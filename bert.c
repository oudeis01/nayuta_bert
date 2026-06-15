/* Inference for BERT-base-uncased model in pure C.
 *
 * Based on llama2.c by Andrej Karpathy, adapted for BERT architecture.
 * Reference: modernbert.c by Hardik Vala (bidirectional attention pattern).
 *
 * Key differences from Llama (run.c):
 *   1. Embeddings: word + position + token_type + LayerNorm (not token-only)
 *   2. Normalization: LayerNorm with bias (not RMSNorm without bias)
 *   3. Attention: bidirectional N×N (not causal mask)
 *   4. No RoPE (learned position embeddings instead)
 *   5. Activation: GELU (not SiLU)
 *   6. FFN: standard 2-layer with bias (not SwiGLU 3-layer without bias)
 *   7. Post-norm (not pre-norm)
 *
 * Every operation is an explicit loop for operation-level hook insertion.
 * No OpenMP, no BLAS — fully serial, fully observable.
 *
 * Compile with -DINSTALLATION_MODE to enable queue-based event stream:
 *   ZeroMQ PUSH for FMA batches, OSC for structural events.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <time.h>
#if defined _WIN32
    #include "win.h"
#else
    #include <unistd.h>
    #include <sys/mman.h>
#endif

// ----------------------------------------------------------------------------
// Model structures

#define ZMQ_DEFAULT_PORT 5555

typedef struct {
    int dim;          // hidden size (768 for base)
    int hidden_dim;   // intermediate/FFN size (3072 for base)
    int n_layers;     // number of transformer layers (12 for base)
    int n_heads;      // number of attention heads (12 for base)
    int vocab_size;   // vocabulary size (30522)
    int seq_len;      // max sequence length (512)
} Config;

typedef struct {
    // Embedding weights
    float* word_embedding;       // (vocab_size, dim)
    float* position_embedding;   // (seq_len, dim)
    float* token_type_embedding; // (2, dim)
    float* emb_ln_w;             // (dim,)
    float* emb_ln_b;             // (dim,)
    // Attention weights (all n_layers stacked contiguously)
    float* wq;           // (n_layers, dim, dim)
    float* bq;           // (n_layers, dim)
    float* wk;           // (n_layers, dim, dim)
    float* bk;           // (n_layers, dim)
    float* wv;           // (n_layers, dim, dim)
    float* bv;           // (n_layers, dim)
    float* wo;           // (n_layers, dim, dim)
    float* bo;           // (n_layers, dim)
    float* attn_ln_w;    // (n_layers, dim)
    float* attn_ln_b;    // (n_layers, dim)
    // FFN weights (all n_layers stacked contiguously)
    float* wup;          // (n_layers, hidden_dim, dim)  intermediate dense
    float* bup;          // (n_layers, hidden_dim)
    float* wdown;        // (n_layers, dim, hidden_dim)  output dense
    float* bdown;        // (n_layers, dim)
    float* ffn_ln_w;     // (n_layers, dim)
    float* ffn_ln_b;     // (n_layers, dim)
    // Pooler (optional, not used in forward pass)
    float* pooler_w;     // (dim, dim)
    float* pooler_b;     // (dim,)
} Weights;

typedef struct {
    float* x;       // (seq_len, dim) main activation
    float* xb;      // (seq_len, dim) buffer inside residual branch
    float* xb2;     // (seq_len, dim) additional buffer
    float* hb;      // (seq_len, hidden_dim) FFN intermediate
    float* q;       // (seq_len, dim) queries for all positions
    float* k;       // (seq_len, dim) keys for all positions
    float* v;       // (seq_len, dim) values for all positions
    float* att;     // (n_heads, seq_len, seq_len) attention scores
} RunState;

typedef struct {
    Config config;
    Weights weights;
    RunState state;
    int fd;
    float* data;
    ssize_t file_size;
} Model;

// ----------------------------------------------------------------------------
// Hook system for installation mode (protocol v2)
//
// Architecture: producer-consumer queue with ZeroMQ + OSC
//
// bert.c (this process) is the producer:
//   - Every floating-point op (FMA + non-FMA) emits one OpRec
//   - OpRecs are batched into OpMsg messages over ZeroMQ PUSH
//   - Structural milestones go out via OSC to SuperCollider
//   - ZeroMQ PUSH blocks when HWM is reached → natural backpressure
//   - Consumer rate determines effective throughput (~1092 ops/sec)
//
// ZeroMQ PUSH socket (tcp://*:5555), v2 binary protocol:
//   OpMsg header (16 bytes):
//     uint64 base_op_count    // op_count of records[0]
//     uint16 count            // number of valid records (≤ BATCH_SIZE)
//     uint16 version          // = 2
//     uint32 reserved
//   Followed by `count` × OpRec (24 bytes each):
//     uint32 op_count_lo      // low 32 bits of this record's op_count
//     uint8  op_type          // OpType enum
//     uint8  layer            // 0..11, 0xFF for embed/global
//     uint8  head             // 0..11, 0xFF if N/A
//     uint8  flags            // bit0=q_pos valid, bit1=k_pos valid
//     uint16 q_pos            // 0..n_tokens, 0xFFFF if N/A
//     uint16 k_pos            // 0..n_tokens, 0xFFFF if N/A; reused as i-index
//     float  a, b, r          // operand_a, operand_b, result
//   Max message size: 16 + 128*24 = 3088 bytes
//   HWM: 3000 messages (~50 seconds of buffer at design pace)
//
// OSC events (UDP localhost:57120):
//   op_count is sent as OSC int64 ('h') because a single N=32 sequence already
//   exceeds INT32_MAX (~2.74B ops) and the corpus pass is ~5e15 ops.
//   /bert/embed          <pos:int32> <token_id:int32> <op_count:int64>
//   /bert/qkv            <layer:int32> <pos:int32> <op_count:int64>
//   /bert/att            <layer:int32> <head:int32> <q_pos:int32> <k_pos:int32> <score:float>   pre-softmax (debug)
//   /bert/att_w          <layer:int32> <head:int32> <q_pos:int32> <k_pos:int32> <weight:float>  post-softmax (trigger)
//   /bert/token_att      <layer:int32> <q_pos:int32> <op_count:int64>                           Axis 1 (~12 min, N=512)
//   /bert/outproj        <layer:int32> <pos:int32> <op_count:int64>
//   /bert/ffn            <layer:int32> <pos:int32> <op_count:int64>
//   /bert/token_layer    <layer:int32> <q_pos:int32> <op_count:int64>                           Axis 2 (~2 hr, N=512)
//   /bert/layer          <layer:int32> <op_count:int64>                                         Axis 3 (~43 days, N=512)
//   /bert/sequence_start <seq_idx:int32> <source_id:int32> <n_tokens:int32> <op_count:int64>
//   /bert/sequence_end   <seq_idx:int32> <op_count:int64>                                       Axis 4 (~1.4 yr, N=512)
//   /bert/done           <op_count:int64>                                                       Axis 5 (corpus complete)
//   /bert/clock          <op_count:int64> <elapsed:double> <progress:double>

#define OSC_DEFAULT_PORT "57120"
#define OSC_DEFAULT_HOST "localhost"

#ifdef INSTALLATION_MODE

#include <zmq.h>
#include <lo/lo.h>
#include <stdint.h>
#include <assert.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <signal.h>
#include <time.h>

#define ZMQ_HWM 3000
#define ZMQ_DEFAULT_PORT 5555
#define BATCH_SIZE 128
#define PROTOCOL_VERSION 2
#define CLOCK_INTERVAL 1092  // emit clock ~every 1092 ops (= 1 per second at design pace)
#define FLOW_INTERVAL  1092  // emit /bert/op_flow ~every 1092 ops (= 1 per second at design pace)
// Wall-clock interval between word-cloud triggers. Rate-limit independent.
// Varies by computation phase: +WORD_PHASE_BONUS_MS during QKV, +half during FFN,
// 0 during attention — so timing is process-driven, not fixed.
// Per-trigger jitter of 0-480ms from (trigger_pos % 7)*80 adds irregularity.
// Target: ~2s average per speaker across 6 channels (11 sounds/cloud ÷ 6ch ≈ 2s/ch).
#define WORD_MIN_INTERVAL_MS  2000   // base: 2 s between word clouds
#define WORD_PHASE_BONUS_MS   1000   // +1 s during QKV, +500 ms during FFN
#define WORD_WALK_RESET       20     // re-inject sequence position every N graph steps

// corpus.bin layout (little-endian, mmap-friendly). Written by tokenize_corpus.py.
#define CORPUS_MAGIC    0x4E534252u  // "NSBR"
#define CORPUS_VERSION  1
#define CORPUS_NAME_LEN 56

// Checkpoint format (single file, atomic rename on save).
// Cadence: every /bert/token_layer event, gated by wall-clock interval.
// Saves enough state to resume mid-layer at q_pos boundary.
#define CKPT_MAGIC   0x4E435054u  // "NCPT"
#define CKPT_VERSION 1

// Whisper graph integration (§7 of integration design doc)
#define WORDS_MAGIC  0x4E574252u  // "NWBR" — corpus_words.bin
#define WORDS_VERSION 2            // v2: payload = lemma_id (was node_id in v1)
#define GRAPH_MAGIC  0x57475242u  // "WGRB" — whisper_graph.bin
#define GRAPH_VERSION 2            // v2: lemma-based graph (was surface-based in v1)
#define LOOKUP_MAGIC 0x00524156u  // "VAR\0" — variant_lookup.bin
#define NO_VARIANT   255u          // sentinel: no variant chosen
#define WHISPER_MAX_NBR 10
#define GRAPH_HEADER_SIZE 252

typedef struct __attribute__((packed)) {
    uint32_t node_id;
    uint32_t count;
    float    affinity[8];
    uint8_t  is_bridge;
    uint8_t  _pad[3];
    uint32_t neighbor_off;
    uint16_t n_neighbors;
    uint16_t _pad2;
} GraphNode;

typedef struct __attribute__((packed)) {
    uint32_t node_id;
    float    dist;
} GraphNeighbor;

typedef struct {
    int     fd;
    size_t  file_size;
    void   *base;
    int     n_nodes;
    int     words_fd;
    size_t  words_file_size;
    void   *words_base;
    uint32_t corpus_n_seqs;
    // variant_lookup.bin (optional — NULL if not loaded)
    int      lookup_fd;
    size_t   lookup_file_size;
    void    *lookup_base;
    uint32_t lookup_n_lemmas;
    uint32_t lookup_k;
    const uint8_t *lookup_table;  // [n_lemmas][lookup_k], NO_VARIANT=255
    int64_t *last_fired_ms;       // [n_nodes], monotonic ms; 0 = never fired
} WhisperCtx;

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t version;
    uint32_t n_sources;
    uint32_t n_seqs;
    uint64_t total_tokens;
    uint64_t reserved;
} CorpusHeader;  // 32 bytes

typedef struct __attribute__((packed)) {
    uint32_t source_id;
    uint32_t _pad;
    char     name[CORPUS_NAME_LEN];
} CorpusSource;  // 64 bytes

typedef struct __attribute__((packed)) {
    uint32_t source_id;
    uint32_t seq_len;
    uint64_t byte_offset;
} CorpusSeq;     // 16 bytes

// Checkpoint header. Followed by tokens[n_tokens] (int32) and four
// (n_tokens × dim) float tensors (x, q, k, v) — RunState slice needed to
// resume forward() at (layer_idx, next_q_pos). When layer_idx==0 and
// next_q_pos==0 the tensors are unused but still written for format
// uniformity (worst case ~6 MB at N=512, dim=768).
typedef struct __attribute__((packed)) {
    uint32_t magic;             // CKPT_MAGIC
    uint32_t version;           // CKPT_VERSION
    uint32_t corpus_n_sources;  // identity check vs corpus.bin header
    uint32_t corpus_n_seqs;
    uint64_t corpus_total_tokens;
    uint64_t corpus_start_unix; // wall-clock epoch of very first run
    uint64_t op_count;          // cumulative ops at this checkpoint
    uint32_t seq_idx;           // 0..n_seqs (== n_seqs => corpus complete)
    uint32_t layer_idx;         // 0..n_layers-1
    uint32_t next_q_pos;        // 0..n_tokens-1
    uint32_t n_tokens;          // for payload sizing
    uint32_t dim;               // for payload sizing
    uint32_t reserved;
} CkptHeader;  // 64 bytes

#define POS_NA  ((uint16_t)0xFFFF)
#define LH_NA   ((uint8_t)0xFF)

// Op type taxonomy (1 byte). Values match the implementation order in forward();
// the consumer can derive a human-readable label via OP_TYPE_NAMES.
typedef enum {
    OP_EMB_POS_ADD       = 0,
    OP_EMB_TT_ADD        = 1,
    OP_LN_MEAN_ACC       = 2,
    OP_LN_VAR_ACC        = 3,
    OP_LN_RSQRT          = 4,
    OP_LN_NORM           = 5,
    OP_LN_GAMMA          = 6,
    OP_LN_BETA           = 7,
    OP_MUL_QKV_PROJ      = 8,
    OP_ADD_BIAS_QKV      = 9,
    OP_MUL_ATTN_QK       = 10,
    OP_ATT_SCALE         = 11,
    OP_SOFTMAX_EXP       = 12,
    OP_SOFTMAX_SUM       = 13,
    OP_SOFTMAX_DIV       = 14,
    OP_MUL_ATTN_AV       = 15,
    OP_MUL_OUT_PROJ      = 16,
    OP_ADD_BIAS_OUT      = 17,
    OP_ADD_RESIDUAL_ATTN = 18,
    OP_MUL_FFN_UP        = 19,
    OP_ADD_BIAS_FFN_UP   = 20,
    OP_GELU              = 21,
    OP_MUL_FFN_DOWN      = 22,
    OP_ADD_BIAS_FFN_DOWN = 23,
    OP_ADD_RESIDUAL_FFN  = 24,
    OP_TYPE_COUNT        = 25
} OpType;

typedef struct __attribute__((packed)) {
    uint32_t op_count_lo;   // low 32 bits of this record's op_count
    uint8_t  op_type;       // OpType
    uint8_t  layer;         // 0..n_layers-1, or LH_NA
    uint8_t  head;          // 0..n_heads-1, or LH_NA
    uint8_t  flags;         // bit0=q_pos valid, bit1=k_pos valid
    uint16_t q_pos;         // or POS_NA
    uint16_t k_pos;         // or POS_NA (reused for i-index)
    float    a;             // operand_a (or input for unary)
    float    b;             // operand_b (or 0 for unary)
    float    r;             // result of the op
} OpRec;                    // 24 bytes

typedef struct __attribute__((packed)) {
    uint64_t base_op_count; // op_count of records[0]
    uint16_t count;         // number of valid records
    uint16_t version;       // PROTOCOL_VERSION
    uint32_t reserved;
    OpRec    records[BATCH_SIZE];
} OpMsg;                    // header 16 B + 128*24 = 3088 bytes max

// ---------------------------------------------------------------------------
// Residual-stream PCA records (opt-in, --residual-basis). At each residual
// readout (post-attention LN, post-FFN LN) the 768-d residual is projected onto
// a FIXED PCA basis -> 3 coords, so the wire payload stays tiny. Carried over
// the SAME ZMQ socket as OpMsg; the 16-byte header is identical and `reserved`
// is the msg_type discriminator (0 = OpMsg, 1 = ResidualMsg) so a consumer
// branches on it without any new framing. Emission is gated on a loaded basis,
// so without --residual-basis the install behaves exactly as before.
#define RESIDUAL_MSG_TYPE 1u
#define RESIDUAL_BATCH 128
typedef struct __attribute__((packed)) {
    uint8_t  layer;
    uint8_t  strand;   // 0 = post-attn, 1 = post-ffn
    uint16_t q_pos;
    float    c0, c1, c2;
} ResidualRec;          // 16 bytes
typedef struct __attribute__((packed)) {
    uint64_t base_op_count; // op_count when this batch began (timeline only)
    uint16_t count;
    uint16_t version;
    uint32_t reserved;      // = RESIDUAL_MSG_TYPE
    ResidualRec records[RESIDUAL_BATCH];
} ResidualMsg;          // 16-byte header (matches OpMsg) + 128*16

// Fixed PCA basis (residual_basis.bin, written by the pilot tool). Per layer:
// mean[dim] + n_pcs principal components, SHARED across both strands.
typedef struct {
    int   loaded;
    int   n_layers, dim, n_pcs;
    float *mu;   // [n_layers * dim]
    float *pc;   // [n_layers * n_pcs * dim]
} ResidualBasis;
static ResidualBasis g_rbasis = {0};
static const char *g_residual_basis_path = NULL;
static int load_residual_basis(const char* path);

#define MAX_OSC_TARGETS 8

typedef struct {
    unsigned long long op_count;
    unsigned long long op_total;
    int n_tokens;
    struct timespec start_time;       // CLOCK_MONOTONIC, for /bert/clock elapsed
    uint64_t corpus_start_unix;       // CLOCK_REALTIME epoch, persisted via ckpt
    unsigned long long next_clock;
    void *zmq_ctx;
    void *zmq_push;
    lo_address osc_addrs[MAX_OSC_TARGETS];
    const char *osc_hosts[MAX_OSC_TARGETS];
    const char *osc_ports[MAX_OSC_TARGETS]; // per-target port; NULL = use osc_port default
    int n_osc_targets;
    const char *osc_port;           // OSC UDP port string (default "57120")
    OpMsg msg;
    int batch_idx;
    ResidualMsg rmsg;               // residual-stream PCA batch (opt-in)
    int r_batch_idx;

    // Checkpoint / shutdown control
    const char *ckpt_path;            // NULL => ckpt disabled
    long long ckpt_interval_ms;       // wall-clock interval between saves
    long long last_ckpt_mono_ms;      // monotonic ms at last save
    volatile sig_atomic_t shutdown_requested;
    int early_shutdown;               // suppress parity warning on signal-driven exit

    // Corpus identity (for ckpt validation)
    uint32_t corpus_n_sources;
    uint32_t corpus_n_seqs;
    uint64_t corpus_total_tokens;

    // Whisper trigger gating (0 = disabled = current behaviour)
    float     whisper_threshold;      // att_w minimum to fire
    long long whisper_debounce_ms;    // per-node cooldown in ms
    long long whisper_min_interval_ms; // global minimum interval between any two fires
    int64_t   whisper_last_any_ms;    // monotonic ms of last successful fire

    // Rate limit & ZMQ bypass
    unsigned long long rate_limit;    // 0 = unlimited; target ops/sec (e.g. 1092)
    unsigned long long rate_start_ops; // op_count at init, for resume-safe pacing
    int no_zmq;                       // 1 = skip ZMQ entirely (OSC-only mode)

    // /bert/op_flow state — feeds SC ambient audio (~1/sec at design pace)
    unsigned long long next_flow;
    float     flow_r_ema;
    uint8_t   flow_op_type;
    int8_t    flow_layer;
    int16_t   flow_q_pos;

    // /bert/word_trigger state — process-based voice triggers, wall-clock gated
    // node_ids and wctx are borrowed; valid for current forward_from() call.
    const int32_t   *word_node_ids;    // seq's lemma_id per position, NULL if unavailable
    int              word_n_tokens;
    const WhisperCtx *word_wctx;       // graph for neighbor lookup + osc_whisper
    int32_t          word_next_lid;    // graph-walk: next suggested word; -1 = pos cycle
    int              word_trigger_pos; // position cycle index (mod n_tokens)
    int              word_walk_depth;  // graph steps since last sequence-position reset
    long long        word_last_ms;     // monotonic ms of last trigger

    // Capture-stop (web full-dump): exit cleanly once a target (layer, q_pos)
    // has fully completed. -1 = disabled (normal run, no early stop).
    int capture_stop_layer;
    int capture_stop_qpos;
} HookCtx;

static HookCtx g_hook;

// Pure: total emit-record count for a single forward pass at a given sequence
// length. Mirrors what `forward()` actually emits via hook_emit (FMA + non-FMA),
// which is what `op_total` is checked against in hook_cleanup.
//
// Per-LayerNorm op count: 5*D element-wise records + 1 RSQRT reduction.
// Embedding block (per token): pos_add(D) + tt_add(D) + LN(5*D + 1).
unsigned long long ops_for_sequence(int n_tokens, int dim, int hidden_dim,
                                     int n_layers, int n_heads) {
    int head_size = dim / n_heads;
    unsigned long long N  = n_tokens;
    unsigned long long D  = dim;
    unsigned long long HD = hidden_dim;
    unsigned long long L  = n_layers;
    unsigned long long H  = n_heads;
    unsigned long long dh = head_size;

    unsigned long long ln_per = 5 * D + 1;
    unsigned long long emb    = N * (2 * D + ln_per);

    unsigned long long qkv_mm    = 3 * N * D * D;
    unsigned long long qkv_bias  = 3 * N * D;
    unsigned long long att_score = H * N * N * dh;
    unsigned long long att_scale = H * N * N;
    unsigned long long att_sm    = H * N * 3 * N;
    unsigned long long att_wsum  = H * N * N * dh;
    unsigned long long out_mm    = N * D * D;
    unsigned long long out_bias  = N * D;
    unsigned long long res1      = N * D;
    unsigned long long ln1       = N * ln_per;
    unsigned long long ffn_up    = N * D * HD;
    unsigned long long ffn_ubias = N * HD;
    unsigned long long ffn_gelu  = N * HD;
    unsigned long long ffn_down  = N * HD * D;
    unsigned long long ffn_dbias = N * D;
    unsigned long long res2      = N * D;
    unsigned long long ln2       = N * ln_per;

    unsigned long long per_layer = qkv_mm + qkv_bias + att_score + att_scale
        + att_sm + att_wsum + out_mm + out_bias + res1 + ln1
        + ffn_up + ffn_ubias + ffn_gelu + ffn_down + ffn_dbias + res2 + ln2;

    return emb + L * per_layer;
}

// Set up sockets, OSC target, message buffer. Caller fills op_total/op_count
// and next_clock (so resume can restart at non-zero op_count).
static void hook_init_common(int zmq_port) {
    g_hook.batch_idx = 0;
    memset(&g_hook.msg, 0, sizeof(OpMsg));
    g_hook.msg.version = PROTOCOL_VERSION;

    g_hook.r_batch_idx = 0;
    memset(&g_hook.rmsg, 0, sizeof(ResidualMsg));
    g_hook.rmsg.version = PROTOCOL_VERSION;
    g_hook.rmsg.reserved = RESIDUAL_MSG_TYPE;
    if (g_residual_basis_path) load_residual_basis(g_residual_basis_path);

    if (!g_hook.no_zmq) {
        g_hook.zmq_ctx = zmq_ctx_new();
        if (!g_hook.zmq_ctx) {
            fprintf(stderr, "[hook] zmq_ctx_new failed\n"); exit(EXIT_FAILURE);
        }
        g_hook.zmq_push = zmq_socket(g_hook.zmq_ctx, ZMQ_PUB);
        if (!g_hook.zmq_push) {
            fprintf(stderr, "[hook] zmq_socket failed\n"); exit(EXIT_FAILURE);
        }
        int hwm = ZMQ_HWM;
        zmq_setsockopt(g_hook.zmq_push, ZMQ_SNDHWM, &hwm, sizeof(hwm));
        char endpoint[64];
        snprintf(endpoint, sizeof(endpoint), "tcp://*:%d", zmq_port);
        if (zmq_bind(g_hook.zmq_push, endpoint) != 0) {
            fprintf(stderr, "[hook] zmq_bind %s failed: %s\n",
                    endpoint, zmq_strerror(zmq_errno()));
            exit(EXIT_FAILURE);
        }
        fprintf(stderr, "[hook] ZeroMQ PUB bound to %s (HWM=%d, protocol v%d)\n",
                endpoint, hwm, PROTOCOL_VERSION);
    } else {
        fprintf(stderr, "[hook] ZeroMQ disabled (--no-zmq)\n");
    }

    const char *default_port = g_hook.osc_port ? g_hook.osc_port : OSC_DEFAULT_PORT;
    for (int i = 0; i < g_hook.n_osc_targets; i++) {
        const char *port = g_hook.osc_ports[i] ? g_hook.osc_ports[i] : default_port;
        g_hook.osc_addrs[i] = lo_address_new(g_hook.osc_hosts[i], port);
        fprintf(stderr, "[hook] OSC target %d: %s:%s\n", i, g_hook.osc_hosts[i], port);
    }

    clock_gettime(CLOCK_MONOTONIC, &g_hook.start_time);
    g_hook.rate_start_ops = g_hook.op_count;

    fprintf(stderr, "[hook] total ops: %llu (%.3fB)\n",
            g_hook.op_total, g_hook.op_total / 1e9);
    if (g_hook.rate_limit > 0)
        fprintf(stderr, "[hook] rate limit: %llu ops/sec\n", g_hook.rate_limit);
}

// Single-sequence dev/test mode (legacy single-token-file invocation).
void hook_init(int n_tokens, int dim, int hidden_dim, int n_layers, int n_heads,
               int zmq_port) {
    g_hook.op_total = ops_for_sequence(n_tokens, dim, hidden_dim,
                                       n_layers, n_heads);
    g_hook.op_count = 0;
    g_hook.next_clock = CLOCK_INTERVAL;
    g_hook.next_flow  = FLOW_INTERVAL;
    g_hook.flow_r_ema    = 0.0f;
    g_hook.flow_op_type  = 0;
    g_hook.flow_layer    = -1;
    g_hook.flow_q_pos    = -1;
    g_hook.word_node_ids  = NULL;
    g_hook.word_n_tokens  = 0;
    g_hook.word_wctx      = NULL;
    g_hook.word_next_lid  = -1;
    g_hook.word_trigger_pos = 0;
    g_hook.word_walk_depth  = 0;
    g_hook.word_last_ms   = 0;
    g_hook.n_tokens = n_tokens;
    g_hook.corpus_start_unix = 0;
    g_hook.ckpt_path = NULL;
    g_hook.ckpt_interval_ms = 0;
    g_hook.shutdown_requested = 0;
    g_hook.early_shutdown = 0;
    g_hook.capture_stop_layer = -1;
    g_hook.capture_stop_qpos = -1;
    hook_init_common(zmq_port);
}

// Multi-sequence corpus mode. resume_op_count and corpus_start_unix come from
// a checkpoint when resuming, otherwise pass 0 / time(NULL). corpus_n_sources
// / corpus_n_seqs / corpus_total_tokens are stored for ckpt identity checks.
// ckpt_path = NULL disables checkpoint writing.
void hook_init_corpus(const uint32_t *seq_lens, int n_seqs,
                      int dim, int hidden_dim, int n_layers, int n_heads,
                      int zmq_port,
                      unsigned long long resume_op_count,
                      uint64_t corpus_start_unix,
                      uint32_t corpus_n_sources, uint32_t corpus_n_seqs,
                      uint64_t corpus_total_tokens,
                      const char *ckpt_path,
                      long long ckpt_interval_ms) {
    unsigned long long total = 0;
    for (int i = 0; i < n_seqs; i++) {
        total += ops_for_sequence((int)seq_lens[i], dim, hidden_dim,
                                  n_layers, n_heads);
    }
    g_hook.op_total = total;
    g_hook.op_count = resume_op_count;
    g_hook.next_clock = ((resume_op_count / CLOCK_INTERVAL) + 1) * CLOCK_INTERVAL;
    g_hook.next_flow  = ((resume_op_count / FLOW_INTERVAL)  + 1) * FLOW_INTERVAL;
    g_hook.flow_r_ema    = 0.0f;
    g_hook.flow_op_type  = 0;
    g_hook.flow_layer    = -1;
    g_hook.flow_q_pos    = -1;
    g_hook.word_node_ids  = NULL;
    g_hook.word_n_tokens  = 0;
    g_hook.word_wctx      = NULL;
    g_hook.word_next_lid  = -1;
    g_hook.word_trigger_pos = 0;
    g_hook.word_walk_depth  = 0;
    g_hook.word_last_ms   = 0;
    g_hook.n_tokens = 0;
    g_hook.corpus_start_unix = corpus_start_unix;
    g_hook.corpus_n_sources = corpus_n_sources;
    g_hook.corpus_n_seqs = corpus_n_seqs;
    g_hook.corpus_total_tokens = corpus_total_tokens;
    g_hook.ckpt_path = ckpt_path;
    g_hook.ckpt_interval_ms = ckpt_interval_ms;
    g_hook.shutdown_requested = 0;
    g_hook.early_shutdown = 0;
    g_hook.capture_stop_layer = -1;
    g_hook.capture_stop_qpos = -1;
    hook_init_common(zmq_port);
    {
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        g_hook.last_ckpt_mono_ms =
            (long long)now.tv_sec * 1000 + now.tv_nsec / 1000000;
    }
    fprintf(stderr, "[hook] corpus mode: %d sequences (resume_op_count=%llu)\n",
            n_seqs, resume_op_count);
    if (ckpt_path) {
        fprintf(stderr, "[hook] ckpt: path=%s interval=%lld ms\n",
                ckpt_path, ckpt_interval_ms);
    }
}

// Called once per sequence (before forward_from) to arm word triggers.
// node_ids and wctx are borrowed; valid for the duration of the forward pass.
// Pass NULL for both on resume paths where node_ids is unavailable.
void hook_set_word_context(const int32_t *node_ids, int n_tokens,
                           const WhisperCtx *wctx) {
    g_hook.word_node_ids    = node_ids;
    g_hook.word_n_tokens    = n_tokens;
    g_hook.word_wctx        = wctx;
    g_hook.word_next_lid    = -1;
    g_hook.word_trigger_pos = 0;
    g_hook.word_walk_depth  = 0;
    // word_last_ms intentionally not reset — preserves inter-cloud interval across seqs
}

// Flush current OpMsg batch over ZeroMQ PUSH and enforce rate limit.
static void hook_flush_batch(void) {
    if (g_hook.batch_idx == 0) return;
    g_hook.msg.base_op_count = g_hook.op_count - g_hook.batch_idx;
    g_hook.msg.count = (uint16_t)g_hook.batch_idx;
    g_hook.msg.version = PROTOCOL_VERSION;
    g_hook.msg.reserved = 0;
    size_t bytes = 16 + (size_t)g_hook.batch_idx * sizeof(OpRec);
    // ZMQ_DONTWAIT: skip send when no PULL consumer is connected or HWM is
    // reached, instead of blocking indefinitely.  Safe for SC-only testing
    // without a ZMQ graphics consumer; dropped batches are acceptable because
    // structural state is carried by OSC events, not ZMQ OpRecs.
    if (!g_hook.no_zmq)
        zmq_send(g_hook.zmq_push, &g_hook.msg, bytes, ZMQ_DONTWAIT);
    g_hook.batch_idx = 0;

    // Rate limiter: sleep until we're on pace with the target ops/sec.
    // Uses start_time + rate_start_ops so resume mode starts from a clean
    // relative clock, not from op_count=0.
    if (g_hook.rate_limit > 0) {
        unsigned long long ops_done = g_hook.op_count - g_hook.rate_start_ops;
        double target_elapsed = (double)ops_done / (double)g_hook.rate_limit;
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        double actual_elapsed = (now.tv_sec  - g_hook.start_time.tv_sec)
                              + (now.tv_nsec - g_hook.start_time.tv_nsec) * 1e-9;
        double sleep_sec = target_elapsed - actual_elapsed;
        if (sleep_sec > 0.001) {
            struct timespec ts;
            ts.tv_sec  = (time_t)sleep_sec;
            ts.tv_nsec = (long)((sleep_sec - (double)ts.tv_sec) * 1e9);
            nanosleep(&ts, NULL);
            // SIGINT interrupts nanosleep — check here so Ctrl+C exits promptly.
            if (g_hook.shutdown_requested) exit(EXIT_SUCCESS);
        }
    }
}

// ---- Residual-stream PCA projection (opt-in via --residual-basis) ----
static int load_residual_basis(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "[residual] cannot open basis %s: %s\n",
                path, strerror(errno));
        return 0;
    }
    uint32_t hdr[6];
    if (fread(hdr, sizeof(uint32_t), 6, f) != 6 || hdr[0] != 0x53414252u) {
        fprintf(stderr, "[residual] bad basis header in %s\n", path);
        fclose(f);
        return 0;
    }
    int nl = (int)hdr[2], dim = (int)hdr[3], npc = (int)hdr[4];
    size_t mu_n = (size_t)nl * dim;
    size_t pc_n = (size_t)nl * npc * dim;
    g_rbasis.mu = (float*)malloc(mu_n * sizeof(float));
    g_rbasis.pc = (float*)malloc(pc_n * sizeof(float));
    if (!g_rbasis.mu || !g_rbasis.pc) {
        fprintf(stderr, "[residual] out of memory loading basis\n");
        free(g_rbasis.mu); free(g_rbasis.pc);
        g_rbasis.mu = g_rbasis.pc = NULL;
        fclose(f);
        return 0;
    }
    int ok = 1;
    for (int l = 0; l < nl && ok; l++) {
        if (fread(g_rbasis.mu + (size_t)l * dim,
                  sizeof(float), dim, f) != (size_t)dim) ok = 0;
        if (ok && fread(g_rbasis.pc + (size_t)l * npc * dim,
                  sizeof(float), (size_t)npc * dim, f) != (size_t)npc * dim) ok = 0;
    }
    fclose(f);
    if (!ok) {
        fprintf(stderr, "[residual] short read in %s\n", path);
        free(g_rbasis.mu); free(g_rbasis.pc);
        g_rbasis.mu = g_rbasis.pc = NULL;
        return 0;
    }
    g_rbasis.n_layers = nl;
    g_rbasis.dim = dim;
    g_rbasis.n_pcs = npc;
    g_rbasis.loaded = 1;
    fprintf(stderr, "[residual] basis loaded: %d layers, dim=%d, %d PCs "
            "(msg_type=%u)\n", nl, dim, npc, RESIDUAL_MSG_TYPE);
    return 1;
}

// Flush the residual batch as one ResidualMsg over the shared ZMQ socket.
static void hook_flush_residual(void) {
    if (g_hook.r_batch_idx == 0) return;
    g_hook.rmsg.base_op_count = g_hook.op_count;
    g_hook.rmsg.count = (uint16_t)g_hook.r_batch_idx;
    g_hook.rmsg.version = PROTOCOL_VERSION;
    g_hook.rmsg.reserved = RESIDUAL_MSG_TYPE;
    size_t bytes = 16 + (size_t)g_hook.r_batch_idx * sizeof(ResidualRec);
    if (!g_hook.no_zmq)
        zmq_send(g_hook.zmq_push, &g_hook.rmsg, bytes, ZMQ_DONTWAIT);
    g_hook.r_batch_idx = 0;
}

// Project one residual vector (post-attn or post-ffn at a token position) onto
// the layer's PCA basis and queue 3 coords. No-op until a basis is loaded.
static inline void hook_emit_residual(uint8_t layer, uint8_t strand,
                                      uint16_t q_pos, const float* x) {
    if (!g_rbasis.loaded || layer >= g_rbasis.n_layers) return;
    int dim = g_rbasis.dim, npc = g_rbasis.n_pcs;
    const float* mu = g_rbasis.mu + (size_t)layer * dim;
    const float* pc = g_rbasis.pc + (size_t)layer * npc * dim;
    float c[3] = {0.0f, 0.0f, 0.0f};
    int kn = npc < 3 ? npc : 3;
    for (int k = 0; k < kn; k++) {
        const float* pk = pc + (size_t)k * dim;
        float acc = 0.0f;
        for (int i = 0; i < dim; i++) acc += (x[i] - mu[i]) * pk[i];
        c[k] = acc;
    }
    ResidualRec* r = &g_hook.rmsg.records[g_hook.r_batch_idx++];
    r->layer = layer;
    r->strand = strand;
    r->q_pos = q_pos;
    r->c0 = c[0]; r->c1 = c[1]; r->c2 = c[2];
    if (g_hook.r_batch_idx >= RESIDUAL_BATCH) hook_flush_residual();
}

void hook_cleanup(void) {
    hook_flush_batch();
    hook_flush_residual();
    if (!g_hook.early_shutdown && g_hook.op_count != g_hook.op_total) {
        fprintf(stderr,
                "[hook] WARNING: op_count(%llu) != op_total(%llu); diff=%lld\n",
                g_hook.op_count, g_hook.op_total,
                (long long)g_hook.op_count - (long long)g_hook.op_total);
    }
    if (!g_hook.no_zmq) {
        zmq_close(g_hook.zmq_push);
        zmq_ctx_destroy(g_hook.zmq_ctx);
    }
    for (int i = 0; i < g_hook.n_osc_targets; i++)
        lo_address_free(g_hook.osc_addrs[i]);
}

// Multi-target OSC send helpers
#define OSC_SEND(path, types, ...) do { \
    for (int _oi = 0; _oi < g_hook.n_osc_targets; _oi++) \
        lo_send(g_hook.osc_addrs[_oi], path, types, __VA_ARGS__); \
} while(0)

#define OSC_SEND_MSG(path, msg) do { \
    for (int _oi = 0; _oi < g_hook.n_osc_targets; _oi++) \
        lo_send_message(g_hook.osc_addrs[_oi], path, msg); \
} while(0)

// Forward declaration: defined below, after forward decls for osc_whisper/whisper_get_node
static void hook_check_word(long long now_ms);

// Emit periodic clock event (~1 per second of ops)
static inline void hook_check_clock(void) {
    if (g_hook.op_count < g_hook.next_clock) return;
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    double elapsed = (now.tv_sec - g_hook.start_time.tv_sec)
        + (now.tv_nsec - g_hook.start_time.tv_nsec) / 1e9;
    double progress = (double)g_hook.op_count / (double)g_hook.op_total * 100.0;
    OSC_SEND( "/bert/clock", "hdd",
            (int64_t)g_hook.op_count, elapsed, progress);
    long long now_ms = (long long)now.tv_sec * 1000 + now.tv_nsec / 1000000;
    hook_check_word(now_ms);
    g_hook.next_clock += CLOCK_INTERVAL;
}

// Emit /bert/op_flow every FLOW_INTERVAL ops — feeds SC ambient audio.
static inline void hook_check_flow(void) {
    if (g_hook.op_count < g_hook.next_flow) return;
    OSC_SEND("/bert/op_flow", "iiif",
             (int32_t)g_hook.flow_op_type,
             (int32_t)g_hook.flow_layer,
             (int32_t)g_hook.flow_q_pos,
             g_hook.flow_r_ema);
    g_hook.next_flow += FLOW_INTERVAL;
}

// Forward declarations needed by hook_check_word (defined later in this file)
static void osc_whisper(int32_t node_id, const GraphNode *gn, const WhisperCtx *wctx);
static const GraphNode *whisper_get_node(const WhisperCtx *ctx, int node_id);

// Process-based word cloud trigger. Called from hook_check_clock() with real-time now_ms.
// Wall-clock gated so trigger rate is independent of --rate-limit.
// Interval varies by computation phase + per-trigger jitter (process-derived, not random).
// Periodically resets graph walk to a fresh sequence position for lexical diversity.
static void hook_check_word(long long now_ms) {
    // Phase-dependent interval + deterministic jitter from trigger_pos
    long long jitter_ms  = (long long)(g_hook.word_trigger_pos % 7) * 80LL;
    long long interval_ms = WORD_MIN_INTERVAL_MS + jitter_ms;
    int8_t op = g_hook.flow_op_type;
    if (op >= 8 && op <= 9)           // QKV projection: heavier computation
        interval_ms += WORD_PHASE_BONUS_MS;
    else if (op >= 19 && op <= 24)    // FFN: moderate
        interval_ms += WORD_PHASE_BONUS_MS / 2;

    if (now_ms - g_hook.word_last_ms < interval_ms) return;

    if (!g_hook.word_wctx) { g_hook.word_last_ms = now_ms; return; }

    // Periodically reset walk to explore new areas of the lexicon
    if (g_hook.word_walk_depth >= WORD_WALK_RESET)
        g_hook.word_next_lid = -1;  // force back to sequence-position mode

    int32_t lid = -1;
    const GraphNode *gn = NULL;

    // Graph-walk mode: use neighbor pre-selected from the previous trigger
    if (g_hook.word_next_lid >= 0) {
        gn = whisper_get_node(g_hook.word_wctx, (int)g_hook.word_next_lid);
        if (gn && gn->n_neighbors > 0) { lid = g_hook.word_next_lid; }
        g_hook.word_next_lid = -1;
    }

    // Fallback / reset: cycle through valid sequence positions
    if (lid < 0 && g_hook.word_node_ids && g_hook.word_n_tokens > 0) {
        for (int i = 0; i < g_hook.word_n_tokens; i++) {
            int pos = (g_hook.word_trigger_pos + i) % g_hook.word_n_tokens;
            int32_t c = g_hook.word_node_ids[pos];
            if (c >= 0) {
                const GraphNode *cg = whisper_get_node(g_hook.word_wctx, (int)c);
                if (cg && cg->n_neighbors > 0) {
                    lid = c; gn = cg;
                    g_hook.word_trigger_pos = pos + 1;
                    break;
                }
            }
        }
        g_hook.word_walk_depth = 0;  // fresh start from sequence position
    }

    if (lid < 0) { g_hook.word_last_ms = now_ms; return; }

    // Trigger: reuse whisper path — SC bertWhisper handler plays word + neighbor cloud
    osc_whisper(lid, gn, g_hook.word_wctx);
    g_hook.word_last_ms = now_ms;
    g_hook.word_walk_depth++;

    // Pre-select next word: walk to neighbor using prime-step index for full coverage.
    // Mix in flow_layer so path varies by computation context, not just trigger count.
    const GraphNeighbor *nbrs = (const GraphNeighbor *)
        ((const char *)g_hook.word_wctx->base + gn->neighbor_off);
    int n_nbrs = (int)gn->n_neighbors;
    if (n_nbrs > WHISPER_MAX_NBR) n_nbrs = WHISPER_MAX_NBR;
    if (n_nbrs > 0) {
        int layer_off = (g_hook.flow_layer >= 0) ? (int)g_hook.flow_layer : 0;
        int nbr_idx = (g_hook.word_trigger_pos * 13 + layer_off) % n_nbrs;
        g_hook.word_next_lid = (int32_t)nbrs[nbr_idx].node_id;
    }
}

// Append one OpRec to the batch and flush when full. Increments op_count.
// q_pos / k_pos may be POS_NA when not applicable.
static inline void hook_emit(uint8_t op_type, uint8_t layer, uint8_t head,
                             uint16_t q_pos, uint16_t k_pos,
                             float a, float b, float r) {
    g_hook.op_count++;
    OpRec *rec = &g_hook.msg.records[g_hook.batch_idx++];
    rec->op_count_lo = (uint32_t)g_hook.op_count;
    rec->op_type = op_type;
    rec->layer = layer;
    rec->head = head;
    rec->flags = (uint8_t)(((q_pos != POS_NA) ? 1 : 0)
                         | ((k_pos != POS_NA) ? 2 : 0));
    rec->q_pos = q_pos;
    rec->k_pos = k_pos;
    rec->a = a;
    rec->b = b;
    rec->r = r;

    float abs_r = fabsf(r);
    g_hook.flow_r_ema   = g_hook.flow_r_ema * 0.999f + abs_r * 0.001f;
    g_hook.flow_op_type = op_type;
    g_hook.flow_layer   = (layer  != LH_NA)  ? (int8_t)layer  : -1;
    g_hook.flow_q_pos   = (q_pos  != POS_NA) ? (int16_t)q_pos : -1;

    if (g_hook.batch_idx >= BATCH_SIZE) {
        hook_flush_batch();
    }
    hook_check_clock();
    hook_check_flow();
}

// OSC event senders
static void osc_embed(int pos, int token_id) {
    OSC_SEND( "/bert/embed", "iih",
            pos, token_id, (int64_t)g_hook.op_count);
}
static void osc_qkv(int layer, int pos) {
    OSC_SEND( "/bert/qkv", "iih",
            layer, pos, (int64_t)g_hook.op_count);
}
static void osc_att(int layer, int head, int q_pos, int k_pos, float score) {
    OSC_SEND( "/bert/att", "iiiif",
            layer, head, q_pos, k_pos, score);
}
static void osc_att_w(int layer, int head, int q_pos, int k_pos, float weight) {
    OSC_SEND( "/bert/att_w", "iiiif",
            layer, head, q_pos, k_pos, weight);
}
// Axis 1: 1 token completes attention across all 12 heads (~12 min at N=512).
static void osc_token_att(int layer, int q_pos) {
    OSC_SEND( "/bert/token_att", "iih",
            layer, q_pos, (int64_t)g_hook.op_count);
}
static void osc_outproj(int layer, int pos) {
    OSC_SEND( "/bert/outproj", "iih",
            layer, pos, (int64_t)g_hook.op_count);
}
static void osc_ffn(int layer, int pos) {
    OSC_SEND( "/bert/ffn", "iih",
            layer, pos, (int64_t)g_hook.op_count);
}
// Axis 2: 1 token completes a full transformer layer (~2 hr at N=512).
static void osc_token_layer(int layer, int q_pos) {
    OSC_SEND( "/bert/token_layer", "iih",
            layer, q_pos, (int64_t)g_hook.op_count);
}
// Axis 3: full layer for all tokens (~43 days at N=512).
static void osc_layer(int layer) {
    OSC_SEND( "/bert/layer", "ih",
            layer, (int64_t)g_hook.op_count);
}
static void osc_sequence_start(int seq_idx, int source_id, int n_tokens) {
    OSC_SEND( "/bert/sequence_start", "iiih",
            seq_idx, source_id, n_tokens, (int64_t)g_hook.op_count);
}
// Axis 4: one full sequence done (~1.4 yr at N=512).
static void osc_sequence_end(int seq_idx) {
    OSC_SEND( "/bert/sequence_end", "ih",
            seq_idx, (int64_t)g_hook.op_count);
}
// Axis 5: corpus pass complete.
static void osc_done(void) {
    OSC_SEND( "/bert/done", "h", (int64_t)g_hook.op_count);
}
// Resume: emitted once after a successful ckpt load, before any other event
// from the resumed run. Lets consumers reset / suppress duplicate state.
static void osc_resume(int seq_idx, int layer_idx, int next_q_pos) {
    OSC_SEND( "/bert/resume", "iiih",
            seq_idx, layer_idx, next_q_pos, (int64_t)g_hook.op_count);
}

// OSC /bert/whisper layout (v2, lemma-based):
//   int32  triggered_lemma_id
//   int32  triggered_variant_idx   (always 0 = canonical surface)
//   int32  is_bridge
//   float  affinity[8]             (ecology..power)
//   int32  n_nbrs
//   n_nbrs × { int32 nbr_lemma_id, int32 nbr_variant_idx, float dist }
//
// nbr_variant_idx: precomputed closest surface variant of neighbor given the
// triggered lemma as context (from variant_lookup.bin). 0 if lookup not loaded.
static void osc_whisper(int32_t node_id, const GraphNode *gn,
                        const WhisperCtx *wctx) {
    if (g_hook.n_osc_targets == 0) return;
    const GraphNeighbor *nbrs = (const GraphNeighbor *)
        ((const char *)wctx->base + gn->neighbor_off);
    int n = (int)gn->n_neighbors;
    if (n > WHISPER_MAX_NBR) n = WHISPER_MAX_NBR;

    lo_message msg = lo_message_new();
    lo_message_add_int32(msg, node_id);
    lo_message_add_int32(msg, 0);                  // triggered variant = 0 (canonical)
    lo_message_add_int32(msg, (int32_t)gn->is_bridge);
    for (int d = 0; d < 8; d++)
        lo_message_add_float(msg, gn->affinity[d]);
    lo_message_add_int32(msg, n);
    for (int i = 0; i < n; i++) {
        uint8_t var_idx = 0;
        if (wctx->lookup_table
                && (uint32_t)node_id < wctx->lookup_n_lemmas
                && (uint32_t)i < wctx->lookup_k) {
            uint8_t v = wctx->lookup_table[
                (uint32_t)node_id * wctx->lookup_k + (uint32_t)i];
            if (v != NO_VARIANT) var_idx = v;
        }
        lo_message_add_int32(msg, (int32_t)nbrs[i].node_id);
        lo_message_add_int32(msg, (int32_t)var_idx);
        lo_message_add_float(msg, nbrs[i].dist);
    }
    OSC_SEND_MSG("/bert/whisper", msg);
    lo_message_free(msg);
}

// ----------------------------------------------------------------------------
// Whisper graph I/O

static WhisperCtx *whisper_load(const char *corpus_path,
                                const char *words_path,
                                const char *graph_path,
                                const char *lookup_path) {
    // Validate corpus_words.bin against corpus.bin header
    CorpusHeader corpus_hdr;
    {
        int fd = open(corpus_path, O_RDONLY);
        if (fd < 0) { fprintf(stderr, "[whisper] open corpus: %s\n", strerror(errno)); return NULL; }
        if (read(fd, &corpus_hdr, sizeof(corpus_hdr)) != (ssize_t)sizeof(corpus_hdr)) {
            fprintf(stderr, "[whisper] corpus header read failed\n"); close(fd); return NULL;
        }
        close(fd);
        if (corpus_hdr.magic != CORPUS_MAGIC) {
            fprintf(stderr, "[whisper] bad corpus magic\n"); return NULL;
        }
    }

    WhisperCtx *ctx = (WhisperCtx*)calloc(1, sizeof(WhisperCtx));
    ctx->lookup_fd = -1;  // calloc zeroes all fields; -1 = not opened

    // --- mmap corpus_words.bin ---
    ctx->words_fd = open(words_path, O_RDONLY);
    if (ctx->words_fd < 0) {
        fprintf(stderr, "[whisper] open(%s): %s\n", words_path, strerror(errno));
        free(ctx); return NULL;
    }
    struct stat ws;
    if (fstat(ctx->words_fd, &ws) != 0) {
        fprintf(stderr, "[whisper] fstat words: %s\n", strerror(errno));
        close(ctx->words_fd); free(ctx); return NULL;
    }
    ctx->words_file_size = (size_t)ws.st_size;
    ctx->words_base = mmap(NULL, ctx->words_file_size, PROT_READ, MAP_PRIVATE,
                           ctx->words_fd, 0);
    if (ctx->words_base == MAP_FAILED) {
        fprintf(stderr, "[whisper] mmap words: %s\n", strerror(errno));
        close(ctx->words_fd); free(ctx); return NULL;
    }
    {
        const CorpusHeader *wh = (const CorpusHeader*)ctx->words_base;
        if (wh->magic != WORDS_MAGIC) {
            fprintf(stderr, "[whisper] bad words magic: 0x%08x (want 0x%08x)\n",
                    wh->magic, WORDS_MAGIC);
            munmap(ctx->words_base, ctx->words_file_size);
            close(ctx->words_fd); free(ctx); return NULL;
        }
        if (wh->n_sources != corpus_hdr.n_sources
         || wh->n_seqs    != corpus_hdr.n_seqs
         || wh->total_tokens != corpus_hdr.total_tokens) {
            fprintf(stderr,
                    "[whisper] words/corpus mismatch: words(%u/%u/%llu) vs corpus(%u/%u/%llu)\n",
                    wh->n_sources, wh->n_seqs, (unsigned long long)wh->total_tokens,
                    corpus_hdr.n_sources, corpus_hdr.n_seqs,
                    (unsigned long long)corpus_hdr.total_tokens);
            munmap(ctx->words_base, ctx->words_file_size);
            close(ctx->words_fd); free(ctx); return NULL;
        }
        ctx->corpus_n_seqs = wh->n_seqs;
        fprintf(stderr, "[whisper] corpus_words.bin: %u sources, %u seqs, %llu tokens\n",
                wh->n_sources, wh->n_seqs, (unsigned long long)wh->total_tokens);
    }

    // --- mmap whisper_graph.bin ---
    ctx->fd = open(graph_path, O_RDONLY);
    if (ctx->fd < 0) {
        fprintf(stderr, "[whisper] open(%s): %s\n", graph_path, strerror(errno));
        munmap(ctx->words_base, ctx->words_file_size);
        close(ctx->words_fd); free(ctx); return NULL;
    }
    struct stat gs;
    if (fstat(ctx->fd, &gs) != 0) {
        fprintf(stderr, "[whisper] fstat graph: %s\n", strerror(errno));
        close(ctx->fd); munmap(ctx->words_base, ctx->words_file_size);
        close(ctx->words_fd); free(ctx); return NULL;
    }
    ctx->file_size = (size_t)gs.st_size;
    ctx->base = mmap(NULL, ctx->file_size, PROT_READ, MAP_PRIVATE, ctx->fd, 0);
    if (ctx->base == MAP_FAILED) {
        fprintf(stderr, "[whisper] mmap graph: %s\n", strerror(errno));
        close(ctx->fd); munmap(ctx->words_base, ctx->words_file_size);
        close(ctx->words_fd); free(ctx); return NULL;
    }
    {
        const uint32_t *ghdr = (const uint32_t*)ctx->base;
        if (ghdr[0] != GRAPH_MAGIC) {
            fprintf(stderr, "[whisper] bad graph magic: 0x%08x (want 0x%08x)\n",
                    ghdr[0], GRAPH_MAGIC);
            munmap(ctx->base, ctx->file_size); close(ctx->fd);
            munmap(ctx->words_base, ctx->words_file_size); close(ctx->words_fd);
            free(ctx); return NULL;
        }
        ctx->n_nodes = (int)ghdr[2];
        fprintf(stderr, "[whisper] whisper_graph.bin: %d nodes, %.1f MB\n",
                ctx->n_nodes, (double)ctx->file_size / (1024.0 * 1024.0));
    }

    ctx->last_fired_ms = (int64_t*)calloc((size_t)ctx->n_nodes, sizeof(int64_t));
    if (!ctx->last_fired_ms)
        fprintf(stderr, "[whisper] last_fired_ms alloc failed; debounce disabled\n");

    // --- mmap variant_lookup.bin (optional) ---
    if (lookup_path) {
        ctx->lookup_fd = open(lookup_path, O_RDONLY);
        if (ctx->lookup_fd < 0) {
            fprintf(stderr, "[whisper] open(%s): %s (variant lookup disabled)\n",
                    lookup_path, strerror(errno));
        } else {
            struct stat ls;
            if (fstat(ctx->lookup_fd, &ls) != 0) {
                fprintf(stderr, "[whisper] fstat lookup: %s (variant lookup disabled)\n",
                        strerror(errno));
                close(ctx->lookup_fd); ctx->lookup_fd = -1;
            } else {
                ctx->lookup_file_size = (size_t)ls.st_size;
                ctx->lookup_base = mmap(NULL, ctx->lookup_file_size, PROT_READ,
                                        MAP_PRIVATE, ctx->lookup_fd, 0);
                if (ctx->lookup_base == MAP_FAILED) {
                    fprintf(stderr, "[whisper] mmap lookup: %s (variant lookup disabled)\n",
                            strerror(errno));
                    ctx->lookup_base = NULL;
                    close(ctx->lookup_fd); ctx->lookup_fd = -1;
                } else {
                    const uint32_t *lhdr = (const uint32_t*)ctx->lookup_base;
                    if (lhdr[0] != LOOKUP_MAGIC) {
                        fprintf(stderr,
                                "[whisper] bad lookup magic: 0x%08x (want 0x%08x, variant lookup disabled)\n",
                                lhdr[0], LOOKUP_MAGIC);
                        munmap(ctx->lookup_base, ctx->lookup_file_size);
                        ctx->lookup_base = NULL;
                        close(ctx->lookup_fd); ctx->lookup_fd = -1;
                    } else {
                        ctx->lookup_n_lemmas = lhdr[1];
                        ctx->lookup_k        = lhdr[2];
                        ctx->lookup_table    = (const uint8_t*)
                            ((const char*)ctx->lookup_base + 16);
                        fprintf(stderr,
                                "[whisper] variant_lookup.bin: %u lemmas, K=%u, %.1f MB\n",
                                ctx->lookup_n_lemmas, ctx->lookup_k,
                                (double)ctx->lookup_file_size / (1024.0 * 1024.0));
                    }
                }
            }
        }
    }

    return ctx;
}

static const int32_t *whisper_get_node_ids(const WhisperCtx *ctx,
                                           int seq_idx, int seq_len) {
    // corpus_words_v2.bin layout: header(32) + seq_table(n_seqs × 16) + data
    // No CorpusSource records — seq_table starts immediately after header.
    const CorpusSeq *seq_tbl = (const CorpusSeq*)
        ((const char*)ctx->words_base + sizeof(CorpusHeader));
    (void)seq_len;
    uint64_t off = seq_tbl[seq_idx].byte_offset;
    return (const int32_t*)((const char*)ctx->words_base + off);
}

static const GraphNode *whisper_get_node(const WhisperCtx *ctx, int node_id) {
    if (node_id < 0 || node_id >= ctx->n_nodes) return NULL;
    const GraphNode *nodes = (const GraphNode*)
        ((const char*)ctx->base + GRAPH_HEADER_SIZE);
    return &nodes[node_id];
}

static void whisper_free(WhisperCtx *ctx) {
    if (!ctx) return;
    if (ctx->base) munmap(ctx->base, ctx->file_size);
    if (ctx->fd >= 0) close(ctx->fd);
    if (ctx->words_base) munmap(ctx->words_base, ctx->words_file_size);
    if (ctx->words_fd >= 0) close(ctx->words_fd);
    if (ctx->lookup_base) munmap(ctx->lookup_base, ctx->lookup_file_size);
    if (ctx->lookup_fd >= 0) close(ctx->lookup_fd);
    free(ctx->last_fired_ms);
    free(ctx);
}

// ----------------------------------------------------------------------------
// Signal handler: SIGTERM / SIGINT / SIGHUP set a flag; the next
// /bert/token_layer hook detects it, saves a final ckpt, and exits cleanly.
static void shutdown_handler(int signo) {
    (void)signo;
    g_hook.shutdown_requested = 1;
}

static void install_signal_handlers(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = shutdown_handler;
    sigemptyset(&sa.sa_mask);
    // No SA_RESTART: a blocked zmq_send returning EINTR is the right signal
    // to stop emitting; the producer will exit at the next token_layer check.
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT,  &sa, NULL);
    sigaction(SIGHUP,  &sa, NULL);
}

// ----------------------------------------------------------------------------
// Checkpoint I/O. Atomic save: write to <path>.tmp, fsync, rename, fsync dir.
// Identity check on load uses the corpus.bin header triplet.

static int ckpt_save(const char *path,
                     int seq_idx, int layer_idx, int next_q_pos,
                     const int *tokens, const RunState *s,
                     int n_tokens, int dim) {
    char tmp_path[1024];
    if ((size_t)snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path)
        >= sizeof(tmp_path)) {
        fprintf(stderr, "[ckpt] path too long\n");
        return -1;
    }

    int fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        fprintf(stderr, "[ckpt] open(%s): %s\n", tmp_path, strerror(errno));
        return -1;
    }

    CkptHeader hdr = {0};
    hdr.magic = CKPT_MAGIC;
    hdr.version = CKPT_VERSION;
    hdr.corpus_n_sources = g_hook.corpus_n_sources;
    hdr.corpus_n_seqs = g_hook.corpus_n_seqs;
    hdr.corpus_total_tokens = g_hook.corpus_total_tokens;
    hdr.corpus_start_unix = g_hook.corpus_start_unix;
    hdr.op_count = g_hook.op_count;
    hdr.seq_idx = (uint32_t)seq_idx;
    hdr.layer_idx = (uint32_t)layer_idx;
    hdr.next_q_pos = (uint32_t)next_q_pos;
    hdr.n_tokens = (uint32_t)n_tokens;
    hdr.dim = (uint32_t)dim;

    size_t tensor_bytes = (size_t)n_tokens * (size_t)dim * sizeof(float);
    size_t tokens_bytes = (size_t)n_tokens * sizeof(int32_t);

    int ok = 1;
    if (write(fd, &hdr, sizeof(hdr)) != (ssize_t)sizeof(hdr)) ok = 0;
    if (ok && n_tokens > 0) {
        int32_t *tokens32 = (int32_t*)malloc(tokens_bytes);
        if (!tokens32) { ok = 0; }
        else {
            for (int i = 0; i < n_tokens; i++) tokens32[i] = (int32_t)tokens[i];
            if (write(fd, tokens32, tokens_bytes) != (ssize_t)tokens_bytes) ok = 0;
            free(tokens32);
        }
    }
    if (ok && tensor_bytes > 0) {
        if (write(fd, s->x, tensor_bytes) != (ssize_t)tensor_bytes) ok = 0;
        if (ok && write(fd, s->q, tensor_bytes) != (ssize_t)tensor_bytes) ok = 0;
        if (ok && write(fd, s->k, tensor_bytes) != (ssize_t)tensor_bytes) ok = 0;
        if (ok && write(fd, s->v, tensor_bytes) != (ssize_t)tensor_bytes) ok = 0;
    }
    if (!ok) {
        fprintf(stderr, "[ckpt] write failed: %s\n", strerror(errno));
        close(fd);
        unlink(tmp_path);
        return -1;
    }
    if (fsync(fd) != 0) {
        fprintf(stderr, "[ckpt] fsync(tmp): %s\n", strerror(errno));
        close(fd);
        unlink(tmp_path);
        return -1;
    }
    close(fd);

    if (rename(tmp_path, path) != 0) {
        fprintf(stderr, "[ckpt] rename: %s\n", strerror(errno));
        return -1;
    }
    // fsync containing directory so the rename itself is durable.
    char dir_path[1024];
    snprintf(dir_path, sizeof(dir_path), "%s", path);
    char *slash = strrchr(dir_path, '/');
    const char *dirname = slash ? (*slash = '\0', dir_path) : ".";
    int dfd = open(dirname, O_RDONLY | O_DIRECTORY);
    if (dfd >= 0) { fsync(dfd); close(dfd); }
    return 0;
}

static int ckpt_load(const char *path,
                     uint32_t corpus_n_sources, uint32_t corpus_n_seqs,
                     uint64_t corpus_total_tokens,
                     CkptHeader *out_hdr,
                     int **out_tokens,
                     float **out_x, float **out_q,
                     float **out_k, float **out_v) {
    *out_tokens = NULL;
    *out_x = *out_q = *out_k = *out_v = NULL;

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[ckpt] open(%s): %s\n", path, strerror(errno));
        return -1;
    }
    if (read(fd, out_hdr, sizeof(*out_hdr)) != (ssize_t)sizeof(*out_hdr)) {
        fprintf(stderr, "[ckpt] short read on header\n");
        close(fd); return -1;
    }
    if (out_hdr->magic != CKPT_MAGIC) {
        fprintf(stderr, "[ckpt] bad magic: 0x%08x (want 0x%08x)\n",
                out_hdr->magic, CKPT_MAGIC);
        close(fd); return -1;
    }
    if (out_hdr->version != CKPT_VERSION) {
        fprintf(stderr, "[ckpt] unsupported version %u\n", out_hdr->version);
        close(fd); return -1;
    }
    if (out_hdr->corpus_n_sources != corpus_n_sources
     || out_hdr->corpus_n_seqs    != corpus_n_seqs
     || out_hdr->corpus_total_tokens != corpus_total_tokens) {
        fprintf(stderr,
                "[ckpt] identity mismatch: ckpt(%u/%u/%llu) vs corpus(%u/%u/%llu)\n",
                out_hdr->corpus_n_sources, out_hdr->corpus_n_seqs,
                (unsigned long long)out_hdr->corpus_total_tokens,
                corpus_n_sources, corpus_n_seqs,
                (unsigned long long)corpus_total_tokens);
        close(fd); return -1;
    }
    int n_tokens = (int)out_hdr->n_tokens;
    int dim = (int)out_hdr->dim;
    if (n_tokens > 0) {
        size_t tokens_bytes = (size_t)n_tokens * sizeof(int32_t);
        size_t tensor_bytes = (size_t)n_tokens * (size_t)dim * sizeof(float);
        int32_t *tokens32 = (int32_t*)malloc(tokens_bytes);
        *out_x = (float*)malloc(tensor_bytes);
        *out_q = (float*)malloc(tensor_bytes);
        *out_k = (float*)malloc(tensor_bytes);
        *out_v = (float*)malloc(tensor_bytes);
        *out_tokens = (int*)malloc((size_t)n_tokens * sizeof(int));
        if (!tokens32 || !*out_x || !*out_q || !*out_k || !*out_v || !*out_tokens) {
            fprintf(stderr, "[ckpt] malloc failed on payload\n");
            close(fd); return -1;
        }
        if (read(fd, tokens32, tokens_bytes) != (ssize_t)tokens_bytes
         || read(fd, *out_x, tensor_bytes) != (ssize_t)tensor_bytes
         || read(fd, *out_q, tensor_bytes) != (ssize_t)tensor_bytes
         || read(fd, *out_k, tensor_bytes) != (ssize_t)tensor_bytes
         || read(fd, *out_v, tensor_bytes) != (ssize_t)tensor_bytes) {
            fprintf(stderr, "[ckpt] short read on payload\n");
            free(tokens32);
            close(fd); return -1;
        }
        for (int i = 0; i < n_tokens; i++) (*out_tokens)[i] = (int)tokens32[i];
        free(tokens32);
    }
    close(fd);
    return 0;
}

// Called from forward_from() after each /bert/token_layer event. Decides
// whether to save a checkpoint based on shutdown_requested (always) or the
// wall-clock interval (if --checkpoint is enabled). On shutdown, exits.
//
// `q_pos_done` is the q_pos that just completed; the next q_pos to compute
// on resume is q_pos_done + 1 (normalized through layer / seq boundaries).
static void hook_check_ckpt(int seq_idx, int layer_idx, int q_pos_done,
                            const int *tokens, const RunState *s,
                            int n_tokens, int dim, int n_layers) {
    if (!g_hook.ckpt_path && !g_hook.shutdown_requested) return;

    int do_save = g_hook.shutdown_requested ? 1 : 0;
    if (!do_save && g_hook.ckpt_path) {
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        long long now_ms =
            (long long)now.tv_sec * 1000 + now.tv_nsec / 1000000;
        if (now_ms - g_hook.last_ckpt_mono_ms >= g_hook.ckpt_interval_ms) {
            do_save = 1;
        }
    }
    if (!do_save) return;

    // Normalize: encode "next state to execute" rather than "what just finished".
    int save_seq = seq_idx;
    int save_layer = layer_idx;
    int save_q = q_pos_done + 1;
    if (save_q >= n_tokens) {
        save_q = 0;
        save_layer += 1;
        if (save_layer >= n_layers) {
            save_layer = 0;
            save_seq += 1;
        }
    }

    if (g_hook.ckpt_path) {
        // Drain pending OpRecs first so consumer state is consistent with ckpt.
        hook_flush_batch();
        if (ckpt_save(g_hook.ckpt_path, save_seq, save_layer, save_q,
                      tokens, s, n_tokens, dim) == 0) {
            struct timespec now;
            clock_gettime(CLOCK_MONOTONIC, &now);
            g_hook.last_ckpt_mono_ms =
                (long long)now.tv_sec * 1000 + now.tv_nsec / 1000000;
            fprintf(stderr,
                    "[ckpt] saved: seq=%d layer=%d q_pos=%d op=%llu\n",
                    save_seq, save_layer, save_q, g_hook.op_count);
        }
    }

    if (g_hook.shutdown_requested) {
        fprintf(stderr, "[hook] shutdown requested; clean exit\n");
        g_hook.early_shutdown = 1;
        hook_cleanup();
        _exit(0);
    }
}

#endif // INSTALLATION_MODE

// WhisperCtx is only fully defined inside INSTALLATION_MODE above.
// Provide an opaque forward declaration so forward_from() can accept a pointer
// in non-installation builds (where wctx is always NULL and never dereferenced).
#ifndef INSTALLATION_MODE
typedef struct WhisperCtx WhisperCtx;
#endif

// ----------------------------------------------------------------------------
// Memory management

void malloc_run_state(RunState* s, Config* p) {
    int seq_len = p->seq_len;
    int dim = p->dim;
    int hidden_dim = p->hidden_dim;
    int n_heads = p->n_heads;

    s->x   = calloc(seq_len * dim, sizeof(float));
    s->xb  = calloc(seq_len * dim, sizeof(float));
    s->xb2 = calloc(seq_len * dim, sizeof(float));
    s->hb  = calloc(seq_len * hidden_dim, sizeof(float));
    s->q   = calloc(seq_len * dim, sizeof(float));
    s->k   = calloc(seq_len * dim, sizeof(float));
    s->v   = calloc(seq_len * dim, sizeof(float));
    s->att = calloc(n_heads * seq_len * seq_len, sizeof(float));

    if (!s->x || !s->xb || !s->xb2 || !s->hb
     || !s->q || !s->k || !s->v || !s->att) {
        fprintf(stderr, "malloc failed!\n");
        exit(EXIT_FAILURE);
    }
}

void free_run_state(RunState* s) {
    free(s->x);
    free(s->xb);
    free(s->xb2);
    free(s->hb);
    free(s->q);
    free(s->k);
    free(s->v);
    free(s->att);
}

// ----------------------------------------------------------------------------
// Weight loading (memory-mapped, matches export_bert_weights.py layout)

void memory_map_weights(Weights* w, Config* p, float* ptr) {
    unsigned long long L = p->n_layers;
    unsigned long long D = p->dim;
    unsigned long long H = p->hidden_dim;

    // Embeddings
    w->word_embedding = ptr;
    ptr += p->vocab_size * D;
    w->position_embedding = ptr;
    ptr += p->seq_len * D;
    w->token_type_embedding = ptr;
    ptr += 2 * D;
    w->emb_ln_w = ptr;
    ptr += D;
    w->emb_ln_b = ptr;
    ptr += D;

    // Attention weights: contiguous per type across all layers
    w->wq = ptr;
    ptr += L * D * D;
    w->bq = ptr;
    ptr += L * D;
    w->wk = ptr;
    ptr += L * D * D;
    w->bk = ptr;
    ptr += L * D;
    w->wv = ptr;
    ptr += L * D * D;
    w->bv = ptr;
    ptr += L * D;
    w->wo = ptr;
    ptr += L * D * D;
    w->bo = ptr;
    ptr += L * D;
    w->attn_ln_w = ptr;
    ptr += L * D;
    w->attn_ln_b = ptr;
    ptr += L * D;

    // FFN weights: contiguous per type across all layers
    w->wup = ptr;
    ptr += L * H * D;
    w->bup = ptr;
    ptr += L * H;
    w->wdown = ptr;
    ptr += L * D * H;
    w->bdown = ptr;
    ptr += L * D;
    w->ffn_ln_w = ptr;
    ptr += L * D;
    w->ffn_ln_b = ptr;
    ptr += L * D;

    // Pooler
    w->pooler_w = ptr;
    ptr += D * D;
    w->pooler_b = ptr;
    // ptr += D; // last field, no need to advance
}

void read_checkpoint(const char* path, Config* config, Weights* weights,
                     int* fd, float** data, ssize_t* file_size) {
    FILE* file = fopen(path, "rb");
    if (!file) {
        fprintf(stderr, "Couldn't open file %s\n", path);
        exit(EXIT_FAILURE);
    }
    // Read config header
    if (fread(config, sizeof(Config), 1, file) != 1) {
        fprintf(stderr, "Failed to read config\n");
        exit(EXIT_FAILURE);
    }
    // Get file size
    fseek(file, 0, SEEK_END);
    *file_size = ftell(file);
    fclose(file);
    // Memory map the weights
    *fd = open(path, O_RDONLY);
    if (*fd == -1) { fprintf(stderr, "open failed!\n"); exit(EXIT_FAILURE); }
    *data = mmap(NULL, *file_size, PROT_READ, MAP_PRIVATE, *fd, 0);
    if (*data == MAP_FAILED) { fprintf(stderr, "mmap failed!\n"); exit(EXIT_FAILURE); }
    float* weights_ptr = *data + sizeof(Config) / sizeof(float);
    memory_map_weights(weights, config, weights_ptr);
}

void build_model(Model* m, const char* checkpoint_path) {
    read_checkpoint(checkpoint_path, &m->config, &m->weights,
                    &m->fd, &m->data, &m->file_size);
    malloc_run_state(&m->state, &m->config);
}

void free_model(Model* m) {
    if (m->data != MAP_FAILED) { munmap(m->data, m->file_size); }
    if (m->fd != -1) { close(m->fd); }
    free_run_state(&m->state);
}

// ----------------------------------------------------------------------------
// Neural net operations
// Pure computation — no hooks here, all hooks in forward().

void layernorm(float* o, float* x, float* w, float* b, int size) {
    // BERT LayerNorm: o = w * (x - mean) / sqrt(var + eps) + b
    float eps = 1e-12f;
    // compute mean
    float mean = 0.0f;
    for (int j = 0; j < size; j++) {
        mean += x[j];
    }
    mean /= size;
    // compute variance
    float var = 0.0f;
    for (int j = 0; j < size; j++) {
        float diff = x[j] - mean;
        var += diff * diff;
    }
    var /= size;
    // normalize and scale
    float inv_std = 1.0f / sqrtf(var + eps);
    for (int j = 0; j < size; j++) {
        o[j] = w[j] * (x[j] - mean) * inv_std + b[j];
    }
}

void softmax(float* x, int size) {
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) max_val = x[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
}

void matmul(float* xout, float* x, float* w, int n, int d) {
    // W (d,n) @ x (n,) -> xout (d,)
    // Dev path only — install path uses matmul_emit() to stream per-op records.
    for (int i = 0; i < d; i++) {
        float val = 0.0f;
        for (int j = 0; j < n; j++) {
            val += w[i * n + j] * x[j];
        }
        xout[i] = val;
    }
}

float gelu_scalar(float x) {
    // Exact GELU: x * 0.5 * (1 + erf(x / sqrt(2)))
    return 0.5f * x * (1.0f + erff(x / sqrtf(2.0f)));
}

// ----------------------------------------------------------------------------
// Hook-emitting variants of the core kernels (INSTALLATION_MODE only).
// Each variant performs the SAME floating-point operations in the SAME order
// as its plain counterpart above; the only change is per-op OpRec emission.
// This preserves bit-identity of the dev binary and keeps the install binary
// numerically equal to the dev binary under the same input.

#ifdef INSTALLATION_MODE

#define EMIT(t, l, h, qp, kp, va, vb, rr) \
    hook_emit((uint8_t)(t), (uint8_t)(l), (uint8_t)(h), \
              (uint16_t)(qp), (uint16_t)(kp), (va), (vb), (rr))

// One matmul row + per-FMA emission. Mirrors matmul() exactly; emits one
// record per inner-loop iteration with op_type from the caller.
static inline void matmul_emit(float* xout, const float* x, const float* W,
                               int n, int d,
                               uint8_t op_type, uint8_t layer,
                               uint16_t pos /* used as q_pos */) {
    for (int i = 0; i < d; i++) {
        float val = 0.0f;
        for (int j = 0; j < n; j++) {
            float a = W[i * n + j];
            float b = x[j];
            val += a * b;                    // identical to dev matmul ordering
            EMIT(op_type, layer, LH_NA, pos, (uint16_t)i, a, b, val);
        }
        xout[i] = val;
    }
}

// LayerNorm with per-op emission. Mirrors layernorm() ordering exactly.
// Emits per element: LN_MEAN_ACC, LN_VAR_ACC, LN_NORM, LN_GAMMA, LN_BETA;
// plus one LN_RSQRT for the inv_std reduction.
// Total ops per call: 5*size + 1.
static inline void layernorm_emit(float* o, const float* x,
                                  const float* gamma, const float* beta,
                                  int size,
                                  uint8_t layer, uint16_t pos) {
    float eps = 1e-12f;
    // mean
    float mean = 0.0f;
    for (int j = 0; j < size; j++) {
        float prev = mean;
        mean += x[j];
        EMIT(OP_LN_MEAN_ACC, layer, LH_NA, pos, (uint16_t)j, prev, x[j], mean);
    }
    mean /= size;
    // variance
    float var = 0.0f;
    for (int j = 0; j < size; j++) {
        float diff = x[j] - mean;
        float prev = var;
        var += diff * diff;
        EMIT(OP_LN_VAR_ACC, layer, LH_NA, pos, (uint16_t)j, prev, diff * diff, var);
    }
    var /= size;
    // 1 / sqrt(var + eps) — single reduction record
    float inv_std = 1.0f / sqrtf(var + eps);
    EMIT(OP_LN_RSQRT, layer, LH_NA, pos, POS_NA, var, eps, inv_std);
    // normalize, scale (gamma), shift (beta)
    // NOTE: dev layernorm uses `gamma * (x - mean) * inv_std + beta`,
    // which under left-to-right evaluation is ((gamma*(x-mean))*inv_std)+beta.
    // We follow the same ordering here so the result is bit-identical.
    for (int j = 0; j < size; j++) {
        float diff = x[j] - mean;
        // step 1: normalize "logically" — emit (x-mean) * inv_std (informational
        // only; the dev path's actual associativity multiplies gamma first)
        float n = diff * inv_std;
        EMIT(OP_LN_NORM, layer, LH_NA, pos, (uint16_t)j, diff, inv_std, n);
        // step 2: gamma * (x-mean) — match dev ordering exactly
        float g = gamma[j] * diff;
        EMIT(OP_LN_GAMMA, layer, LH_NA, pos, (uint16_t)j, gamma[j], diff, g);
        // step 3: (gamma*(x-mean))*inv_std + beta — exact dev ordering
        float scaled = g * inv_std;
        float out = scaled + beta[j];
        EMIT(OP_LN_BETA, layer, LH_NA, pos, (uint16_t)j, scaled, beta[j], out);
        o[j] = out;
    }
}

// Softmax with per-op emission. Mirrors softmax() ordering exactly.
// Emits 3*size records per call (matches existing op_count budget).
// max-finding is comparison-only and not counted (consistent with prior model).
static inline void softmax_emit(float* x, int size,
                                uint8_t layer, uint8_t head, uint16_t q_pos) {
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) max_val = x[i];
    }
    // exp pass + running sum
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        float in = x[i];
        float e = expf(in - max_val);
        x[i] = e;
        EMIT(OP_SOFTMAX_EXP, layer, head, q_pos, (uint16_t)i, in, max_val, e);
        float prev = sum;
        sum += e;
        EMIT(OP_SOFTMAX_SUM, layer, head, q_pos, (uint16_t)i, prev, e, sum);
    }
    for (int i = 0; i < size; i++) {
        float prev = x[i];
        x[i] /= sum;
        EMIT(OP_SOFTMAX_DIV, layer, head, q_pos, (uint16_t)i, prev, sum, x[i]);
    }
}

#endif // INSTALLATION_MODE

// ----------------------------------------------------------------------------
// Forward pass with hooks
// Processes entire sequence at once (bidirectional, not autoregressive).
// Returns hidden states: (n_tokens, dim).
//
// forward_from() is sequence-scoped: it does not emit /bert/sequence_start,
// /bert/sequence_end, or /bert/done. The caller (main()) brackets the
// forward pass with sequence boundary events and fires /bert/done once
// at the end of the entire run.
//
// Resume parameters (INSTALLATION_MODE only; ignored elsewhere):
//   start_layer, start_q_pos: where to resume (0,0 = fresh).
//   resume_x/q/k/v: RunState slices loaded from ckpt; copied into model->state
//                   before the layer loop. Required when start_layer > 0 or
//                   start_q_pos > 0; pass NULL for fresh.
//   seq_idx is propagated to hook_check_ckpt for in-flight checkpoint writes.

float* forward_from(Model* model, int* tokens, int n_tokens, int seq_idx,
                    int start_layer, int start_q_pos,
                    const float* resume_x, const float* resume_q,
                    const float* resume_k, const float* resume_v,
                    const int32_t *wctx_node_ids,
                    const WhisperCtx *wctx) {
    (void)seq_idx;  // unused outside INSTALLATION_MODE
    Config* p = &model->config;
    Weights* w = &model->weights;
    RunState* s = &model->state;

    int dim = p->dim;
    int hidden_dim = p->hidden_dim;
    int head_size = dim / p->n_heads;

    int fresh = (start_layer == 0 && start_q_pos == 0 && resume_x == NULL);

    if (!fresh) {
        // Resume path: skip embedding, copy state from ckpt.
        size_t tensor_bytes = (size_t)n_tokens * (size_t)dim * sizeof(float);
        memcpy(s->x, resume_x, tensor_bytes);
        if (resume_q) memcpy(s->q, resume_q, tensor_bytes);
        if (resume_k) memcpy(s->k, resume_k, tensor_bytes);
        if (resume_v) memcpy(s->v, resume_v, tensor_bytes);
        goto layer_loop;
    }

    // ================================================================
    // 1. EMBEDDINGS: word + position + token_type + LayerNorm
    // ================================================================
    for (int pos = 0; pos < n_tokens; pos++) {
        float* x = s->x + pos * dim;
        // word embedding lookup (no FP ops, just a copy)
        memcpy(x, w->word_embedding + tokens[pos] * dim, dim * sizeof(float));
        // + position embedding
        float* pe = w->position_embedding + pos * dim;
#ifdef INSTALLATION_MODE
        for (int i = 0; i < dim; i++) {
            float prev = x[i];
            float new_v = prev + pe[i];
            EMIT(OP_EMB_POS_ADD, LH_NA, LH_NA, (uint16_t)pos, (uint16_t)i,
                 prev, pe[i], new_v);
            x[i] = new_v;
        }
#else
        for (int i = 0; i < dim; i++) { x[i] += pe[i]; }
#endif
        // + token type embedding (type 0 for single sentence)
        float* te = w->token_type_embedding;
#ifdef INSTALLATION_MODE
        for (int i = 0; i < dim; i++) {
            float prev = x[i];
            float new_v = prev + te[i];
            EMIT(OP_EMB_TT_ADD, LH_NA, LH_NA, (uint16_t)pos, (uint16_t)i,
                 prev, te[i], new_v);
            x[i] = new_v;
        }
#else
        for (int i = 0; i < dim; i++) { x[i] += te[i]; }
#endif
        // LayerNorm on combined embeddings
#ifdef INSTALLATION_MODE
        layernorm_emit(x, x, w->emb_ln_w, w->emb_ln_b, dim, LH_NA, (uint16_t)pos);
        osc_embed(pos, tokens[pos]);
#else
        layernorm(x, x, w->emb_ln_w, w->emb_ln_b, dim);
#endif
    }

    // ================================================================
    // 2. TRANSFORMER LAYERS
    // ================================================================
layer_loop:
    for (int l = start_layer; l < p->n_layers; l++) {
        int q_pos_init = (l == start_layer) ? start_q_pos : 0;
        // Skip 2a only when resuming mid-layer: ckpt-loaded q/k/v are valid
        // for layer L; recomputing 2a from a partially-mutated s->x would
        // produce wrong values for rows already updated by previous q_pos.
        int skip_2a = (l == start_layer && start_q_pos > 0);

        // ------------------------------------------------------------
        // 2a. Q, K, V projections for all positions
        // ------------------------------------------------------------
        if (!skip_2a) for (int pos = 0; pos < n_tokens; pos++) {
            float* x = s->x + pos * dim;
            float* qv = s->q + pos * dim;
            float* kv = s->k + pos * dim;
            float* vv = s->v + pos * dim;
            float* bq = w->bq + l * dim;
            float* bk = w->bk + l * dim;
            float* bv = w->bv + l * dim;
#ifdef INSTALLATION_MODE
            matmul_emit(qv, x, w->wq + l * dim * dim, dim, dim,
                        OP_MUL_QKV_PROJ, (uint8_t)l, (uint16_t)pos);
            for (int i = 0; i < dim; i++) {
                float prev = qv[i]; float out = prev + bq[i];
                EMIT(OP_ADD_BIAS_QKV, l, LH_NA, (uint16_t)pos, (uint16_t)i,
                     prev, bq[i], out);
                qv[i] = out;
            }
            matmul_emit(kv, x, w->wk + l * dim * dim, dim, dim,
                        OP_MUL_QKV_PROJ, (uint8_t)l, (uint16_t)pos);
            for (int i = 0; i < dim; i++) {
                float prev = kv[i]; float out = prev + bk[i];
                EMIT(OP_ADD_BIAS_QKV, l, LH_NA, (uint16_t)pos, (uint16_t)i,
                     prev, bk[i], out);
                kv[i] = out;
            }
            matmul_emit(vv, x, w->wv + l * dim * dim, dim, dim,
                        OP_MUL_QKV_PROJ, (uint8_t)l, (uint16_t)pos);
            for (int i = 0; i < dim; i++) {
                float prev = vv[i]; float out = prev + bv[i];
                EMIT(OP_ADD_BIAS_QKV, l, LH_NA, (uint16_t)pos, (uint16_t)i,
                     prev, bv[i], out);
                vv[i] = out;
            }
            osc_qkv(l, pos);
#else
            matmul(qv, x, w->wq + l * dim * dim, dim, dim);
            for (int i = 0; i < dim; i++) { qv[i] += bq[i]; }
            matmul(kv, x, w->wk + l * dim * dim, dim, dim);
            for (int i = 0; i < dim; i++) { kv[i] += bk[i]; }
            matmul(vv, x, w->wv + l * dim * dim, dim, dim);
            for (int i = 0; i < dim; i++) { vv[i] += bv[i]; }
#endif
        }

        // ------------------------------------------------------------
        // 2b–2d. PER-TOKEN: attention (q-pos-first) + outproj + FFN
        //
        // K and V projections for *all* positions must complete in 2a above
        // before any q_pos can begin attention (every q_pos reads K[k_pos] and
        // V[k_pos] for all k_pos). Within this q_pos loop, attention/outproj/
        // FFN for one token are independent of every other token, so folding
        // 2c (outproj + LN) and 2d (FFN) into the q_pos loop keeps row outputs
        // bit-identical while making "1 token finishes a full layer" a single
        // observable moment (Axis 2).
        // ------------------------------------------------------------
        for (int q_pos = q_pos_init; q_pos < n_tokens; q_pos++) {

            // ---- 2b. attention for q_pos across all 12 heads ----
            for (int h = 0; h < p->n_heads; h++) {
                float* q = s->q + q_pos * dim + h * head_size;
                float* att_row = s->att + h * n_tokens * n_tokens
                                 + q_pos * n_tokens;

                // dot product with all key positions
                for (int k_pos = 0; k_pos < n_tokens; k_pos++) {
                    float* k = s->k + k_pos * dim + h * head_size;
                    float score = 0.0f;
                    for (int i = 0; i < head_size; i++) {
#ifdef INSTALLATION_MODE
                        float ai = q[i], bi = k[i];
                        score += ai * bi;
                        EMIT(OP_MUL_ATTN_QK, l, h, (uint16_t)q_pos, (uint16_t)k_pos,
                             ai, bi, score);
#else
                        score += q[i] * k[i];
#endif
                    }
                    float scaled = score / sqrtf((float)head_size);
                    att_row[k_pos] = scaled;
#ifdef INSTALLATION_MODE
                    EMIT(OP_ATT_SCALE, l, h, (uint16_t)q_pos, (uint16_t)k_pos,
                         score, sqrtf((float)head_size), scaled);
                    osc_att(l, h, q_pos, k_pos, scaled);
#endif
                }

                // softmax over all key positions (bidirectional)
#ifdef INSTALLATION_MODE
                softmax_emit(att_row, n_tokens, (uint8_t)l, (uint8_t)h, (uint16_t)q_pos);
                // A-2: post-softmax attention weights — emit all for visualization
                for (int k_pos = 0; k_pos < n_tokens; k_pos++)
                    osc_att_w(l, h, q_pos, k_pos, att_row[k_pos]);

                // A-3: whisper trigger — reservoir sampling over eligible k_pos.
                // Selects uniformly at random among all candidates in this row,
                // so no single token position monopolises the trigger slot.
                if (wctx && wctx_node_ids) {
                    int64_t now_ms_w = 0;
                    int need_time_w = (g_hook.whisper_debounce_ms > 0
                                          && wctx->last_fired_ms)
                                   || g_hook.whisper_min_interval_ms > 0;
                    if (need_time_w) {
                        struct timespec _ts;
                        clock_gettime(CLOCK_MONOTONIC, &_ts);
                        now_ms_w = (int64_t)_ts.tv_sec * 1000
                                 + _ts.tv_nsec / 1000000;
                    }
                    // Gate on global min-interval before scanning candidates
                    if (g_hook.whisper_min_interval_ms <= 0
                            || now_ms_w - g_hook.whisper_last_any_ms
                               >= g_hook.whisper_min_interval_ms) {
                        // Knuth Algorithm R: pick one uniformly from the stream
                        int32_t sel_nid = -1;
                        const GraphNode *sel_gn = NULL;
                        int n_elig = 0;
                        for (int k_pos = 0; k_pos < n_tokens; k_pos++) {
                            float aw = att_row[k_pos];
                            if (g_hook.whisper_threshold > 0.0f
                                    && aw < g_hook.whisper_threshold) continue;
                            int32_t nid = wctx_node_ids[k_pos];
                            if (nid < 0) continue;
                            const GraphNode *gn = whisper_get_node(wctx, (int)nid);
                            if (!gn || gn->n_neighbors == 0) continue;
                            if (g_hook.whisper_debounce_ms > 0
                                    && wctx->last_fired_ms
                                    && now_ms_w - wctx->last_fired_ms[(uint32_t)nid]
                                       < g_hook.whisper_debounce_ms) continue;
                            // Reservoir: replace current selection with prob 1/n_elig
                            n_elig++;
                            if ((rand() % n_elig) == 0) {
                                sel_nid = nid;
                                sel_gn  = gn;
                            }
                        }
                        if (sel_nid >= 0) {
                            if (g_hook.whisper_debounce_ms > 0 && wctx->last_fired_ms)
                                wctx->last_fired_ms[(uint32_t)sel_nid] = now_ms_w;
                            if (g_hook.whisper_min_interval_ms > 0)
                                g_hook.whisper_last_any_ms = now_ms_w;
                            osc_whisper(sel_nid, sel_gn, wctx);
                        }
                    }
                }
#else
                softmax(att_row, n_tokens);
#endif

                // weighted sum of values
                float* xb = s->xb + q_pos * dim + h * head_size;
                memset(xb, 0, head_size * sizeof(float));
                for (int k_pos = 0; k_pos < n_tokens; k_pos++) {
                    float a = att_row[k_pos];
                    float* v = s->v + k_pos * dim + h * head_size;
                    for (int i = 0; i < head_size; i++) {
#ifdef INSTALLATION_MODE
                        float vi = v[i];
                        xb[i] += a * vi;
                        EMIT(OP_MUL_ATTN_AV, l, h, (uint16_t)q_pos, (uint16_t)k_pos,
                             a, vi, xb[i]);
#else
                        xb[i] += a * v[i];
#endif
                    }
                }
            }
#ifdef INSTALLATION_MODE
            // Axis 1: this token has finished attention in all 12 heads.
            osc_token_att(l, q_pos);
#endif

            // ---- 2c. output projection + bias + residual + LN ----
            {
                float* attn_out = s->xb + q_pos * dim;
                float* proj = s->xb2 + q_pos * dim;
                float* bo = w->bo + l * dim;
                float* x = s->x + q_pos * dim;
#ifdef INSTALLATION_MODE
                matmul_emit(proj, attn_out, w->wo + l * dim * dim, dim, dim,
                            OP_MUL_OUT_PROJ, (uint8_t)l, (uint16_t)q_pos);
                for (int i = 0; i < dim; i++) {
                    float prev = proj[i]; float out = prev + bo[i];
                    EMIT(OP_ADD_BIAS_OUT, l, LH_NA, (uint16_t)q_pos, (uint16_t)i,
                         prev, bo[i], out);
                    proj[i] = out;
                }
                for (int i = 0; i < dim; i++) {
                    float prev = proj[i]; float out = prev + x[i];
                    EMIT(OP_ADD_RESIDUAL_ATTN, l, LH_NA, (uint16_t)q_pos, (uint16_t)i,
                         prev, x[i], out);
                    proj[i] = out;
                }
                layernorm_emit(x, proj, w->attn_ln_w + l * dim,
                               w->attn_ln_b + l * dim, dim,
                               (uint8_t)l, (uint16_t)q_pos);
                // post-attention residual readout (strand 0)
                hook_emit_residual((uint8_t)l, 0, (uint16_t)q_pos, x);
                osc_outproj(l, q_pos);
#else
                matmul(proj, attn_out, w->wo + l * dim * dim, dim, dim);
                for (int i = 0; i < dim; i++) { proj[i] += bo[i]; }
                for (int i = 0; i < dim; i++) { proj[i] += x[i]; }
                layernorm(x, proj, w->attn_ln_w + l * dim,
                          w->attn_ln_b + l * dim, dim);
#endif
            }

            // ---- 2d. FFN up + GELU + down + bias + residual + LN ----
            {
                float* x = s->x + q_pos * dim;
                float* hb = s->hb + q_pos * hidden_dim;
                float* bup_ptr = w->bup + l * hidden_dim;
                float* proj = s->xb2 + q_pos * dim;
                float* bdown_ptr = w->bdown + l * dim;

#ifdef INSTALLATION_MODE
                matmul_emit(hb, x, w->wup + l * hidden_dim * dim, dim, hidden_dim,
                            OP_MUL_FFN_UP, (uint8_t)l, (uint16_t)q_pos);
                for (int i = 0; i < hidden_dim; i++) {
                    float prev = hb[i];
                    float biased = prev + bup_ptr[i];
                    EMIT(OP_ADD_BIAS_FFN_UP, l, LH_NA, (uint16_t)q_pos, (uint16_t)i,
                         prev, bup_ptr[i], biased);
                    float g = gelu_scalar(biased);
                    EMIT(OP_GELU, l, LH_NA, (uint16_t)q_pos, (uint16_t)i,
                         biased, 0.0f, g);
                    hb[i] = g;
                }
                matmul_emit(proj, hb, w->wdown + l * dim * hidden_dim, hidden_dim, dim,
                            OP_MUL_FFN_DOWN, (uint8_t)l, (uint16_t)q_pos);
                for (int i = 0; i < dim; i++) {
                    float prev = proj[i]; float out = prev + bdown_ptr[i];
                    EMIT(OP_ADD_BIAS_FFN_DOWN, l, LH_NA, (uint16_t)q_pos, (uint16_t)i,
                         prev, bdown_ptr[i], out);
                    proj[i] = out;
                }
                for (int i = 0; i < dim; i++) {
                    float prev = proj[i]; float out = prev + x[i];
                    EMIT(OP_ADD_RESIDUAL_FFN, l, LH_NA, (uint16_t)q_pos, (uint16_t)i,
                         prev, x[i], out);
                    proj[i] = out;
                }
                layernorm_emit(x, proj, w->ffn_ln_w + l * dim,
                               w->ffn_ln_b + l * dim, dim,
                               (uint8_t)l, (uint16_t)q_pos);
                // post-FFN residual readout (strand 1) — layer-l output state
                hook_emit_residual((uint8_t)l, 1, (uint16_t)q_pos, x);
                osc_ffn(l, q_pos);
                // Axis 2: this token has finished a full transformer layer.
                osc_token_layer(l, q_pos);
                // Checkpoint / shutdown handling at the natural mid-layer
                // boundary. Saves to disk if wallclock interval elapsed or
                // a shutdown signal was received; on shutdown, exits.
                hook_check_ckpt(seq_idx, l, q_pos, tokens, s,
                                n_tokens, dim, p->n_layers);
                // Capture-stop (web full-dump): once the target (layer, q_pos)
                // has fully completed — all 25 op types emitted incl. attention
                // — flush, emit a clean /bert/sequence_end + /bert/done, and
                // exit. Self-terminating, so the tap dump ends at an exact
                // (layer, q_pos) boundary with no post-hoc truncation.
                if (g_hook.capture_stop_layer >= 0
                        && (int)l == g_hook.capture_stop_layer
                        && (int)q_pos == g_hook.capture_stop_qpos) {
                    fprintf(stderr,
                            "[capture] stop at layer=%d q_pos=%d op_count=%llu\n",
                            (int)l, (int)q_pos, g_hook.op_count);
                    // Put the final OpMsg batch + residual on the ZMQ wire
                    // BEFORE announcing /bert/done over OSC, then pause briefly
                    // so the SUB tap drains the tail before it sees /bert/done.
                    // The tap exits its recv loop on /bert/done without draining
                    // afterward, so this mirrors the normal end-of-seq ordering
                    // (forward_from flushes at its tail, then the caller fires
                    // osc_done) and avoids losing the final < BATCH_SIZE ops.
                    hook_flush_batch();
                    hook_flush_residual();
                    struct timespec grace = {0, 300L * 1000000L};  // 300 ms
                    nanosleep(&grace, NULL);
                    osc_sequence_end(seq_idx);
                    osc_done();
                    g_hook.early_shutdown = 1;  // suppress op_count parity warning
                    hook_cleanup();             // flush (no-op), close ZMQ
                    exit(EXIT_SUCCESS);
                }
#else
                matmul(hb, x, w->wup + l * hidden_dim * dim, dim, hidden_dim);
                for (int i = 0; i < hidden_dim; i++) {
                    hb[i] = gelu_scalar(hb[i] + bup_ptr[i]);
                }
                matmul(proj, hb, w->wdown + l * dim * hidden_dim, hidden_dim, dim);
                for (int i = 0; i < dim; i++) { proj[i] += bdown_ptr[i]; }
                for (int i = 0; i < dim; i++) { proj[i] += x[i]; }
                layernorm(x, proj, w->ffn_ln_w + l * dim,
                          w->ffn_ln_b + l * dim, dim);
#endif
            }
        }

#ifdef INSTALLATION_MODE
        // Axis 3: full layer for all tokens.
        osc_layer(l);
#endif
    }

#ifdef INSTALLATION_MODE
    // Drain any partial batch so the next sequence's records start a clean
    // OpMsg. /bert/sequence_end and /bert/done are fired by the caller.
    hook_flush_batch();
    hook_flush_residual();
#endif

    return s->x; // (n_tokens, dim) hidden states
}

// Legacy entry point: fresh forward pass from token 0 / layer 0.
float* forward(Model* model, int* tokens, int n_tokens) {
    return forward_from(model, tokens, n_tokens,
                        /*seq_idx=*/0,
                        /*start_layer=*/0, /*start_q_pos=*/0,
                        NULL, NULL, NULL, NULL,
                        NULL, NULL);
}

// ----------------------------------------------------------------------------
// Utilities

long time_in_ms(void) {
    struct timespec time;
    clock_gettime(CLOCK_REALTIME, &time);
    return time.tv_sec * 1000 + time.tv_nsec / 1000000;
}

// ----------------------------------------------------------------------------
// Main

int main(int argc, char* argv[]) {
    srand((unsigned)time(NULL));
    char* checkpoint_path = NULL;
    char* tokens_path = NULL;
    char* corpus_path = NULL;
    const char* ckpt_path = NULL;
    const char* resume_path = NULL;
    const char* whisper_map_path = NULL;
    const char* whisper_graph_path = NULL;
    const char* whisper_lookup_path = NULL;
    float whisper_threshold = 0.0f;
    long long whisper_debounce_ms = 0LL;
    long long whisper_min_interval_ms = 0LL;
    const char *osc_port = OSC_DEFAULT_PORT;
    const char *osc_hosts_cli[MAX_OSC_TARGETS];
    const char *osc_ports_cli[MAX_OSC_TARGETS];
    memset(osc_ports_cli, 0, sizeof(osc_ports_cli));
    int n_osc_hosts = 0;
    long long ckpt_interval_ms = 30LL * 60LL * 1000LL;  // 30 min default
    int zmq_port = ZMQ_DEFAULT_PORT;
    int no_zmq = 0;
    unsigned long long rate_limit = 0;
    int capture_stop_layer = -1;   // web full-dump: -1 = disabled
    int capture_stop_qpos = -1;

    if (argc < 2) {
        fprintf(stderr,
                "Usage: %s <weights.bin> [tokens.txt | --corpus corpus.bin] [options]\n",
                argv[0]);
        fprintf(stderr, "  tokens.txt: one token ID per line (0-30521); single forward pass\n");
        fprintf(stderr, "  --corpus corpus.bin: multi-sequence installation feed (NSBR format)\n");
        fprintf(stderr, "  --checkpoint PATH: write checkpoints (atomic) at /bert/token_layer\n");
        fprintf(stderr, "  --checkpoint-every-minutes M: wallclock cadence (default 30)\n");
        fprintf(stderr, "  --resume PATH: load PATH and continue (requires --corpus)\n");
        fprintf(stderr, "  --whisper-map PATH: corpus_words_v2.bin (requires --corpus + --whisper-graph)\n");
        fprintf(stderr, "  --whisper-graph PATH: whisper_graph_v3.bin (requires --corpus + --whisper-map)\n");
        fprintf(stderr, "  --whisper-lookup PATH: variant_lookup.bin (optional, requires --whisper-map)\n");
        fprintf(stderr, "  --whisper-threshold F: min att_w to fire /bert/whisper (default 0 = fire always)\n");
        fprintf(stderr, "  --whisper-debounce-ms N: per-node cooldown in ms (default 0 = no cooldown)\n");
        fprintf(stderr, "  --whisper-min-interval-ms N: global minimum ms between any two fires (default 0 = no limit)\n");
        fprintf(stderr, "  --osc-host HOST: OSC UDP target (repeatable, max %d; default %s)\n", MAX_OSC_TARGETS, OSC_DEFAULT_HOST);
        fprintf(stderr, "  --osc-port PORT: SuperCollider OSC UDP port (default %s)\n", OSC_DEFAULT_PORT);
        fprintf(stderr, "  -z PORT: ZeroMQ PUSH port (default %d)\n",
                ZMQ_DEFAULT_PORT);
        fprintf(stderr, "  --no-zmq: disable ZMQ entirely (OSC-only mode, e.g. for SC testing)\n");
        fprintf(stderr, "  --residual-basis PATH: residual_basis.bin to project residual stream -> 3 PCA coords (opt-in; off if omitted)\n");
        fprintf(stderr, "  --rate-limit N: throttle to N ops/sec (0 = unlimited; installation uses 1092)\n");
        fprintf(stderr, "  --capture-stop-layer L --capture-stop-qpos Q: web full-dump; exit cleanly after (layer L, q_pos Q) completes (requires --corpus)\n");
        fprintf(stderr, "  If neither tokens.txt nor --corpus given, reads token IDs from stdin\n");
        exit(EXIT_FAILURE);
    }
    checkpoint_path = argv[1];

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--corpus") == 0 && i + 1 < argc) {
            corpus_path = argv[++i];
        } else if (strcmp(argv[i], "--checkpoint") == 0 && i + 1 < argc) {
            ckpt_path = argv[++i];
        } else if (strcmp(argv[i], "--resume") == 0 && i + 1 < argc) {
            resume_path = argv[++i];
        } else if (strcmp(argv[i], "--checkpoint-every-minutes") == 0 && i + 1 < argc) {
            double m = atof(argv[++i]);
            if (m <= 0.0) {
                fprintf(stderr, "Error: --checkpoint-every-minutes must be > 0\n");
                exit(EXIT_FAILURE);
            }
            ckpt_interval_ms = (long long)(m * 60000.0);
        } else if (strcmp(argv[i], "--whisper-map") == 0 && i + 1 < argc) {
            whisper_map_path = argv[++i];
        } else if (strcmp(argv[i], "--whisper-graph") == 0 && i + 1 < argc) {
            whisper_graph_path = argv[++i];
        } else if (strcmp(argv[i], "--whisper-lookup") == 0 && i + 1 < argc) {
            whisper_lookup_path = argv[++i];
        } else if (strcmp(argv[i], "--whisper-threshold") == 0 && i + 1 < argc) {
            whisper_threshold = (float)atof(argv[++i]);
            if (whisper_threshold < 0.0f || whisper_threshold > 1.0f) {
                fprintf(stderr, "Error: --whisper-threshold must be in [0, 1]\n");
                exit(EXIT_FAILURE);
            }
        } else if (strcmp(argv[i], "--whisper-debounce-ms") == 0 && i + 1 < argc) {
            whisper_debounce_ms = atoll(argv[++i]);
            if (whisper_debounce_ms < 0) {
                fprintf(stderr, "Error: --whisper-debounce-ms must be >= 0\n");
                exit(EXIT_FAILURE);
            }
        } else if (strcmp(argv[i], "--whisper-min-interval-ms") == 0 && i + 1 < argc) {
            whisper_min_interval_ms = atoll(argv[++i]);
            if (whisper_min_interval_ms < 0) {
                fprintf(stderr, "Error: --whisper-min-interval-ms must be >= 0\n");
                exit(EXIT_FAILURE);
            }
        } else if (strcmp(argv[i], "--osc-host") == 0 && i + 1 < argc) {
            if (n_osc_hosts < MAX_OSC_TARGETS) {
                char *arg = argv[++i];
                char *colon = strrchr(arg, ':');
                if (colon && colon > arg) {
                    *colon = '\0';
                    osc_hosts_cli[n_osc_hosts] = arg;
                    osc_ports_cli[n_osc_hosts] = colon + 1;
                } else {
                    osc_hosts_cli[n_osc_hosts] = arg;
                    osc_ports_cli[n_osc_hosts] = NULL;
                }
                n_osc_hosts++;
            } else { fprintf(stderr, "Warning: too many --osc-host (max %d)\n", MAX_OSC_TARGETS); ++i; }
        } else if (strcmp(argv[i], "--osc-port") == 0 && i + 1 < argc) {
            osc_port = argv[++i];
        } else if (strcmp(argv[i], "-z") == 0 && i + 1 < argc) {
            zmq_port = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--no-zmq") == 0) {
            no_zmq = 1;
#ifdef INSTALLATION_MODE
        } else if (strcmp(argv[i], "--residual-basis") == 0 && i + 1 < argc) {
            g_residual_basis_path = argv[++i];
#endif
        } else if (strcmp(argv[i], "--rate-limit") == 0 && i + 1 < argc) {
            long long rl = atoll(argv[++i]);
            if (rl < 0) { fprintf(stderr, "Error: --rate-limit must be >= 0\n"); exit(EXIT_FAILURE); }
            rate_limit = (unsigned long long)rl;
        } else if (strcmp(argv[i], "--capture-stop-layer") == 0 && i + 1 < argc) {
            capture_stop_layer = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--capture-stop-qpos") == 0 && i + 1 < argc) {
            capture_stop_qpos = atoi(argv[++i]);
        } else if (argv[i][0] != '-') {
            tokens_path = argv[i];
        }
    }

    if (corpus_path && tokens_path) {
        fprintf(stderr, "Error: --corpus and a positional tokens.txt are mutually exclusive.\n");
        exit(EXIT_FAILURE);
    }
#ifndef INSTALLATION_MODE
    if (corpus_path || ckpt_path || resume_path) {
        fprintf(stderr, "Error: --corpus / --checkpoint / --resume require INSTALLATION_MODE (use bert_install).\n");
        exit(EXIT_FAILURE);
    }
#endif
    if (resume_path && !corpus_path) {
        fprintf(stderr, "Error: --resume requires --corpus.\n");
        exit(EXIT_FAILURE);
    }
    if (!!whisper_map_path != !!whisper_graph_path) {
        fprintf(stderr, "Error: --whisper-map and --whisper-graph must be used together.\n");
        exit(EXIT_FAILURE);
    }
    if (whisper_map_path && !corpus_path) {
        fprintf(stderr, "Error: --whisper-map/--whisper-graph require --corpus.\n");
        exit(EXIT_FAILURE);
    }
    if (whisper_lookup_path && !whisper_map_path) {
        fprintf(stderr, "Error: --whisper-lookup requires --whisper-map and --whisper-graph.\n");
        exit(EXIT_FAILURE);
    }
    if ((capture_stop_layer >= 0) != (capture_stop_qpos >= 0)) {
        fprintf(stderr, "Error: --capture-stop-layer and --capture-stop-qpos must be used together.\n");
        exit(EXIT_FAILURE);
    }
    if (capture_stop_layer >= 0 && !corpus_path) {
        fprintf(stderr, "Error: --capture-stop-layer/--capture-stop-qpos require --corpus.\n");
        exit(EXIT_FAILURE);
    }

    Model model;
    build_model(&model, checkpoint_path);
    Config* p = &model.config;

    fprintf(stderr, "BERT model loaded:\n");
    fprintf(stderr, "  dim=%d hidden_dim=%d n_layers=%d n_heads=%d "
            "vocab_size=%d seq_len=%d\n",
            p->dim, p->hidden_dim, p->n_layers, p->n_heads,
            p->vocab_size, p->seq_len);

#ifdef INSTALLATION_MODE
    if (corpus_path) {
        // ---------- Multi-sequence corpus mode ----------
        int fd = open(corpus_path, O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "open(%s): %s\n", corpus_path, strerror(errno));
            exit(EXIT_FAILURE);
        }
        struct stat st;
        if (fstat(fd, &st) != 0) {
            fprintf(stderr, "fstat: %s\n", strerror(errno)); exit(EXIT_FAILURE);
        }
        size_t fsize = (size_t)st.st_size;
        void *base = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) {
            fprintf(stderr, "mmap: %s\n", strerror(errno)); exit(EXIT_FAILURE);
        }

        const CorpusHeader *hdr = (const CorpusHeader*)base;
        if (hdr->magic != CORPUS_MAGIC) {
            fprintf(stderr, "Bad corpus magic: 0x%08x (want 0x%08x)\n",
                    hdr->magic, CORPUS_MAGIC); exit(EXIT_FAILURE);
        }
        if (hdr->version != CORPUS_VERSION) {
            fprintf(stderr, "Unsupported corpus version: %u (want %u)\n",
                    hdr->version, CORPUS_VERSION); exit(EXIT_FAILURE);
        }
        const CorpusSource *src_tbl =
            (const CorpusSource*)((const char*)base + sizeof(CorpusHeader));
        const CorpusSeq *seq_tbl =
            (const CorpusSeq*)((const char*)src_tbl
                + (size_t)hdr->n_sources * sizeof(CorpusSource));
        size_t data_offset = sizeof(CorpusHeader)
            + (size_t)hdr->n_sources * sizeof(CorpusSource)
            + (size_t)hdr->n_seqs * sizeof(CorpusSeq);
        if (data_offset > fsize) {
            fprintf(stderr, "Corpus header/tables exceed file size.\n");
            exit(EXIT_FAILURE);
        }
        const int32_t *data_base = (const int32_t*)base;  // byte_offset is absolute

        fprintf(stderr, "Corpus: %u sources, %u sequences, %llu tokens\n",
                hdr->n_sources, hdr->n_seqs,
                (unsigned long long)hdr->total_tokens);

        // Build a flat seq_lens array for hook_init_corpus.
        uint32_t *seq_lens = (uint32_t*)malloc(hdr->n_seqs * sizeof(uint32_t));
        for (uint32_t i = 0; i < hdr->n_seqs; i++) seq_lens[i] = seq_tbl[i].seq_len;

        // ---- Resume state (defaults: fresh corpus pass) ----
        unsigned long long resume_op_count = 0;
        uint64_t corpus_start_unix = (uint64_t)time(NULL);
        int start_seq_idx = 0;
        int start_layer = 0;
        int start_q_pos = 0;
        int *resume_tokens = NULL;
        float *resume_x = NULL, *resume_q = NULL, *resume_k = NULL, *resume_v = NULL;
        CkptHeader ckpt_hdr = {0};

        if (resume_path) {
            if (ckpt_load(resume_path,
                          hdr->n_sources, hdr->n_seqs, hdr->total_tokens,
                          &ckpt_hdr, &resume_tokens,
                          &resume_x, &resume_q, &resume_k, &resume_v) != 0) {
                fprintf(stderr, "[main] resume failed; aborting\n");
                exit(EXIT_FAILURE);
            }
            resume_op_count = ckpt_hdr.op_count;
            corpus_start_unix = ckpt_hdr.corpus_start_unix;
            start_seq_idx = (int)ckpt_hdr.seq_idx;
            start_layer = (int)ckpt_hdr.layer_idx;
            start_q_pos = (int)ckpt_hdr.next_q_pos;
            fprintf(stderr,
                    "[main] resume: seq=%d layer=%d q_pos=%d op=%llu start_unix=%llu\n",
                    start_seq_idx, start_layer, start_q_pos,
                    resume_op_count, (unsigned long long)corpus_start_unix);
        }

        install_signal_handlers();

        if (n_osc_hosts == 0) { osc_hosts_cli[0] = OSC_DEFAULT_HOST; n_osc_hosts = 1; }
        g_hook.n_osc_targets = n_osc_hosts;
        for (int i = 0; i < n_osc_hosts; i++) {
            g_hook.osc_hosts[i] = osc_hosts_cli[i];
            g_hook.osc_ports[i] = osc_ports_cli[i];
        }
        g_hook.osc_port = osc_port;
        g_hook.no_zmq = no_zmq;
        g_hook.rate_limit = rate_limit;
        hook_init_corpus(seq_lens, (int)hdr->n_seqs,
                         p->dim, p->hidden_dim, p->n_layers, p->n_heads,
                         zmq_port,
                         resume_op_count, corpus_start_unix,
                         hdr->n_sources, hdr->n_seqs, hdr->total_tokens,
                         ckpt_path, ckpt_interval_ms);
        g_hook.capture_stop_layer = capture_stop_layer;
        g_hook.capture_stop_qpos  = capture_stop_qpos;
        free(seq_lens);

        // Whisper graph integration
        WhisperCtx *wctx = NULL;
        if (whisper_map_path) {
            wctx = whisper_load(corpus_path, whisper_map_path, whisper_graph_path,
                                whisper_lookup_path);
            if (!wctx) { exit(EXIT_FAILURE); }
            g_hook.whisper_threshold        = whisper_threshold;
            g_hook.whisper_debounce_ms      = whisper_debounce_ms;
            g_hook.whisper_min_interval_ms  = whisper_min_interval_ms;
            if (whisper_threshold > 0.0f || whisper_debounce_ms > 0
                    || whisper_min_interval_ms > 0)
                fprintf(stderr,
                        "[whisper] gating: threshold=%.3f debounce=%lld ms"
                        " min-interval=%lld ms\n",
                        whisper_threshold, whisper_debounce_ms,
                        whisper_min_interval_ms);
        }

        // Fully-done resume: ckpt indicates the last sequence already finished.
        if (start_seq_idx >= (int)hdr->n_seqs) {
            fprintf(stderr, "[main] ckpt indicates corpus complete; emitting /bert/done and exiting\n");
            osc_resume(start_seq_idx, 0, 0);
            osc_done();
            hook_cleanup();
            free(resume_tokens); free(resume_x); free(resume_q);
            free(resume_k); free(resume_v);
            if (wctx) whisper_free(wctx);
            munmap(base, fsize); close(fd); free_model(&model);
            return 0;
        }

        if (resume_path) {
            osc_resume(start_seq_idx, start_layer, start_q_pos);
        }

        int max_tokens = p->seq_len;
        int *tokens = (int*)malloc(max_tokens * sizeof(int));

        // Capture mode: bert's ZMQ_PUB starts emitting on the first op, but a
        // freshly-connected SUB tap may not have finished subscribing yet
        // (PUB/SUB "slow joiner"), silently dropping the opening frames. Pause
        // after bind so the tap's subscription is live before op 0. Localhost
        // subscription propagation is sub-second; 2s is ample margin. Only in
        // capture mode (single tap, exact-losslessness required); the live
        // installation tolerates the slow joiner via OSC-carried state.
        if (g_hook.capture_stop_layer >= 0 && !g_hook.no_zmq) {
            fprintf(stderr, "[capture] waiting 2s for SUB tap to subscribe before op 0\n");
            struct timespec sub_grace = {2, 0};
            nanosleep(&sub_grace, NULL);
        }

        long t_start = time_in_ms();
        for (uint32_t i = (uint32_t)start_seq_idx; i < hdr->n_seqs; i++) {
            uint32_t seq_len = seq_tbl[i].seq_len;
            if (seq_len == 0 || seq_len > (uint32_t)max_tokens) {
                fprintf(stderr, "[corpus] seq %u: invalid seq_len=%u\n", i, seq_len);
                exit(EXIT_FAILURE);
            }
            const int32_t *src = (const int32_t*)
                ((const char*)data_base + seq_tbl[i].byte_offset);
            for (uint32_t k = 0; k < seq_len; k++) {
                int32_t tok = src[k];
                if (tok < 0 || tok >= p->vocab_size) {
                    fprintf(stderr, "[corpus] seq %u tok %u out of range: %d\n",
                            i, k, tok); exit(EXIT_FAILURE);
                }
                tokens[k] = (int)tok;
            }

            int is_resumed_seq = (resume_path && (int)i == start_seq_idx);
            int mid_seq_resume = (is_resumed_seq && (start_layer > 0 || start_q_pos > 0));

            if (mid_seq_resume) {
                // Belt-and-suspenders: ckpt's saved tokens must equal the
                // tokens we're about to feed into forward_from() — otherwise
                // identity-matched corpus is being reused with mutated data.
                if ((uint32_t)ckpt_hdr.n_tokens != seq_len) {
                    fprintf(stderr,
                            "[main] resume token-count mismatch: ckpt=%u corpus=%u\n",
                            ckpt_hdr.n_tokens, seq_len);
                    exit(EXIT_FAILURE);
                }
                for (uint32_t k = 0; k < seq_len; k++) {
                    if (resume_tokens[k] != tokens[k]) {
                        fprintf(stderr,
                                "[main] resume token mismatch at %u: ckpt=%d corpus=%d\n",
                                k, resume_tokens[k], tokens[k]);
                        exit(EXIT_FAILURE);
                    }
                }
                // sequence_start was emitted before the crash; do not refire.
                hook_set_word_context(NULL, 0, wctx);  // node_ids not persisted in ckpt
                (void)forward_from(&model, tokens, (int)seq_len, (int)i,
                                   start_layer, start_q_pos,
                                   resume_x, resume_q, resume_k, resume_v,
                                   NULL, wctx);  // wctx_node_ids NULL on resume:
                                                 // ckpt does not persist them
            } else {
                const int32_t *wctx_node_ids = wctx
                    ? whisper_get_node_ids(wctx, (int)i, (int)seq_len) : NULL;
                hook_set_word_context(wctx_node_ids, (int)seq_len, wctx);
                osc_sequence_start((int)i, (int)seq_tbl[i].source_id, (int)seq_len);
                (void)forward_from(&model, tokens, (int)seq_len, (int)i,
                                   0, 0, NULL, NULL, NULL, NULL,
                                   wctx_node_ids, wctx);
            }
            osc_sequence_end((int)i);

            // After processing the resumed seq, free ckpt buffers (no longer needed).
            if (is_resumed_seq) {
                free(resume_tokens); resume_tokens = NULL;
                free(resume_x); resume_x = NULL;
                free(resume_q); resume_q = NULL;
                free(resume_k); resume_k = NULL;
                free(resume_v); resume_v = NULL;
                start_layer = 0;
                start_q_pos = 0;
            }
        }
        long t_end = time_in_ms();
        fprintf(stderr, "Corpus pass: %ld ms\n", t_end - t_start);

        osc_done();
        hook_cleanup();
        free(tokens);
        munmap(base, fsize);
        close(fd);
        free_model(&model);
        return 0;
    }
#endif // INSTALLATION_MODE corpus branch

    // ---------- Legacy single-sequence path (dev + install) ----------
    int max_tokens = p->seq_len;
    int* tokens = (int*)malloc(max_tokens * sizeof(int));
    int n_tokens = 0;

    FILE* tf = tokens_path ? fopen(tokens_path, "r") : stdin;
    if (!tf) {
        fprintf(stderr, "Couldn't open tokens file: %s\n", tokens_path);
        exit(EXIT_FAILURE);
    }
    char line[64];
    while (fgets(line, sizeof(line), tf) && n_tokens < max_tokens) {
        int tok = atoi(line);
        if (tok < 0 || tok >= p->vocab_size) {
            fprintf(stderr, "Token %d out of range [0, %d)\n",
                    tok, p->vocab_size);
            exit(EXIT_FAILURE);
        }
        tokens[n_tokens++] = tok;
    }
    if (tokens_path) fclose(tf);

    if (n_tokens == 0) {
        fprintf(stderr, "No tokens provided\n");
        exit(EXIT_FAILURE);
    }
    fprintf(stderr, "  n_tokens=%d\n", n_tokens);

#ifdef INSTALLATION_MODE
    if (n_osc_hosts == 0) { osc_hosts_cli[0] = OSC_DEFAULT_HOST; n_osc_hosts = 1; }
    g_hook.n_osc_targets = n_osc_hosts;
    for (int i = 0; i < n_osc_hosts; i++) {
        g_hook.osc_hosts[i] = osc_hosts_cli[i];
        g_hook.osc_ports[i] = osc_ports_cli[i];
    }
    g_hook.osc_port = osc_port;
    g_hook.no_zmq = no_zmq;
    g_hook.rate_limit = rate_limit;
    hook_init(n_tokens, p->dim, p->hidden_dim, p->n_layers, p->n_heads,
              zmq_port);
    osc_sequence_start(0, 0, n_tokens);
#endif

    long start = time_in_ms();
    float* hidden = forward(&model, tokens, n_tokens);
    long end = time_in_ms();

    fprintf(stderr, "Forward pass: %ld ms\n", end - start);

#ifndef INSTALLATION_MODE
    printf("Hidden states (%d x %d):\n", n_tokens, p->dim);
    for (int pos = 0; pos < n_tokens; pos++) {
        printf("  token[%d] (id=%d): [", pos, tokens[pos]);
        for (int i = 0; i < 5; i++) {
            printf("%.6f", hidden[pos * p->dim + i]);
            if (i < 4) printf(", ");
        }
        printf(", ...]\n");
    }
#else
    fprintf(stderr, "First hidden state: [");
    for (int i = 0; i < 5; i++) {
        fprintf(stderr, "%.6f", hidden[i]);
        if (i < 4) fprintf(stderr, ", ");
    }
    fprintf(stderr, ", ...]\n");
    osc_sequence_end(0);
    osc_done();
#endif

    free(tokens);
    free_model(&model);
#ifdef INSTALLATION_MODE
    hook_cleanup();
#endif
    return 0;
}
