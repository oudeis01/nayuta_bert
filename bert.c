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
//   /bert/clock          <op_count:int64> <elapsed:float> <progress:float>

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

#define ZMQ_HWM 3000
#define ZMQ_DEFAULT_PORT 5555
#define OSC_DEFAULT_PORT "57120"
#define BATCH_SIZE 128
#define PROTOCOL_VERSION 2
#define CLOCK_INTERVAL 1092  // emit clock ~every 1092 ops (= 1 per second at design pace)

// corpus.bin layout (little-endian, mmap-friendly). Written by tokenize_corpus.py.
#define CORPUS_MAGIC    0x4E534252u  // "NSBR"
#define CORPUS_VERSION  1
#define CORPUS_NAME_LEN 56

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

typedef struct {
    unsigned long long op_count;
    unsigned long long op_total;
    int n_tokens;
    struct timespec start_time;
    unsigned long long next_clock;
    void *zmq_ctx;
    void *zmq_push;
    lo_address osc_addr;
    OpMsg msg;
    int batch_idx;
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

// Set up sockets, OSC target, clock, message buffer. Caller fills op_total.
static void hook_init_common(int zmq_port) {
    g_hook.op_count = 0;
    g_hook.next_clock = CLOCK_INTERVAL;
    g_hook.batch_idx = 0;
    memset(&g_hook.msg, 0, sizeof(OpMsg));
    g_hook.msg.version = PROTOCOL_VERSION;

    g_hook.zmq_ctx = zmq_ctx_new();
    if (!g_hook.zmq_ctx) {
        fprintf(stderr, "[hook] zmq_ctx_new failed\n"); exit(EXIT_FAILURE);
    }
    g_hook.zmq_push = zmq_socket(g_hook.zmq_ctx, ZMQ_PUSH);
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

    g_hook.osc_addr = lo_address_new("localhost", OSC_DEFAULT_PORT);

    clock_gettime(CLOCK_MONOTONIC, &g_hook.start_time);

    fprintf(stderr, "[hook] total ops: %llu (%.3fB)\n",
            g_hook.op_total, g_hook.op_total / 1e9);
    fprintf(stderr, "[hook] ZeroMQ PUSH bound to %s (HWM=%d, protocol v%d)\n",
            endpoint, hwm, PROTOCOL_VERSION);
    fprintf(stderr, "[hook] OSC target: localhost:%s\n", OSC_DEFAULT_PORT);
}

// Single-sequence dev/test mode (legacy single-token-file invocation).
void hook_init(int n_tokens, int dim, int hidden_dim, int n_layers, int n_heads,
               int zmq_port) {
    g_hook.op_total = ops_for_sequence(n_tokens, dim, hidden_dim,
                                       n_layers, n_heads);
    g_hook.n_tokens = n_tokens;
    hook_init_common(zmq_port);
}

// Multi-sequence corpus mode: total op_total is the sum across all sequences.
void hook_init_corpus(const uint32_t *seq_lens, int n_seqs,
                      int dim, int hidden_dim, int n_layers, int n_heads,
                      int zmq_port) {
    unsigned long long total = 0;
    for (int i = 0; i < n_seqs; i++) {
        total += ops_for_sequence((int)seq_lens[i], dim, hidden_dim,
                                  n_layers, n_heads);
    }
    g_hook.op_total = total;
    g_hook.n_tokens = 0; // not meaningful in corpus mode
    hook_init_common(zmq_port);
    fprintf(stderr, "[hook] corpus mode: %d sequences\n", n_seqs);
}

// Flush current OpMsg batch over ZeroMQ PUSH (blocks if HWM reached).
static void hook_flush_batch(void) {
    if (g_hook.batch_idx == 0) return;
    g_hook.msg.base_op_count = g_hook.op_count - g_hook.batch_idx;
    g_hook.msg.count = (uint16_t)g_hook.batch_idx;
    g_hook.msg.version = PROTOCOL_VERSION;
    g_hook.msg.reserved = 0;
    size_t bytes = 16 + (size_t)g_hook.batch_idx * sizeof(OpRec);
    zmq_send(g_hook.zmq_push, &g_hook.msg, bytes, 0);
    g_hook.batch_idx = 0;
}

void hook_cleanup(void) {
    hook_flush_batch();
    if (g_hook.op_count != g_hook.op_total) {
        fprintf(stderr,
                "[hook] WARNING: op_count(%llu) != op_total(%llu); diff=%lld\n",
                g_hook.op_count, g_hook.op_total,
                (long long)g_hook.op_count - (long long)g_hook.op_total);
    }
    zmq_close(g_hook.zmq_push);
    zmq_ctx_destroy(g_hook.zmq_ctx);
    lo_address_free(g_hook.osc_addr);
}

// Emit periodic clock event (~1 per second of ops)
static inline void hook_check_clock(void) {
    if (g_hook.op_count < g_hook.next_clock) return;
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    double elapsed = (now.tv_sec - g_hook.start_time.tv_sec)
        + (now.tv_nsec - g_hook.start_time.tv_nsec) / 1e9;
    double progress = (double)g_hook.op_count / (double)g_hook.op_total * 100.0;
    lo_send(g_hook.osc_addr, "/bert/clock", "hff",
            (int64_t)g_hook.op_count, (float)elapsed, (float)progress);
    g_hook.next_clock += CLOCK_INTERVAL;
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
    if (g_hook.batch_idx >= BATCH_SIZE) {
        hook_flush_batch();
    }
    hook_check_clock();
}

// OSC event senders
static void osc_embed(int pos, int token_id) {
    lo_send(g_hook.osc_addr, "/bert/embed", "iih",
            pos, token_id, (int64_t)g_hook.op_count);
}
static void osc_qkv(int layer, int pos) {
    lo_send(g_hook.osc_addr, "/bert/qkv", "iih",
            layer, pos, (int64_t)g_hook.op_count);
}
static void osc_att(int layer, int head, int q_pos, int k_pos, float score) {
    lo_send(g_hook.osc_addr, "/bert/att", "iiiif",
            layer, head, q_pos, k_pos, score);
}
static void osc_att_w(int layer, int head, int q_pos, int k_pos, float weight) {
    lo_send(g_hook.osc_addr, "/bert/att_w", "iiiif",
            layer, head, q_pos, k_pos, weight);
}
// Axis 1: 1 token completes attention across all 12 heads (~12 min at N=512).
static void osc_token_att(int layer, int q_pos) {
    lo_send(g_hook.osc_addr, "/bert/token_att", "iih",
            layer, q_pos, (int64_t)g_hook.op_count);
}
static void osc_outproj(int layer, int pos) {
    lo_send(g_hook.osc_addr, "/bert/outproj", "iih",
            layer, pos, (int64_t)g_hook.op_count);
}
static void osc_ffn(int layer, int pos) {
    lo_send(g_hook.osc_addr, "/bert/ffn", "iih",
            layer, pos, (int64_t)g_hook.op_count);
}
// Axis 2: 1 token completes a full transformer layer (~2 hr at N=512).
static void osc_token_layer(int layer, int q_pos) {
    lo_send(g_hook.osc_addr, "/bert/token_layer", "iih",
            layer, q_pos, (int64_t)g_hook.op_count);
}
// Axis 3: full layer for all tokens (~43 days at N=512).
static void osc_layer(int layer) {
    lo_send(g_hook.osc_addr, "/bert/layer", "ih",
            layer, (int64_t)g_hook.op_count);
}
static void osc_sequence_start(int seq_idx, int source_id, int n_tokens) {
    lo_send(g_hook.osc_addr, "/bert/sequence_start", "iiih",
            seq_idx, source_id, n_tokens, (int64_t)g_hook.op_count);
}
// Axis 4: one full sequence done (~1.4 yr at N=512).
static void osc_sequence_end(int seq_idx) {
    lo_send(g_hook.osc_addr, "/bert/sequence_end", "ih",
            seq_idx, (int64_t)g_hook.op_count);
}
// Axis 5: corpus pass complete.
static void osc_done(void) {
    lo_send(g_hook.osc_addr, "/bert/done", "h", (int64_t)g_hook.op_count);
}

#endif // INSTALLATION_MODE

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
// forward() is sequence-scoped: it does not emit /bert/sequence_start,
// /bert/sequence_end, or /bert/done. The caller (main()) brackets the
// forward pass with sequence boundary events and fires /bert/done once
// at the end of the entire run.

float* forward(Model* model, int* tokens, int n_tokens) {
    Config* p = &model->config;
    Weights* w = &model->weights;
    RunState* s = &model->state;

    int dim = p->dim;
    int hidden_dim = p->hidden_dim;
    int head_size = dim / p->n_heads;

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
    for (int l = 0; l < p->n_layers; l++) {

        // ------------------------------------------------------------
        // 2a. Q, K, V projections for all positions
        // ------------------------------------------------------------
        for (int pos = 0; pos < n_tokens; pos++) {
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
        for (int q_pos = 0; q_pos < n_tokens; q_pos++) {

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
                // A-2: post-softmax attention weights for trigger logic
                for (int k_pos = 0; k_pos < n_tokens; k_pos++) {
                    osc_att_w(l, h, q_pos, k_pos, att_row[k_pos]);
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
                osc_ffn(l, q_pos);
                // Axis 2: this token has finished a full transformer layer.
                osc_token_layer(l, q_pos);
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
#endif

    return s->x; // (n_tokens, dim) hidden states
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
    char* checkpoint_path = NULL;
    char* tokens_path = NULL;
    char* corpus_path = NULL;
    int zmq_port = ZMQ_DEFAULT_PORT;

    if (argc < 2) {
        fprintf(stderr,
                "Usage: %s <checkpoint.bin> [tokens.txt | --corpus corpus.bin] [-z PORT]\n",
                argv[0]);
        fprintf(stderr, "  tokens.txt: one token ID per line (0-30521); single forward pass\n");
        fprintf(stderr, "  --corpus corpus.bin: multi-sequence installation feed (NSBR format)\n");
        fprintf(stderr, "  -z PORT: ZeroMQ PUSH port (default %d)\n",
                ZMQ_DEFAULT_PORT);
        fprintf(stderr, "  If neither tokens.txt nor --corpus given, reads token IDs from stdin\n");
        exit(EXIT_FAILURE);
    }
    checkpoint_path = argv[1];

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--corpus") == 0 && i + 1 < argc) {
            corpus_path = argv[++i];
        } else if (strcmp(argv[i], "-z") == 0 && i + 1 < argc) {
            zmq_port = atoi(argv[++i]);
        } else if (argv[i][0] != '-') {
            tokens_path = argv[i];
        }
    }

    if (corpus_path && tokens_path) {
        fprintf(stderr, "Error: --corpus and a positional tokens.txt are mutually exclusive.\n");
        exit(EXIT_FAILURE);
    }
#ifndef INSTALLATION_MODE
    if (corpus_path) {
        fprintf(stderr, "Error: --corpus is only supported in INSTALLATION_MODE (use bert_install).\n");
        exit(EXIT_FAILURE);
    }
#endif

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
        hook_init_corpus(seq_lens, (int)hdr->n_seqs,
                         p->dim, p->hidden_dim, p->n_layers, p->n_heads,
                         zmq_port);
        free(seq_lens);

        int max_tokens = p->seq_len;
        int *tokens = (int*)malloc(max_tokens * sizeof(int));

        long t_start = time_in_ms();
        for (uint32_t i = 0; i < hdr->n_seqs; i++) {
            uint32_t seq_len = seq_tbl[i].seq_len;
            if (seq_len == 0 || seq_len > (uint32_t)max_tokens) {
                fprintf(stderr, "[corpus] seq %u: invalid seq_len=%u\n", i, seq_len);
                exit(EXIT_FAILURE);
            }
            const int32_t *src = (const int32_t*)
                ((const char*)data_base + seq_tbl[i].byte_offset);
            // Validate token range and copy into the int buffer used by forward().
            for (uint32_t k = 0; k < seq_len; k++) {
                int32_t tok = src[k];
                if (tok < 0 || tok >= p->vocab_size) {
                    fprintf(stderr, "[corpus] seq %u tok %u out of range: %d\n",
                            i, k, tok); exit(EXIT_FAILURE);
                }
                tokens[k] = (int)tok;
            }

            osc_sequence_start((int)i, (int)seq_tbl[i].source_id, (int)seq_len);
            (void)forward(&model, tokens, (int)seq_len);
            osc_sequence_end((int)i);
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
