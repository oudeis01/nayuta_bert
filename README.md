# bert.c

A pure-C, fully serial, fully observable inference engine for BERT-base-uncased.

Every floating-point operation is an explicit loop, so an operation-level hook
can be inserted at any point of the forward pass. There is no OpenMP and no
BLAS. The engine can run as a standalone dev binary, or in installation mode
where it streams every operation as an event for downstream visualization and
audio.

This engine is the computation core of the installation work *Nayuta: The
Transformer*, factored out here as a reusable, self-contained component.

## Provenance

Based on [llama2.c](https://github.com/karpathy/llama2.c) by Andrej Karpathy
(MIT). The bidirectional attention pattern references modernbert.c by Hardik
Vala. Key differences from Llama: word + position + token_type embeddings with
LayerNorm, bidirectional N×N attention (no causal mask), no RoPE, GELU
activation, standard 2-layer FFN with bias, and post-norm. See the header
comment in `bert.c` for the full list.

## Build

Two targets are produced from the single `bert.c`:

```sh
cmake -B build
cmake --build build
```

- `bert` — dev mode, pure C, no dependencies (`-lm` only).
- `bert_install` — installation mode (`-DINSTALLATION_MODE`), streams FMA
  batches over ZeroMQ (PUSH) and structural events over OSC. Requires
  `libzmq` and `liblo` (resolved via `pkg-config`).

## Inputs

The engine consumes a weights file exported from a Hugging Face BERT-base
checkpoint plus a pre-tokenized corpus. The exporters and corpus builders are
not part of this engine repo; they live alongside the installation that drives
it.

## Use as a submodule

In the parent installation this repo is mounted at `bert_inference/engine/` and
built from there.

## License

MIT. See `LICENSE`. Original llama2.c copyright retained.
