# nimblechonk's ideas, ported to this fork on 0.6.2

2026-12-30. What was taken from [hamb1y/nimblechonk](https://github.com/hamb1y/nimblechonk) and the r/LocalLLaMA
post that showed it off, and what this fork does with it. Pinned to **v0.6.2** (`9085245e0`), the version the main rig
runs, on branch `port/nimblechonk-0.6.2`.

nimblechonk is a from-scratch C++20/CUDA engine for Mistral 5 Nano on a 16 GB card, published 2026-12-27. Its licence
field says "Other" and its own LICENSE text is not a recognised one, so **nothing here is copied from it**. Everything
below is written from the public description: the README, `OPTIMIZATIONS.md`'s summary in the post, and the r/LocalLLaMA
writeup. Where the idea is already Basalt's own, this says so and leaves it alone.

## What was ported

### The radix prefix cache, with msg-continue and turn-rewind

**The gap.** `--prompt-cache` parks whole conversation checkpoints and reuses one only when a request matches it from
its first token (`include/basalt/core/conversation_cache.hpp`). An agent loop breaks that constantly: a tool call comes
back and rewrites the JSON argument order, a system message is edited, a branch is retried from an earlier turn. Each
time, the checkpoint is dropped and the prompt is read again from token zero.

**What was added.** `include/basalt/core/radix_cache.hpp` and `src/core/radix_cache.cpp`: the same checkpoints, keyed by
their tokens in a radix tree instead of by conversation.

- A node holds one span of tokens, the payload saved at its end (the caller's own id, e.g. a `ConversationCheckpoint`
  and the KV that goes with it), and the turn boundaries inside the span.
- A request that agrees with part of a node and then diverges splits it: the shared part becomes a node of its own and
  both requests hang under it. Branches share everything above the point they differ.
- `match()` returns the longest prefix held, the payload at it, and the deepest ancestor payload to resume from, which
  is what a request re-prefills from (this is the "msg-continue" case: the tail changed, the head is still good).
- `rewind(turns)` cuts back to the start of the turn the request is in, or of the turn before it: a retried turn
  resumes at the boundary instead of at the rewritten text (the "turn-rewind" case).
- `evict()` drops the least recently used payloads over a byte budget, but never one whose node has children: those
  tokens are the way to the entries under it.

**Checked.** `tests/core/radix_cache_test.cpp`, 35 checks, compiled and run on CPU:

```
g++ -std=c++20 -O1 -Wall -Wextra -Iinclude tests/core/radix_cache_test.cpp src/core/radix_cache.cpp -o radix_cache_test
./radix_cache_test        # radix_cache_test: all ok
```

or `cmake --preset release -DBUILD_TESTING=ON` and `ctest -R radix_cache_test`. The last group simulates twelve turns
of an agent loop that rewrites one token per turn: whole-conversation matching reuses nothing, the trie reuses at least
80% of the tokens and reads under a quarter of what exact matching reads.

**Not done yet.** The server does not call it. Wiring it into `--serve` means taking a match, checking that the
checkpoint's KV and image keys still agree, and resuming the prefill at `resume_length`; that path can only be tested
with a GPU build, which the machine that wrote this did not have. The module is in the `tiers` library and builds with
the rest of the engine.

## What 0.6.2 already had

Two of the four things in the post are already here, so there is nothing to port:

- **Zero-VRAM CPU vision.** `include/basalt/vision/encoder_cpu.hpp` and `src/vision/encoder_cpu.cpp` run the encoder on
  the CPU with fp32 activations and bf16 weights widened in the GEMM, with `src/vision/gemm_cpu_avx512.cpp` for
  AVX-512. `--vision` keeps it in this process, `--vision-external` moves it to `basalt-vision`. nimblechonk's version
  adds AVX2 as a fallback where AVX-512 is missing; that is the only gap worth a look, and it needs a machine without
  AVX-512 to test.
- **A RAM expert arena.** `--resident-budget-gib` sizes the host tier (`src/core/expert_tier.cpp`, `ram_load.cpp`), and
  `--resident-experts` pins what fits. nimblechonk's difference is a fixed arena of compact experts with the rest read
  from NVMe by io_uring; Basalt already reads file experts that way (`src/core/file_reads.cpp`). Whether its packing
  wins on this box is a measurement, not a port.

## What is left for a GPU session

- **The lossless two-pass head.** Score every vocabulary row from a compact copy of the head, then compute exactly the
  rows that can still be picked. Basalt has the shape of it in `src/kernels/cuda/q80_screen.cu` for the Hy4-flash
  drafter's head only; a general version for a model's own head is GPU work with a quality gate (greedy tokens must be
  identical to the one-pass path), so it stays open.
- **Wiring the radix cache into the request path** as above, with a counter for tokens saved.

## Sources

- https://github.com/hamb1y/nimblechonk (README, created 2026-12-27)
- https://www.reddit.com/r/LocalLLaMA/comments/1yworj6/nimblechonk_mistral_5_nano_95b_parameters_at_200/
- Basalt v0.6.2: `include/basalt/core/conversation_cache.hpp`, `include/basalt/vision/encoder_cpu.hpp`,
  `src/core/expert_tier.cpp`, `src/kernels/cuda/q80_screen.cu`
