# Inkling 2 Mini: two-tier KV experiment

Scope: prepare a comparison on one 16 GiB RTX 5060 Ti. No runtime code or default changes in this commit. Separate from LoopMax and from the Swift fine-tune.

## Reproduce before porting

- Basalt control: `d551bed2d9a797fb864ed4cae64644cae9fc5122`, the existing 5060 Ti Inkling deployment and comparison branch. Use base Inkling rather than Swift. Record exact pack hash, KV format, and CPU expert residency.
- JetBrains runner: `77ca8d537bdba8ef3216596e7c84bdebed858b76` at https://github.com/JetBrains-Hardware/llama.cpp/tree/inkling2-mini-500k . Use the documented UD-Q3_K_XL recipe with single slot and record host memory. First compare both with drafting off; then separately reproduce its DSpark-enabled recipe with drafter KV capped. Never quote the RTX 4090's 384K throughput as 5060 Ti throughput.
- The runtimes use different pack formats and likely different weight quantizations. The cross-engine A/B answers practical fit, not the isolated effect of the cache. The internal JetBrains control is its same build + same GGUF without two-tier KV wherever both arms fit. The internal future Basalt control must use the same .basalt pack and flags except the cache toggle.
- Start at 32K capacity/filled prompt smoke test, then 150K, 384K, 500K only after each prior point is stable, with one slot throughout. Record requested/actual filled context separately, cold first-token latency, prefill and decode separately, peak device/pinned host memory, transfer waits, and task quality. Use fixed public tasks, including long-distance retrieval and coding checks. Time offloads and graph changes separately. Record OOM as a result and do not reduce either arm silently.

## Basalt port boundary

At this pin `src/models/inkling2/caches.hpp` and the `VisitCache` initialization in `session.cpp` separate SWA rings from full-context K/V. There are eight full-attention visits; the existing FP8 global cache alone uses 16 KiB/position (500,000 positions are about 7.63 GiB), excluding the drafter, fixed rings, model and scratch. The full visits use device elastic arrays; the existing conversation persistence layer is not a row cache for live decode. Inkling's short convolution rings remain untouched.

First experimental slice after usable comparison evidence: add one read-only candidate row selector and validate candidate recall/context position against dense full-attention on one full visit. Next add host backing plus a bounded resident Q8-style row cache, using Basalt's own KV encoding and preserving visit/head identity and checkpoint/rewind semantics. Only then wire selected rows into one greedy decode slot with approximate-cache versus dense attention quality checks. Keep the old path by default. No transfer of llama.cpp-specific patches or training weights assumed. Primary design: https://github.com/JetBrains-Hardware/llama.cpp/blob/inkling2-mini-500k/docs/development/kvq-algorithm.md .

Needs an authorized CUDA 5060 Ti rig or user-run test, an idle card, and both appropriate local packs. No tests on a device have been run.
