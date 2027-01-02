# L0xRE-KV ideas on Basalt: bounded host admission

2026-12-19. Experimental branch, not a new model runtime or production upgrade. Basalt comparison base: upstream v0.8.0, `bb70ebecd4fa0a0413aceaa42922f36b3fe810b7` (the peeled release commit). Reference: [L0xRE-KV v0.1.0](https://github.com/seanyourhighness/L0xRE-KV/releases/tag/v0.1.0), `1b1ba9e12e8a45e27100fe5b38e15b6b163693d8`. Both repositories have MIT licenses. This first patch is original host-side policy code, no donor code or binaries. If donor code is later copied, retain its copyright and license.

## What does and does not need porting

| Piece | Already in this Basalt pin | Plan |
| --- | --- | --- |
| Active attention K/V spill | Qwen4 `--kv-resident N` puts the authoritative backing in mapped/pinned host RAM and resolves selected QSA pages into a bounded GPU cache. `N` is per QSA layer, floor 20,480 cells, not an aggregate host budget. Contexts at/below the floor are resident. Some other model families use a different dense tail-stream path. | Keep the existing selection, format, allocation layout and resolver. Compare with that same path, not just against fully resident KV. |
| Pin limits and visibility | Basalt has OS/cgroup memory, RAM reserve, pin checks in other paths and QSA page counters. QSA backing allocates directly in `qsa_state_init`; its pin failure gives an error and the pinned bytes to date. | Add opt-in whole-plan accounting for this path before its backing allocations, using existing platform readers. Track requested/live/peak/refused bytes by pool and count staged overlaps. Do not replace the existing OS guard or report theoretical fit as success. |
| Recurrent state | Basalt already has conversation checkpoint pools and GDN state transfer. That is distinct from the active attention K/V store and the donor's optional cold recurrent-prefix tier. | Audit parity and actual occupancy first. Only prototype recurrent-only spill if a matched run shows duplicated or retained GPU state is a real limit the existing checkpoint pool cannot address. Preserve convolution, accepted token boundaries and checkpoint generation/identity. |
| Page policy | Basalt already uses QSA selection and a GPU clock-style resolver for page misses. Donor also offers its own selector and hot-cache/admission policy. | No new selector, cache quantization or donor kernel in month one. Consider prefill pollution telemetry only if measured. |

The [existing v0.7.3 Qwen4 host-KV A/B](https://github.com/azg-dev/basalt/blob/experiment/qwen4-host-kv-ab/experiments/qwen4-host-kv-ab/README.md) compares resident and streamed operation, not new functionality. The production v0.6.2 install and the historical trial stay untouched. It already has a Qwen4 `--kv-resident` path too; a newer pin is for isolation and comparison, not a fix claim.

### Source map for integration review

- `src/models/qwen4exp/decode/layer.cpp`: `kv_plan`, `qsa_state_init`, `qsa_state_release`. Compute padded allocation sizes using the allocator's existing layout and stage lifetimes, not a single-token bytes estimate. Include all simultaneously live slots, staged/warm copies and enabled draft host storage without counting the same arena twice.
- `src/models/qwen4exp/kernels/kv_stream.cu`: keep the same resolver and existing counters. Count SRAM/VRAM traffic and PCIe/RAM traffic separately; measure promotion and duplicate-slot pressure before changing selection.
- `src/models/qwen4exp/decode/verify/batch_sessions.cpp`: enforce matching formats and stream layout. The streamed batch path checks format (resident FP16 is different); confirm effective runtime path rather than infer from a flag.
- `src/core/ram_load.cpp`, `src/platform/memory_available.cpp`: reuse already supported budget readings; missing pin allowance is unknown, not zero or proof of success. An explicit host cap requires a real current RAM reading for a positive allocation.
- `src/core/checkpoint_transfer.cpp`, `src/models/qwen4exp/load/helpers.cpp`, `src/program/serve/session_pool.cpp`: existing host checkpoint infrastructure, including reserve/pool checks; don't duplicate it.

## First patch and local check

`host_budget.hpp` is a CPU-only policy prototype, **not wired into Basalt**. It checks prospective pinned and pageable allocation classes, explicit cumulative KV cap, remaining RAM after reserve, and a platform-reported remaining pin allowance if known. Overflow or unknown available RAM for a nonzero request fails closed. The existing live KV bytes count against the cumulative cap, not again against the OS's current available RAM. Next step: review lifetime locking and failure unwind; use a whole-plan preflight plus allocator-side reservation/release so concurrent allocations cannot each consume the same remaining budget. Existing default must stay unchanged when the experimental control is off. Don't claim the pure check grants a pin.

From the repository root, with a C++17 compiler:

```sh
c++ -std=c++17 -Wall -Wextra -Wconversion -Werror -fsanitize=undefined \
  experiments/l0xre-host-kv/host_budget_test.cpp -o /tmp/basalt-host-budget-test
/tmp/basalt-host-budget-test
```

14 fixture cases passed. No CUDA SDK/device, engine compile, model weights or benchmark runs at kickoff.

## Month-one gates (SGT)

- **Dec 26:** integrate the opt-in startup preflight and counters on the existing Qwen4 path, with no default change; test allocator-failure unwind and repeated state churn. If no CUDA toolchain is available, stop short of a build claim and carry the patch review forward.
- **Jan 2:** single 5090, one verified Qwen4 pack, same NVFP4 KV, cold 8–32K then 128K/longer only if feasible, no draft initially. Three arms: resident (correctness reference where it fits), native streaming (baseline), native streaming plus proposed cap/counters (same effective residency). Compare exact first-/follow-up needle answers, no cross-slot mixups and deterministic short outputs or logit tolerance. A rejected cap case is its own behavior test, not throughput zero.
- **Jan 9:** verify actual admitted clients (1, then 4, then 16 only if feasible), cancellation/resume, first and second turns, device/cache/host telemetry, startup and peak pinned bytes. If checkpoints are the surviving bottleneck, compare against Basalt's own conversation cache before adding another tier; otherwise leave it out.
- **Jan 16:** summarize cold vs warm TTFT, p95 at sufficient sample size, real per-token ITL only if instrumented, tokens per second, cache misses/copies, PCIe traffic and memory headroom. A 5090+5060 Ti is a **separate** gate after the single GPU passes, if placement actually supports streaming and ownership is verified. DFlash2 is a separate phase with the same quantization and workload in both arms.
- **Jan 19:** close with landed code vs measured hardware vs blocked work. No promotion into the existing install on the strength of CPU fixtures.

Use benign prompts, isolated runs, no production port/data, no wheel install and no machine changes. Record actual context and overlap; a queued request, a theoretical capacity or a startup reservation is not successful active context.

## Dec 26 offline checkpoint: accounting lifetime, not a CUDA patch

The v0.8.0-based experiment stays on its original fixture. The separate v0.9.0 control is `e013a79b3a598630784c716f058a0db1185e9f2e`. It already prices padded streamed QSA backing and draft-ring stores in the Qwen4 memory plan (target session roll-up for the non-split plan) and separately estimates GPU mapping costs. Its plan is not a new allocation backend, nor does it make a direct `cudaHostAlloc` reservation. In both pins, `qsa_state_init` allocates the page-rounded backing with 1,024 extra layout bytes, then obtains a mapped device pointer. The legacy counter increments after mapping but `qsa_state_release` never subtracts it. It is not live pressure. Do not use it for a cumulative admission gate. The smaller staging pins for step/positions are separate and are not in this prototype's backing scope.

`host_ledger.hpp` models one shared cap across target and draft backing. It reserves before pin/mapping, distinguishes pending from published live bytes, retains charges on failed cleanup, and only releases a known ticket once. Pending also counts during current RAM/pin allowance checks: if partially reflected in those live samples, this can conservatively refuse a fit. The cap counts requested backing bytes, not total RAM/driver pin overhead. A zero-byte resident path adds nothing. This is still a standalone offline prototype; no flags, engine or CUDA sources were modified.

```sh
for test in host_budget host_ledger host_ownership host_admission host_checkpoint; do
  c++ -std=c++17 -O1 -pthread -Wall -Wextra -Wconversion -Werror -fsanitize=undefined \
    "experiments/l0xre-host-kv/${test}_test.cpp" -o "/tmp/basalt-${test}-test" && "/tmp/basalt-${test}-test" || exit 1
done
```

Passed the 14 original admission cases plus the ledger lifecycle checks, 64 contention rounds (eight contenders each), and 1,000 churn cycles. CMake 3.22.1 failed before configuring the engine (requires 3.24+); no CUDA compiler or SDK header was found locally. Do not wire this prototype into runtime without a compile and failure-unwind check. The ownership trace through first and later target slots, distinct MTP ring stores, and failed map/free cleanup landed at `93935acc`; the next gate is the single-GPU parity comparison itself. No device was probed and no performance, fit or improvement is claimed.

## Wiring notes for the runtime patch

- **Size bound belongs above the ledger.** A request whose size cannot be represented in the running total is refused as `arithmetic_overflow`, but a maximum-size request is admitted when it fits exactly, because zero plus the maximum does not overflow. The ledger cannot tell a nonsense size from a large one, so the bound on what a caller may ask for has to sit above it (`experiments/l0xre-host-kv/host_admission_test.cpp`).
- **The cap is aggregate over both pools.** A draft reservation can refuse a target one and the reverse, which is the intended admission behaviour and is pinned by a test. A refusal that looks like the wrong pool's fault is the aggregate working, not a bug to fix.
