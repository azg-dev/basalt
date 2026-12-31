# halcyon's three patch families: where they apply, and where they do not

2026-12-31. Ash said "Yes all trees" to cherry-picking three patch families out of
[Pigzields/halcyon](https://github.com/Pigzields/halcyon) into his engine trees. This is the assessment that came out of
reading them, and what actually landed.

Halcyon is a fork of `Skyrayss/halcyon`, which is based on **PolyStrata**; its binary is `strata-poly` and its knobs are
`STRATA_POLY_*`. The patches come from one commit, `a9cb324e5` ("feat(8gb-cuda): IQ3_S TC, #879/#963 nonfinite guard,
#1510/#1511 MTP, #1526 align"), plus `7ceadafe2` for the later PolyStrata ports.

## What the three families are

| Family | Halcyon's files | Size |
|---|---|---|
| #879/#963 non-finite guard | `engine/src/poly/nonfinite_error.hpp`, `engine.cpp`, `main.cpp`, `sampler.hpp` | ~40 lines of new code, ~250 changed |
| #1510/#1511 async mailbox + speculative expert-swap accounting | `engine/src/poly/swap_accept_accounting.{hpp,cpp}`, `mtp_host_io_policy.{hpp,cpp}`, `demote_reclaim.hpp`, `engine.cpp` | ~420 new, ~600 changed |
| IQ3_S Tensor Core MoE prefill (`moe_iq3s_tc`) | `engine/src/poly/moe_iq3s_tc.{cu,hpp}`, `moe_iq3s_tc_test.cu`, `qwen4.cu` | ~1,950 new |

## Where they apply

**Nowhere, cleanly, and the reason is structural.** Every one of them lives under `engine/src/poly/`, PolyStrata's own
engine directory. Checked against the trees:

| Tree | Has `engine/src/poly/`? | What it has instead |
|---|---|---|
| Basalt v0.6.2 (`azg-dev/basalt`, `port/nimblechonk-0.6.2`) | No | Its own prefill: IQ3_S MoE runs through `src/prefill/moe_mmq.cu` and `include/basalt/models/qwen4exp/prefill/moe_fused_iq.hpp`, not a PolyStrata kernel. Its sampler already treats NaN and -inf as values that can never be picked (`src/kernels/cuda/sampler.cu`), and the decode loop has its own error paths (`src/program/serve/decode_loop.hpp`). |
| Tundra (`azg-dev/tundra-ampere`, Strata 0.2.43+) | No | `engine/src/` is Strata's layout: `kernels`, `core`, `dsv41`, `glimmer`, `inkling2`, `prefill`, `mgpu`. No `poly`. |
| Strata (`azg-dev/Strata`, `azjhf-dev/Strata`) | No | Upstream Strata's own engine; PolyStrata is a downstream of it, not the other way round. |
| Carnelian, PDHyperMix-Strata-gfx906 | No | Same, Strata-lineage. |

So a "cherry-pick" would not be a cherry-pick: it would be reimplementing three PolyStrata features against three
different internals, with no way to validate them here (no CUDA toolkit, no GPU). Pushing that into a tree he runs in
production would be a guess wearing a patch's clothes.

## What landed instead

One piece was portable as a decision rather than as code, and it is the half of the #879/#963 guard that Basalt does
not already have: **what a step does when *every* logit is non-finite.** Basalt's sampler handles a single bad logit
correctly (it never wins a comparison), but it has no rule for the all-bad case, where the head has produced nothing
and the sampler's sentinel becomes a token nobody chose. That is exactly the "Mode B silent garbage" halcyon guards.

- `include/basalt/program/nonfinite_guard.hpp`: a pure function over a logits span and a retry budget, returning
  `ok` (at least one finite logit), `retry` (none, and a retry is left: drop the step's state and read the prompt
  again), or `fail` (none, and no retry left), with a one-line reason for the log.
- `tests/program/nonfinite_guard_test.cpp`: 9 checks, compiled with g++ and passing.
- Wired into `ctest` as `nonfinite_guard_test`. Header-only, no GPU, no change to any existing path.

The call site is the decode loop, where the head's logits are read before sampling; hooking it up changes behaviour on
a production engine, so it waits for a GPU session on his box rather than going in blind.

## What does not transfer, and why

- **`moe_iq3s_tc`**: a tensor-core IQ3_S MoE prefill kernel written against PolyStrata's expert flow. Basalt's IQ3_S
  prefill is MMQ-based and its own; porting the kernel means porting the flow around it.
- **#1510/#1511 (async mailbox, speculative expert-swap accounting)**: PolyStrata's swap machinery. Basalt's expert
  tiers and peer cards solve the same problem differently; Tundra inherits Strata's own.
- **The guard's retry half**: the decision is now in Basalt, but "drop the poisoned state" is a call into Basalt's
  conversation and KV handling that has to be made where that state lives, on a build that can run.

## Sources

- https://github.com/Pigzields/halcyon (commit `a9cb324e5`, `7ceadafe2`)
- https://github.com/Skyrayss/halcyon
- https://www.reddit.com/r/LowEndLocalAI/comments/1yx4e1a/
