# Inkling LoopMax verifier prototype

Host-side piece only. No production path calls it. No flags, CUDA changes or different defaults.

`final_core_slots` uses Inkling's real `Geometry::visits`: for the shipped 24-layer, three-pass schedule, the 12 last-core-pass slots are 36 through 47. They do not include the coda. The selector does not expose a device pointer or change cache ownership. `plan` takes simulated full-target greedy rows for a fixed provisional block chain. It emits through the correction/bonus token and returns the input-row coordinates that can be kept. It cannot adopt a later block unless both the shallow accepted-prefix length and next anchor match the full target. EOS and budget stop the plan early. This is ordinary C++ run on synthetic picks, not a drafter or a speed measurement. Research: https://arxiv.org/html/2612.11533v1.

Test on Linux without a CUDA toolkit (only the pack's visit scheduler is retained at link time):

```sh
c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -ffunction-sections -fdata-sections \
  -Iinclude -Isrc src/models/inkling2/loopmax_verify_plan_test.cpp \
  src/models/inkling2/pack.cpp -Wl,--gc-sections -o /tmp/inkling-loopmax-test
/tmp/inkling-loopmax-test
```

On a configured CUDA build it is registered as `inkling2_loopmax_verify_plan_test`. Basalt's top-level CMake requires CUDA even for CPU-labeled tests; the CMake path was not executed here.

Next native slice, before seeking drafter weights: use one slot on a CUDA-capable Inkling run, feed fixed synthetic drafts through the existing full target window and compare committed token IDs and per-visit cache/ring state to serial greedy, including wraparound. This code must not call `decode_kept` as if it rolls back arbitrary branches: the existing hook accounts for kept rows for expert placement and is not a general transaction. A separate staged walk/snapshots for attention and convolution state and a safe KV read/commit path are needed before fusing chained branches. True LoopMax additionally needs a model-specific shallow drafter trained against the same target/loop schedule. Keep DFlash2 as the control, and do not compare speed before parity.
