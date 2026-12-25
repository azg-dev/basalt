# Mistral 5 Nano peer prefill, asymmetric x4 experiment

This branch is for testing an RTX 5090 lead with one RTX 5060 Ti peer on a measured x4 link. It is not a replacement for a working Basalt install. It targets the native Mistral 5 Nano MXFP4 prompt path in `--gpu-mode peer`, not tensor mode, other models, or a decode-speed change. No CUDA build or 5090 + 5060 Ti measurements have been run here.

## Source pins

- Clean comparison build: Basalt upstream `d4ea895400434f29eff655e791c356eb245f211f`, the parent of [PR #3245's peer-resident expert commit](https://github.com/jesdga95/basalt/commit/e9db037cec6ac9da6e73538a8a777cc879ee1c47).
- [PR #3245](https://github.com/jesdga95/basalt/pull/3245) adds peer-side routed-expert prefill. Its public [overlap commit](https://github.com/jesdga95/basalt/commit/0b28dcfe453b30f8f65f76acec9cb30f3ef27e5a) credits the contributor patch, trace and tests. The peer sends a compact weighted partial back through host memory while the main card can run independent mixer/shared-MLP work. This branch uses that published implementation, not an unpublished binary from the Reddit benchmark. The reported 23K tok/s on two 5090s is not an expected speed for this rig.
- The fork's default is `off`. Explicitly set `BASALT_MISTRAL5_X4_PEER_PREFILL=early` to merge on the original schedule, or `late` to enable the published overlap. `BASALT_MISTRAL5_X4_NARROW=1` starts eligible work at 1,024 rows, the existing upstream asymmetric-peer limit, rather than starting wider and ruling the slower card out. It only applies to one supported peer with no bidirectional CUDA P2P and a lead with more than twice its SM count. It preserves placement and allocation gates and the upstream 24,576-token no-P2P read limit. This limit applies at peer-buffer setup, not as a model context limit. The mode does not force host transport on a system where CUDA reports bidirectional P2P. It does not set, detect or change PCIe width or generation.

## Build and verify separately

On an authorized Linux test setup with both cards available, CMake 3.24+, CUDA 13.0+ and a compatible driver (check the pinned release build requirements), build in fresh directories for each source checkout. Do not install over production. Both cards are the `sm_120` target, so no Ampere or Ada build flag is needed.

```sh
cmake -S . -B build-peer-x4 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS=mistral5 -DBUILD_TESTING=ON
cmake --build build-peer-x4 --target basalt basalt-bench mistral5_kernels_parity
ctest --test-dir build-peer-x4 -R '^mistral5_kernels_parity$' --output-on-failure
```

The CPU-only decision-table check can be run from the candidate checkout without CUDA:

```sh
c++ -std=c++20 -Wall -Wextra -Werror -Isrc tests/models/mistral5/peer_x4_policy_test.cpp \
  -o /tmp/basalt-peer-x4-policy-test
/tmp/basalt-peer-x4-policy-test
```

## Test order

1. Record commit, binary/model/fixture checksums, driver/CUDA, NVIDIA UUIDs and PCI bus IDs in the lead/peer order, link width and generation under load, and whether Basalt reports exchange through the host. Read the actual GPU plan/`loaded` lines, including VRAM and RAM experts. With a 32 GiB + 16 GiB pair, expect to check host spill for the roughly 59 GB official pack rather than assuming full VRAM residency. `--gpu 0,1` below assumes the 5090 is first in the actual process's CUDA order. Verify before running; do not reconfigure or restart a live service for this test.
2. On one fixed link, compare the clean pinned baseline, fork `off`, fork `early` with narrow enabled, and fork `late` with narrow enabled. Hold exact pack, fixtures, seed, effective expert placement, KV format, context, clocks/power and other flags fixed. Start at 8K/16K actual cold prefill and repeat in balanced order (`off,early,early,off` and separately `early,late,late,early`). Keep raw JSON and logs per run. A workable command shape (point `BENCH`, `ENGINE`, `PACK`, and `FIXTURES` to the actual files):

```sh
BASALT_MISTRAL5_X4_PEER_PREFILL=late BASALT_MISTRAL5_X4_NARROW=1 \
  "$BENCH" --engine "$ENGINE" --model "$PACK" --fixtures "$FIXTURES" \
  --seed 1 -p 8192,16384 -o json --logs "$RUN_LOG_DIRECTORY" -- \
  --gpu 0,1 --gpu-mode peer --kv int8 --max-context 32768 --max-running 1 --spec 0
```

3. Only call a run `late` if logs show `peer prompt offload active` and `merge=late`, and only call it narrow if `rows` confirms at most 1,024. Keep `early (no late buffer)`, host-staging skips and window fallback separate. Reject mismatched placement, unexpected path, or missing occupied/uncached prompt counts from comparisons. Measure engine prompt rate, wall-clock TTFT, link traffic, and short single-request decode separately. Before treating a speed-up as usable, compare greedy outputs and paired quality (assistant-reference KLD, top-1, and perplexity) on the same fixtures; the changed summation can round differently. Do not lift the no-P2P long-read guard to chase the 64K headline until the shorter test passes. A 64K run that takes host staging is a fallback control, not evidence for peer overlap.
4. Only after the same-link A/B, repeat the same matrix on measured Gen4 x4 versus Gen5 x4, if both are available without changing other variables. If not, report the tested link only. No riser swap, purchases, driver changes, or power changes are part of this checkout.
