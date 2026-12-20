# Native Linux RTX 3090 reference: pinned Glimmer Turbo

Use this for the 3090 counterpart to the [archived Windows run](windows.md). For Basalt vs llama.cpp on **one Linux RTX 5090**, use the [main comparison](README.md) instead. The upstream Turbo build below is a standalone Linux reference; don't swap it in for the pinned 5090 llama.cpp arm or mix cards in the same two-arm result. [Stock Basalt v0.10.0](https://github.com/jesdga95/basalt/blob/v0.10.0/docs/platforms.md) does not support the 3090 as the primary Glimmer device; the separate [Amperite port](https://raw.githubusercontent.com/Artiik373/amperite/main/README.md) has short-context dev results but no verified matched 512K comparison.

## Linux pin and offline verification

- [NevermindNilas/glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo), pin `ae78e6a8d62210a5c3fa80c8fb906c81b1fa807c`. Its `versions.env` pins llama.cpp to `e922afc6eaafefa3aafe1ef5a806643171b46841` and the same Meta Q4_K target/INT4 DFlash2 GGUF files as Windows. Verify the target/draft SHA-256s in [pins.json](pins.json).
- At the Linux pin, `glimmer-turbo.patch` SHA-256 is `44af270f37bbb3d6e1e7bfc986370cf1bb7bc95ebd4edfb2981f3db1927052db`; `glimmer-w8-attn.patch` is `94a7385f20fa910a542d202cd8a66faa1a749a60e6b6011c59d8a91bc173bbaf`. Both source patches were checked to apply cleanly in that order on the exact llama.cpp base. No CUDA build or run performed for this kit.
- Linux upstream uses the stock Jinja template, Q8_0 K/V at the available cache controls, no separate Windows SWA KV flags, no Windows mask-free/Q8_blk long-context DLL, no Windows compat template or injected date. The optional Linux `GLIMMER_ATTN_W8` is distinct, off for the reference. No mmproj for this text-only run. Document a separate row if changing any of these.

## Build and use on the 3090 only

In new scratch directories, use a recent NVIDIA driver and CUDA toolkit (upstream says tested with CUDA 13.5), CMake and C++ compiler. Ensure the RTX 3090 is idle and selected by UUID in `CUDA_VISIBLE_DEVICES`; allow space for about 17.6 GB of target+draft weights plus source and build. Keep tune/power settings as-is and record actual settings and versions. Avoid modifying any standing setup. Build after reviewing the pinned source; these commands create local source trees, not services. `MODELS` and `KEY_FILE` below are absolute paths to verified target+draft files and a separate private lab-only key file, respectively.

```sh
git clone --no-checkout https://github.com/NevermindNilas/glimmer-turbo.git linux-turbo
git -C linux-turbo checkout --detach ae78e6a8d62210a5c3fa80c8fb906c81b1fa807c
TURBO="$PWD/linux-turbo"
git init llama-linux-ref
git -C llama-linux-ref fetch --depth 1 https://github.com/ggml-org/llama.cpp.git e922afc6eaafefa3aafe1ef5a806643171b46841
git -C llama-linux-ref checkout --detach FETCH_HEAD
(cd "$TURBO" && sha256sum -c <<'PATCH_SHA'
44af270f37bbb3d6e1e7bfc986370cf1bb7bc95ebd4edfb2981f3db1927052db  patches/glimmer-turbo.patch
94a7385f20fa910a542d202cd8a66faa1a749a60e6b6011c59d8a91bc173bbaf  patches/glimmer-w8-attn.patch
PATCH_SHA
) || exit 1
for PATCH in glimmer-turbo.patch glimmer-w8-attn.patch; do
  git -C llama-linux-ref apply --check "$TURBO/patches/$PATCH" || exit 1
  git -C llama-linux-ref apply "$TURBO/patches/$PATCH" || exit 1
done
cmake -S llama-linux-ref -B llama-linux-ref/build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build llama-linux-ref/build --target llama-server -j
```

Start at `CTX=262144`. Set the lab settings explicitly to avoid inherited values and enable key authentication only on loopback. This invocation selects the author's default one-slot/FA-on/Q8_0/tree-32/DFlash max-15 profile, with explicit fresh-cache/no-context-shift controls for your independent retention test. Stock draft-off on the 5090 is a different lane.

```sh
MODELS="$MODELS" LLAMA_BIN="$PWD/llama-linux-ref/build/bin/llama-server" \
  CTX=262144 PORT=18164 TREE=1 DMAX=15 LLAMA_ARG_BATCH=1536 GLIMMER_ATTN_W8=0 \
  "$TURBO/run.sh" --api-key-file "$KEY_FILE" --no-cache-prompt --no-context-shift
```

Verify logs show a single 3090, correct target+draft, effective context, no model offload, and free VRAM through load and peak prefill. Use the same three-position synthetic fixture/oracle method linked in the main README, grading the visible reply independently and recording actual prompt tokens. The main `lab.py` 5090 gate is intentionally not a certificate for this reference. Log the 3090 results separately. Only try `CTX=524288` after a valid cold 262K test at ≥250,000 actual tokens passes with no paging/OOM/offload and at least 1 GiB observed free VRAM, and after rechecking at 512K startup; stop rather than substituting spill, narrower KV or context shift. Report whether ≥500,000 actual input tokens were processed, not merely whether the 512K cap was accepted. Stop only your lab process to return its VRAM.

## What upstream measured on Linux

The maintainer's RTX 3090 CachyOS run (365 W limit plus memory tune, not advice to copy it) used a **262,144 cap**, official target+draft, Q8_0, and mixed fixed prompts: 192 aggregate generated tok/s and 17,882 MiB server VRAM for Turbo. Their **524,288 cache reservation** run used a small LoRA and private coding turns with **7K–37K** actual contexts, and reported 235 aggregate generated tok/s and 20,178 MiB server VRAM. Those aren't measurements at 262K/512K actual occupancy, don't reproduce the Windows 505K figures and weren't rerun on this source pin by us. Evidence: [maintainer benchmarks and setup](https://github.com/NevermindNilas/glimmer-turbo). The current guide is verified at source/patch-application level only.
