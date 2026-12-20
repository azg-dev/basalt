# Historical Windows RTX 3090 reference

This is the archived configuration that prompted the comparison. For both current Linux routes start at the [experiment README](README.md). Do not copy the Windows binaries or patch stack onto Linux or the 5090.

## Exact inputs

- [ApatheticMioz/glimmer-turbo-win v0.3.0](https://github.com/ApatheticMioz/glimmer-turbo-win/releases/tag/v0.3.0), commit `e2b2cc4c86cdd7133c02599a3aae61c997100b14`. Base llama.cpp `e922afc6eaafefa3aafe1ef5a806643171b46841`, glimmer-turbo `3e5dfe88`, Windows `glimmer-w8-attn.patch` then `glimmer-v030-longctx.patch`. Binary, patch and mmproj hashes are in [windows-pins.json](windows-pins.json).
- Official Meta GGUF revision `916bf4e6737f6e99751310a7d4c569f21da516aa`: `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (15,686,273,440 bytes), `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (1,883,980,192 bytes), and `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (1,664,293,760 bytes). The shared target/draft fingerprints are under `llama5090` in [pins.json](pins.json); the mmproj appears only in the Windows pins.
- Native Win11, MSVC 19.44, CUDA 13.1, driver 616.92, one RTX 3090 24 GB (`sm_86`), Ryzen 7 7700, 31.1 GiB usable RAM. Published 505K numbers use a 262.5 W custom voltage/fan profile with +250 MHz memory offset, not a general recommendation or a measurement at the stock 350 W profile.

## Exact launcher profile for 505K

The [tagged Windows launcher](https://github.com/ApatheticMioz/glimmer-turbo-win/blob/v0.3.0/scripts/start.ps1) is the release's reproduction path. The `512k` mode uses `-c 524288 -ctk q8_0 -ctv q8_0 -ctks q8_0 -ctvs q8_0 -fa on -np 1`, target and draft GPU layers 999, CPU mmproj, `draft-dflash` max 15, and the Windows repo's compat Jinja with `CurrentDate=2026-12-20` in the system prefix. Use the tagged script rather than a transcription of the Windows launch command. Env: `GLIMMER_Q8_ATTN=1`, `GLIMMER_MASK_FREE=1`, `SPEC_TREE_N=32`, `SPEC_TREE_GROW=0.01,0.5,0.8`, `LLAMA_ARG_BATCH=1536`. The cited request used seed 2026 and a 256-token output cap; the published default sampling is temp 1.0, top-p .95, top-k 64, min-p 0.0. The `1m` mode instead uses 1,048,576 cap, Q4_1 K/V global and Q8_0 K/V SWA, 16 draft nodes; `1m-q8k` uses Q8_0 global K and Q4_1 global V.

## Published outcomes, not rerun here

| Actual input | Profile | Prefill tok/s | Decode tok/s | Caveat |
| ---: | --- | ---: | ---: | --- |
| 505,540 | 512K Q8/Q8 | 686.45 | 223.50 | One 256-token trajectory, 54.40 ms/step and 74.3% draft acceptance; the paired older W8 baseline was 569.26/168.87 and 60.94 ms/step (62.7% acceptance). Approximate query path, not guaranteed bit identity generally. |
| 506,072 | Hybrid global Q4_1/SWA Q8_0 | 657.22 | 71.74 | Different prompt and cache; needle in reasoning, no visible answer within the cap. |
| 856,289 | 1M cap, global Q4_1/SWA Q8_0 | 468.5 | 58.0 | Needle in reasoning, final answer truncated. Not a full-1M recall pass. |

[Author's measured results and artifact notes](https://github.com/ApatheticMioz/glimmer-turbo-win/blob/main/RESULTS.md). The Windows release warns its patch predates the Blackwell producer-read waits in [upstream b4a44bee](https://github.com/NevermindNilas/glimmer-turbo/commit/b4a44bee), which are compiled out on its 3090 target. Its timings do not carry over to [the separate Linux 3090 path](linux3090.md) or the [Linux 5090 comparison](README.md).
