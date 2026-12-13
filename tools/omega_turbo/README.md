# Omega Factory Turbo v4.0: Basalt conversion gate

No full weights or model outputs have been downloaded. Production UD-IQ1_M remains unchanged.

- [Omega Factory v4.0](https://huggingface.co/Omega-Factory/DeepSeek-V4.1-Flash-1017-Turbo-GGUF), resolved revision `010e24d210312294e598c093677b962faacec9eb`, MIT metadata. Each checksum list contains the seven expected Hub LFS digests for one mode. Partial header reads do not verify whole-file digests.
- Direct header inspection on both seven-shard sets: `deepseek41`, 40 layers, 288 routed experts, top-6, 1043 tensors. Each set contains 216,583,372,800 bytes in 120 MXFP4 routed tensors. Q2_K mostly changes other parts, not the expert bank. `per_layer_token_embd.weight` is IQ4_NL (110,595,290,400 bytes) in Q2_K and Q5_K (135,172,021,600 bytes) in Q4_K_M.
- Metadata-only checks using real converter validation routines: both sets passed shard, expert and native dense planning. Q2_K passed Engram on the older `deepseek41-pruned-experts` head `77681c37ad3e87faf4813edcb9773351d59f074e`; Q4_K_M failed there (IQ4_NL-only). Both passed Engram planning on the upstream [Basalt v0.7.3](https://github.com/jesdga95/basalt/releases/tag/v0.7.3) code (`fc721dec25adfb0ea7fb1dcbc2bd05c6508599af`). Passing metadata does not prove conversion, engine loads or template/logit parity.

## Before pulling files

Use a separate scratch path on Linux NVMe and a reviewed binary/checkout, not the directory or service that owns the live pack. Check actual mount space and allocation policies; allow about 800 GiB free after the live pack as a conservative staging target for one variant and output/scratch. Q2_K input alone is 309.52 GiB, Q4_K_M is 332.95 GiB, and this is a two-copy conversion with possible extra dense data. Do not pull both. Calculate expected elapsed transfer from an agreed measured link and check data caps. At 100 Mbit/s, 332.35 GB alone is about 7.4 hours in ideal conditions, before retries/verification. Stop if there is no confirmed scratch capacity or the run would disrupt a live service.

Use one variant, preferably Q2_K, and exact source revision above. Compare local complete files with its SHA-256 list before opening them. Begin with an isolated docs/experiment checkout from 0.7.3, not a replacement of fork main. Do not attach a reused DSpark section yet. Bash, CUDA and dependencies must already be available or handled separately.

## Conversion and parity on that host only

1. Run the pinned Basalt converter on the candidate first shard with no vision/drafter for a new filename, never overwrite a working pack: `python3 tools/convert/convert.py --gguf /scratch/omega/DeepSeek-V4.1-Flash-1017-Turbo-Q2_K-00001-of-00007.gguf --no-vision --out /scratch/Omega-Q2_K-undrafted.basalt`. Save the tool output, checksum after success, and report first converter exception if any. Preserve the source shards for comparison.
2. Compare a short fixed text prompt on one slot and at a 2K–4K configured context, using identical token IDs including BOS/template delimiters and the full original GGUF on the reference backend. The publisher says llama-server commit `e578dffa8a57`, which resolves to upstream `e578dffa8a5733f600bb1e3044a31c815e63f768`. No raw-logit exporter for that build has been validated here. Disable speculation in both (`--spec 0` in Basalt). Use Basalt `--diag-logits` with its token-file option and a reference path that exposes raw vocabulary logits for the same prompt. Compare finite flags, selected top-1, top-k and normalized KLD; record max differences. Text agreement alone is a smoke, not logits parity. If the reference only exposes sampled/top-k probabilities, report that limit rather than claiming parity. Start with one short prompt, then vary templates/prompt lengths only after the gate passes.
3. Separately test a pinned DSpark artifact only after verifying the pruned pack geometry/tokenizer and loading without it; do not assume stock or a different quant's bundled drafter works. Record verify-window acceptance and actual kept tokens/window, expert placement and SSD read count normalized per generated token (`TIER final` in Basalt logs), prefill and decode time separately. Use the same prompts, depth and slot occupancy and mark warm/cold file-cache state. Ordinary latency is not captured by a single top-1 match.

Status: conversion and GPU tests await an authorized target with space and GPU access. Do not promote a metadata pass to runnable status.

## Branch helpers

From the repo root, after a deliberate download onto a suitable scratch volume:

```sh
python3 tools/omega_turbo/run.py --source /scratch/omega --out /scratch/Omega-Q2_K-undrafted.basalt
# Repeat with --convert only once you intend to write the separate candidate.
```

The default only checks local scratch output space, exact total input bytes and all seven SHA-256 digests. It never fetches weights, does not touch services, and will not overwrite a candidate. `--convert` calls the pinned converter. This is an experimental runner, not proof this model can load.

For the Basalt half of the first-logit check, use a fresh output filename and the exact same token IDs as the reference:

```sh
bin/basalt generate --model /scratch/Omega-Q2_K-undrafted.basalt \
  --tokens-file prompt.ids --max-context 4096 --max-new 1 --greedy --spec 0 \
  --diag-logits /scratch/basalt-first.f32
python3 tools/omega_turbo/logits.py /scratch/reference-first.f32 /scratch/basalt-first.f32 \
  --vocab-size VOCAB_SIZE
```

Replace `VOCAB_SIZE` with the verified vocabulary size from the two backends. The comparison helper reads the first raw little-endian float32 row from each file. It is not a llama.cpp export adapter; acquire the raw first row from a separately verified model-compatible reference build. Do not compare different prompt token IDs or a top-k-only response. Run the offline helper tests with `python3 -m unittest tools.omega_turbo.test_tools`.
