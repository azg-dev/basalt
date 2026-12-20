# Glimmer 1.5 on a single RTX 5090: Basalt vs llama.cpp

**262,144 context cap first; 524,288 only after both arms pass.** This is a reproducibility and comparison kit, not a hardware result or a deployment. It leaves the live QFN/Nano A/B and the earlier k3s swap kit alone. Run sequentially on the same dedicated 5090, after the active A/B is done. No Kubernetes service or changes are required. The kit never starts, stops or installs an engine for you.

## Exact 3090 reference, not the second 5090 arm

[Windows Glimmer Turbo v0.3.0 release](https://github.com/ApatheticMioz/glimmer-turbo-win/releases/tag/v0.3.0), release commit `e2b2cc4c86cdd7133c02599a3aae61c997100b14`: llama.cpp `e922afc6eaafefa3aafe1ef5a806643171b46841`, glimmer-turbo `3e5dfe88`, plus the Windows `glimmer-w8-attn` and `glimmer-v030-longctx` patches. [Pinned launcher](https://github.com/ApatheticMioz/glimmer-turbo-win/blob/v0.3.0/scripts/start.ps1) and [author's results and hashes](https://github.com/ApatheticMioz/glimmer-turbo-win/blob/main/RESULTS.md) govern exact reproduction. Pin the official Meta INT4 Q4_K target, INT4 DFlash 2 draft and INT4 mmproj, all from GGUF revision `916bf4e6737f6e99751310a7d4c569f21da516aa`; hashes are in `pins.json`.

- Native Windows 11, MSVC 19.44, CUDA 13.1, `sm_86`, one RTX 3090 24 GB at the author's 262.5 W undervolt/fan/memory profile (+250 MHz memory). Do not apply that tuning to another machine. Default 512K: `-c 524288`, Q8_0 K/V both globally and in SWA, FA on, one slot, target/draft GPU layers 999, CPU vision mmproj, Windows repo's Glimmer compat Jinja and pinned date 2026-12-20. Keep the unmodified tagged launcher for exact Windows reproduction.
- `GLIMMER_Q8_ATTN=1`, `GLIMMER_MASK_FREE=1`, adaptive `SPEC_TREE_N=32`, `SPEC_TREE_GROW=0.01,0.5,0.8`, `LLAMA_ARG_BATCH=1536`, DFlash draft max 15. Author's named head-to-head: seed 2026, temp 1, top-p .95, top-k 64, min-p 0, 256-token output cap, **505,540 actual input tokens; 686.45 prefill/223.50 decode tok/s**, 54.40 ms/step, 74.3% acceptance. Different ~506K prompt with hybrid KV got 71.74 tok/s decode. These are source results; no new reproduction or general speed claim. Same-3090 Basalt is not an arm: stock v0.10.0 needs Blackwell as primary; [Amperite](https://raw.githubusercontent.com/Artiik373/amperite/main/README.md) is a separate development fork without a matched 512K reference.
- Do **not** copy the Windows binaries/patched source stack intact onto the 5090. The release warns about missing Blackwell producer waits, added upstream in [glimmer-turbo b4a44bee](https://github.com/NevermindNilas/glimmer-turbo/commit/b4a44bee). The matched arm below is not a port of those Windows patches.

## Same-5090 arms and deviations

| | Basalt arm | llama.cpp arm |
| --- | --- | --- |
| Engine | v0.10.0 `a4cfc94f798402d9895a55a68fdd3fafcc6ec429` | [b13522](https://github.com/ggml-org/llama.cpp/releases/tag/b13522) `66ec941668edabe27c88a0dfcd1c2a4825d6ceea`, native CUDA `sm_120` |
| Weights | Stock Muse Glimmer 1.5 NVFP4 `.basalt`, embedded Meta DFlash 2 | Same Meta Q4_K and DFlash 2 GGUF assets as Windows reference |
| KV | Basalt `int8` | Q8_0 K/V (`-ctk q8_0 -ctv q8_0`); stock sliding window, no Windows-only per-SWA flags or patched mask/Q8 block controls |
| Lanes | `spec: 0`, then `spec: 16` | `spec-type none`, then `draft-dflash2` with up to 15 proposed tokens; stock scheduler, not the Windows 32-node tree |

The pinned b13522 build is separately grounded by [public RTX 5090/Linux Glimmer Q4_K/Q8_0/DFlash2 runs](https://bench.vok.sh/) at a **32K cap**. Its source flags were inspected at the pinned commit. This does not verify b13522 fit, correctness or speed at 262K/512K. Both local arms use the same OS/driver/power setting, one slot, native templates (which may render slightly differently), text only, temperature 0, request seed 2026, thinking requested off, no vision and no tools. Unlike the Windows reference this uses no compat template, mmproj, fixed 2026-12-20 date, legacy W8 patch, or custom long-context/INT8 query kernel toggles. Basalt NVFP4/INT8 and llama.cpp Q4_K/Q8_0 are not interchangeable: this compares stacks, not engine-only throughput. Treat CPU/host offload or changed KV as a separately named trial, never as passing this one.

## Preflight and launch, one arm at a time

Use a fresh scratch directory; keep logs, key and oracle private. Start only after confirming the same 5090 is idle, with `CUDA_VISIBLE_DEVICES` set to its verified GPU UUID in both shells. Save actual OS/driver/toolkit, power/clocks, command lines, target/assistant IDs, `nvidia-smi` baselines, effective context, slot count, allocation and placement from logs. Don't retune the rig. Download only the pinned assets after reviewing licenses, sizes and ample disk. Check SHA-256 against `pins.json`. A separate local test key must already exist in `KEY_FILE`; no credential values go into flags, logs or Git. Use a fresh shell without unrelated Basalt or `LLAMA_ARG_*` overrides. No server should be running on ports 18162/18163 already. Avoid tests that dump prompt or private paths to public logs.

From this directory, use `LAB="$PWD/lab.py"` and absolute `BPACK`, `LLPACK`, `LDRAFT`, `KEY_FILE` variables. `BASALT` and `LLAMA` are the respective pinned local executables. Build b13522 with CUDA (from its checked-out exact commit, `cmake -S . -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120` and `cmake --build build --config Release --target llama-server -j`) or use a locally verified Blackwell build for that exact pin. Check `--version`, `--help`, logs and the one visible device. Basalt's tagged archive/source provenance matters too. The examples below use Linux shell syntax for both 5090 arms.

```sh
# Basalt draft-off, with Bash and a new scratch dir.
python3 "$LAB" basalt-config --profile 262k --lane plain --pack "$BPACK" --out basalt-262-plain.json
"$BASALT" config check basalt-262-plain.json
# Direct-engine dry-run on ONLY the idle lab card, inspect output before serving:
"$BASALT" --model "$BPACK" --serve --kv int8 --max-context 262144 --gpu 0 --spec 0 --gpu-plan
"$BASALT" serve --config basalt-262-plain.json --api-key-file "$KEY_FILE"
```

```sh
# llama.cpp draft-off. Only after stopping the isolated Basalt process and confirming VRAM released.
CTX=262144
"$LLAMA" -m "$LLPACK" -ngl 999 -fa on -c "$CTX" -np 1 -ctk q8_0 -ctv q8_0 \
  -b 1536 -ub 512 --no-context-shift --no-cache-prompt --spec-type none --jinja \
  --host 127.0.0.1 --port 18163 --alias glimmer-llama5090-lab --api-key-file "$KEY_FILE"
```

Omit mmproj and confirm no CPU **model** offload. At draft-on, generate a new Basalt `--lane draft` config. In llama.cpp replace `--spec-type none` with `--spec-type draft-dflash2 --model-draft "$LDRAFT" -ngld 999 --spec-draft-n-max 15`. Treat draft-on as a separate matched lane; same profile/settings otherwise. Do not override fit, paging or context warnings. Stop only the active lab process and confirm VRAM released between arms. Never run them together.

## Independent retrieval and fit gates

Generate the same byte-for-byte synthetic prompt for both arms with `python3 "$LAB" fixture --seed 3141 --rows 18000 --prompt prompt-262.txt --oracle oracle-262.json`. This row count is only a starting point. Keep the oracle away from the request and use a new file pair after any adjustment. The probe tokenizes the raw text first and refuses to generate if it is outside its input band (250,000 to 261,632 for 262K, 500,000 to 523,776 for 512K). Adjust rows using the reported tokenizer count. Final gates use **observed rendered prompt counts**, not the raw-text estimate or context setting. Warm-up at short context as a distinct fixture; record cold-load separately from cold-prefix TTFT. For a different seed, regenerate the shared fixture and grade separately.

```sh
# Use only the matching open lab endpoint; run arms in sequence.
python3 "$LAB" probe --profile 262k --lane plain --arm basalt --port 18162 \
  --prompt prompt-262.txt --key-file "$KEY_FILE" --out b262.json
python3 "$LAB" probe --profile 262k --lane plain --arm llama5090 --port 18163 \
  --prompt prompt-262.txt --key-file "$KEY_FILE" --out l262.json
```

For each receipt copy `fit-review.example.json`, fill it **after** independent log and telemetry review, and bind it with `python3 "$LAB" review-id b262.json` or its llama equivalent. Set a field true only if evidence shows it. During load/prefill/decode capture dedicated 5090 VRAM, free guest RAM, cgroup limit/events if applicable and host swap/page activity; inspect target and draft tensor placement, graph errors, context and `no shift`, no other GPU processes and one slot. `evidence_ref` is your private log/telemetry ID. `min_free_vram_mib` is the minimum observed free VRAM, not idle; use at least one-second sampling and cross-check any allocator peak in engine logs. This is an operator attestation, not an automated telemetry collector. Keep peak host RAM, VRAM and configured cap separate. The gate requires ≥1 GiB sampled free VRAM, no offload/OOM/paging, and matching GPU UUID/OS/driver/power profile, not proof of 512K headroom.

```sh
python3 "$LAB" gate --profile 262k --lane plain --basalt b262.json --llama l262.json \
  --oracle oracle-262.json --basalt-review b262-review.json --llama-review l262-review.json
```

Gate independently checks exact visible JSON (all three early/middle/late facts), a successful untruncated finish, same prompt fingerprint, zero cached prefix, actual occupancy and matched counts within 64 tokens, arm pins and paired fit receipts. Wrong/missing tokens or a fact only in thinking do not pass. For repeatability run several seeds and alternate the first engine. Compare medians of like rows; failures get reported separately, not silently dropped.

**Only after both 262K arms pass that same lane:** recheck current card/host headroom, repeat Basalt `--gpu-plan` at 524288, and separately verify llama.cpp startup's 512K allocation, effective KV and no spill before any long prompt. The Basalt 13-global-layer INT8 cells alone add about **1.73 GiB** from 262K to 512K (13 × 2 × 272 B × 262,144); scratch, drafter, fragmentation and llama.cpp allocation can change separately. Neither estimate nor an idle start proves fit. Use new 512K filenames, a new shared fixture adjusted to ≥500,000 actual input tokens, change the Basalt config to `--profile 512k`, and set llama `CTX=524288`. For each `probe --profile 512k` add `--prior-262 b262.json l262.json oracle-262.json b262-review.json l262-review.json` from the matching lane, and run `gate --profile 512k` on the new pair/reviews. If startup can't confirm headroom or timings indicate paging, stop, keep the 262K result and record the 512K failure. The script gates inference at 512K, not the operator's server launch.

## Read the measurements

Keep measured input/output tokens, generated and first visible TTFT, total client time, optional server timing fields, actual draft acceptance and ms/step from engine logs, loaded/peak VRAM and RAM, and fit/accuracy separate. The 3-fact test is retention evidence, not a coding benchmark; measure coding TTCR with the same benign tasks and independent tests separately. Include retries/timeouts and count passes first. Don't treat community [~520K and near-1M Basalt figures](https://github.com/jesdga95/basalt/pull/3555) as your own. No hardware/guest tests, executable build, measured result, or assurance of 512K in this branch.

Offline: `PYTHONPATH=. python3 -m unittest discover -s experiments/glimmer-basalt-llamacpp-long-context -v` from the repo root (Python 3.11+). Includes tagged Basalt parser coverage and synthetic negative cases. This does not independently measure your rig or claim full API interoperability.
