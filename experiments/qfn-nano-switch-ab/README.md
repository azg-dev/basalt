# Switch between pinned Qwen Flash-Next and Mistral 5 Nano

2026-12-19. Two separate Basalt setups and a localhost A/B kit. This branch adds instructions and a probe only. It does not modify Basalt's runtime, load two engines at once, migrate a cache, or implement the separate active-KV port.

| Arm | Basalt | Model | Role |
| --- | --- | --- | --- |
| A | Existing v0.6.2, upstream tag commit `9085245e027788e0a08a1d9465d73150b994c2d6` | Exact existing Qwen3.8-Flash-Next pack and settings. Record actual paths, digests and flags locally; don't substitute Qwen4 35B, Qwen3-Next or a different QFN quant. | Working control and rollback. If the installed binary is a fork, record its real revision and hash instead of assuming byte equivalence to the tag. |
| B | Isolated [v0.9.0](https://github.com/jesdga95/basalt/releases/tag/v0.9.0), upstream tag commit `e013a79b3a598630784c716f058a0db1185e9f2e` | Maintainer `Mistral-5-Nano-Preview-MXFP4.basalt` | Start on 5090 alone; separately test 5060 Ti peer. v0.6.2 cannot load this model. This is support for the Preview weights, not a stable model announcement. |

## Prepare without touching the working install

1. Record the exact current working service's start, graceful stop and restart method, basename and service name, PID/listener, boot-on-start setting, working directory, executable digest, model digest, config and launch flags. Copy files or config to a trial directory; leave the working path and the real config unchanged. Don't publish paths, secrets, conversation logs or prompts. Stay inside the guest that actually owns the passed-through cards. Check device UUIDs/indices and free VRAM with `nvidia-smi`, guest available memory, disk space, and absence of a second service or job on those devices. A 55.15 GiB pack is neither a VRAM requirement nor the whole host memory requirement.
2. Get the full archive for the guest from the [v0.9.0 release](https://github.com/jesdga95/basalt/releases/tag/v0.9.0) or build the pinned source. For Linux x64 the GitHub release asset `basalt-v0.9.0-linux-x64.tar.gz` has SHA-256 `7fc79fd3fd88f37cc8d3327cb806718020ac53d316eb7b52901302c729c4e37c`. Verify that digest before unpacking; keep its Python/server files beside its binary in the new directory. Other platforms have different assets and digests. Read [tagged platform prerequisites](https://github.com/jesdga95/basalt/blob/v0.9.0/docs/platforms.md): CUDA/cuBLAS and driver matter. The tag's docs warn that Linux 615 builds before 615.71.09 can cause endless generation loops. Record the installed version; don't change drivers mid-trial or attribute recurring loops to the model before checking the environment.
3. The [official pack](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt/tree/main) is `Mistral-5-Nano-Preview-MXFP4.basalt`, 59,214,119,810 bytes, HF revision `dfade8767dcf25d6c7114fe32c19e442d7b7beac`, LFS SHA-256 `a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200`. Keep it in the trial directory and verify its full byte count and digest. Example from the trial directory if using the HF CLI:

```sh
hf download jesdga/Mistral-5-Nano-Basalt Mistral-5-Nano-Preview-MXFP4.basalt \
  --revision dfade8767dcf25d6c7114fe32c19e442d7b7beac --local-dir ./models
printf '%s  %s\n' a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200 \
  ./models/Mistral-5-Nano-Preview-MXFP4.basalt | sha256sum -c -
```

After checking the license and hardware, stop **only the known QFN service**, after its work drains, using its recorded method. Verify its listener is gone and GPU processes have exited. If anything is still using the devices, stop and identify it, don't kill by device or process-name pattern. Use a different local listener for Nano rather than editing or pointing the main harness at it globally. Verify the two index placeholders against the guest; CUDA visibility masks can renumber them. Set `NANO_PACK` to the verified absolute pack path and run from the separate extracted v0.9.0 directory:

```sh
# Example only: GPU0 is the guest's verified 5090 index.
GPU0=0
./bin/basalt serve "$NANO_PACK" --host 127.0.0.1 --port 18090 \
  --gpu "$GPU0" --max-context 32768 --max-running 1 --kv int8 --spec 0
```

Check startup logs, `curl --fail --silent http://127.0.0.1:18090/health`, and `/v1/models`; wait until a short request completes from the intended model and port. Keep it text-only initially, no image flag. Record load-to-ready time separately if comparing starts. For a larger input plan, restart the trial with enough context for **actual input plus output** (e.g. 73728 for about 64K input and a small answer), then confirm no clipping. Don't resize the working production server for the sake of a comparison.

Once single GPU works, stop the trial and confirm GPU release again. In a separate peer run add the verified 5060 Ti index as `--gpu "$GPU0,$GPU1" --gpu-mode peer` in place of the single `--gpu` option. Nano's [tagged guide](https://github.com/jesdga95/basalt/blob/v0.9.0/docs/models/mistral5.md) says layer split is refused. After plain parity, repeat as a separate phase with `--spec 4` on Nano (MTP) and record whatever the QFN setup really uses. Preserve the original binary/config and never update the production service to point to the test engine.

**Rollback:** stop only the trial process via its foreground terminal or known supervisor. Verify its listener and both devices are released, then restart the original QFN service with the recorded working command. Check its original listener, exact model ID and one known short prompt. For a model switch, start a fresh harness session with notes, last error, verified facts and the diff if applicable; don't reuse live KV, tool history or a snapshot from the other model. No shared-URL switch or production deployment is required for the test.

## A/B lanes and what to measure

**A vs B here measures the setups you can use**, not model-only quality: the engine, pack, quantization, templates and potentially reasoning budget all change. A fairer second matrix runs both packs on an isolated v0.9.0 build **only after QFN loads and behaves there**, with matched hardware, actual input lengths, KV precision, concurrency and speculation off where possible. Different tokenizers and distinct released weight formats still make this a deployment comparison. Vary one dimension at a time: same model engine upgrade, same model solo/peer, and same model draft on/off are separate arms. Don't silently conflate them.

- Start with one client. Save model/pack SHA, binary SHA, startup version/log, device UUID/BDF, driver, power, VRAM/RSS/available RAM, model settings and actual server token counts, output cap and finish reason. Use the same text across arms with near-matched actual input token lengths; for speed at nominal 16K/64K use separately labeled calibration runs on each tokenizer, or report actual tokens rather than pretend a fixture line count is tokens. Add short (2–4K) to reflect real work. Do not publish absolute rates until the workload, cold/warm status, accepted reasoning/output tokens and overlap are known.
- Alternate A/B and B/A; use a new shared fixture ID per repeat and restart/reinitialize each arm identically without touching production data. Use at least three paired repeats per size for an early check; report median and range rather than claim stable p95 with that sample. Keep cold candidates only if cache counters show the long prefix was not reused. Any reused template stub is not a reused 64K prompt. Mark absent cache usage as unverified rather than zero.
- Separate process ready time, cold prompt TTFT (first reasoning/output chunk), first visible-answer TTFT and total wall time. Exact prompt replay is a cache check, **not a natural warm follow-up**. For the latter, run a separate two-turn retained history test and verify its cached-token count. Don't treat SSE chunk spacing as per-token latency.
- Use the same benign real workload on each arm: fresh multi-document research with source checks; a small repo edit scored by tests; one brownfield task where QFN has looped; and a local/synthetic RPA flow scored by correct tool calls and completion. Run worktrees separately, snapshot changes, use no real payments/accounts, and don't give the probe or an unreviewed agent live tools. Put in the same stop rule: after two repeated calls or failures with no new evidence, save the diff, last error and attempted work, then stop or hand off. Record task success, loop stops, tokens to solution, tool retries and wall time including tool waits. A working patch or correct result beats a fast partial answer.

## Optional localhost probe

Run the same fixture ID, row count, output cap and effort selection for both arms sequentially (the model ID and port will differ). Only the loopback API is used. If a server requires an API key, use an isolated unauthenticated loopback-only trial rather than forwarding the key or changing production. The script stores timing, usage and an answer digest, not raw prompts or reasoning. A long output that hits the cap is not an exact success even if the key appears.

```sh
python3 probe.py --arm a --port "$QFN_TRIAL_PORT" --model "$QFN_MODEL_ID" \
  --setup-label qfn-062-solo --pair cold001 --rows 1000 --out a-cold001.json
# Stop the identified A trial; start and check B, never concurrently on the same GPU.
python3 probe.py --arm b --port 18090 --model "$NANO_MODEL_ID" \
  --setup-label nano-090-solo --pair cold001 --rows 1000 --out b-cold001.json
python3 -m unittest -v test_probe
```

Start tiny before sizing up; `--rows` counts fixture lines and never promises a token length. Apply an explicit `--effort` only when verified for both setups; defaults are allowed for the deployment lane and must be recorded separately in the run manifest. The script verifies `/v1/models`, not the server binary metadata. Write down the startup evidence before interpreting results. Use the probe as a correctness, cold/warm usage and basic latency check, not a substitute for the end-to-end workload tests or vendor fixtures.

**Verified here:** five CPU tests, including a local HTTP mock with SSE timing, end marker, exact model, first cold/replayed cache counters and no tool execution. No pack or binary installed or downloaded, no real Basalt service, GPU run, port change or stop/restart on the user machine.
