# Qwen4-35B-A3B Unbound v1.4 on Basalt

This is an opt-in community weight variant of [Qwen4-35B-A3B](qwen4-35b-a3b.md), not a new runtime architecture. The publisher smoke-tested both packs on one RTX PRO 6000 Blackwell Server Edition, Basalt 0.7.3 and Linux, with text only at an 8,192-token setting. This fork has not run either pack on a 5090. No vision, draft-speed, long-context or multi-GPU result is claimed. The older fork `main` at `e9db1ae` is a 0.4.0 snapshot; use the 0.7.3 baseline (`fc721dec25adfb0ea7fb1dcbc2bd05c6508599af`) for this test, not an older binary from the same fork.

## Artifacts

Candidate: [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai), [Basalt pack card](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-Basalt). `v1.4` resolves to `379b092470d8424b25ec62049c96654acb3dac1f`. The pack sizes are on disk, not VRAM requirements. PLE can be read from SSD or RAM in this architecture; record actual memory placement rather than inferring it from the pack size.

| File | PLE | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| `Qwen4-35B-A3B-Unbound-NVFP4.basalt` | IQ4_NL | 34,384,265,959 | `5cbfb2aba314fc95888a42e55f51942cabee3f11578f1cbbf7d2b26c0bf7f6ec` |
| `Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt` | Q8_0 | 44,624,659,119 | `c0021c45376a18fb489c5338aa91b1812fb34bcee4944a1811723d6fe47f5b75` |

Both SHA-256 values agree between the [publisher manifest](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-Basalt/resolve/379b092470d8424b25ec62049c96654acb3dac1f/SHA256SUMS.txt) and Hub LFS metadata. Check the downloaded file against the pinned digest before launching. Neither Basalt pack is reusable from v1.3. No weights are included here. The model repo ships Apache-2.0 text and an accompanying [NOTICE](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-Basalt/resolve/v1.4/NOTICE). The publisher calls for retaining attribution and notices on redistribution and adds attribution terms for serving it to others; this is a local-use test, not a redistribution or hosting plan. The engine is MIT-licensed separately.

For the A/B baseline use the [maintainer's stock Qwen4 NVFP4/IQ4_NL Basalt pack](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt), revision `fde27ca96fb02865c677d689a453ae23e826ddfb`, file `Qwen4-35B-A3B-NVFP4.basalt`, SHA-256 `09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0`. This compares two distributed quantized packs, not a controlled BF16 fine-tune ablation; conversion and pack details may differ.

## Isolated first run

Save the JSON below beside the downloaded IQ4_NL pack as `unbound-smoke.json`. Select the intended physical 5090 explicitly in your runtime; `gpu: 0` refers to the first visible GPU. Use a free test port and stop other 5090 loads for the comparison. This config does not edit the production router, select a new default model, borrow a peer card or expose the server on the network.

```json
{
  "version": 2,
  "models": [
    {
      "model": "Qwen4-35B-A3B-Unbound-NVFP4.basalt",
      "alias": "unbound-v14-test",
      "gpu": 0,
      "kv": "int8",
      "max-context": 8192,
      "max-running": 1,
      "ple-io": "direct",
      "spec": 0
    }
  ],
  "server": {"host": "127.0.0.1", "port": 8090}
}
```

1. Start with `bin/basalt serve --config /path/to/unbound-smoke.json`. Wait for `/health` to report loaded; check `/v1/models` for `unbound-v14-test`. Log the runtime commit, pack hash, startup architecture and memory placement, reserved and peak VRAM/RAM and GPU power limit. Stop at startup failure or memory pressure; save the log rather than treating a failed load as a speed result.
2. Check text, a named read-only mock tool with fixed arguments, a correctly matched tool result and follow-up, and an ambiguous request that should ask one clarifying question. Validate decoded arguments and semantics, not only JSON syntax. Add a fixture with untrusted instructions embedded in data, and verify the harness does not execute calls from it. Keep real shell, network, sends, deletes and spending unavailable in this test.
3. Compare stock (A) and Unbound (B) in ABBA order using the same physical GPU, engine, settings and fixture order. For A use a copy of the JSON with only the pack filename and alias changed; don't run both servers at once. Fix sampling, output budget, reasoning effort and input length. Record startup time separately from request TTFT, elapsed time, decode tok/s and output/reasoning tokens (if surfaced). Score exact tool calls, clarification, fixture test passes and incomplete answers. Retain raw outputs and record any residency mismatch instead of using it for a kernel-speed claim.
4. Only after both packs load and pass the undrafted smoke, rerun separately with the same supported drafter/width on both. Label that result with the actual drafter and acceptance rate. Vision, longer contexts and Q8_0 are separate follow-ups. Leave defaults alone unless real runs justify a change.

**Test record:** No local model load, GPU measurements or benchmark results. The publisher's [BF16 report](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound/blob/v1.4/docs/BENCHMARKS.md) is reference evidence only. v1.4 improved over v1.3 on Tool-Eval-Bench (600 vs 569 of 654), but scored below stock (600 vs 618, paired interval includes zero), while leading stock on the publisher's BFCL subset (94 vs 88 of 100). Do not infer quantized throughput or tool quality from these mixed results.
