# AtomicChat 1214: Basalt vs Magnitude, plain decode

Dec 16, 2026. **Status: source headers and converter layout checked. No full pack, GPU inference, output-parity result, or speed result.** This is a test branch, not an upgrade to an installed Basalt pin.

## Pins and scope

- Weights: [AtomicChat full 1214 GSQ-RCO, `IQ2_XXS/` at b2a70d8](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/tree/b2a70d8f89091a067b597504f0c937904c83813a/IQ2_XXS). `weights.json` pins all seven byte sizes and LFS SHA-256 values. Total: 248,991,542,784 bytes. First shard is metadata only; shard 3 holds the IQ4_NL Engram. Source headers list 384 routed experts (top 6) and 120 gate/up/down tensors across 40 layers, all with a 384-expert axis; those payload types are mixed IQ1_M, IQ2_XXS and IQ2_XS. `IQ2_XXS` is the release label, not a promise of a single tensor type.
- Exclude the separate Q3_K Engram release, 192-expert pruned variant, uncensored variant, DSpark, MTP and vision. Do not use another engine's built-in preset to substitute a different download.
- Basalt engine and converter: [007731b70f02ef0e036abf8fd9b6dc5301442f4c](https://github.com/jesdga95/basalt/commit/007731b70f02ef0e036abf8fd9b6dc5301442f4c), parent of this documentation-only test branch. Magnitude: [56b0ae285b10c710cef72d773b55c0ee74932c3e](https://github.com/magnitudedev/magnitude/commit/56b0ae285b10c710cef72d773b55c0ee74932c3e). Record actual build identities, CUDA and driver versions; avoid substituting a moving binary for either pin.

## What was tested

Read all seven real GGUF headers using the pinned revision. Verified the complete first shard's SHA-256 against LFS; read only the first 1 MiB of each of the six remaining shards, validating HTTP range totals. Basalt's `--dry-run --no-vision` accepted the real headers with lengths simulated by sparse files, planned 12 sections including the 110,595,290,400-byte Engram, and projected a 249,611,795,339-byte pack (232.469 GiB). No draft or vision sections, no output file. This was a header/layout check only. Never build or load a pack from sparse placeholders. At the same Basalt pin, `python -m unittest test_convert_deepseek41 -q` from `tools/convert` passed 46 synthetic fixture tests, including byte checks, mixed expert types and IQ4_NL Engram. No local GPU; available disk was about 19 GiB.

## Stage 1: verify exact weights and conversion

Keep more than 500 GB free across the input and output volumes, allowing extra space for staging and cache copies. With Hugging Face CLI already installed, in a clean test environment:

```sh
hf download AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF \
  --revision b2a70d8f89091a067b597504f0c937904c83813a \
  --include 'IQ2_XXS/*.gguf' --local-dir /models/atomicchat1214
python3 experiments/atomicchat-1214-parity/verify_weights.py /models/atomicchat1214
FIRST=/models/atomicchat1214/IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00007.gguf
PACK=/packs/atomicchat-1214-iq2xxs-text.basalt
python3 tools/convert/convert.py --gguf "$FIRST" --out "$PACK" --no-vision
python3 tools/convert/convert.py --verify "$PACK" --gguf "$FIRST"
```

Stop if any check fails. The Basalt route is designed to keep stored tensor types/codes, change layout and duplicate the dense pool where needed, and copy the Engram section as stored. The last command is the actual byte-preservation gate: checks section hashes, compares source tensor bytes against their mapped storage, and checks relevant metadata. Record the tool output and pack SHA-256. Do not use requant, replacement metadata, pruning or borrowed sections. Matching tensor bytes would not prove identical activations, sampling or output; both engines can make different kernel and routing choices.

## Stage 2: compatibility and output parity

- Use the same physical 5090 alone for the first A/B, with the same RAM and SSD, one request at a time. Do not mix in the 5060 Ti or compare with 96 GB-card community speeds. Record expert placement, actual RAM/VRAM and SSD backing. Don't assume a one-card fit or equal resident sets.
- Basalt: `basalt serve "$PACK" --gpu 0 --spec 0 --vision off --no-prompt-skip --kv fp16`. Confirm startup sees the expected model, no drafter or vision, and no lossy routing flags. Magnitude: use an isolated test instance, register the same verified `IQ2_XXS` shard folder with `magnitude models folders add /models/atomicchat1214/IQ2_XXS`, identify that exact local model with `magnitude models list --all`, then `magnitude models drafter <local-model-id> none`, `magnitude models show <local-model-id>`, and `magnitude models load <local-model-id>`. Check logs for the actual weights and drafter off. If Magnitude rejects the file or can't confirm placement/settings, record precisely where. Do not silently switch weights. Keep the baseline's KV settings documented on both sides; if Magnitude cannot match FP16, call out the mismatch and make no arithmetic-isolation claim.
- Submit a fixed text-only corpus for short code, prose and JSON, one short prompt from each. Confirm identical rendered prompt tokens, BOS/EOS, stop rules and thinking mode; request greedy (`temperature=0`) and cap at 128 generated tokens. Use stored prompt bytes/token IDs and an identical fixed continuation to compare teacher-forced token positions (where both engines expose scores). Report first differing generated token and greedy agreement separately from teacher-forced top-1/logit differences (KLD only if both provide full distributions). If tokens/logits cannot be exposed, report only matched visible-output and task checks, not token or distribution parity.
- For performance, separate model load from cold request TTFT, prefill and steady-state decode, with a 4K input first. Re-run at a 64K input only after the baseline passes on both. Fix request parameters, compare actual prompt/output token counts, alternate engine order, record at least three runs per workload per arm and report median/range. Split cold and warm cache results and note any backing/quant differences. A throughput result with mismatched tokenization or major output-length changes is not a clean engine race.

### Starter smoke prompts

Use these prompts as literal UTF-8 user content with no additional system prompt. For 4K and 64K timing, save and hash separate fixed input fixtures and check the actual token counts on both engines before comparing.

| Case | Exact user content | Task check |
|---|---|---|
| Code | `Write a Python function middle(xs) that returns the element at index len(xs)//2, or None for an empty list. Output only the function.` | Static review only; do not execute generated code. |
| Prose | `A shop opened Tuesday, sold five notebooks on Wednesday, and closed Thursday. Summarize this in one sentence.` | Three events and their dates retained. |
| JSON | `Return only a JSON object with keys city and count. The city is Singapore and the count is 7.` | Parse JSON and compare the keys, values and types. |

## Sources and limits

- [Basalt DeepSeek docs](https://github.com/jesdga95/basalt/blob/007731b70f02ef0e036abf8fd9b6dc5301442f4c/docs/models/deepseek41.md) and [Magnitude CLI reference](https://docs.magnitude.dev/reference) cover the relevant model paths and controls. Magnitude split-file discovery and custom drafter controls are present at the pin; the pinned source also has IQ1_M repack and dispatch test coverage. Neither establishes loadability for this exact mixed DeepSeek checkpoint on a 5090.
- [Community report](https://lcz.me/topic/3910) reports a full IQ4_NL Engram conversion on Basalt 0.7.3, with a separate drafter path involving metadata changes. Neither its speed nor its quality claims transfer to this data set and configuration. [Basalt issue #2668](https://github.com/jesdga95/basalt/issues/2668) also reports a **different pruned** AtomicChat variant and a rejected BF16 DSpark file. Neither is this plain-decode A/B.
