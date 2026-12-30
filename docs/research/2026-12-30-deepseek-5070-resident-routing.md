# A 552B model at 149 tok/s on a 12 GB card: routing toward what is resident

2026-12-30. Research note. Not a Basalt result and not reproduced here; it is one person's engine and one thread's
checks. What matters for this fork is the idea, not the build.

Source: [r/LocalLLM, "I got DeepSeek V4.1 Flash (552B) to 149 tok/s on one RTX 5070 with 12GB"](https://www.reddit.com/r/LocalLLM/comments/1yvvu2y/i_got_deepseek_v41_flash_552b_to_149_toks_on_one/),
u/OwnAd193, flair Project, 1,142 upvotes at 0.95 ratio, 2026-12-30.

## What the author says he did

- **Box:** RTX 5070 12 GB, i7-12700K, 64 GB DDR5-5200, NVMe.
- **Weights:** ISTA-DASLab GSQ-RCO quants of the 1214 checkpoint, about 1.55 bit on average. The 3,000 most sensitive
  experts are IQ1_M (~1.75 bit), the other 12,360 are IQ1_S (~1.5 bit); shared parts IQ2_XXS, the Engram table IQ4_NL.
  Files are 116 GB and 100 GB, nothing cut out.
- **Residency:** about 5.8 GB of hot experts in VRAM (roughly 850 of 15,360), another ~41 GB in RAM, the rest streams
  from the SSD while it writes.
- **Engine:** his own CUDA engine for this one model, no repository. It drafts ahead and verifies up to four tokens in a
  pass, keeping about 3.3.
- **Speed:** 149 tok/s on short coding prompts. At 80-95k tokens of context, 55-115 tok/s. First token about 1.3 s.

## What he gives up, in his own words

> "It also swaps or skips about 40% of the experts the model picks (around 31% of their weight), so this is NOT
> lossless. It's a heavily approximated DeepSeek."

He reports 57 of 60 on his own coding tasks, which he calls not an official benchmark, and says short coding prompts
are the best case. There is no repository, so nothing here can be checked or rerun, and the engine is built around his
one PC.

## The idea worth keeping

The GPU never waits on the SSD or the PCIe link, because it is asked for less than the router originally chose. Two
parts, and only the first costs quality:

1. **Route toward what is already resident.** An expert the card or RAM holds costs a bus copy or CPU time; an expert on
   the SSD costs a read. Biasing the choice toward the cheap ones, and skipping the picks that carry little weight,
   keeps the pipeline moving. That is the same trade as this fork's `--route-prior` and `--route-tail-skip`, and the
   same one SSDamn and ssdamn-fast tune, so the 40% figure is a dial, not a free lunch.
2. **Prefetch with the drafter.** The draft tokens say which experts the next pass will want, so those reads start
   before the pass needs them. This part is lossless: it only changes when a read happens.

## The independent check in the thread

A commenter ran one Three.js "observatory" simulation prompt, once each, and reported the results below. They come from
the thread's comments as captured in our extract on 2026-12-30, not re-fetched at comment level, so treat them as
reported rather than verified.

| Setup | Result |
|---|---|
| This engine, 5070 12 GB | Astronomy right, but the telescope floats 1.1 m above its mount and pokes through the closed roof |
| Qwen4-35B-A3B NVFP4 on Basalt, one 7900 XTX | 14 minutes, one minor bug |
| Full DeepSeek V4.1 Flash, same rig | Same time, seven times the tokens |
| DeepSeek V4.1 Flash via Maya at 2.7 bpw, 2x 7900 XTX + MI50 | 161 tok/s, 13 minutes |

The 40% figure drew pushback: residency is about 5% of experts in VRAM, not 40%, and biasing the router by what is
already in RAM is worse for quality than simply using a straight IQ1 quant of the same size. The author's answer is
that the skipping is what keeps the GPU from stalling, which is the arithmetic above rather than a quality claim.

## For this box

The 5090 + 5060 Ti rig has 128 GB of RAM, so DeepSeek UD-IQ1_M at 122 GB loads nearly whole: the SSD stall this
engine is built around is a small part of its token time here, and paying 31% of the expert weight for it would be a
bad trade. The part that does transfer is the prefetch: a draft's expert picks are known before the pass, and reading
them early is free in quality. That is the piece worth measuring on this box, not the routing bias.
