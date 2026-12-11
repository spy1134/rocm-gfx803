# DFT2 result: the Gemma 4 drafter's VRAM, and whether it pays through Ollama

## Result

Measured 2026-12-10 on the `perf-drafter` branch. Image `rocm-gfx803-ollama:dft2` = 2d2249e04f16 (a test image, since
deleted): the M2 image plus llama.cpp patch 167 and a reworked `draft-fit-pad.patch`. The measurements ran on an
earlier build of the same sources (9c295e647d7d; its llama.cpp libraries are byte-identical to this image's).

**Shipped:** patch 167 and the new pad are in `rocm-gfx803-ollama:latest` (bbd643ebf304, from main 922c8bf), together
with Gemma 4's decode fusions 163-166 ([gfuse.md](gfuse.md)). The drafter still ships off (`draft_num_predict 0`): on
that image it loses after a prompt (Current result below).

- The drafter (the Q8_0 Gemma 4 assistant of the 26B A4B) used 939 MiB of VRAM at 64k context and 668 MiB at 32k; the
  fit pad reserved 1,098 and 986 MiB for it. It now uses 434 and 433 MiB, and the pad is 457 MiB.
- Two causes, both fixed at the source:
  1. llama.cpp gives a draft context the target's physical batch (1024 tokens at 64k, 512 at 32k) and reserves its
     compute buffer for it, although a Gemma 4 assistant decodes one token per sequence per step. Ollama now passes
     `--spec-draft-n-ubatch 1`.
  2. At one token the compute buffer still held 256 MiB at 64k (128 MiB at 32k): fp16 copies of the whole K/V of the
     target's head-512 layer, reserved for the tile kernel. Patch 102's decode kernel serves that node at run time
     and reads the q8_0 cache as stored. Patch 167 makes the size query ask the same question as the launcher.
- Correctness: test-backend-ops FLASH_ATTN_EXT counts equal M2; Gemma KLD equals M2 digit for digit at the same list
  cache size; greedy texts with the drafter are identical before and after both fixes.
- Speed through Ollama, two rounds each: with the drafter, generation is faster or equal at every depth, at both
  context sizes, headless and beside 950 MiB of desktop VRAM. Short answers +11 to +14%, after an 8k prompt +4 to
  +10%, after a 2k prompt +7 to +10% headless and level beside the desktop (+0.1% at 64k, +0.7% at 32k). Prompt
  reads are unchanged. On M2, with the old pad, the drafter still lost after prompts beside the desktop.
- On the shipped image, which adds patches 163-166, the drafter no longer pays after a prompt: 163 and 164 fuse the
  one-token decode path, the two-token verify batch does not take them, so generation without the drafter gained
  more than with it. After a 2k prompt the drafter costs 5% headless and 8% beside the desktop (Current result).

## Current result: the shipped image

`rocm-gfx803-ollama:latest` (DFT2's changes plus patches 163-166) through Ollama, 64k tag, `draft_num_predict` 1 or 0
per request, one round, load average at most 4, generation in tok/s as in Speed below:

| desktop | drafter | short | after 2k | after 8k | read 2k | read 8k | free at peak |
|---|---|---|---|---|---|---|---|
| none | off | 34.62 | 38.76 | 37.63 | 450.5 | 409.2 | 584 MiB |
| none | on | 36.50 (+5.4%) | 36.85 (-4.9%) | 37.55 (-0.2%) | 451.5 | 411.4 | 611 MiB |
| 950 MiB | off | 32.52 | 36.84 | 35.31 | 461.0 | 413.8 | 588 MiB |
| 950 MiB | on | 33.77 (+3.8%) | 33.85 (-8.1%) | 34.42 (-2.5%) | 462.0 | 414.4 | 611 MiB |

The drafter-on rows are level with DFT2's (Speed below); the drafter-off rows gained 6-14%, because patches 163 and
164 fuse the norms around each layer at one token, and a verify batch of two tokens runs the unfused kernels. The
Gemma 4 tags therefore keep `draft_num_predict 0`. The fused kernels at two to four tokens would make the drafter
pay again (open in `docs/OPTIMIZATION_TARGETS.md`, LLM-20). Qwen 4 through `start-qwen4.sh` with its MTP drafter
beside the desktop on the same image: 29.51 / 30.76 / 28.65 tok/s, 303 MiB free at peak (DFT2 29.71 / 30.41 / 29.02).

## What the drafter uses

Gemma 4 26B A4B heretic-ara Q4_K_M through `llama-server` with the runner's arguments for the tag (q8_0 KV cache,
`-fa auto`, `-b`/`-ub` 1024 at 64k and 512 at 32k, `-np 1`, `--load-mode none`, expert list cache), headless. The fit
target is fixed at 1,900 MiB, so the target model is planned the same with and without the drafter; the difference
of the VRAM peaks over the benchmark set (warm-up, 6 greedy answers, two 2k and two 8k prompts) is what the drafter
uses on the card. Drafter: `--spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-backend-sampling`.

| image | context | draft ubatch | drafter compute buffer | peak without | peak with | drafter uses | pad |
|---|---|---|---|---|---|---|---|
| M2 | 64k | 1024 (default) | 506 MiB | 6,496 | 7,435 | 939 | 1,098 |
| M2 | 64k | 1 | 256.2 MiB | 6,496 | 7,184 | 688 | |
| DFT2 | 64k | 1 | 1-3 MiB | 6,496 | 6,930 | 434 | 457 |
| M2 | 32k | 512 (default) | 236.5 MiB | 6,362 | 7,030 | 668 | 986 |
| M2 | 32k | 1 | 128.2 MiB | 6,362 | 6,921 | 559 | |
| DFT2 | 32k | 1 | 1.0 MiB | 6,362 | 6,795 | 433 | 457 |

The 434 MiB are 425.3 MiB of weights, 1.8 MiB of rotation buffers, the compute buffer and a few MiB of attention
scratch from the pool. The old pad's fixed 448 MiB assumed ~180 MiB of BLAS handle and pool allocations at the first
decode; the drafter makes none of them (the hipblasCreate failure that motivated it was the target's, with the card
already overfilled).

### The 256 MiB at one token

`GGML_SCHED_DEBUG=2` lists the assistant's reserve graph: every node is a few KiB except the flash-attention node of
its global layer, which reads the target's layer-29 cache (2 K/V heads of size 512, 65,536 cells). Head size 512 has
no vec kernel instance, so `ggml_cuda_get_best_fattn_kernel` classes one query token as tile, and
`ggml_cuda_flash_attn_ext_get_alloc_size` adds fp16 copies of K and V: 65,536 x 2 x 512 x 2 bytes x 2 = 256 MiB. At
run time `ggml_cuda_flash_attn_ext_gcn4_decode` (patch 102, two tokens since 157) takes the node first and launches
with `need_f16_K = need_f16_V = false`. Patch 167 moves the decode kernel's eligibility test into
`ggml_cuda_flash_attn_ext_gcn4_decode_applies(device, dst)` and has the size query call it. The target model never
showed the waste, because its compute buffer is sized by its prompt batch, which takes other kernels.

## Correctness (headless)

| check | DFT2 | M2 |
|---|---|---|
| test-backend-ops FLASH_ATTN_EXT | 4466/4466 | 4466/4466 |
| same, `GGML_TBO_GCN4=eval2` (two-token gcn4 cases) | 4858/4858 | 4858/4858 |
| same, `TBO_MASKED_ROWS=7 GGML_TBO_GCN4=eval` (GPU_RISKY) | 6517/6517 | 6517/6517 |
| Gemma 4 KLD vs CPU, chat text 6 x 2048, q8_0 KV, list cache, fit target 2,200 MiB, `-ub 2` | 0.029520 +- 0.004570, same top 96.970% (list cache 4,084 MiB) | 0.027744 +- 0.004166, 97.133% (4,078 MiB) |
| same, fit target 2,206 MiB | 0.027744 +- 0.004166, max 18.419010, 97.133% (4,078 MiB) | |
| same, `-ub 1`, fit target 2,200 MiB | 0.028398 +- 0.003874, 97.035% (4,085 MiB) | 0.029214 +- 0.003854, 96.888% (4,078 MiB) |
| greedy texts, drafter at a one-token batch, DFT2 vs M2 | 11/11 identical (64k), 11/11 (32k) | |
| drafts accepted | 745 of 985 (64k), 736 of 983 (32k) | same |

Greedy texts with the drafter differ from the texts without it on 9 of 11 answers at both context sizes (from the
first few to a few hundred characters in; the texts stay coherent). That is not the pad or patch 167: the M2 image
gives the same split, with either draft ubatch, and the drafter-on texts are identical across all three drafter
configurations. With a drafter the target reads each accepted token in a two-token verify batch, which takes the
two-token kernels (156's paired dot products, 157's two-token attention, 159's list tables) instead of the one-token
ones, so the sums run in another order and near-tied greedy choices can flip. The `-ub 2` KLD line above measures
that path against the CPU: it is as close as the one-token path.

Patch 167 also shrinks the target's own compute buffer slightly for `-ub 1` and `-ub 2` (its one- and two-token
attention nodes no longer reserve fp16 K/V), so at the same fit target the fit gives the list cache 6-7 MiB more,
a few more experts run on the card, and the KLD moves within its error. With the fit target raised by those 6 MiB the
cache is back at 4,078 MiB and the `-ub 2` line repeats M2's to every printed digit. Greedy text follows the same
rule: it depends on the list-cache size, which the fit sets from the VRAM free when the model loads.

## Speed

Image DFT2 through Ollama 0.40.21 with the tags' own Modelfiles, `draft_num_predict` 1 or 0 per request; the
desktop is either absent or emulated by 950 MiB held in VRAM by another process (as KDE with a video playing), which
ROCm's free-memory query does not see and the fit target adds. Load average at most 4 for every run. Generation in
tok/s: the mean over six greedy answers to short chat prompts, and the answer after a 2,013-token and an 8,012-token
prompt; prompt reads in tok/s. Two rounds per row (round 1 / round 2).

| desktop | tag | drafter | short | after 2k | after 8k | read 2k | read 8k | free at peak |
|---|---|---|---|---|---|---|---|---|
| 950 MiB | :64k | on | 33.80 / 33.88 | 34.05 / 34.23 | 34.51 / 34.59 | 454 / 462 | 412 / 414 | 611 MiB |
| 950 MiB | :64k | off | 30.49 / 30.42 | 34.17 / 34.02 | 33.35 / 33.31 | 458 / 465 | 413 / 414 | 588 MiB |
| 950 MiB | :32k | on | 35.39 / 35.36 | 35.95 / 36.10 | 36.14 / 36.14 | 414 / 418 | 379 / 379 | 749 MiB |
| 950 MiB | :32k | off | 31.77 / 31.76 | 35.76 / 35.78 | 34.76 / 34.73 | 416 / 418 | 379 / 380 | 726 MiB |
| none | :64k | on | 36.64 / 36.50 | 38.01 / 37.92 | 36.91 / 36.89 | 458 / 463 | 415 / 413 | 611 MiB |
| none | :64k | off | 32.29 / 32.30 | 35.65 / 35.58 | 34.43 / 34.46 | 461 / 464 | 414 / 414 | 588 MiB |
| none | :32k | on | 37.84 / 37.86 | 40.32 / 40.34 | 39.18 / 39.27 | 414 / 418 | 380 / 380 | 749 MiB |
| none | :32k | off | 33.35 / 33.35 | 36.74 / 36.65 | 35.79 / 35.65 | 417 / 418 | 380 / 380 | 724 MiB |

On DFT2 (without 163-166) the rule for turning the drafter on was a win or a tie at all three depths, at both context sizes, headless and
beside the desktop, in both rounds. It holds: the closest pair is 64k beside the desktop after a 2k prompt (34.05 and
34.23 with the drafter, 34.17 and 34.02 without), a tie, then 32k there (+0.5% in the worse pairing of rounds);
every other pair is a win of 3.5% or more. Free VRAM at the
peak is the same with and without the drafter (the fit gives the drafter's 457 MiB pad to the list cache when the
drafter is off), and drafts are accepted at 75-76%.

The drafter-off rows equal M2's (64k beside the desktop: 30.53 / 34.17 / 33.07 on M2), so the gain is the drafter's
alone. On M2 the drafter-on rows beside the desktop read 32.40 / 31.59 / 31.53 tok/s at 64k: the oversized pad took
VRAM from the list cache, which cost more than the drafts gained after a prompt.

Other models on the same image, beside the desktop, against M2 on the same runs: Qwen 4 35B A3B through
`start-qwen4.sh` with its MTP drafter 29.71 / 30.41 / 29.02 (M2 29.48 / 30.20 / 27.97), Qwen 3.5 9B without MTP
32.75 / 32.23 / 31.83 (M2 32.64 / 32.29 / 31.90) and with its MTP head 43.33 / 39.15 / 45.60 (M2 headless 43.39 /
39.24 / 45.65): no change. Neither uses the Ollama pad (`start-qwen4.sh` runs `llama-server` itself; the 9B's MTP
head is part of its model file), and patch 167 does not change their compute buffers.

Qwen 4 beside the desktop peaked at 7,903 MiB on DFT2 against 7,841 on M2 in that queue. Two more runs back to back
gave 7,907 (M2) and 7,778 (DFT2). The fit gave both images the same list cache (709-718 MiB; the 9 MiB differences
follow the VRAM in use when the fit ran), so the peak varies by about 130 MiB from run to run, independent of the
image.

The 9B with its MTP head left 91 MiB free at the peak beside the desktop. That is not new: it uses 7,133 MiB of its
own on both images (M2 headless 7,148 MiB peak with 15 MiB in use before; DFT2 8,101 with 968 in use). The fit plans
6,003 MiB and leaves 2,024 MiB free against a target of 1,736 MiB, but the first long prompt adds two steps of about
400 MiB each to the peak: one is the target's (the 9B without MTP shows it too, and the 768 MiB headroom covers it),
the other comes only with the MTP head and no plan counts it. Beside a desktop above about 1,040 MiB, or wherever the
fit has to trim the 9B, the MTP head leaves the card short at the first 2k prompt. The 9B's MTP head stays off in
Ollama (as shipped) until that step is traced and counted.
