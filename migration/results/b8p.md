# Phase B8p result: MoE expert prefetch slots on b12734 (patch 154)

## Status

2026-12-05: patch 154 is correct on both bases and measured. On the 6.4.4 base it brings the prompt reads to the old
stack's level (below). On the 10.2 base (b8pr4-ollama:b12734-r4) the gain is small (35B +9%) or absent (Gemma):
under investigation in `workspace/scratch/rocm10/b8p10/` (STATUS.md there), with the trace of the copy stream on
both bases.

`$B8` = `$REPO/workspace/scratch/rocm10/b8p/` (`src/` = development tree, branch
`b8pdev` on B7's `8bd70ae08`; `out/` = 6.4.4-base image card steps, `out-r4/` = 10.2 r4 image; `STATUS.md` = log).

## Why

b12734 copies the experts of host-resident MoE layers for prompt batches in the copy callback, on the compute stream,
after a device synchronize and a read-back of the router's ids: every byte is exposed. The shipped b11232 stack hid
these copies with patches 108, 126 and 143. The B8p prompt profile (`migration/b8p/prof-prompt.sh`,
`workspace/scratch/rocm10/prompt/out`, first round) shows the size of it on the shipped image, 2k / 8k prompts,
tok/s:

| Model | shipped, prefetch 3 slots | shipped, 2 slots | shipped, prefetch off | B7 (b12734) |
| --- | --- | --- | --- | --- |
| Gemma 4 26B-A4B | 438.5 / 400.3 | 396.4 / 407.7 | 337.6 / 316.4 | 342.9 / 355.5 |
| Qwen3.6 35B-A3B | 609.2 / 564.6 | 576.5 / 537.9 | 454.3 / 432.1 | 482.4 / 448.6 |

## Patch 154

`patches/ollama/llama-cpp-sched/154-moe-expert-prefetch.patch` (header = WHY, WHAT, switches). Differences from
the b11232 patches it carries:

- Only the expert tensors a MUL_MAT_ID of the split reads as its experts go into a slot (108 took every host weight of
  the split; on b12734 that would include the MoE cache's slot maps, which the copy callback must handle). The list
  is recorded at assignment (143's fix), so a view of a host weight keeps its normal copy.
- The copy goes through the copy callback with a NULL graph: with a fixed list cache (`--moe-cache-list`, CPU share 1)
  the experts in the cache's banks are copied device to device on the copy stream, the rest uploaded; a cache that
  changes, or no cache, uploads the whole tensor (b12734's own large-batch path also takes the cached experts from
  the banks: "large batches: N experts copied from the cache").
- Split inputs are no longer capped at 30 on b12734, so the slot list is a flat array in split order instead of
  143's [split x 30] table.
- With 151, a split computed as head and tail waits for its copy before the head and records its compute event after
  the tail.

## Correctness (card)

Image b8p-ollama:b12734 (fa660cba6c90), `migration/b8p/check.sh`, log `$B8/out/summary.txt`, KLD files
`$B8/out/kld-*-b8p-*.txt`. 0 steps failed, no prefetch-disabled warnings.

| Check | prefetch 3 slots | 2 slots | off | B7 |
| --- | --- | --- | --- | --- |
| test-backend-ops MUL_MAT_ID | 1077/1077 | | | 1077/1077 |
| test-backend-ops MUL_MAT | 2724/2724 | | | 2724/2724 |
| Gemma KLD vs CPU, default batch | 0.035550 +- 0.005717, top 96.905% | same digits | same digits | 0.035550 |
| Qwen3.6 35B KLD vs CPU, default batch | 0.005155 +- 0.000196, top 96.383% | same digits | same digits | 0.005155 |
| Gemma KLD vs CPU, -ub 1 | 0.030979 +- 0.004249, top 96.970% | | | B6 0.031053 |

Prefetch on, 2 slots and off give bit-identical results. The fit counts the slots: the MoE cache shrinks from 3373
MiB (off) to 2828 (2 slots) and 2556 MiB (3 slots) on Gemma, 4721 / 4301 / 4091 MiB on the 35B.

## Speed (card)

`migration/b8p/speed.sh`: llama-server end to end through bench3 with the B6/B7 gate's arguments (Ollama 0.40.19's
for the tags: Gemma 4 64k context, -b/-ub 1024; Qwen3.6 35B 32k, -b/-ub 2048; q8_0 cache; list cache with all
misses on the CPU; fit margin of start-ollama.sh + 256 MiB), the image's own binaries, no desktop session, load
<= 1.6 at every step end. 6.4.4 base: image b8p-ollama:b12734 fa660cba6c90, two rounds; 10.2 r4 base:
b8pr4-ollama:b12734-r4 e2db1401b856, one round. Files `$B8/out/bench/sp-*.json`, `$B8/out-r4/bench/sp-*.json`.
"gen" = mean generation tok/s of the six greedy prompts (26-58 token prompts, up to 256 tokens), per round; p2k /
p8k = prompt read tok/s of the 2,013 / 8,012-token (Gemma) and 2,052 / 8,141-token (35B) prompts, mean of all runs.

| Image | Model | prefetch | p2k read | p8k read | gen | peak VRAM MiB |
| --- | --- | --- | --- | --- | --- | --- |
| 6.4.4 base | Gemma 4 26B-A4B | off | 378.5 | 362.3 | 30.76 / 32.26 | 7,733 |
| 6.4.4 base | Gemma 4 26B-A4B | 2 slots | 445.0 | 422.7 | 31.44 / 31.49 | 7,614 |
| 6.4.4 base | Gemma 4 26B-A4B | 3 slots | 454.6 | 427.1 | 29.99 / 31.06 | 7,616 |
| 6.4.4 base | Qwen3.6 35B-A3B | off | 475.0 | 462.6 | 36.49 / 36.58 | 7,718 |
| 6.4.4 base | Qwen3.6 35B-A3B | 2 slots | 546.6 | 535.8 | 35.37 / 36.21 | 7,604 |
| 6.4.4 base | Qwen3.6 35B-A3B | 3 slots | 585.5 | 571.8 | 35.08 / 35.96 | 7,604 |
| 10.2 r4 base | Gemma 4 26B-A4B | off | 359.2 (1 run 279.5) | 347.4 | 32.64 | 7,731 |
| 10.2 r4 base | Gemma 4 26B-A4B | 2 slots | 358.4 | 349.2 | 31.82 | 7,611 |
| 10.2 r4 base | Gemma 4 26B-A4B | 3 slots | 363.8 | 346.0 | 31.38 | 7,613 |
| 10.2 r4 base | Qwen3.6 35B-A3B | off | 451.4 | 438.8 | 36.80 | 7,719 |
| 10.2 r4 base | Qwen3.6 35B-A3B | 2 slots | 492.8 | 483.5 | 36.13 | 7,602 |
| 10.2 r4 base | Qwen3.6 35B-A3B | 3 slots | 492.8 | 484.0 | 36.10 | 7,602 |

Old shipped stack (BASELINE.md, through Ollama): p2k Gemma 450.6, 35B 596.9; gen 31.3 / 36.2.

- 6.4.4 base: three slots read 2k prompts 20% (Gemma) and 23% (35B) faster than prefetch off, 8k prompts 18% / 24%:
  Gemma at 101% of the old stack, the 35B at 98%. Two slots give 1-7% less than three.
- Generation: the slots take VRAM from the MoE cache (above), and the greedy set runs up to 3% slower with them; the
  spread between two rounds of one setting is as large (Gemma off 30.76 / 32.26). Short prompts (26-58 tokens, below
  the prefetch threshold) read at the same speed within 4%.
- 10.2 r4 base: Gemma gains nothing (p2k 359 -> 364, p8k 347 -> 346); the 35B gains 9% with two or three slots alike
  (451 -> 493). The intermittent 2-3 s stall of 10.2 shows here as one Gemma p2k at 279.5 (off) and short prompts at
  9.5 (Gemma "explain", off) and 12.0 tok/s (35B "logic", 3 slots). Image environment is the same as the 6.4.4
  image's (HSA_ENABLE_SDMA=1, ROC_CPU_WAIT_FOR_SIGNAL=1, GGML_CUDA_DISABLE_GRAPHS=1).
- Default stays three slots.
