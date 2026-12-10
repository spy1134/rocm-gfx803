# Phase B8p result: MoE expert prefetch slots on b12734 (patch 154)

## Status

2026-12-05: patch 154 is correct on both bases and measured. On the 6.4.4 base it brings the prompt reads to the old
stack's level (below). On the 10.2 base the gain is small (35B +9%) or absent (Gemma) because ROCR 10.2 has no SDMA
engine for gfx8 (section "Why the copies do not overlap on 10.2"); the fix belongs in ROCR (owed, toolchain batch).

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

## Why the copies do not overlap on 10.2

ROCR 10.2 has no SDMA blit for gfx7/8. `GpuAgent::CreateBlitSdma` (rocr-runtime `amd_gpu_agent.cpp`) lists ISA
majors 9 to 12 only; ROCm 6.4.4's had `case 7: case 8: sdma = new BlitSdmaV2V3();`, and 10.2's `BlitSdma` template
(64-bit ring and doorbell pointers, `count = size - 1`) no longer has the 32-bit, wrapping variant gfx8 needs. With
HSA_ENABLE_SDMA=1 the call returns no blit and ROCR falls back to its blit kernel, so every host-to-device and
device-to-host copy runs as shader waves on a compute queue. Such a copy competes with the computation for the CUs
instead of running beside it on the DMA engine.

Evidence (scratch `workspace/scratch/rocm10/b8p10/`; tools `migration/b8p/bwprobe.hip`, `probe.sh`, `trace3.sh`,
`pseg3.py`):

- KFD queue types of the probe process (`probe.sh` with QTYPES=1): 6.4.4 image one SDMA queue + three compute
  queues; 10.2 image four compute queues, no SDMA queue.
- `bwprobe` (pinned host buffer, 1 GiB, two non-blocking streams), GiB/s and overlap of a 1 GiB copy (3.5 MiB pieces)
  with a 400 ms kernel on the other stream:

  | | H2D 64 MiB | H2D 3.5 MiB | H2D 256 KiB | D2H | copy hidden behind the kernel | 154's slot pattern, copy hidden |
  | --- | --- | --- | --- | --- | --- | --- |
  | 6.4.4, SDMA=1 | 12.42 | 12.31 | 10.76 | 13.33 | 99% | 96% |
  | 6.4.4, SDMA=0 | 10.52 | 9.34 | 6.22 | 8.03 | 2-33% | 17% |
  | 10.2, SDMA=1 | 10.47 | 9.64 | 6.06 | 7.88 | 20-23% | 17% |
  | 10.2, SDMA=0 | 10.48 | 9.21 | 6.03 | 7.70 | 25-31% | 16% |

  On 10.2 the copy issued on the second stream finishes only after the kernel on the first (0.487 s for 0.400 +
  0.108 s alone): the blit kernel's waves wait for CU slots. The D2H figure is also the 8 GB/s read-back seen on 10.2
  before.
- Gemma 4 2,000-token prompt (`trace3.sh`, rocprofv3, second request; H2D bytes from the legacy rocprof trace of the
  6.4.4 image, the same copy plan on both):

  | Image | prefetch | p2k tok/s | compute-queue kernels s | H2D bytes | H2D time s | GiB/s | H2D exposed s | engine |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | 6.4.4 | off | 373.7 | 3.92 | 13.29 GiB | 1.07 | 12.4 | 1.07 | SDMA |
  | 6.4.4 | 3 slots | 452.0 | 4.14 | 20.86 GiB | 1.71 | 12.2 | 0.06 | SDMA |
  | 6.4.4, SDMA=0 | off | 360.2 | 3.92 | 13.29 GiB | 1.29 | 10.3 | 1.29 | blit kernel |
  | 6.4.4, SDMA=0 | 3 slots | 366.9 | 5.18 | 20.86 GiB | 2.06 | 10.1 | 0.05 | blit kernel |
  | 10.2 | off | 338.0 | 3.88 | 13.29 GiB | 1.29 | 10.3 | 1.29 | blit kernel |
  | 10.2 | 3 slots | 362.2 | 5.17 | 20.86 GiB | 2.39 | 8.7 | 0.12 | blit kernel |

  With the blit kernel the prefetched copies hide behind kernels (0.05-0.12 s exposed) but the compute queue's own
  kernels take 1.3 s longer (3.9 -> 5.2 s), which eats the gain. The 6.4.4 image with HSA_ENABLE_SDMA=0 reproduces
  10.2's result (367 vs 360 tok/s), so the missing SDMA engine accounts for the whole difference; kernel time with
  prefetch off is the same on both bases (3.92 / 3.88 s).
- The prefetch uploads 57% more bytes than b12734's router-filtered copy at this prompt length (20.86 vs 13.29 GiB;
  device-to-device from the cache's banks 6.05 vs 6.90 GiB): with a DMA engine this is hidden, with blit kernels
  it is paid in CU time. Not traced further.

Fix: a ROCR 10.2 patch that gives gfx7/8 an SDMA blit again (32-bit ring index that wraps, 32-bit write pointer and
doorbell writes, `count = size` in the copy and fill packets, no HDP flush packets, as 6.4.4's `BlitSdmaV2V3`), in
the next toolchain batch. Running new SDMA queue code on the card is a risky step (ROCR marks gfx8 user SDMA queues
unstable; 6.4.4 runs them with HSA_ENABLE_SDMA=1 in every image): headless only, `bwprobe` first, then
`trace3.sh` and the speed set.
