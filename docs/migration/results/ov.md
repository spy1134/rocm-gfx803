# Phase OV result: chat-length MoE prompts past the 6.4.4 stack (patch 155)

## Status

2026-12-07: patch 155 is correct and measured on the ROCm 10.2 R5 base, with libraries mounted into
`b8pr5-ollama:b12734-r5` and in the image `ov-ollama:b12734-r5` (`e010ba3d4aa3`, `migration/ov/Dockerfile.ov`). Prompts of 32 to
263 tokens read 6-24% faster on Qwen3.6 35B-A3B and Gemma 4 26B-A4B (experts in host memory, fixed MoE list cache);
everything else is unchanged and bit-identical. The unpatched R5 image reads these prompts at the 6.4.4 stack's
speed, so the gain is over both stacks. The image reads them at the mounted libraries' speed, and 155 adds no peak
VRAM at any ubatch measured (section "VRAM").

`$OV` = `$REPO/workspace/scratch/rocm10/ov/` (`src/` = development tree, branch
`ovdev` on B8p's `ee711e374`; `check/` = correctness, `out/` = speed, `STATUS.md` = log).

`$P1` = `$REPO/workspace/scratch/rocm10/p1/` (the image's second speed pass and the VRAM
runs: `run1.sh` through `migration/ov/ab.sh` with its `CNAME`, `SRVARGS` and `PEAKLOG` settings; `vr.py` reads the
buffer sizes from the server logs).

## Where a chat-length prompt's time goes

Qwen3.6 35B, 41-token prompt, 816 ms unprofiled (rocprofv3 trace of the R5 image, scaled; the trace itself inflates
the gaps between device operations, 1,106 ms traced):

| Part | ms |
| --- | --- |
| Expert uploads (host to device, PCIe) | 366 |
| All kernels | 255 |
| Device-to-device copies from the MoE cache's banks (blit kernels) | 32 |
| Synchronizations, host waits, launch overhead | rest |

Below 4 x n_expert selections per batch (128 tokens of the 35B, 64 of Gemma 4) patch 154 does not prefetch: the copy
callback reads the router's ids and copies only the selected experts, on the compute stream. Nothing overlaps.

Two facts set what can overlap:

- The images set `ROC_CPU_WAIT_FOR_SIGNAL=1` (the sdma0 ring timeout, `docs/FINDINGS.md`). With it, CLR waits on the
  host for each SDMA copy before it submits the next (`rocvirtual.cpp`, `HwQueueTracker::WaitingSignal`: any engine
  other than compute always waits for its previous operation). `$OV/probe/issue.hip`: a 600 KiB `hipMemcpyAsync`
  returns after 49.5 us, the time of the copy itself. A batch of copies holds the issuing thread until the last one
  has started.
- The runtime also waits at every engine change. In expert order, SDMA uploads and the blit kernels of the bank copies
  alternate.

## Options measured

| Option | Result |
| --- | --- |
| (a) Prefetch whole tensors at chat lengths (lower 154's threshold) | Rejected: a whole tensor costs a floor of 1,410-1,460 ms (35B) / ~1,100 ms (Gemma) at every size from 36 to 113 tokens, against 730-1,230 ms filtered. |
| Copy order: all uploads of a tensor, then the bank copies | Adopted: -1..2% filtered, -8..12% on 154's whole-tensor prefetch (35B 263 tokens 1,531 -> 1,342 ms). |
| (b1) Filtered copies into 154's slots on the copy stream, a layer's three tensors issued at its first split | -2..3% only: the issuing thread is held by the host waits, and the gate MUL_MAT_ID starts after all copies. |
| (b2) Same, the next tensor's copy issued right after the current split is launched | Adopted: -10..13% at 36-113 tokens. The up copy overlaps the gate MUL_MAT_ID, the down copy the up one. |
| Threshold for whole vs filtered with (b2) | Crossover measured at ~7 selections per expert (35B) and ~10 (Gemma); threshold set to 8 x n_expert. |

Not pursued (estimated larger, numerics change, see "Owed"): run the misses of a 2-100 token batch on the CPU with the
cached experts on the card, as the one-token path does.

## Correctness (`$OV/check/summary.txt`)

- test-backend-ops MUL_MAT_ID 1077/1077 (image libraries and patched libraries).
- KL divergence vs the CPU backend, every statistic line bit-identical patched vs unpatched: Gemma default batch
  0.035550, -ub 48 (filtered copies) 0.034196; 35B default 0.005155, -ub 64 0.004970 (also with
  `GGML_SCHED_FILTERED_SLOTS=0`). The -ub 64 run with HIP API logging put 477k uploads on the copy stream (no kernel
  launches there) and 463 on the compute stream.
- Greedy texts: 6 x 256 tokens and 12 chat prompts x 3 rounds x 2 passes per model, all identical.

## Speed (`$OV/out/fin-*`, `$OV/out/bench/fin-*`; 2 passes alternating, load <= 4, headless)

Prompt time, ms, llama-server `prompt_ms`, median of 3 rounds, mean of the two passes, unpatched -> 155:

| tokens | Qwen3.6 35B-A3B | change | tokens | Gemma 4 26B-A4B | change |
| --- | --- | --- | --- | --- | --- |
| 26 | 448 -> 426 | (CPU path; one slow round in the unpatched first pass, minima 421 vs 422) | 26 | 551 -> 552 | (CPU path) |
| 36 | 746 -> 668 | -10% | 37 | 780 -> 706 | -9% |
| 41 | 816 -> 726 | -11% | 42 | 828 -> 749 | -10% |
| 57 | 888 -> 786 | -11% | 58 | 886 -> 783 | -12% |
| 63 | 935 -> 820 | -12% | 63 | 916 -> 813 | -11% |
| 88 | 1,105 -> 962 | -13% | 88 | 1,118 -> 898 | -20% |
| 113 | 1,227 -> 1,053 | -14% | 113 | 1,144 -> 970 | -15% |
| 163 | 1,438 -> 1,169 | -19% | 163 | 1,152 -> 1,076 | -7% |
| 263 | 1,532 -> 1,343 | -12% | 263 | 1,144 -> 1,086 | -5% |

2k / 8k prompt tok/s: 35B 593 -> 599 / 577 -> 587; Gemma 464 -> 464 / 432 -> 434. Generation (greedy set): 35B 35.4
and 37.0 -> 36.9 and 37.0 tok/s; Gemma 31.9 -> 31.9.

Below 32 tokens the experts run on the CPU (op offload starts at 32), so the patch does not touch them.

The image `ov-ollama:b12734-r5` (`e010ba3d4aa3`, `migration/ov/imgcheck.sh`): KL divergence statistics
bit-identical to the mounted libraries in all four runs, MUL_MAT_ID 1077/1077, chat texts identical. Prompt times
equal the mounted libraries: Gemma 4 within 0.5% (one pass); Qwen3.6 35B, three runs of the image and three of the
mounted libraries alternating (`$P1/out/sp-q-*`, load <= 4), mean of the per-run medians
within -0.5..+0.2% at 36-263 tokens (57 tokens +1.4%, inside both sides' run-to-run spread of 20 ms); e.g. 263
tokens 1,346 against 1,351 ms, 41 tokens 732 against 730 ms.

### VRAM (`$P1/out/vr-*`, `$P1/vr.py`; fit target 787 MiB, headless, one chat round per run)

| Run | MoE cache MiB | ROCm0 compute buffer MiB | VRAM after load | Peak VRAM |
| --- | --- | --- | --- | --- |
| Qwen3.6 35B default ubatch, unpatched / 155 | 4,257 / 4,257 | 1,174 / 1,174 | 7,375 / 7,375 | 7,527 / 7,527 |
| Qwen3.6 35B -ub 64, unpatched / 155 | 5,102 / 4,474 | 427 / 706 | 7,472 / 7,122 | 7,555 / 7,204 |
| Gemma 4 default ubatch, unpatched / 155 | 3,258 / 3,258 | 1,379 / 1,379 | 7,383 / 7,383 | 7,584 / 7,584 |
| Gemma 4 -ub 48, unpatched / 155 | 4,373 / 3,556 | 465 / 1,118 | 7,497 / 7,339 | 7,564 / 7,406 |

With the default ubatch nothing changes. Below the threshold the slots are new VRAM, the fit counts them and the MoE
cache gives up the room (-12% / -19%); the peak falls (-351 / -158 MiB) because cache and compute buffer together
come out 349 / 164 MiB below the unpatched sum (the fit plans more for this case than gets allocated; not traced
further). The prompts still read faster than unpatched with the smaller cache (one round; 35B 41 tokens 817 -> 720
ms, 263 tokens 3,483 -> 3,082 ms; Gemma 4 42 tokens 785 -> 738 ms, 263 tokens 3,518 -> 3,208 ms). For B8's
margins: 155 adds no peak VRAM in any configuration measured; the unpatched peaks sit 120-180 MiB above the fit's
target (7,405 MiB), which the planned +256 MiB headroom (768 MiB for MoE tags) covers as before.

## Owed

- Hybrid path for 2-100 token batches (cached experts on the card, misses on the CPU, no expert PCIe copies at all;
  estimated -25..30% at 16-48 tokens). Blockers: the cache's slot and CPU maps are built only for one-token batches;
  MUL_MAT_ID with -1 ids at 5+ tokens goes to MMQ, whose ids helper leaves rows unwritten (B3); the CPU half would be
  offloaded at >= 32 tokens unless pinned. Results would not be bit-identical to B8p.
- CLR: under `ROC_CPU_WAIT_FOR_SIGNAL=1` a copy waits on the host even for a previous copy on the same SDMA engine,
  which the engine orders by itself. Skipping that wait would let a layer's copies queue ahead (needs its own check
  against the sdma0 timeout that made the setting necessary).
- VRAM at a desktop session (measured headless only; the fit target follows the desktop's VRAM, so the same
  relation is expected).
- Generation with the smaller MoE cache that a ubatch below the threshold leaves (not a shipped configuration).
