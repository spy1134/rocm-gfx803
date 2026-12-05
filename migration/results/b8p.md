# Phase B8p result: MoE expert prefetch slots on b12734 (patch 154)

## Status

2026-12-05 15:35: image b8p-ollama:b12734 (6.4.4 base, fa660cba6c90) built and correct (below). Speed runs
pending: `$B8/speed-chain.sh` (detached) waits for the r4 image build, then runs `migration/b8p/speed.sh` on the
6.4.4 image (2 rounds -> `$B8/out/`) and on b8pr4-ollama:b12734-r4 (1 round -> `$B8/out-r4/`); it ends with
"CHAIN DONE" in `$B8/out/summary.txt`. Patch 154 stays NOT YET RE-VERIFIED ON REAL HARDWARE for speed until then.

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

(pending)
