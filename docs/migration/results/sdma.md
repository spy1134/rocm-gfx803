# ROCR patch: SDMA copy engine for gfx7/8 (rocr-gfx8-sdma-blit-10.2)

## Status

DONE on the card (2026-12-05) with a scratch build of libhsa-runtime64 mounted over the library of the
rocm10.2-r4 images. Not in an image yet: the patch is wired into `patches/rocr/build-rocr.sh` (fourth patch,
marker check on the built library), so the next base-image build picks it up; no image chain was rebuilt for
this. Scratch: `workspace/scratch/rocm10/sdma/` in the main tree (`sdma/` below; `STATUS.md` there is the run log).

## 1. Cause

ROCR 10.2's `GpuAgent::CreateBlitSdma` has cases for ISA majors 9-12 only. A gfx803 agent gets no SDMA blit even
with `HSA_ENABLE_SDMA=1`, so every host copy runs as a blit kernel on the compute units: the KFD queue list of a
copying process holds compute queues only, H2D is slower (10.5 against 12.4 GiB/s), and a copy on a second stream
does not overlap a kernel on the first. That is why llama.cpp patch 154 (MoE expert prefetch) gained nothing on the
10.2 base (traces and the 6.4.4 `HSA_ENABLE_SDMA=0` A/B: llama-b12734 `migration/results/b8p.md`). ROCm 6.4.4 had
`BlitSdmaV2V3` for majors 7 and 8. 10.2 rewrote the blit around 64-bit monotonic ring pointers, a 64-bit doorbell
store and count = bytes - 1, and none of the three fits the GFX7/8 engine (32-bit wrapped byte offsets that KFD
restores from a 32-bit value, 4-byte doorbells packed next to each other, count = bytes). Details in the patch header.
Nothing else in this ROCR turns SDMA off for gfx8 beyond the old default (`InitDma`: on only with
`HSA_ENABLE_SDMA=1`, as on 6.4.4; the images set it).

## 2. Change

| Change | Where |
| --- | --- |
| `legacy_sdma_` (ISA major < 9) in `BlitSdma`: 32-bit wrapped write offset and doorbell store, read index recovered from the 32-bit read offset and the commit index, byte counts in LINEAR_COPY / CONSTANT_FILL, a log line under the SDMA log flag (also the build marker); `BlitSdmaV2V3` = the SDMA 4 instantiation; `CreateBlitSdma` majors 7/8 | `patches/rocr/rocr-gfx8-sdma-blit-10.2.patch` |
| Driver: needs the image patch first, applies with `patch -p1`, greps eight markers | `patches/rocr/rocr-gfx8-sdma-blit-10.2.sh` |
| Fourth patch in `prepare`; `build` fails if the compiled library lacks the log string | `patches/rocr/build-rocr.sh` |
| The missing SDMA engine added to the list of ROCR faults at the top | `Dockerfile` |

gfx9 and newer take exactly the template's old paths (the flag is false there).

## 3. Build

`sdma/bctx`: the Dockerfile's rocr-builder stage alone on `rocm-gfx803:rocm10.2-r4`, 8 jobs, nice 15, from the
pinned rocm-systems commit 43fa692e with the four patches from the worktree. All four drivers report "applied and
verified"; `lib/libhsa-runtime64.so.1.21.0` md5 d4afd8a4, marker string present. Two `-Wunused-variable` warnings in
untouched code.

## 4. Card results

Every step through `workspace/gpu-step.sh` with `GPU_RISKY=1`, headless, a fresh container per step, the scratch
library mounted at `/opt/rocm/core-10.2/lib/libhsa-runtime64.so.1.21.0`, `HSA_ENABLE_SDMA=1`; no amdgpu or KFD
message after any step, no fault.

Copy correctness (`sdma/tools/copycheck.hip`; device memory filled and read back by kernels, the read-back through
mapped host memory, 16 guard bytes each side of every destination):

| Test | Result |
| --- | --- |
| `tiny 4096` (CLR copies up to 16 KiB with a kernel) / `tiny 20000` (first SDMA copy: marker logged, ring write offsets 0x3c, 0x78) | 0 bad bytes |
| `sizes`: H2D pinned + pageable, D2H pinned + pageable, D2D; 35 sizes 1 B to 64 MiB + 7 incl. 0x3fffdf/e0/e1, 4 MiB +-1, 3 x 0x3fffe0 + 5; 8 offset pairs up to 4093; sync and async = 2,800 copies; hipMemset and hipMemsetD32 at 14 sizes x 6 offsets | 2,912 checks, 0 failed |
| `big`: 1 GiB + 13 bytes H2D (offsets 3/1, 0/0) and D2H | 0 bad bytes |
| `wrap 50000 2 20000`: two threads, a stream each, ~20 KB H2D + D2H round trips, two SDMA queues | 100,000 checks, 0 wrong |
| `wrap 20000 1 20000` with `AMD_LOG_LEVEL=7`: 40,000 SDMA submissions on one queue, monotonic index 2,400,024 = the 1 MiB ring wrapped twice | 0 wrong |

Queue types: KFD lists queue type 1 (SDMA) beside the compute queues in every process that copied more than 16 KiB
(`sizes`, `bwprobe`, `copychurn`, two in `wrap`); `migration/b8p/probe.sh` with `QTYPES=1` on
`b8pr4-ollama:b12734-r4` + the library: compute 0/1/2 and SDMA queue 3 (stock 10.2: compute only).

A1 gate basics (`tools/gate/bringup/spike.sh`): rocminfo lists gfx803 as KERNEL_DISPATCH, hsa_vadd 1 and 10,000
dispatches, queue probe 64-131,072 packets, HIP vadd 1 (queues at 16,384) and 10,000 launches, image calls refused
with a kernel running afterwards: all PASS.

A2 runtime probes (`tools/gate/runtime`, the "-on" rows of `migration/r2/lists/reg-a2.txt`): tcgraph, loadpaths,
tccross, splitk 0 stale; hostcall all launches returned; copychurn 3,000 iterations 0 wrong (hipHostMalloc 962,
hipHostRegister 1,009, pageable 1,029; SDMA queue present); mtqueue 32,000 + 32,000 kernels right; evict 3.92 M
launches counted exactly across 4,773 evictions. Same as the R4 gate.

Bandwidth and overlap (`migration/b8p/bwprobe.hip`, pinned buffer, two non-blocking streams):

| | stock 10.2 (SDMA=1) | patched 10.2, r4 base | patched, b8pr4 image (+ ROC_CPU_WAIT_FOR_SIGNAL=1) | 6.4.4 SDMA (b8p.md) |
| --- | --- | --- | --- | --- |
| H2D 64 MiB chunks | 10.45 GiB/s | 12.30 | 12.47 | 12.42 |
| H2D 3.5 MiB | 9.66 | 12.25 | 12.35 | |
| H2D 256 KiB | 5.86 | 10.58 | 10.42 | 10.76 |
| D2H 256 MiB | 7.47 | 13.34 | 13.32 | 13.33 |
| copy hidden behind a 400 ms kernel | 37% / 2% | 100% / 99% | 99% / 100% | 99% |
| prefetch slot pattern (24 x 30 ms kernel + 272 MiB) | 17% hidden | 95% | 99% | |

End to end (`sdma/speed.sh` = `migration/b8p/speed.sh`, one round, on `b8pr4-ollama:b12734-r4` with the library;
load <= 4, headless; prompt tok/s, mean of 2 requests; references from `b8p/out-r4` (stock 10.2, same image) and
`b8p/out` (6.4.4, 2 rounds)):

| Model, prefetch | p2k stock 10.2 | p2k patched | p2k 6.4.4 | p8k stock 10.2 | p8k patched | p8k 6.4.4 |
| --- | --- | --- | --- | --- | --- | --- |
| Gemma 4, 3 slots | 363.8 | 460.7 | 451.6 / 457.6 | 346.0 | 431.0 | 426.9 / 427.3 |
| Gemma 4, 2 slots | 358.4 | 449.7 | 442.9 / 447.2 | 349.2 | 423.4 | 422.6 / 422.9 |
| Gemma 4, off | 319.4 | 330.4 | 375.7 / 381.3 | 347.4 | 363.4 | 362.1 / 362.5 |
| Qwen3.6 35B, 3 slots | 492.8 | 499.3 (411.3 + 587.3) | 583.2 / 587.9 | 484.0 | 574.2 | 570.3 / 573.3 |
| Qwen3.6 35B, 2 slots | 492.8 | 561.7 | 546.2 / 546.9 | 483.5 | 547.8 | 535.3 / 536.3 |
| Qwen3.6 35B, off | 451.4 | 382.8 (293.9 + 471.7) | 474.9 / 475.1 | 438.8 | 463.7 | 462.1 / 463.0 |

Generation at 2k/8k depth 33.7-34.7 (Gemma) and 38.4-39.4 tok/s (35B), level with or 1-2% above stock 10.2. All 66
generated texts (11 requests x 6 steps) are identical to the stock-library run's.

Trace (`migration/b8p/trace3.sh`, Gemma p2k, 3 slots, rocprofv3; `sdma/tr/g102sdma-on3/pseg3.txt`): request 4.378 s
wall, kernels 4.103 s, H2D 1.716 s of which 0.054 s exposed. 6.4.4: 4.415 / 4.127 / 1.712 / 0.054; stock 10.2:
5.527 / 5.186 / 2.394 / 0.118. The blit kernels that stood in for the copies (and slowed the compute beside them) are
gone; the remaining "CLR copy/fill kernels" are D2D and fills, as on 6.4.4.

## 5. Open

- The first 2k request of two 35B steps read slowly (411 and 294 tok/s; the second request 587 / 472, at 6.4.4's
  level). Gemma showed none here. Stock 10.2 had the 35B pairs steady but Gemma stalls (A8 item 2, "intermittent
  2-3 s stall"); whether this is that item or something the SDMA path adds is not known from one round. Owed: a
  second round (`ROUNDS=2`-style rerun of `sdma/speed.sh` with a fresh OUT) and, if the slow first request
  repeats, a trace of the 35B p2k pair.
- gfx7 untested (no card). Rect copies stay unsupported below gfx9 (unchanged). `HSA_ENABLE_SDMA` unset keeps
  blit kernels on gfx8, as on 6.4.4.
- The next base-image build carries the patch (build-rocr.sh); the llama.cpp images then need a rebuild on that
  base before the copy engine is in them without the scratch mount.
