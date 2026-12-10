# ROCR patch: pinned host memory mapped private again (rocr-paged-host-mem-private-10.2)

## Result

Verified on the card 2026-12-05 with a separately built libhsa-runtime64 (all five `patches/rocr/` patches, md5
a9f89733) mounted over the library of the rocm10.2-r4 images, then built into the base image by R5
(`patches/rocr/build-rocr.sh`, fifth patch, after the SDMA patch, marker check on the built library). It removes the
prompt-phase stalls of the speed set (8 to 0) and cuts eviction time inside requests by three quarters. A residue of
about 1 s evictions under heavy host compaction remains, on 10.2 and on 6.4.4 alike (section 5). Raw logs and the
measurement scripts are not published.

## 1. Cause

On the 10.2 base with the SDMA patch, some requests of the llama.cpp speed set took 0.9-3.7 s longer than their
twins, at random, short prompts as well as 2k-token reads (run "speed2": 8 of 132 prompt phases; counting
generation too, 18 of 132 requests had 0.9-3.2 s of eviction). Every slow prompt had 900-3,080 ms of KFD eviction time for
the server process (`/sys/class/kfd/kfd/proc/<pid>/stats_*/evicted_ms`) and thousands of pages migrated by
compaction (`pgmigrate_success`, `compact_isolated` in `/proc/vmstat`) in the same window; requests without the
stall had neither (a sampler of those counters next to the server's request log). In the same speed sets ROCm
6.4.4 with the same llama.cpp showed no prompt stall; a longer run later showed that 6.4.4 has the residual
evictions of section 5 too.

The model's expert weights sit in one hipHostMalloc buffer (18.9 GB for Qwen3.6 35B-A3B). On a GPU without
recoverable page faults libhsakmt registers that memory with KFD as a userptr BO, and the kernel's MMU notifier
evicts the BO, and with it every queue of the process, whenever one of its pages moves; the restore faults the
whole BO in again. 10.2's libhsakmt maps the buffer `MAP_ANONYMOUS | MAP_SHARED` (rocm-systems 53ba025a2e,
PR #356, "libhsakmt: Don't use MADV_DONTFORK for paged memory": a child process segfaulted reading pinned memory
its parent had allocated before fork, a pattern of Megatron-LM and NCCL; MAP_SHARED lets the child share the
buffer and spares the parent the write-protect eviction at fork). Shared anonymous memory is shmem, and with the
host's `shmem_enabled=never` (the kernel default) the `MADV_HUGEPAGE` libhsakmt applies does nothing: the buffer
is 4.6 million 4 KiB pages that compaction is free to move. ROCm 6.4.4 mapped it `MAP_PRIVATE`, which gets
transparent huge pages; compaction does not move those. (6.4.4's `MADV_DONTFORK | MADV_HUGEPAGE` was not a valid
advice value and amounted to `MADV_HUGEPAGE`, so its buffers of 2 MiB and more were inherited by fork as
copy-on-write.) PR #2886 restored `MAP_PRIVATE` upstream for allocation speed and was reverted (#4024).

Not gfx8-specific: every GPU that takes the userptr path (`HSA_USERPTR_FOR_PAGED_MEM`, default on, unless the
node runs in recoverable-fault mode, which consumer GPUs do not by default) pays it on such a host. Upstream report
text in section 6.

## 2. Change

| Change | Where |
| --- | --- |
| `paged_mem_shared` per process: true when shmem can get huge pages (`hugepages-2048kB/shmem_enabled`, or the global setting on `inherit`, is always / within_size / advise / force), false otherwise; `HSA_PAGED_MEM_SHARED=0/1` overrides. On the userptr path paged memory is mapped `MAP_PRIVATE` when it is false. The SVM path keeps `MAP_SHARED`; no `MADV_DONTFORK` either way | `patches/rocr/rocr-paged-host-mem-private-10.2.patch` |
| Driver: needs the SDMA patch first, `patch -p1`, greps four markers | `patches/rocr/rocr-paged-host-mem-private-10.2.sh` |
| Fifth patch in `prepare`; `build` fails if the library lacks `HSA_PAGED_MEM_SHARED` | `patches/rocr/build-rocr.sh` |
| The fault added to the list at the top | `Dockerfile` |

What a forking process gives up: fork write-protects the parent's buffer pages, and a parent write while the
child lives copies the page; both evict the queues (forkcheck below: 2.2 s for 1 GiB, 4.6 s for 4 GiB written
after fork, the same as 6.4.4's 4.8 s), and the child sees the buffer as it was at fork. `system()` and
`popen()` (posix_spawn, no copy-on-write) cost nothing either way.

## 3. Build

`docker build --target rocr-export` of the rocr-builder stage with `patches/rocr/` (five patches; prepare log
shows both "applied and verified" lines), 8 jobs: `libhsa-runtime64.so.1.21.0`, md5 a9f89733, marker string
present.

## 4. Card results

All runs headless, one step at a time on the card, with the five-patch library mounted. No amdgpu fault, timeout
or reset in the kernel log.

| Check | Result |
| --- | --- |
| A1 spike: rocminfo, HSA vadd 1 / 10,000, queue probe, HIP vadd 1 / 10,000, image calls refused | 7/7 PASS |
| Copy sizes (H2D/D2H/D2D, 1 B..256 MiB, offsets) | 2,912 checks, 0 failed |
| A2 probes: tcgraph, loadpaths, tccross, splitk, hostcall, copychurn, mtqueue, evict | all rc 0, results = SDMA-only lib; evict 3,830,001 kernels counted right across 4,778 evictions |
| forkcheck 1 GiB / 4 GiB | PASS; table below |
| llama.cpp speed set, 2 rounds x (Gemma 4 26B-A4B, Qwen3.6 35B-A3B) x (prefetch 3 / 2 / off) | 0 steps failed |

### forkcheck (a test program, not published)

A HIP process allocates a pinned buffer, the CPU writes pattern A and the GPU sums it; GPU sums run while the
process calls `system("true")` and `popen()`; a raw `fork()` child sums the buffer before and after the parent
writes pattern B, while the GPU sums the parent's B; the GPU writes C and the CPU checks it. Eviction time from
`evicted_ms` per phase.

| Library | Buffer | Data checks | Child sees after the parent's write | Eviction: system/popen | Eviction: fork + parent write |
| --- | --- | --- | --- | --- | --- |
| 10.2 + SDMA patch (MAP_SHARED) | 1 GiB | pass | B (shared) | 0 ms | 0 ms |
| 10.2 + this patch | 1 GiB | pass | A (private copy) | 0 ms | 2,213 ms |
| 10.2 + this patch, `HSA_PAGED_MEM_SHARED=1` | 1 GiB | pass | B (shared) | 0 ms | 0 ms |
| 10.2 + this patch | 4 GiB | pass | A (private copy) | 0 ms | 4,610 ms |
| ROCm 6.4.4 image | 4 GiB | pass | A (private copy) | 0 ms | 4,790 ms |

### Evictions in the speed set

Eviction time of the server per request (new prompt to slot release), per prompt phase, and during against after
model load. speed2 = SDMA patch only, speed3 = with this patch, same image (`b8pr4-ollama:b12734-r4`), same host
settings, 12 server runs and 132 requests each.

| | speed2 (MAP_SHARED) | speed3 (this patch) |
| --- | --- | --- |
| Requests with >= 0.5 s eviction | 18 | 6 |
| Eviction time inside requests | 30.2 s | 7.5 s |
| Prompt phases with >= 0.5 s eviction | 8 | 0 |
| Eviction jumps >= 0.5 s after model load (all, incl. idle) | 27 (43.5 s) | 7 (9.1 s) |
| Eviction during model load | 53.2 s, 26 jumps | 56.0 s, 29 jumps |
| Mean model load time (set by how much of the model file the page cache held, see section 5) | 54.6 s | 64.0 s |
| Slowest greedy generation of 72 | 15.5 tok/s | 26.1 tok/s |

Requests with >= 0.5 s of eviction:

| Run | speed2 (tokens: eviction) | speed3 (tokens: eviction) |
| --- | --- | --- |
| sp-g-on3-1 | 2013: 2,124 ms | 38: 1,037 ms |
| sp-q-on3-1 | 41: 977, 38: 903 | 26: 1,243 |
| sp-g-on2-1 | 8012: 2,173 | 38: 1,230 |
| sp-q-on2-1 | | 36: 1,117 |
| sp-g-off-1 | 58: 1,000, 38: 976, 8012: 960 | |
| sp-q-off-1 | | 19: 1,033 |
| sp-g-on3-2 | 37: 1,856, 2013: 1,894 | |
| sp-q-on3-2 | 36: 1,300 | |
| sp-g-on2-2 | 20: 2,113, 37: 2,117, 2013: 1,080, 2013: 3,206 | 58: 1,100 |
| sp-g-off-2 | 38: 1,063 | |
| sp-q-off-2 | 38: 940, 26: 1,100, 2052: 3,077 | |

In speed3 the remaining jumps all fall in windows where the host migrated 60,000-540,000 pages within 3 s (in
speed2, jumps came with as few as 250-4,000); no transparent huge page was migrated in either run
(`thp_migration_success` 0). The residue is what section 2 names: the ~2% of the buffer that fell back to 4 KiB
pages when it was faulted in (Gemma's 15.4 GB buffer: 98.3% AnonHugePages in smaps), and the small pinned buffers.
An attempt to fault the buffer in and `MADV_COLLAPSE` it before the userptr BO is created did not
change that: the host could not supply the huge pages (`thp_collapse_alloc` +16, `thp_collapse_alloc_failed` +51,
the 35B buffer kept 411 MB of 4 KiB pages); dropped.

### Speed (tok/s, mean of 2 requests per kind; greedy = mean generation of 6 short chats)

| Model, prefetch | 6.4.4 ([b8p.md](b8p.md)) p2k / p8k / gen | speed2 p2k / p8k / gen | speed3 p2k / p8k / gen |
| --- | --- | --- | --- |
| Gemma, 3 slots, round 1 / 2 | 451.6 / 426.9 / 33.41; 457.6 / 427.3 / 33.49 | 413.8 / 430.5 / 30.47; 387.3 / 430.4 / 34.35 | 454.3 / 428.2 / 34.22; 451.7 / 429.0 / 34.25 |
| Gemma, 2 slots | 442.9 / 422.6; 447.2 / 422.9 | 455.6 / 428.4; 409.2 / 428.6 | 439.7 / 427.2; 450.5 / 427.7 |
| Gemma, off | 375.7 / 362.1; 381.3 / 362.5 | 379.6 / 355.6; 378.1 / 363.6 | 375.5 / 362.5; 374.6 / 362.5 |
| 35B, 3 slots | 583.2 / 570.3 / 38.27; 587.9 / 573.3 / 38.22 | 583.0 / 575.7 / 39.24; 584.2 / 576.2 / 39.30 | 591.6 / 572.8 / 39.31; 587.7 / 574.0 / 39.22 |
| 35B, 2 slots | 546.2 / 535.3; 546.9 / 536.3 | 564.6 / 549.4; 564.3 / 549.0 | 556.6 / 547.1; 557.4 / 547.3 |
| 35B, off | 474.9 / 462.1; 475.1 / 463.0 | 479.5 / 461.8; 375.7 / 465.0 | 472.8 / 463.1; 474.3 / 463.7 |

speed3's per-request p2k spread: Gemma 3 slots 449.1-458.6, 35B 3 slots 587.4-592.4 (speed2: 317.0-460.3 and
576.7-589.3). Where speed2 had no stall the two agree within about 2% either way (prefetch off Gemma p2k 375 vs
379, 35B 473 vs 480); speed3 loses the stall dips. Against 6.4.4, every speed3 row is above it or within 1.5%
(lowest: Gemma 2 slots round 1 p2k 439.7 vs 442.9, Gemma 3 slots round 2 p2k 451.7 vs 457.6), and generation is
2-3% faster.

## 5. Residual evictions and limits

- Model load time does not depend on the mapping or the stack. Almost all of it is reading the model file into the
  pinned buffer: 78.6 s for the 19.7 GB Qwen3.6 35B file from the array (250 MB/s), 3.8-5.5 s when the file is in
  the page cache, the same on 6.4.4 and on 10.2 with this patch (83-84 s and 8-10 s in all; allocating the buffer
  takes 2.6 s on both). The two means in the table differ because the speed sets alternate two models that each pin
  15-19 GB, so how much of the next file is still cached varies from start to start (the read phase ran 4-80 s);
  the allocation phase, where compaction for the huge pages would show, averaged 4.8 s with this patch and 8.8 s
  without.
- Residual evictions (6 of 132 requests) on a host that compacts this hard. Repeated Gemma runs on R5, stopped
  after three evictions of 0.5 s or more, measured both stacks on a host that had been up for days: 10.2 R5 3 in 24
  minutes (254k pages migrated), 6.4.4 3 in 26 minutes (545k pages); speed the same (gen / p2k / p8k 31.20 / 459.5
  / 431.8 against 30.39 / 457.0 / 429.0). The model buffer stayed 100% transparent huge pages with about 5 MiB of
  4 KiB pages through every stall, so compaction moves other userptr memory of the process. On a freshly booted
  host compaction migrated nothing and no server was evicted in 2.4 hours of requests. With host memory fragmented
  on purpose (35 GiB of 4 KiB pages, every other one freed) compaction ran 6-10 times harder and the stalls were
  rarer (2 in 160 minutes). `GPU_PINNED_MIN_XFER_SIZE=1` (CLR pins pageable copies from 1 MiB, as on 6.4.4) was
  tested as a cause and stalls as well; it is not a fix. The residue is a property of userptr host buffers under
  host compaction on both stacks, not a 10.2 gap. Lowering `vm.compaction_proactiveness` or keeping compaction away
  from pinned pages (`mlock` with `vm.compact_unevictable_allowed=0`) are host settings; a host buffer that
  compaction cannot move would be a design change in ROCR and KFD.
- A forking process with a large pinned buffer pays eviction for copy-on-write again (as on 6.4.4); a workload
  that forks and writes pinned memory a lot can set `HSA_PAGED_MEM_SHARED=1`.

## 6. Upstream report (not filed)

Title: libhsakmt: MAP_SHARED paged host memory gets 4 KiB shmem pages; compaction then evicts all queues (~1 s per
event for large hipHostMalloc buffers)

Since 53ba025a2e ("libhsakmt: Don't use MADV_DONTFORK for paged memory", #356), `fmm_allocate_host_gpu` maps paged
host memory `MAP_ANONYMOUS | MAP_SHARED` and registers it as a userptr BO (`HSA_USERPTR_FOR_PAGED_MEM` default).
A shared anonymous mapping is shmem. With the kernel default `transparent_hugepage/shmem_enabled = never`, the
`MADV_HUGEPAGE` applied to buffers >= 2 MiB has no effect, so the buffer is 4 KiB pages. Memory compaction
(kcompactd, or direct compaction for THP allocations of other processes) migrates such pages; every migration
inside the buffer fires `amdgpu_hmm_invalidate_hsa`, which evicts the userptr BO and all user queues of the
process, and the restore worker revalidates the whole BO.

Observed (Linux 6.18, THP enabled=always, shmem_enabled=never, llama.cpp with an 18.9 GB hipHostMalloc buffer, a
dGPU without retry faults): 18 of 132 requests of a benchmark had 0.9-3.2 s of eviction time
(`/sys/class/kfd/kfd/proc/<pid>/stats_*/evicted_ms`), each with thousands of `pgmigrate_success` in
`/proc/vmstat` in the same window. Mapping the same memory `MAP_PRIVATE` (as before #356) gave the buffer 98%
transparent huge pages and cut that to 6 requests and a quarter of the eviction time; prompt-phase stalls went
from 8 to 0.

#2886 restored `MAP_PRIVATE` for allocation speed and was reverted (#4024) as a workaround; the eviction cost
above is a separate and larger effect. It hits every GPU that takes the userptr path for paged memory (every GPU
not in recoverable-fault mode, i.e. consumer dGPUs by default) on any host with shmem THP off and other THP users.

Possible fixes: map `MAP_PRIVATE` when shmem THP is unavailable (fork children then get a copy-on-write view, the
pre-#356 behaviour for buffers >= 2 MiB, since `MADV_DONTFORK | MADV_HUGEPAGE` was not a valid advice and amounted
to `MADV_HUGEPAGE`); or back the shared mapping with huge-page-capable shmem (memfd with `MFD_HUGETLB`, or a
`huge=` tmpfs); or have KFD keep userptr pages of such BOs unmovable instead of evicting on migration.
