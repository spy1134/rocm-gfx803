# tools/gate/runtime

Hardware probes for the runtime layer of the ROCm 10.2 stack on gfx803 (RX 590): the CLR
cache-maintenance fix (`patches/clr`), device printf (`patches/device-libs`), the legacy doorbell
and double-mapped ring (`patches/rocr`) under several producers and under queue eviction, copies
under allocation churn, pageable host memory, and stock libraries under the rebuilt CLR. They use
HIP only, so they also run on build stages of the image that have no gfx803 PyTorch or rocBLAS; where a probe stands
for one in `tools/tc-staleness` that needs PyTorch or rocBLAS, its header says which.

Each probe exits 0 when clean and 1 when it found what it looks for, so it drops into a script.
`run.sh` builds them in a container without the card and runs one in a fresh container with the
card, then checks the kernel log:

```sh
tools/gate/runtime/run.sh build rocm-gfx803:rocm10.2 OUT
GPU_LOCK=/path/to/gpu.lock tools/gate/runtime/run.sh step rocm-gfx803:rocm10.2 OUT loadpaths-off 600 \
    -e CLR_GFX8_TC_INVALIDATE=0 -- /out/bin/loadpaths
```

`run.sh step` exits with the probe's exit code, or 3 when the kernel log has amdgpu or KFD lines
with fault keywords. Probes that read `/sys/class/kfd/kfd/proc/<pid>` (`mtqueue`, `evict`) need
`--pid=host` so that the process sees its global pid.

## Probes

| file | what it shows | without the fix it covers |
|---|---|---|
| `../../tc-staleness/loadpaths.hip` | stale reads of a recycled 4 KiB buffer per load path and per kernel-entry invalidate | `CLR_GFX8_TC_INVALIDATE=0`: buffer loads with descriptor bit 27 clear and scalar buffer loads read stale data on nearly every trial; with the fix every cell is 0 |
| `splitk.hip` | partial sums of a split-K style atomic accumulation served from L1 to the next kernel (stands for `probe_rocblas.py`, which needs a gfx803 rocBLAS) | `CLR_GFX8_TC_INVALIDATE=0`: wrong elements; with the fix 0 |
| `tcgraph.hip` | the same stale read inside a HIP graph: direct launches against graph replays | `CLR_GFX8_TC_INVALIDATE=0`: both modes stale on nearly every step. CLR's default graph executor copies the captured packets into the ring in bulk, so a fix that only covers single dispatches leaves replays stale; the fix routes gfx7/gfx8 graphs to the per-command executor (`DEBUG_HIP_GRAPH_CLASSIC_PATH=1` selects it on any GPU) |
| `tccross.hip` | host copy of a buffer a kernel just wrote (same stream, and on another stream after an event), and a kernel reader on another stream after an event; 4 KiB, 64 KiB, 1 MiB (stands for `conbrace3.py`, `ms3.py`, `multistream2.py`, `xprobe2.py`) | `CLR_GFX8_TC_INVALIDATE=0`: the cross-stream kernel reader at 4 KiB reads stale data on nearly every trial (larger sizes evict the L1 themselves); host copies stay right, as on 6.4.4 |
| `tcprod.hip` | `CLR_GFX8_TC_PRODUCERS_ONLY` (slot only while a kernel with buffer instructions has no retired slot behind it): lines left by buffer loads, flat loads, flat stores, flat atomics and buffer stores; buffer loads through an MTYPE_NC descriptor (`nc-*`, `xqnc`, `xqlnc`), which the runtime's code scan clears of the slot, against the same rewrite with an MTYPE_NC_NV keeper and a flat reader (`kf-*`, `xqkf`, `xqlkf`); pages from hipMalloc, hipHostMalloc (coherent and not), hipHostRegister and hipMallocManaged; a buffer-load reader and a flat reader with a non-keeper kernel in between; and cross-stream readers ordered by an event without a slot or by a host flag, on 2 or 8 streams, with or without queue eviction (`TCPROD_EVICT=1`) | `CLR_GFX8_TC_INVALIDATE=0`: every cell but the flat-store, flat-atomic and MTYPE_NC ones reads stale data on nearly every trial (those show that flat stores, flat atomics and MTYPE_NC buffer loads leave no line a later dispatch can read stale; the `kf-*` cells are their controls) |
| `rtcprintf.hip` | which ockl a hiprtc (comgr) compilation links: writes the code object of a printf kernel for disassembly, no card needed | a no-return `flat_atomic_add_x2` means printf in runtime-compiled kernels hangs |
| `imgcheck.sh` | which file each rebuilt runtime library and `ockl.bc` resolves to in an image, stock twins anywhere in the image, patch markers; no card needed | exit 1 on a twin or a missing marker |
| `copychurn.hip` | H2D, kernel, D2H through pinned, registered and pageable host memory, sync and stream-ordered, sizes 4 KiB to 8 MiB, with allocations recycled around them | a fault or a wrong element |
| `hostcall.hip` | device printf from 1 lane and from 64 lanes, three launches each | with a stock `ockl.bc` the program never returns from the second launch: run it under `timeout` |
| `mtqueue.hip` | 16 host threads launching onto one stream, and 16 streams on 4 hardware queues | lost or doubled launches |
| `evict.hip` | kernels launched while KFD evicts and restores the process's queues (userptr invalidation through `madvise(MADV_DONTNEED)` on registered memory) | lost or replayed launches after a restore; exits 1 as well when KFD recorded no eviction |
| `pageable.hip` | what HIP returns for pageable host memory (attributes, device-kind copies, prefetch, advise); `kernel` mode also dereferences a malloc pointer in a kernel, which is a GPU page fault on gfx803 | compare two runtimes line by line |
| `stockload.hip` | stock libraries of the base image (rocBLAS, hipBLASLt, MIOpen, rocRAND, rocFFT, ...) open and create a handle under the rebuilt CLR | compare with the stock CLR line by line |

Run each cache probe twice, once with `CLR_GFX8_TC_INVALIDATE=0` as the control: a probe that
does not fail with the knob off cannot show the fix at work.
