# Runtime layer survey: ROCm 6.4.4 -> TheRock 10.2 (ROCR-Runtime, CLR/HIP, device-libs)

Source survey only. No GPU, no docker, no build. Nothing in the 10.2 clones was modified.
Sources: `workspace/scratch/rocm10/src/rocm-systems` (tag therock-10.2, 43fa692e), `src/llvm-project`
(bdc35841, therock-10.2), `src/TheRock` (9a27442c). 6.4.4 comparison files fetched into
`workspace/scratch/rocm10/src-old/{rocr-644,clr-644}/` (amd_aql_queue.cpp, amd_gpu_agent.cpp, amd_blit_sdma.cpp,
hsa_ext_amd.h, rocvirtual.cpp, flags.hpp at tag rocm-6.4.4). Kernel check read from linux v6.18 kfd_queue.c.
All paths below are relative to `src/rocm-systems/projects/` unless noted. "R" = rocr-runtime/runtime/hsa-runtime,
"C" = clr/rocclr.

Verdict labels: CARRY / RE-PORT / FIXED-UPSTREAM / UNKNOWN as requested. "unverified" = not provable from source.

Note: the repo does NOT preload a stock libhsa. `Dockerfile:1184` is
`ENV LD_PRELOAD=/opt/rocm/lib/libgfx803_sgemm_shim_batched.so` only; grep for libhsa/hsa-runtime64 in Dockerfile*,
start-*.sh, container-args.sh finds nothing. "Stock libhsa" means the 6.4.4 base image's
`libhsa-runtime64.so.1.15.60404` is used unmodified (docs/FINDINGS.md section 4).

---------------------------------------------------------------------------------------------------

## A. Our patches

### A1. patches/clr/clr-gfx8-tc-invalidate-6.4.4.patch (+ .sh, build-clr.sh)

- Bug: gfx7/8 MEC firmware ignores AQL acquire/release scope bits, so a kernel is served stale lines from the
  per-CU vector L1/scalar cache after a recycled address is refilled (rocBLAS probe case 225, batched eigh,
  linalg). Fix publishes a PM4 slot (CS_PARTIAL_FLUSH + ACQUIRE_MEM TCL1|SH_KCACHE + RELEASE_MEM AQL) in its own
  ring slot at 3 sites: every kernel dispatch, `releaseGpuMemoryFence()` (barrier / slot / barrier), event-record
  marker. Flags CLR_GFX8_TC_INVALIDATE, CLR_GFX8_TC_RECORD_FENCE.
- Class: correctness (silent wrong results).
- Is the bug still in 10.2 source? Yes as far as source shows: the only gfx8 cache action in the whole tree is
  ROCr `GpuAgent::InvalidateCodeCaches` (R/core/runtime/amd_gpu_agent.cpp:3482-3542, ACQUIRE_MEM via ExecutePM4 on
  the utility queue). `grep ACQUIRE_MEM|TCL1|CP_COHER` over clr/rocclr finds only profiler counter tables
  (roccounters.cpp:406, palcounters.cpp). The defect itself is firmware, so source cannot prove it is gone; the
  hardware repro below decides.
- Target: C/device/rocm/rocvirtual.cpp: new `VirtualGPU::insertTcFence()` (next to `CompleteAqlSubmission`,
  :1535); call sites `dispatchGenericAqlPacket` (:1542), `releaseGpuMemoryFence` (:2373), `submitMarker`
  (:5327, else branch "Submit a barrier with a cache flushes" ~:5385); rocvirtual.hpp; C/utils/flags.hpp.
- Apply check (`patch -p1 --dry-run`, run from projects/clr): hpp hunk OK (offset 205); cpp hunk 1 (function body)
  "succeeded with fuzz 2 offset 644" but the body is written against the old ring API; cpp hunks 2, 3, 4 FAILED
  (:977 dispatchGenericAqlPacket, :1334 releaseGpuMemoryFence, :3761 submitMarker); flags.hpp hunk FAILED
  (anchor `AMD_DIRECT_DISPATCH` default changed). `git apply --check` with a directory prefix fails the same way.
- Verdict: **RE-PORT**. What drifted:
  1. Ring API. 6.4.4 used `hsa_queue_add_write_index_screlease` + a spin on `read_index`. 10.2 takes slots with
     `ReserveAqlSlots(n)` (rocvirtual.cpp:1474, CAS on write index, stalls itself until the ring has room) and must
     close with `CompleteAqlSubmission(reservation)` (:1536) so `last_aql_packet_slot_` and the
     `OptimizeStreamOrderingBarrier` stream-ordering optimization (:1500, flag `DEBUG_CLR_AQL_BARRIER_OPT` default
     true, utils/flags.hpp:142) stay correct. The old spin loop must go. The slot header must not look like an AQL
     barrier (bit 8 of dword 0; EVENT_WRITE 0x46<<8 and ACQUIRE_MEM 0x58<<8 are clear; add a static_assert).
  2. Packet write path. 10.2 writes AQL packets with `writePacketToRingBuffer` (:1450: MOVDIR64B or non-temporal
     copy + `nontemporalStoreFence()` + `packet_store_release`). Device-memory ring and MOVDIR64B are enabled only
     for gfx94x/gfx125x (rocsettings.cpp:setKernelArgImpl, `aql_device_ring_buf_`), so gfx803 takes the legacy
     system-memory path: write dwords 1..15, `nontemporalStoreFence()`, then `packet_store_release(dst, lo16, hi16)`
     of dword 0.
  3. Site 1 template guard: `dispatchGenericAqlPacket` is now also instantiated for
     `hsa_amd_ext_kernel_dispatch_packet_t` (gfx12.5 only; harmless, but guard on both types).
  4. **Coverage hole: HIP graph replay.** `dispatchAqlPacketBatchFlat` (:1753-2150) copies captured packets into
     the ring in bulk (`ReserveAqlSlots(thisChunk)` :2017, `chunk_size = min(kLead=8, kPeriod)`), so kernel nodes of
     a replayed graph get no fence. 6.4.4's patch covered graphs because replay went through
     `dispatchGenericAqlPacket` one packet at a time. Schaka's header says the same hole exists on their 10.1 and
     measured 0/40 poisoned on one torch CUDAGraph probe (so unproven, not known broken). Closing it means
     interleaving a PM4 slot before each kernel packet while building the flat buffer at capture
     (`dispatchAqlPacket` capture branch :1691-1712 and `validFullHeaders`).
  5. releaseGpuMemoryFence now reads `GetStateFlag(kHasPendingDispatch) || isFenceDirty() || ...` and uses
     `ClearStateFlag(kHasPendingDispatch)` instead of `hasPendingDispatch_` (:2373-2380).
  6. submitMarker has event coalescing (`ShouldCoalesceMarker`, `last_barrier_hw_event_`, :5337-5395). Schaka's
     re-port gates site 3 on `vcmd.coalesceEvent() != 0`. Keep "raw slot only, no barrier, no signal"; our header and
     theirs both record that a barrier at this spot corrupts the marker's signal bookkeeping.
  7. Defaults that moved under us (flags.hpp, 6.4.4 -> 10.2): `AMD_DIRECT_DISPATCH` false -> `IS_LINUX` (:174),
     `ROC_CPU_WAIT_FOR_SIGNAL` true -> false (:185). Our FINDINGS section on SDMA/scratch deadlock sets
     ROC_CPU_WAIT_FOR_SIGNAL=1; on 10.2 that is no longer the default. See B-notes on SDMA below.
  8. Library naming: 10.2 HIP is 7.17 (`projects/hip/VERSION`), so `libamdhip64.so.7`. build-clr.sh hard-codes
     `ROCM_VERSION=6.4.4`, `CLR_COMMIT`, `libamdhip64.so.6.4.<n>` and SONAME `.so.6`; it needs rewriting for TheRock
     (clr is built inside the core super-project). TheRock carries source patches as
     `patches/amd-mainline/rocm-systems/*.patch` applied with `git am` (TheRock/patches/README.md; one existing patch
     as a model); our plain `patch -p1` diffs would be converted to mailbox format.
  9. The L2 direction (sites 2 and 3): 6.4.4 never failed on it because shader copies write through L2 and ROCr has
     no SDMA on gfx8. 10.2 ROCR has no gfx8 SDMA blit either (see B-notes), so the same reasoning holds, but our own
     header records that "ROCm 10.x on the same card showed exactly that (conv output right on the GPU, wrong in
     the host copy, in 64-float blocks)" and that the L1+scalar word alone does not cover it while the TC+TC_WB word
     does. Treat the CP_COHER word for sites 2/3 as OPEN on 10.2 (use L1|K$ first, add TC_ACTION|TC_WB if the
     host-copy probe fails). Unverified.
- Hardware repro to rerun: `probe_rocblas.py` 511 cases (flag on: all pass; `CLR_GFX8_TC_INVALIDATE=0`: stops at
  case 225, rocblas_sgemm_strided_batched m=n=k=8 batch 4); `tools/correctness-suite/pytorch/linalg_check.py`
  204/204; batched fp32 `torch.linalg.eigh` 4x33x33, 300 calls (0 wrong vs ~8/30 without the CS_PARTIAL_FLUSH);
  `tools/tc-staleness` probe/soak/graphprobe/conbrace3/ms3 (conbrace3 = host copy direction); shim bit-identity 46;
  a hipGraph replay probe (new, to test the hole).
- Effort: **M** for sites 1-3 (re-port), plus **M-L** if graph-replay coverage is wanted. Build script: S-M.

### A2. patches/device-libs/ockl-gfx8-signal-returning-atomics-6.4.4.patch (+ build-device-libs.sh)

- Bug: gfx803 executes a no-return system-scope atomic RMW on fine-grained host memory as a plain store of its
  operand, so `__ockl_hsa_signal_{add,sub,and,or,xor}` never change the signal; hostcall's doorbell
  (`__ockl_hsa_signal_add(signal,1,...)`, ockl/src/hostcall_impl.cl:83) never wakes the CLR listener; device
  printf / assert hang. Fix keeps the returned old value (empty asm consumes it when `__oclc_ISA_version < 9000`).
- Class: correctness / hang (diagnostic features: printf, assert, other hostcall services).
- Target: llvm-project/amd/device-libs/ockl/src/hsaqs.cl, the five functions at :94 (add), :102 (and), :110 (or),
  :118 (xor), :135 (sub) still read `AF(long, ..., &s->value, ...)` with the result discarded; `__oclc_ISA_version`
  still available (`oclc.h`, used in the same file :76). CLR's listener still waits on `Condition::Ne`
  (C/device/devhostcall.cpp:431,451), so the failure mode is unchanged.
- Apply check: `git apply --check` from `src/llvm-project` root: **APPLIES** cleanly.
- Verdict: **CARRY**. device-libs still builds a gfx803 ISA-version bitcode (`oclc_isa_version_803`,
  cmake/OCL.cmake:221).
- Repro: a kernel where one lane `printf("x\n")`, then `hipDeviceSynchronize` (1 and 64 printing lanes): must
  print and return hipSuccess; failed `assert()` must print and exit via the trap handler rather than hang. Also
  keeps the existing check that the image's `ockl.bc` contains the patched signal code.
- Effort: **S**. build-device-libs.sh needs the 6.4.4 tag/commit pins replaced; in TheRock device-libs is built
  inside amd-llvm (compiler/), so the patch has to be carried through whichever mechanism TheRock uses for the
  llvm-project submodule (not checked: TheRock/patches only contains an `amd-mainline/rocm-systems` directory today).
- Note: ockl/src/hsaqs.cl store() still contains the legacy-doorbell device-side code (`__oclc_ISA_version >= 9000`
  hardware doorbell else legacy lock path, :155-175), i.e. device-libs still knows legacy doorbells.

(No other patches/ subtree belongs to the runtime layer. patches/llvm is the compiler, not in this survey.)

---------------------------------------------------------------------------------------------------

## B. Schaka runtime patches with no counterpart in ours
(patches/rocm-systems/*.patch, written for rocm-systems release/therock-10.1 commit 7da43026; every claim below
is Schaka's, rechecked only against the 10.2 source. `git apply --check` was run from `src/rocm-systems` root.)

| # | patch | claim | 10.2 source still shows it? | apply on 10.2 | exposed here? | fix or workaround | verdict |
|---|-------|-------|-----------------------------|---------------|---------------|-------------------|---------|
| B1 | hsa-agent-rejects-legacy-doorbell | Polaris reports DoorbellType 1; ROCR drops the agent; legacy doorbell protocol (SW watermark + 32-bit doorbell) deleted | YES, see section C(1) | FAILS (amd_aql_queue.cpp:480 hunk; StoreRelaxed drifted) | certain, card does not exist for HSA without it | source fix (restores code that 6.4.4 still has; AMD engineer's version, they report rocminfo ok on RX 550/470) | RE-PORT (M) |
| B2 | aql-ring-queue-full-workaround | upstream deleted userspace half of KFD's "GFX7/8 AQL ring appears twice its size" contract; every queue above 64 packets fails EINVAL | YES, confirmed (below) | FAILS (depends on B1, amd_aql_queue.* drift) | certain: ROC_AQL_QUEUE_SIZE 16384 would degrade to 64 packets | source fix, matches 6.4.4 behaviour | RE-PORT (M), required |
| B3 | opencl-gfx8-hardcoded-rejection | `Isa::runtimeRocSupported()` rejects every versionMajor 8 for non-HIP; populateOCLDeviceConstants aborts device on image query failure | device.hpp:1600-1604 YES (`if (!IS_HIP && (versionMajor_ == 8)) return false`). rocdevice.cpp:1071+ image-query early returns, YES (code unchanged) | APPLIES clean | HIP: not exposed by the first hunk. Second hunk is reachable from HIP too (rocdevice.cpp:739 runs for HIP) but R only reports 0 image handles when the ISA lacks image support, and gfx8 has an image manager (R/image/image_runtime.cpp:216 default -> ImageManagerKv), so query failure is unproven | source fix | CARRY only if OpenCL/clinfo is wanted; defer for the HIP spike (S) |
| B4 | graph-replay-batch-chunk-deadlock | `kPeriod` (graph batch) not clamped to ring capacity, hangs on 64-packet rings | NO, fixed | n/a | none | n/a | **FIXED-UPSTREAM**: C/device/rocm/rocvirtual.cpp:1833 `const size_t kPeriod = std::min<size_t>(DEBUG_HIP_GRAPH_BATCH_SIZE, sw_queue_size);` plus kLead ramp (:1841, :2010, :2139) and the comment at :2008 "Reserving the full batch up front lets the write index lead the read index by a full ring or more, which the CP cannot tell apart from an empty queue" |
| B5 | graph-replay-queue-size-cap | report doubled ring size without mirror | n/a, self-marked SUPERSEDED/DO NOT APPLY | applies textually, must not be used | n/a | workaround, superseded by B2 | DROP |
| B6 | diag-graph-replay-spin | debug prints in WaitForQueueSlot | diagnostic only | FAILS | n/a | diagnostic | DROP |
| B7 | gfx803-tc-invalidate-acquire-mem | Schaka's equivalent of our A1 (TC + TC_WB word, no CS_PARTIAL_FLUSH, adds the graph caveat) | same as A1 | 3 of 4 cpp hunks apply with offsets, releaseGpuMemoryFence hunk fails (:2439); flags/hpp apply | see A1 | same source fix | use as the shape of the 10.2 port of A1, but ours is stricter (CS_PARTIAL_FLUSH is what cured batched eigh) |
| B8 | va-reuse-defer, -mapping, -noremap | freed VA recycled at once corrupts MIOpen CK reduce; defer FIFO in libhsakmt fmm.c; fragment allocator off | the immediate-recycle code is still there (fmm.c still has the original release path), but see exposure | FAILS (fmm.c:119/209 hunks, flag.h:226 hunk) | **we already decided against it**: FINDINGS section 4 shows the 6.4.4 form page-faulted ("Page not present", GEGLU test, wide GEMM + transposed copy) and that CLR's cache invalidate removes the MIOpen reduce failures. Schaka's own `-mapping`/`-noremap` follow-ups show their version faulting too and then breaking code-object loads (va conflict -> HSA_STATUS_ERROR_OUT_OF_RESOURCES) | defer = workaround of a coherence bug that A1 fixes at the source | **DROP**; env alternative `HSA_DISABLE_FRAGMENT_ALLOCATOR=1` exists in 10.2 (R/core/util/flag.h:232) if a test wants the fragment allocator off |
| B9 | d2h-staged-copy, d2h-null-dsthost, h2d-staged-copy, pinned-release-system-scope | on 10.x, D2H/H2D through pinned/registered host memory faults ("Page not present, write from TC") under alloc/free churn; claim copy-engine host writes drain after completion; also KFD userptr eviction hangs (kernel 7.0) | not testable from source; code paths (rocblit.cpp readBuffer/writeBuffer pinning via getBuffer) still exist | d2h-staged-copy APPLIES, pinned-release-system-scope APPLIES, d2h-null-dsthost FAILS (rocvirtual.cpp:3427), h2d-staged-copy FAILS (rocvirtual.cpp:3435) | UNKNOWN. Their fault reproduced on their 10.0/7.14 stacks with their va-reuse-defer in tree; our 6.4.4 does not show it with stock ROCR. Our host kernel 6.18.57 is not their kernel 7.0.0 (h2d hang) | d2h/h2d staging = workaround (extra copy, hides a copy-engine/host-lifetime race); pinned-release marker scope = plausible source fix of an ordering race | UNKNOWN; do not carry. Re-test on a plain 10.2 build first (pinned D2H churn loop `x.double().cpu()`); if it faults, root-cause, then decide |
| B10 | sdma-doorbell-missing-sfence | add `_mm_sfence()` in SdmaQueue::RingDoorbell | Schaka's own header says inert on WB rings | APPLIES (offset 2) | irrelevant here: no gfx8 SDMA blit exists in 10.2 (see below) | cosmetic | DROP |

B2 confirmation chain (all read, not run): kernel v6.18 `kfd_queue.c:245-252`:
`/* AQL queues on GFX7 and GFX8 appear twice their actual size */ ... expected_queue_size = properties->queue_size / 2;`
then `kfd_queue_buffer_get(... expected_queue_size)` compares against the BO mapping size (kfd_queue.c:204-214;
check skipped when expected size shifts to 0, i.e. only the 4096-byte = 64-packet ring passes). 10.2 userspace
never sets the flag: `MemoryRegion::AllocateDoubleMap` (R/core/inc/memory_region.h:96, "Deprecated:") is
referenced only by `R/core/driver/virtio/amd_kfd_virtio_driver.cpp:244`; `KfdDriver::AllocateMemory`
(R/core/driver/kfd/amd_kfd_driver.cpp:266-330) never sets `AQLQueueMemory`. `AqlQueue::AllocRegisteredRingBuffer`
(R/core/runtime/amd_aql_queue.cpp:595-640) allocates a plain ring `queue_size_pkts*64` bytes, no doubling, and
ComputeRingBufferMin/MaxPkts (:578-596) have no workaround branch. 6.4.4 has all of it
(src-old/rocr-644/amd_aql_queue.cpp:100-112 `queue_full_workaround_`, :570-606 min/max, :735-755 AllocateDoubleMap
and `ring_buf_alloc_bytes_ *= 2`). The libhsakmt half is still present in 10.2
(libhsakmt/src/fmm.c:2408 maps AQL_QUEUE_MEM, :2718 and :3006 double the VA size), so the port is ROCR-only.
Then CLR (C/device/rocm/rocdevice.cpp:3597-3607) halves `queue_size` on each `hsa_amd_queue_create` failure until
64, so on a stock-minus-doorbell build the card would run with a 64-packet ring (63 usable, minus one slot per
dispatch from A1). Schaka measured 64 -> 16384. They also retract their earlier hang theory (README: VRAM clock
marginality, not this); the fix stands on the queue-size evidence alone.
Caveat: they claim the thunk "UNCACHED" flag riding with AQL_QUEUE_MEM is ignored by gmc_v8. Unverified by me.

Other Schaka items in migration notes with no source counterpart: "EOP completion-notification loss" +
`blit-kernel-eop-interrupt-retry` (bounded retry; their own notes record it causing a bus-death reset; do not
carry; the root cause they later give is VBIOS VRAM clock marginality, not firmware) and "ldconfig silently reverting
the patched libamdhip64" (packaging trap: stock `-0000000` duplicates; relevant to our image assembly, not to
source).

### 10.2 runtime differences found that no patch of ours or Schaka's mentions
1. **No gfx8 SDMA blit in 10.2 ROCR.** `GpuAgent::CreateBlitSdma` switch (R/core/runtime/amd_gpu_agent.cpp:877-903)
   has cases 9, 10, 11/12 and `default: assert(false); return nullptr;`. 6.4.4 had a BlitSdmaV3 for gfx7/8.
   `blit_lambda` (:992-1030) makes SDMA opt-in on gfx8 (`use_sdma = major != 8`; `HSA_ENABLE_SDMA=1` forces
   `use_sdma=true`), then on `ret == nullptr` falls through to `CreateBlitKernel` (:1037-1042). So
   `HSA_ENABLE_SDMA=1` (set in our Dockerfile-Ollama) silently becomes a no-op on 10.2 (release build: assert
   compiled out). Consequences: the "ring sdma0 timeout" reset class in FINDINGS goes away; H2D/D2H use shader
   copies (our patched TC fence covers those); any PCIe-rate gain from SDMA is lost. If SDMA matters, a BlitSdmaV3
   would have to be re-ported (L).
2. gfx8 pieces that DID survive in 10.2 ROCR: ISA registry entries gfx801/802/803/805/810 (R/core/runtime/isa.cpp:362-370),
   gfx8 trap handler `kCodeTrapHandler8` (amd_gpu_agent.cpp:357,371; unchanged logic vs 6.4.4 including the
   `TrapHandlerKfdExceptions` path), gfx8 blit shaders `kCodeCopyAligned8/Misaligned8/Fill8` (:384-410, precompiled
   in core/inc/amd_blit_shaders.h:103, not in the CMake TARGET_DEVS list which is gfx900+ only), `ExecutePM4`
   gfx8 branch (amd_aql_queue.cpp:1618-1700), Polaris10/11/12 device IDs in libhsakmt/src/topology.c:181-200,
   legacy doorbell field/lock in `amd_queue_t` (amd_hsa_queue.h:88-89,129-130) and
   `AMD_SIGNAL_KIND_LEGACY_DOORBELL` (amd_hsa_signal.h:55), 4-byte doorbell sizing for gfx<9 in libhsakmt/src/queues.c:42,
   image extension for gfx8 (ImageManagerKv default, image/blit_object_gfx8xx.cpp), `rocm_agent_enumerator`
   Polaris PCI IDs (rocminfo/rocm_agent_enumerator:34-38).
3. TheRock build config has no gfx803 target at all (`grep -ri gfx803 src/TheRock` over cmake/toml/md/py finds
   nothing; targets in cmake/therock_amdgpu_targets.cmake start at gfx900). The runtime layer itself (ROCR, CLR)
   compiles no per-GPU device code for gfx8, so this is a TheRock plumbing task, not a runtime bug.
4. `rocm-systems` hotswap/rocjitsu (R/core/runtime/runtime.cpp:3282-3320; TheRock flag HSA_HOTSWAP_DEFAULT_ON)
   loads only for a gfx1250 A0 agent: not relevant.
5. New CLR requirements on ROCR: `GET_ROCR_SYMBOL` is fatal on a missing symbol (C/device/rocm/rocrctx.hpp:157-162
   returns false from `Hsa::LoadLib`). It needs many entry points absent from 6.4.4's hsa_ext_amd.h
   (hsa_amd_ais_file_read, hsa_amd_svm_discard_batch_async, hsa_amd_memory_async_batch_copy,
   hsa_amd_memory_get_preferred_copy_engine, hsa_amd_portable_export_dmabuf_v2, hsa_amd_vmem_export_fabric_handle;
   grep count 0 each in src-old/rocr-644/hsa_ext_amd.h). `hsa_amd_queue_create` is optional there but CLR's queue
   creation (rocdevice.cpp:3597) calls it unconditionally.

---------------------------------------------------------------------------------------------------

## C. Answers to the four specific questions

### (1) Legacy doorbell types and the minimum change for the card to enumerate in rocminfo

Where the card is dropped: R/core/runtime/amd_gpu_agent.cpp:139-167. `switch (node_props.Capability.ui32.DoorbellType)`
accepts only `case 2`; types 0 and 1 (the comment says Polaris10/11/12 = type 1, Kaveri/Hawaii/Tonga = 0) and any
default throw `HSA_STATUS_ERROR_INVALID_ISA`; `DiscoverGpu` (R/core/runtime/amd_topology.cpp:188-200) catches that
as "Skipping unsupported GPU" and moves on, so rocminfo lists no GPU agent and HIP sees none.
6.4.4 had no such switch (src-old/rocr-644/amd_gpu_agent.cpp has no DoorbellType check).

Enumeration alone (change just that switch to accept 0/1) is NOT enough to dispatch; the minimum set that works
(and restores 6.4.4 behaviour, src-old/rocr-644/amd_aql_queue.cpp:105-170, 290-300, 470-545, 556-563):
 a. amd_gpu_agent.cpp: accept DoorbellType 0 and 1.
 b. inc/amd_hsa_signal.h: add `volatile uint32_t* legacy_hardware_doorbell_ptr` to the signal union (the kind enum
    value `AMD_SIGNAL_KIND_LEGACY_DOORBELL = -2` and `amd_queue_t::max_legacy_doorbell_dispatch_id_plus_1` /
    `legacy_doorbell_lock` already exist).
 c. core/inc/amd_aql_queue.h + core/runtime/amd_aql_queue.cpp: cache `doorbell_type_`; for type != 2 set
    `queue_rsrc.Queue_write_ptr_aql = &amd_queue_.max_legacy_doorbell_dispatch_id_plus_1` (software watermark the CP
    polls) instead of `write_dispatch_id` (10.2 :141); `signal_.kind = AMD_SIGNAL_KIND_LEGACY_DOORBELL` (:154);
    `legacy_hardware_doorbell_ptr = (volatile uint32_t*)queue_rsrc.Queue_DoorBell` (:291 today reads
    `Queue_DoorBell_aql`, a union alias of the same pointer, so a 64-bit store would hit a 4-byte doorbell and
    clobber the neighbouring queue's doorbell); rewrite `StoreRelaxed` (:484-493) with the 6.4.4 body: spinlock on
    `legacy_doorbell_lock`, `legacy_dispatch_id = value + 1`, discard backwards/duplicate values, store watermark,
    then a 32-bit doorbell write (type 1 = dispatch id, type 0 = dword offset); `GetInfo(HSA_AMD_QUEUE_INFO_DOORBELL_ID)`
    (:523) must return `HSA_STATUS_ERROR_INVALID_QUEUE` for legacy (CLR then falls back to
    `hsa_signal_store_screlease(doorbell_signal)`, C/device/rocm/rocvirtual.cpp:1466-1470; the direct-doorbell
    shortcut is off by default, `DEBUG_CLR_DIRECT_DOORBELL=false`, flags.hpp:285). 10.2's StoreRelaxed also has a
    DTIF/DXG branch and `store_fence()`; keep them only on the type-2 side.
 d. Double-mapped ring (B2), otherwise only 64-packet queues can be created on kernel 6.18:
    KfdDriver::AllocateMemory: `kmt_alloc_flags.ui32.AQLQueueMemory = (alloc_flags & AllocateDoubleMap)`;
    AqlQueue: `queue_full_workaround_ = major 7|8`, min 4096 bytes / max halved, allocate the ring with
    `AllocateExecutable | AllocateNonPaged | AllocateDoubleMap`, `ring_buf_alloc_bytes_ *= 2` after allocation,
    legacy type-0 doorbell mask `(1+workaround)*size - 1`, and make sure the metadata-prefetch ring appended to the
    allocation (:597-651) stays zero on gfx8 (it is gated on gfx12.5, :118-121).
 Schaka's `hsa-agent-rejects-legacy-doorbell.patch` is a ready template for a-c (they report rocminfo/clinfo OK on
 RX 550 and RX 470 with it, and credit lucbruni-amd's TheRock fork commit 3d4ad60); `aql-ring-queue-full-workaround.patch`
 for d. Neither applies as is; port against the 6.4.4 files above.
 Assumptions to flag: (i) the 6.4.4 `queue_full_workaround_` code is gated to dGPU double map through
 the KFD flag, but Schaka's header says the 6.4.4 munmap/Windows branches are APU-only; not relevant to the port;
 (ii) combination NonPaged + AQLQueueMemory on a 6.18 kernel is untested by me.

### (2) gfx8 code paths still in CLR 10.2?
Yes, and no device-enumeration rule rejects gfx803 for HIP.
- C/device/device.cpp:109-117: ISA table lists gfx801, gfx801:xnack-/+, gfx802, gfx803, gfx805, gfx810(+xnack) with
  `runtimeRocSupported = true` (first bool after the name) and `{8,0,3}`, wavefront 4 SIMD x 16, LDS 64 KiB.
- C/device/device.hpp:1600-1604: `runtimeRocSupported()` returns false when `!IS_HIP && versionMajor_ == 8` (the only
  gfx8 gate; applies to OpenCL; HIP is unaffected). `rocdevice.cpp:88, :332, :638` consume it.
- C/device/device.cpp:991 `GetMaxStackSize` treats "gfx8" like gfx9 (kMaxStackSize9X).
- C/device/rocm/rocsettings.cpp: no gfx8 branches; gfx803 gets defaults (HostKernelArgs, no device ring, no
  barrier-value packet, no SDMA swap). `setKernelArgImpl` only enables device kernargs/ring for gfx94x/gfx125x.
- C/device/rocm/rocvirtual.cpp:2173-2180 `dispatchCounterAqlPacket` comment on gfx8 PM4 (perf counters only).
- hipamd/src/amd_hsa_elf.hpp:58-61,78: EF_AMDGPU_MACH_AMDGCN_GFX801/2/3/5/810 constants; no HIP-side arch list excludes gfx8.
- `projects/hip` has no gfx8 mentions.
- No gfx803-specific workaround code exists anywhere (no PM4 cache maintenance, no SDMA gating beyond ROCR).
LLVM and device-libs also still support gfx803 (llvm AMDGPU.td:1966 FeatureISAVersion8_0_3; device-libs cmake
`oclc_isa_version_803`).

### (3) Smallest patch set for "one HIP kernel runs and returns the right numbers"
Spike set, in dependency order (ROCR only; CLR and device-libs stock):
  S1 doorbell switch (amd_gpu_agent.cpp) + legacy signal field + AqlQueue doorbell_type_/rsrc/StoreRelaxed/GetInfo (C(1) a-c).
     Alone this lists the agent in rocminfo and can run a trivial kernel on a 64-packet ring.
  S2 double-mapped ring (C(1) d), so CLR's 16384-packet queue can be created; without it CLR's halving loop ends at
     64 packets and a tiny ring makes every later test (graphs, multi-kernel loops) non-representative.
  Both are source fixes taken from 6.4.4 behaviour; 6.4.4 files are in src-old/rocr-644.
Not needed for the first kernel: CLR patches (HIP path does not hit the OpenCL gate; gfx803 is in the ISA table),
the TC fence A1 (a single launch on a fresh buffer cannot see stale L1; but any hipMalloc/hipFree recycle loop,
rocBLAS probe_rocblas.py and MIOpen reductions will), device-libs A2 (only printf/assert), B3 OpenCL patch.
Do NOT start with Schaka's va-reuse-defer / staged-copy patches.
Spike check order: rocminfo lists gfx803 as KERNEL_DISPATCH; hipGetDeviceCount=1; `hipcc --offload-arch=gfx803`
add-kernel with a verify; then A1 and the probe_rocblas.py gate, then A2 and printf.
Risks the spike can hit even with S1-S2 (unverified): AMD_DIRECT_DISPATCH is now on by default (flags.hpp:174);
kernel 6.18 + new `hsa_amd_queue_create` path; metadata/kdq ring is gated to gfx12.5 (ok); trap handler path is the
same as 6.4.4.

### (4) Is there an equivalent of "stock libhsa" on 10.2?
No. Two separate reasons, both from source:
 - 10.2's own stock ROCR rejects the card (C(1)), so "stock" cannot enumerate Polaris. An equivalent choice is a
   minimal-patch build: ROCR 10.2 with only S1+S2 and no va-reuse-defer family, i.e. the same philosophy as our
   current "stock libhsa 1.15.60404 plus CLR fix" choice (FINDINGS section 4: the patched-ROCR form page-faulted).
 - Reusing the 6.4.4 `libhsa-runtime64.so.1.15.60404` under a 10.2 CLR is not possible: CLR's loader treats a
   missing ROCR symbol as fatal (rocrctx.hpp:157-162) and 10.2 CLR requires entry points that the 6.4.4 header
   does not declare (list in B-notes item 5). The reverse (10.2 ROCR under 6.4.4 CLR) is irrelevant to the goal.
 There is also no LD_PRELOAD of libhsa in the repo to replace (Dockerfile:1184 preloads only the SGEMM shim).
 Carry the minimal ROCR patches through TheRock's `patches/amd-mainline/rocm-systems/` (git am) so a TheRock bump
 re-applies them; keep a gate (marker grep) like our .sh drivers.

---------------------------------------------------------------------------------------------------

## D. Summary table of verdicts

| item | verdict | effort |
|------|---------|--------|
| A1 CLR TC-invalidate (sites 1-3) | RE-PORT | M (+M-L graph replay coverage) |
| A2 ockl signal returning atomics | CARRY (applies clean) | S |
| B1 legacy doorbell (ROCR) | RE-PORT, required | M |
| B2 double-mapped AQL ring (ROCR) | RE-PORT, required (else 64-packet queues) | M |
| B3 OpenCL gfx8 rejection / image-query | CARRY only if OpenCL wanted (applies clean) | S |
| B4 graph batch chunk clamp | FIXED-UPSTREAM (rocvirtual.cpp:1833) | - |
| B5, B6, B10 | DROP | - |
| B7 Schaka TC fence | template for A1 only | - |
| B8 va-reuse-defer family | DROP (already rejected on 6.4.4) | - |
| B9 staged copies / pinned release | UNKNOWN, retest on plain 10.2 first | - |
Counts: CARRY 2 (A2, B3 optional), RE-PORT 3 (A1, B1, B2), FIXED-UPSTREAM 1 (B4), UNKNOWN 1 group (B9), DROP 6.

## E. Open questions / unverified
- Whether the gfx803 MEC firmware still ignores acquire/release scope on the 6.18 host with 10.2 (hardware only).
- Whether CP_COHER word L1|K$ is enough for the host-copy direction on 10.2 (sites 2/3).
- Combination KFD AQL_QUEUE_MEM + NonPaged ring on kernel 6.18 for gfx8 (hardware only).
- Whether HSA image-extension init succeeds for gfx803 in 10.2 (B3 second hunk; contingency).
- Whether TheRock can carry llvm-project (device-libs) patches the way it carries rocm-systems ones (patches/ has
  only amd-mainline/rocm-systems); not checked beyond patches/README.md.
- The performance effect of AMD_DIRECT_DISPATCH=true as the new default on gfx8 with PM4 slots in the ring.
- Whether graph-replay (hipGraph, torch CUDAGraph) is in scope for correctness: hole in A1 until closed.
- SDMA on gfx8 is gone in 10.2: confirm nothing in our images depends on HSA_ENABLE_SDMA=1 for speed.
