# MIOpen survey: ROCm 6.4.4 line -> ROCm 10.2 (therock-10.2) for gfx803

Source survey only. No GPU, no docker, no builds, no repo edits. Everything below is read from source.

- New tree: `workspace/scratch/rocm10/src/rocm-libraries/projects/miopen` (MIOpen 3.6.2, `rocm_setup_version(VERSION 3.6.2)` at CMakeLists.txt:181; tag `therock-10.2`, commit 8faffed0). All 10.2 paths below are relative to `projects/miopen` unless prefixed.
- Old tree: `workspace/scratch/rocm10/src-old/miopen-644` (tag rocm-6.4.4, 4d17e9a, version 3.4.0, fetched shallow for this survey).
- Apply checks: `git apply --check --directory=projects/miopen` from the rocm-libraries root, plus `patch -p1 --dry-run -F3 -d <miopen>` to see the drift. Nothing was modified.
- "10.2 CHANGELOG" = `projects/miopen/CHANGELOG.md` (section "MIOpen 3.6.2 for ROCm 10.2.0").

## 0. Summary

| Item | Verdict | Effort |
|---|---|---|
| P1 reduce-prod-wrong-identity | CARRY (applies unchanged) | S |
| P2 conv-direct-fwd-grouped-oob | RE-PORT (solver renamed ConvOclDirectFwd -> ConvHipDirectFwd; kernel logic identical; bug still present in the fused kernel) | S |
| P3 winograd-bin-gfx803-disable | FIXED-UPSTREAM (gfx803 removed from both solvers and their kernel sources) | S (drop + verify) |
| P4 winograd-f2x3-hip-gfx803 | RE-PORT (3 context drifts, 1 hunk that lands in the wrong place with fuzz, 1 renamed compile macro) | M |
| P5 winograd-fused-conv-miscompute | FIXED-UPSTREAM (solver deleted) | S (drop + verify) |
| P6 bn-spatial-variant1-unaligned-hw | RE-PORT: forward-training bug still present verbatim; backward partly fixed upstream, but the new code has a NEW bug in the recomputed-statistics (USESAVED==0) loop | S-M |
| E1-E7 Dockerfile inline edits | see section 3: 3 CARRY, 4 RE-PORT, plus 4 new required flags | M (recipe rewrite) |

Counts for the 6 patches: CARRY 1, RE-PORT 3, FIXED-UPSTREAM 2, UNKNOWN 0.

Top risks:
1. `ConvHipWinogradF2x3` registration: the solver.cpp hunk applies with fuzz 3 at the WRONG place (line 707, mid-registry). Committed that way it shifts every later solver id. It must go at the end (after solver.cpp:810).
2. BatchNorm backward, recomputed statistics, H*W >= 4096 and H*W % 4 != 0: upstream's fix introduced a loop that steps `lid << 2` while reading one element per thread (MIOpenBatchNormBwdSpatial.cpp:426). Statistics are wrong. PyTorch always passes saved statistics, so only direct MIOpen callers reach it. (CONFIRMED by reading; not run.)
3. Training weight-gradient (WrW) convolutions lose `ConvOclBwdWrW2` and `ConvOclBwdWrW1x1` (removed, solver.cpp:314-321). On gfx803 only ConvAsmBwdWrW3x3 (fp32), ConvAsmBwdWrW1x1, ConvHipBwdWrW53, GemmWrw* and the naive solver remain. fp16 3x3 WrW is GEMM-only.
4. No gfx803 system find-db any more; the user find-db filename changes with the version (`HIP.3_6_2_...`), so the current `miopen/config/*.ufdb.txt` (3_4_0_4d17e9a-dirty) is not read. Every shape is re-benchmarked once.
5. CMake defaults that break a gfx803 build: `MIOPEN_USE_HIPBLASLT` defaults ON and is REQUIRED if on; `MIOPEN_USE_HIPCONV` defaults ON (needs CMake HIP language, builds gfx950 templates for the gfx803 target; the other project reports a GCC 15 constexpr failure). TheRock has no gfx803 target at all, so MIOpen has to be built standalone from `projects/miopen`.
6. The new cross-arch LightGBM solver ranker scores unseen architectures (gfx803 included) in immediate/AI fallback mode. Its picks on gfx803 are unvalidated. Not a patch target; disable with `MIOPEN_ENABLE_LGBM_SELECTOR=0` or the build option while validating.

Open questions: see section 6.

## 1. Answers to the five questions

### (1) Convolution solvers gfx803 workloads rely on: removed, renamed, gated

What Find picked on this card with the 6.4.4 build (count of winners in `miopen/config/gfx803_36.HIP.3_4_0_4d17e9a-dirty.ufdb.txt`, 515 records, first-ranked solver): ConvHipWinogradF2x3 240, GemmFwd1x1_0_1 149, GemmFwdRest 92, GemmBwd1x1_stride1 28, GemmBwdRest 6. ConvDirectNaiveConvFwd/Bwd appear only as slow alternatives. No WrW record exists (LoRA training freezes conv weights).

| 6.4.4 solver | 10.2 status | Evidence (10.2) | Effect on gfx803 |
|---|---|---|---|
| ConvBinWinogradRxS, ConvBinWinograd3x3U | gfx803 removed (applicable only on gfx900/906/908; fp16 only gfx906/908) | conv_bin_winoRxS.cpp:262-272, conv_bin_wino3x3U.cpp:60-62; CHANGELOG 3.6.2 "Removed the gfx803 code paths and kernel sources from ConvBinWinograd3x3U and ConvBinWinogradRxS"; no gfx8 .inc left in src/kernels (the 6.4.4 `conv_3x3_wheel_alpha_v9_0_15_gfx8.inc` is gone) | Our disable patch is moot. The hang/corruption source is gone upstream. |
| fusion::ConvBinWinogradRxSFused | deleted | solver.cpp:563 `++id; // removed solver fusion::ConvBinWinogradRxSFused`; CHANGELOG "Removed gfx803 convolution solver ConvBinWinogradRxSFused and its kernel sources" | Our narrowing patch is moot. |
| ConvOclDirectFwd, ConvOclDirectFwdFused | renamed ConvHipDirectFwd, fusion::ConvHipDirectFwdFused (HIP kernels, same algorithm); gfx8 allowed | conv_hip_dir2Dfwd.cpp:23-25 `StartsWith(name,"gfx8")\|\|gfx90\|\|gfx103`; solver.cpp:803-808 | Bug still present, see P2. |
| ConvOclDirectFwd1x1, ConvOclDirectFwdGen, ConvOclDirectFwd3x3 | removed, no replacement | solver.cpp:305-309 | Only matters when GEMM is slower; GEMM 1x1 solvers cover 1x1. |
| ConvOclDirectFwd11x11 | renamed ConvHipDirectFwd11x11, gfx8 deliberately excluded | conv_hip_dir2D11x11.cpp:28-33 ("gfx8 is intentionally excluded") | Irrelevant for SDXL. |
| ConvOclBwdWrW2<n>, ConvOclBwdWrW2NonTunable, ConvOclBwdWrW1x1 | removed | solver.cpp:314-321; CHANGELOG 3.5.2 | Training WrW regression risk (see below). |
| ConvOclBwdWrW53 | renamed ConvHipBwdWrW53, gfx8 allowed | conv_hip_dir2D_bwdWrW_53.cpp:48 | Only for 5x5/3x3-ish shapes it supports. |
| ConvAsmBwdWrW3x3, ConvAsmBwdWrW1x1 | unchanged; gfx8 allowed; fp16 3x3 still rejected on gfx8 | conv_asm_dir_BwdWrW3x3.cpp:397-399,454-457; conv_asm_dir_BwdWrW1x1.cpp:482-484 | These plus GemmWrw* are the WrW path. |
| ConvAsm3x3U, ConvAsm1x1U stride 2, 5x10u2v2, 7x7c3 | unchanged gfx8 gating | conv_asm_3x3u.cpp:179, conv_asm_1x1u_stride2.cpp:488 | Unchanged vs 6.4.4. |
| ConvAsm1x1U (stride 1) | gfx90x only in both versions | conv_asm_1x1u.cpp:527-529 | Unchanged. |
| ConvMPBidirectWinograd*, ConvWinograd3x3MultipassWrW | gfx8 rejected (transforms), same as 6.4.4 | conv_MP_bidirectional_winograd.cpp:199-202; conv_multipass_wino3x3WrW.cpp:115,222 | Unchanged. |
| ConvHipImplicitGemm V4R1/V4R4 fwd, BwdDataV1R1, V4R4WrW (non-xdlops, gfx8 listed) | applicable only with exactly 64 CUs | static_ck_common.hpp:53-62 `gfx803 && GetMaxComputeUnits()==64`; 6.4.4 implicitgemm_util.hpp:574-577 identical rule | RX 590 has 36 CUs: never applicable, same as now. |
| ConvHipConv (new, hipconv) | not applicable (registry has no gfx8) | src/hipconv CMake: baseline gfx942, kernels for gfx942/950/1250 | Build it off (section 3). |
| GemmFwd1x1_0_1, GemmFwdRest, GemmBwd1x1_stride1, GemmBwdRest, GemmWrw* | present, same names; NHWC support added; rocBLAS entry points unchanged (rocblas_gemm_ex, rocblas_gemm_strided_batched_ex, `_ex3`) | solvers.hpp:2364-2554; gemm_v2.cpp | The SGEMM shim keeps intercepting the same symbols. |
| ConvDirectNaiveConv* | kept, per-direction kernels, float accumulation, "2-35x" faster (CHANGELOG 3.6.2); naive time-bounded in Find (3.6.0, `MIOPEN_NAIVE_TIMEOUT`) | conv_direct_naive_conv*.cpp | Fallback only; speed up is a plus, correctness needs a sweep. |
| BnFwdTrainingSpatial / BnBwdTrainingSpatial | the Single/Multiple pairs merged into one solver; the gfx8 asm BN backward (`gcnAsmBNBwdTrainSpatial.s`) is gone | solver.cpp:538-543; grep finds no `gcnAsmBNBwd` | See P6. |

WrW detail: with `ConvOclBwdWrW2` gone, fp16 3x3 WrW on gfx803 has GemmWrw* and the naive solver only (asm WrW3x3 rejects fp16 on gfx8). fp32 3x3 pad 1 stride <= 2 and 1x1 stay on the asm solvers. Not measured; treat as a perf check item (see section 5).

Fusion (MIGraphX/ORT ConvActivationFusion): the only fusion solver left that can run on gfx803 is `ConvHipDirectFwdFused` (fp32 only, conv_hip_dir2Dfwd_fused.cpp:80-90). `ConvBiasActivAsm1x1U` is gfx90x only, the Winograd fused solvers are gfx9+/gfx10+ (conv_winoRxS_fused.cpp:157-164), CK is off. Fused 3x3 fp32 convs that used the Winograd fused kernel now use the direct fused HIP kernel, or are not fused.

### (2) Backend and kernel layout

- HIP only. `MIOPEN_BACKEND` choices are `HIP HIPOC HIPNOGPU` (CMakeLists.txt:246-249; default HIP at :196). CHANGELOG 3.6.0: "Removed the OpenCL (OCL) backend". Our `-DMIOPEN_BACKEND=HIP` stays valid.
- Kernel layout: 6.4.4 shipped 60 `.cl` files (e.g. MIOpenConvDirBatchNormActiv.cl, MIOpenBatchNormBwdSpatial.cl); 10.2 ships none (`find src -name '*.cl'` empty). They became HIP C++ `.cpp` kernels (MIOpenConvDirUniHip.cpp, MIOpenConvDirBatchNormActivHip.cpp, MIOpenBatchNormBwdSpatial.cpp, ...). The diff of the converted fused-conv kernel is a mechanical port (get_group_id -> blockIdx etc.), the indexing is unchanged.
- Compiler: `MIOPEN_USE_COMGR` and `MIOPEN_USE_HIPRTC` both default ON and must match (CMakeLists.txt:303-316). Runtime kernels are therefore compiled by hipRTC -> libamd_comgr -> clang's AMDGPU backend. In 6.4.4 the OpenCL kernels also went through comgr (clang `-x cl`). The frontend changes (OpenCL C -> HIP C++), the backend is the same libamd_comgr. The repo's LLVM backend fixes (queue pointer, M0, dynamic LDS alignment, saturating add) act in the backend, so they still cover MIOpen's runtime kernels, provided libhiprtc loads the patched libamd_comgr (STACK.md states the image builds it that way; I did not re-verify it for 10.2).
- Compile macro changed: comgr.cpp:805 defines `-DMIOPEN_HIP_RUNTIME_COMPILE`; the 6.4.4 name `MIOPEN_DONT_USE_HIP_RUNTIME_HEADERS` (6.4.4 comgr.cpp:965) no longer exists. Our F2x3 kernel file guards its `#include <hip/hip_runtime.h>` with the old name (patch line 133+). See P4.
- New hazard in the converted BN kernels: the non-GFX9 reduction path uses `__shfl_down_sync(detail::FULL_MASK, ...)` (reduction_functions.hpp:23, 327-340). The CLR header turns each `*_sync` call into a waterfall loop with `__hip_assert`, which is `__builtin_trap()` unless NDEBUG is defined (hip_assert.h:70-76, amd_warp_sync_functions.h:132-146). All 1024 threads run these calls, so the assert should not fire; whether MIOpen's runtime compile defines NDEBUG: UNVERIFIED. Run the BN sweeps with `AMD_SERIALIZE_KERNEL=3`.
- GFX9-only DPP asm is correctly gated (`MIOPEN_USE_GFX9_DPP` only under `__GFX9__`, default_configurations.hpp:69-76; CHANGELOG 3.6.2 "restricting the Welford reduction's DPP inline assembly to GFX9"), so gfx803 takes the shuffle path (reduction_functions.hpp:354-364). Wave size 64 holds: `miopen_warp_size.hpp:28` treats `__GFX8__` as 64; BN LDS sizing uses `wavesize = gfx10 ? 32 : 64` on the host (backward_spatial.cpp:199).

### (3) find-db / perf-db for gfx803

- No gfx803 databases in 10.2. `ALL_GPU_DATABASES` = gfx900 gfx906 gfx908 gfx90a gfx942 gfx950 gfx1030 gfx1100 gfx1102 gfx1151 gfx1200 gfx1201 (CMakeLists.txt:782); `src/kernels` has no `gfx803*` file (6.4.4 had `gfx803_36/64.HIP.fdb.txt.bz2` and `.OpenCL.` ones); CHANGELOG 3.6.2 "Removed the gfx803 find-database files". There was never a gfx803 kdb or perf-db.
- Miss behaviour: default find mode is DynamicHybrid (`FindMode::Values::Default_`; find_controls.cpp:267 for convolutions, Fast for fusion). On a miss `GetWorkSpaceSize`/Find ask Immediate mode first (AI fallback or WTI ranking). In Hybrid modes a non-`None` fallback falls through to a Normal Find restricted to dynamic solvers (convolution.cpp:408-416 `ctx.use_dynamic_solutions_only = findMode.IsDynamicHybrid(ctx)`). `ConvHipWinogradF2x3` declares `IsDynamic() == true`, so it is still benchmarked. Result goes to the user find-db.
- User db path suffix: `HIP.<major>_<minor>_<patch>_<tweak>` (CMakeLists.txt:647). Version 3.4.0 -> 3.6.2, so the current `miopen/config/*.HIP.3_4_0_4d17e9a-dirty.ufdb.txt` and `miopen/cache/3.4.0.4d17e9a-dirty/` are ignored. The STACK.md rule "delete the user ufdb once after installing a build with the F2x3 solver" is automatically satisfied. Solver names in the file (GemmFwdRest, ConvHipWinogradF2x3, ...) are unchanged, so copying the file to the new suffix would work technically; I do not recommend it (timings were taken under the old GEMM stack and the old kernel set).
- New: AI fallback. `MIOPEN_ENABLE_AI_IMMED_MODE_FALLBACK` and `..._KERNEL_TUNING` default ON (CMakeLists.txt:127-128). TunaNet has models for gfx908/90a/942/950 only (ai_heuristics.cpp:677-706). The new cross-arch LGBM ranker also engages for architectures outside its vocabulary: lgbm_pick.cpp:250-270 scores an unseen gfx_id through the "missing" branch from CU count, wave size, LDS, L2, clock and VRAM (model note `_note_unseen_arch` in src/kernels/lgbm_model_meta.json). Fusion defaults to Fast mode, where this ranking is used directly. `MIOPEN_ENABLE_LGBM_SELECTOR=0` forces WTI (ai_heuristics.cpp:1016). A second LGBM model picks perf-config for tunable solvers (lgbm_pcfg_pick.cpp). Unvalidated on gfx803: either disable (env or `-DMIOPEN_ENABLE_AI_IMMED_MODE_FALLBACK=Off -DMIOPEN_ENABLE_AI_KERNEL_TUNING=Off`, which also drops the frugally-deep/Eigen/FunctionalPlus build dependency) or run the solver sweep with it enabled.

### (4) Hard dependencies and whether they can be off

| Dependency | 10.2 behaviour | gfx803 setting |
|---|---|---|
| composable_kernel | `MIOPEN_USE_COMPOSABLEKERNEL` default On but now only gates the per-arch CK plugin build and CK-header tests. Host registers the CK solvers unconditionally and dlopens `libMIOpenCKGroupedConv_<arch>.so` at handle creation, degrading gracefully when absent (CMakeLists.txt:280-297; ck_impl_lib_loader.cpp:128-149 log a warning). requirements.txt still lists `../composablekernel/`. | `-DMIOPEN_USE_COMPOSABLEKERNEL=Off` (carry). Expect a one-line CK-library-not-found warning per handle (MIOPEN_LOG_W). The CK solvers are not applicable on gfx803 (need xdlops/arch checks). |
| rocMLIR | `MIOPEN_USE_MLIR` default OFF (CMakeLists.txt:538) | carry Off. |
| hipBLASLt | `MIOPEN_USE_HIPBLASLT` default ON when not Windows, then `find_package(hipblaslt REQUIRED)` (CMakeLists.txt:503-511) | MUST pass `-DMIOPEN_USE_HIPBLASLT=Off` (carry). |
| hipDNN | `MIOPEN_ENABLE_HIPDNN_WRAPPER` default OFF (CMakeLists.txt:160); hipDNN is only required when ON | nothing to do; `projects/hipdnn` is not needed. |
| hipconv (vendored) | `MIOPEN_USE_HIPCONV` default ON (CMakeLists.txt:300); builds a CMake `HIP` language project, arch directories gfx942/950/1250 only, compiles their templates for the requested target; with no served GPU it falls back to gfx942 | `-DMIOPEN_USE_HIPCONV=Off`; the stub path is in conv_hipconv.cpp:773-843. The other project reports a constexpr-step static_assert failure with GCC 15 headers when it is on (scratch/rocm10/schaka/scripts/build/miopen.sh, comment). |
| rocBLAS | required (`find_package(rocblas REQUIRED)`, :496) | unchanged; patched rocBLAS + shim as now. |
| rocRAND | `find_package(rocrand REQUIRED)` unconditional (:684); in 6.4.4 it was conditional (old :564) | the image must provide rocRAND headers/libs. |
| boost | no `find_package(Boost)` any more | drop `libboost-*` from the apt line. |
| rocm-cmake | `find_package(ROCmCMakeBuildTools)` (:96) instead of `find_package(ROCM 0.7.3)` | `rocm-cmake` package still needed, check its version provides ROCmCMakeBuildTools. |
| half, sqlite3, bzip2, nlohmann_json, zstd | still needed; `MIOPEN_STANDALONE_BUILD` (default ON when no toolchain file is given, CMakeLists.txt:62-73) fetches missing ones via FetchContent from cmake/ThirdParty.cmake (Eigen, nlohmann_json 3.12, FunctionalPlus, frugally-deep, BZip2, SQLite3 amalgamation, GTest) with pinned hashes | build needs network or pre-fetched copies; cget/install_deps no longer required. |
| C++ | C++20 (CMakeLists.txt:78) | amdclang++ from 10.x is fine; no GCC-15 workaround known to be needed except hipconv. |
| TheRock | no gfx803 in its target lists (`grep gfx803` finds nothing); `ml-libs/CMakeLists.txt` builds MIOpen only for TheRock targets | build `projects/miopen` standalone (as the Dockerfile does today). |

### (5) The other project's MIOpen patches with no counterpart in ours

Files: `workspace/scratch/rocm10/schaka/patches/miopen/` has only `reduce-prod-wrong-identity.patch` (byte-identical to ours) and `winograd-fused-conv-miscompute.patch` (same hunk as ours; header text differs and it adds a "VERIFIED ON HARDWARE 10.0" section: forcing ConvBinWinograd3x3U gave 18/18 shapes right with MIOPEN_DEBUG_FIND_ONLY_SOLVER). Their notes (`rocm7.14/MIGRATION_NOTES.md` "Layer 4: MIOpen") add three claims. Evidence against 10.2:

| Claim | Status in 10.2 |
|---|---|
| "conv-direct-fwd-grouped-oob blocked, ConvOclDirectFwd* removed; unconfirmed whether ConvHipDirectFwd has the same OOB" | Removed: true (solver.cpp:305-309). Same OOB: CONFIRMED present in the fused kernel by reading (see P2): MIOpenConvDirBatchNormActivHip.cpp has no group handling at all. Their image on 7.14/10.x therefore still ships the bug for grouped fused convs on gfx803. |
| "reduce-program-bound-eviction / reduce-kernel-cache-eviction not attempted" | Not needed: in our tree both were dropped, the root cause is the stale vector L1 fixed in CLR (docs/KERNEL_BUGS.md "The ReduceSum kernel-cache mystery"). 10.2 still uses the same dynamic CK reduction kernels (`gridwise_generic_reduction_*_reduce_{all,partial}_dims.cpp` via reducetensor.cpp:426-440). So the dependency is the CLR cache-invalidate patch for 10.2 (another survey); re-run `tools/reduce-harness` (52 shapes). |
| "MIOpen still lists gfx803 in ALL_GPU_DATABASES" (miopen.Dockerfile comment) | False for 10.2 (CMakeLists.txt:782). |
| Their build flags | They add `-DMIOPEN_USE_HIPCONV=Off` and `-Wno-error=#warnings`; both useful (section 3). They do not apply any Winograd-disable patch: moot in 10.2 since gfx803 is removed upstream. |

## 2. Patch-by-patch

### P1 reduce-prod-wrong-identity (`patches/miopen/reduce-prod-wrong-identity.{patch,sh}`)
- What: ReduceCalculation Prod seeds its accumulator with 0 instead of 1, output always 0.
- Class: correctness (generic).
- Target: `src/kernels/MIOpenReduceCalculation.cpp`, kernels `calculationfwdcontiguous` and `calculationparallelfwdcontiguous` (unchanged names).
- 10.2 code: `FLOAT_ACCUM calculation = static_cast<FLOAT_ACCUM>(0);` at MIOpenReduceCalculation.cpp:57 and :99, then `reduce_func<FLOAT_ACCUM, op>{}.calculate(calculation, val)`; `reduce_func<..., Prod>` still multiplies (MIOpenReduceCalculation.hpp:49).
- Apply: `git apply --check --directory=projects/miopen` clean (patch -F3: offset +1).
- Verdict: CARRY. Effort S (copy, adjust sh marker count stays 2).
- Hardware check: `tools/correctness-suite/reduce_sweep.cpp` (miopenReduceCalculationForward PROD vs host, cos == 1); header repro (SUM and PROD over 3D tensor, reducing a non-last axis).

### P2 conv-direct-fwd-grouped-oob (`patches/miopen/conv-direct-fwd-grouped-oob.{patch,sh}`)
- What: reject GroupCount() != 1 in `ConvOclDirectFwd::IsApplicable` so the fused kernel `MIOpenConvUniBatchNormActiv` (out-of-bounds weights read for grouped/depthwise convs) is never selected.
- Class: correctness (crash: GPU page fault attributed with AMD_SERIALIZE_KERNEL=3).
- Target in 10.2: `src/solver/conv/conv_hip_dir2Dfwd.cpp`, `ConvHipDirectFwd::IsApplicable`, group gate at :52 (`if (problem.GetGroupCount() == 1)`); fused solver `ConvHipDirectFwdFused::IsApplicable` (conv_hip_dir2Dfwd_fused.cpp:45-91) delegates to it (:90 `conv::ConvHipDirectFwd{}.IsApplicable`).
- Evidence the bug is still there: the fused kernel `src/kernels/MIOpenConvDirBatchNormActivHip.cpp` has no group macro (`MLO_GROUP_COUNTS`, `MLO_GRPWISE_*` appear only in MIOpenConvDirUniHip.cpp:227-228,561-563,696...). Its weight index is `wei_off = o_map_plane * (MLO_N_INPUTS * MLO_FILTER_SZ)` (:526) and `gbl_we_off = (lcl_o * MLO_N_INPUTS + ...) * MLO_FILTER_SZ ...` (:681), `MLO_N_INPUTS` being the full channel count while a grouped weights tensor holds C/G channels per filter. The diff 6.4.4 `MIOpenConvDirBatchNormActiv.cl` vs 10.2 `...Hip.cpp` shows only the mechanical port, same indexing. CONFIRMED by reading the whole path (solver gate -> kernel). The plain (non-fused) kernel MIOpenConvDirUniHip.cpp does handle groups.
- Apply: path rename only. `sed 's#conv_ocl_dir2Dfwd#conv_hip_dir2Dfwd#g' patch | patch -p1 --dry-run` -> "Hunk #1 succeeded at 48 (offset -22 lines)". `git apply --check` fails as written (file missing).
- Verdict: RE-PORT. Effort S. Rename the file in diff header/sh/marker check, rewrite the comment text (it names the OpenCL solver and kernel names). Option for later (needs hardware validation, not a pure carry): move the group gate into `ConvHipDirectFwdFused::IsApplicable` only, because the broken kernel is the fused one and the plain kernel supports groups; the 6.4.4 patch is broader (rejects grouped plain direct as well) and the blanket form is the safe equivalent of what ships today.
- Hardware check: `tools/repros/miopen_depthwise_fusion_repro.cpp` (K=240 depthwise 3x3, groups=240, first execute faults without the patch; run with `AMD_SERIALIZE_KERNEL=3`), then `tools/repros/clap_churn_repro.py` (40 session churns, ConvActivationFusion on).

### P3 winograd-bin-gfx803-disable (`patches/miopen/winograd-bin-gfx803-disable.{patch,sh}`)
- What: ConvBinWinogradRxS and ConvBinWinograd3x3U not applicable on gfx803 (wheel asm kernels corrupt memory written by the kernel and hang the GPU).
- Class: correctness + crash.
- 10.2: both solvers list only gfx900/906/908 for fp32 (`conv_bin_wino3x3U.cpp:61`: `if(!(name == "gfx900" || name == "gfx906" || name == "gfx908")) return false;`; `conv_bin_winoRxS.cpp:271`: same condition for fp32, `:266` `gfx906||gfx908` for fp16). gfx8 `.inc` kernel sources are deleted (src/kernels lists only gfx9 wheel `.inc`).
- Apply: `git apply --check` fails (hunk 3x3U:60, "patch failed"); `patch -F3` lands both hunks on the new gates, which are already satisfied. Irrelevant.
- Verdict: FIXED-UPSTREAM. Effort S: delete patch + driver + Dockerfile step; keep the check.
- Hardware check: SD1.5 VAE encode std check (docs/FINDINGS.md section 2 "Check": compare `latent_dist.std` GPU vs CPU, 10 encodes) and the 45 min UNet-block replay; `MIOPEN_LOG_LEVEL=6` must never name ConvBinWinograd*; `tools/correctness-suite/conv_solver_sweep.cpp` can confirm with `MIOPEN_DEBUG_FIND_ONLY_SOLVER=ConvBinWinograd3x3U` that the solver reports not applicable.

### P4 winograd-f2x3-hip-gfx803 (`patches/miopen/winograd-f2x3-hip-gfx803.{patch,sh}`)
- What: new solver ConvHipWinogradF2x3: Winograd F(2x2,3x3), 3x3 stride 1 pad 1, fp32/fp16 fwd and bwd-data on gfx8, three HIP transform kernels around one strided-batched rocBLAS GEMM, registered with the Winograd list so Find ranks it against GEMM.
- Class: perf (feature). 240 of 515 user find-db winners on this card are this solver; SD1.5 UNet convs ~2x vs GEMM, LoRA training 10-15% faster.
- Targets in 10.2 (all five integration points still exist):
  - `src/include/miopen/conv/solvers.hpp`: struct goes next to `ConvBinWinogradRxSf2x3g1` (:1602); `ConvSolver`, `GetSolverDbId<>` unchanged.
  - `src/solver.cpp`: registrar must append AFTER the last line `Register(registry, ++id, Primitive::Softmax, softmax::SoftmaxNoncontiguous{}.SolverDbId());` (solver.cpp:810, comment :811-812 says "New solvers should be added to the end").
  - `src/mlo_dir_conv.cpp` `GetWindogradSolvers()` (:98-137): append before `>{};` at :137 (the list now has Transposed* solvers after `ConvWinoRageRxS<2,3>`; the old tail line `ConvWinoFuryRxS<2, 3>>{}` is gone).
  - `src/CMakeLists.txt`: MIOpen_Source list (conv_MP_bidirectional_winograd.cpp at :233), `GPU_BATCHED_TRANSPOSE_KERNEL_HIP` glob (:385) and `MIOPEN_KERNELS` list (:544-551).
  - New kernel file `src/kernels/gpu_winograd_f2x3_kernel/winograd_f2x3_xform.cpp`.
- APIs the solver uses, all present in 10.2: `GemmDescriptor` 17-argument constructor (gemm_v2.hpp:77-93), `CallGemmStridedBatched(handle, desc, A, offA, B, offB, C, offC, GemmBackend_t)` (gemm_v2.hpp:147-155), `ctx.general_compile_options`, `Handle::AccumKernelTime` (handle.hpp:118), `IsProfilingEnabled`, `GetAlphaBetaCase`, `IsTensorsCasted`, `IsLayoutDefault`, `AllTensorsDimsFitIntoInt`, `TensorDescriptor::IsPacked`, `ConvolutionDescriptor::mode/attribute.deterministic`, `MIOPEN_USE_ROCBLAS`/`MIOPEN_BACKEND_HIP` macros. MIOpen still calls the same rocBLAS symbols as 6.4.4 (grep of gemm_v2.cpp), so the SGEMM shim path for the middle GEMM is unchanged.
- Apply check: `git apply --check` fails in 4 files (CMakeLists, solvers.hpp, mlo_dir_conv.cpp, solver.cpp). `patch -F3 --dry-run`: CMakeLists hunks succeed (offsets -39/+4/+28 with fuzz 2 on the third), solvers.hpp fuzz 1 at :1614, mlo_dir_conv.cpp FAILED, solver.cpp "succeeded at 707 with fuzz 3" = wrong place (middle of the registry; do not use -F).
- Required changes (RE-PORT):
  1. Hunk re-do for mlo_dir_conv.cpp and solver.cpp as above.
  2. Kernel guard: the kernel file has `#ifndef MIOPEN_DONT_USE_HIP_RUNTIME_HEADERS #include <hip/hip_runtime.h>`. 10.2 passes `-DMIOPEN_HIP_RUNTIME_COMPILE` instead (comgr.cpp:805; every converted kernel uses `#ifndef MIOPEN_HIP_RUNTIME_COMPILE`, e.g. MIOpenReduceCalculation.cpp:26). With the old name the header would be included under hipRTC where it is not expected. Rename the macro.
  3. Fold the solver id: id changes with the registry tail; the user find-db keys on the solver name, so no db impact. Document that the id is "next after SoftmaxNoncontiguous" so a later upstream rebase does not collide.
  4. Check `IsApplicable` against the new default find path (Transposed* wrappers are for NHWC; ours is NCHW-only via `IsLayoutDefault`, unchanged).
  5. Update the marker check in the .sh (`src/solver.cpp`, `src/mlo_dir_conv.cpp`, `src/include/miopen/conv/solvers.hpp`).
- Verdict: RE-PORT. Effort M (mechanical, but needs the full numeric sweep because compiler and hipRTC changed).
- Hardware check: `tools/correctness-suite/conv_solver_sweep.cpp` forcing the solver (`MIOPEN_DEBUG_FIND_ONLY_SOLVER=ConvHipWinogradF2x3`) over the 17 header shapes fp32 and fp16, fwd and bwd-data, against float64 CPU (expected 7e-7..2.4e-6); `workspace/scratch/fp16/conv_check16.py` (fp16 route); `training/gfx803_unet_check.py` stages 1 and 2; compare Find times against GemmFwdRest (header table). Empty `MIOPEN_USER_DB_PATH` for the run.

### P5 winograd-fused-conv-miscompute (`patches/miopen/winograd-fused-conv-miscompute.{patch,sh}`)
- What: narrow `ConvBinWinogradRxSFused::IsApplicable` to true 3x3 filters (padded 1x1 miscomputed, CLAP encoder cos 0.79-0.86).
- Class: correctness.
- 10.2: solver is deleted: `solver.cpp:563 ++id; // removed solver fusion::ConvBinWinogradRxSFused`; file `src/solver/conv_winoRxS_fused.cpp` holds only `ConvBinWinogradRxSf2x3g1Fused` (gfx9+/gfx10+/gfx11+/gfx12, :157-164). `conv_bin_winoRxS_fused.cpp` does not exist. `git apply --check` fails (no such file).
- Verdict: FIXED-UPSTREAM. Effort S: drop patch + driver + Dockerfile step.
- Hardware check: the CLAP/ORT bisection (`tools/repros/clap_churn_repro.py`, `tools/correctness-suite/model_bisect.py`) with ConvActivationFusion enabled; cos(CPU_EP, ROCM_EP) ~1.0 at the 1x1 node `specialist.backbone.features.2.block.2.0` (C=64, K=24). Note fused convs on gfx803 now map to ConvHipDirectFwdFused (fp32 only) or are unfused; verify performance of the CLAP fp32 graph.

### P6 bn-spatial-variant1-unaligned-hw (`patches/miopen/bn-spatial-variant1-unaligned-hw.{patch,sh}`)
- What: scalar loads when H*W % 4 != 0 in spatial BN variant 1 (NCHW) training forward and backward; correct the backward USESAVED==0 remainder stride.
- Class: correctness (generic; statistics/gradients off by 1e-2..1e-1 at 33x33, 65x65 etc.).
- Targets moved: `.cl` -> `src/kernels/MIOpenBatchNormBwdSpatial.cpp` and `src/kernels/MIOpenBatchNormFwdTrainSpatial.cpp` (templated `MIOpenBatchNorm*SpatialImpl<1,...>` structs). Variant 1 is still chosen for NCHW backward with H*W > 1024 and N*H*W < 32M (common_spatial.hpp:278-285) and for forward when H*W > 1024-ish (same file), so the shapes reach it. `git apply --check` fails (files missing); even with the extension renamed all 5 hunks fail (code rewritten).
- 10.2 state, forward training (`MIOpenBatchNormFwdTrainSpatial.cpp`, struct `<1,...>`): STILL BROKEN. `if constexpr(!mio_config::layout_nhwc && mio_bn_config::hw >= 4096)` at :234 reads `fp_type4 read4 = *(reinterpret_cast<const fp_type4*>(in + index))` at indices `nidx*chw + chwid + hwidx` with `(k + (lid << 2))` stepping over N*H*W (:238-250), no `hw % 4` condition. When hw % 4 != 0 the last vector of a plane crosses into the next channel and the next plane starts misaligned (exactly the header's analysis). The scalar `else` branch (:255-282) already handles NCHW correctly, so the fix is one condition: `... && mio_bn_config::hw % 4 == 0`. The output loops further down are scalar (verified). CONFIRMED by reading.
- 10.2 state, backward (`MIOpenBatchNormBwdSpatial.cpp`, struct `<1,...>` at :346): upstream fixed the dscale/dbias loops (`read_size = hw % 4 == 0 ? 4 : 1`, :353; CHANGELOG 3.5.2 "cross-channel vectorized memory access bug in the backward spatial variant 1 kernel" and 3.6.0 "off-by-stride indexing bug in the backward CalcStats mean/variance remainder loop"). So hunks 1-3 of the patch are obsolete for the USESAVED==1 path (what PyTorch uses).
- NEW upstream bug (not in 6.4.4): in the recompute branch (MIO_BN_USESAVED == 0, `hw >= 4096`) the loop is
  `for(unsigned int k = lid << 2; k < less4; k += grprd)` (:426) with `grprd = grp0 * rd_blk * read_size` (:364). When hw % 4 != 0, `read_size == 1`, so grprd == grp0 while each thread starts at `lid << 2` and reads ONE element: thread lid visits `4*lid + j*grp0`, many positions are read several times and every position not divisible by 4 is never read. Mean/variance are wrong. The remainder block (:434-448) has the same `lid << 2` offset with scalar reads. Only reachable when a caller passes no saved statistics (MIOpenDriver `bnorm -s 0`, or direct API users); PyTorch always saves (docs/FINDINGS.md section 2). Confidence: CONFIRMED by reading the loop; not run. Fix (S): use `lid * read_size` for the start and remainder offset, and `(lid * read_size) < rem4` for the guard; or gate the vector branch on `read_size == 4`.
- Verdict: RE-PORT. Effort S-M: (a) forward: add the `hw % 4 == 0` condition; (b) backward USESAVED==0: fix the stride above; (c) rewrite patch headers/markers (`GFX803_BN_VARIANT1_UNALIGNED_HW`) for the new files; (d) delete hunks already fixed upstream. Note: this is a generic MIOpen bug, not gfx803 specific (AGENTS.md rule 3: draft the upstream report for the user).
- Hardware check: `tools/correctness-suite/bn_sweep.cpp` and `bn_bwd_sweep.cpp` (45 shapes, saved and recomputed statistics, float64 reference), `MIOpenDriver bnorm -F 0 -b 1 -V 1` with `-s 0` and `-s 1` at 33x33, 65x65, 129x129, 65x66, 65x67, 80x80, 100x100 (N=1..4, C=1..64); PyTorch `F.batch_norm(training=True)` forward and backward at 1x16x65x65, 2x16x65x65, 4x16x65x65, 2x3x129x129; "Code object build failed" must not appear in logs. Run with `AMD_SERIALIZE_KERNEL=3` once for the `__shfl_*_sync` question in section 1 (2).

## 3. Dockerfile stage `miopen-builder` inline edits (Dockerfile lines 327-462)

| # | Edit | What / why | Class | 10.2 status | Verdict | Effort |
|---|---|---|---|---|---|---|
| E1 | `git clone --branch rocm-${ROCM_VERSION} ... ROCm/MIOpen.git /miopen-src` (:339-340) | stand-alone repo at tag | build | MIOpen now lives in the monorepo `ROCm/rocm-libraries` `projects/miopen` (tag `therock-10.2`; there is no `rocm-10.2` tag in ROCm/MIOpen as far as this survey fetched). `git apply` drivers check `$SRC/.git`, which a sparse clone of the monorepo satisfies only at the monorepo root. | RE-PORT | S |
| E2 | `grep -v "composable_kernel\|rocMLIR" requirements.txt > requirements-gfx803.txt && cp` (:347-349) | keep cget from pulling CK/rocMLIR | build | requirements.txt still has both lines (`../composablekernel/ -DCMAKE_BUILD_TYPE=Release #composable_kernel`, `ROCm/rocMLIR@rocm-5.5.0 ...`), so the filter still matches; but a sparse clone has no `../composablekernel` path. With `MIOPEN_STANDALONE_BUILD` (default ON without a toolchain file) no cget is needed at all. | RE-PORT (drop, or keep as `sed -i`) | S |
| E3 | `cmake -P install_deps.cmake --minimum --prefix /miopen-deps` (:361) | cget deps | build | install_deps.cmake still exists (venv + cget + rocm-recipes pin d7827046); the other project reports cget crashes under Python >= 3.13 (urllib FancyURLopener) and builds with the uv python 3.12 first in PATH. FetchContent route (cmake/ThirdParty.cmake) replaces it. | RE-PORT | S |
| E4a | `-DGPU_TARGETS=gfx803` | arch | build | still the right variable; also feeds hipconv (off) | CARRY | - |
| E4b | `-DMIOPEN_BACKEND=HIP` | backend | build | valid, default | CARRY | - |
| E4c | `-DMIOPEN_USE_COMPOSABLEKERNEL=Off` | | build | valid (section 1 (4)) | CARRY | - |
| E4d | `-DMIOPEN_USE_MLIR=Off` | | build | default OFF, valid | CARRY | - |
| E4e | `-DMIOPEN_USE_HIPBLASLT=Off` | | build | MANDATORY (default ON + REQUIRED) | CARRY | - |
| E4f | `-DMIOPEN_BUILD_DRIVER=Off`, `-DBUILD_TESTING=Off` | | build | valid. Note: the hardware checks named above (`MIOpenDriver ... -V 1`) need a driver; build one separately with `-DMIOPEN_BUILD_DRIVER=On` outside the image. | CARRY | - |
| E4g | NEW flags needed: `-DMIOPEN_USE_HIPCONV=Off`; consider `-DMIOPEN_ENABLE_AI_IMMED_MODE_FALLBACK=Off -DMIOPEN_ENABLE_AI_KERNEL_TUNING=Off`; `"-DCMAKE_CXX_FLAGS=-Wno-error=#warnings"` if the base image libstdc++ is GCC 15 (other project's finding, unverified here) | | build | new in 10.2 | RE-PORT | S |
| E5 | apt line `cmake ninja-build ... rocm-cmake half libboost-system-dev libboost-filesystem-dev libsqlite3-dev libbz2-dev lbzip2` (:329-333) | host deps | build | boost no longer used by CMake; rocRAND is now a hard requirement; cmake >= 3.25 for ThirdParty.cmake / install_deps (`cmake_minimum_required(VERSION 3.25.2)`) | RE-PORT | S |
| E6 | install of `libMIOpen.so.1.0` over `readlink -f /opt/rocm/lib/libMIOpen.so.1`, size must differ from stock (:441-462) | replace stock lib | build | `MIOpen_SOVERSION 1.0` unchanged (src/CMakeLists.txt:42), so `libMIOpen.so.1` and the MIGraphX/ORT/PyTorch link names still match; the "~380 MB vs ~695 MB" comment will change; the stock 10.2 lib is single-arch-neutral | RE-PORT (update the numbers; keep the "size differs" guard) | S |
| E7 | patch steps ordering comment (patches after install_deps; most settled first) | cache layering | build | patch list shrinks to reduce-prod, grouped OOB, F2x3, BN | RE-PORT | S |

## 4. Suggested execution order for the roadmap

1. Standalone configure of `projects/miopen` with the flag set in E4 (no patches) inside the 10.2 base: proves the recipe, library size, `ldd`, soname.
2. Carry P1, re-port P2 (path rename), apply P6 forward/backward fixes, port P4 with the three integration fixes; drop P3/P5.
3. Sweeps (section 5) before any model test.
4. Find-db: let it regenerate (empty user db), then diff winners against the old 515-record file to spot solver regressions (WrW, fp16).
5. Draft upstream reports for the user (generic bugs): BN fwd variant 1 cross-channel loads, BN bwd USESAVED==0 stride, fused direct conv kernel without group support (not to be filed from this project).

## 5. Hardware checks to rerun (do not run now)

- `tools/correctness-suite`: `conv_solver_sweep.cpp` (per solver via `MIOPEN_DEBUG_FIND_ONLY_SOLVER`), `bn_sweep.cpp`, `bn_bwd_sweep.cpp`, `reduce_sweep.cpp`, `reduce_extreme_sweep.cpp`, `model_bisect.py`; `tools/reduce-harness` (52 shapes, needs the CLR patch).
- `workspace/scratch/fp16/conv_check16.py`, `training/gfx803_unet_check.py` (stages 1 and 2), SD1.5 VAE encode std check, 45 min UNet block replay (hang regression), `tools/repros/miopen_depthwise_fusion_repro.cpp`, `clap_churn_repro.py`.
- New for 10.2: (a) Find on fp16 3x3 WrW shapes (training) and compare with the old GemmWrw/OclBwdWrW2 times; (b) a run with `MIOPEN_ENABLE_LGBM_SELECTOR=0` vs default to see if AI fallback changes solver picks on gfx803 (`MIOPEN_LOG_LEVEL=6`, look for "lgbm: engaged"); (c) `MIOPEN_FIND_MODE=FAST` fusion plan picks on CLAP graph.

## 6. Unverified / open

- Whether hiprtc in the 10.2 image loads the patched libamd_comgr (assumed from STACK.md, not read).
- Whether MIOpen's runtime compile defines NDEBUG (then `__hip_assert` in `*_sync` shuffles vanishes) or not (then a trap is possible if a shuffle is ever reached divergently; BN calls are uniform).
- WrW performance after removing ConvOclBwdWrW2/1x1 on gfx803 (no measurement).
- Behavior of the LGBM selector and LGBM perf-config picker on gfx803 (code read, not exercised); whether disabling them changes picks.
- Whether the ConvHipDirectFwdFused kernel is really fine for non-grouped fp32 on gfx803 (its code is a port; 6.4.4 behaviour validated only for the OpenCL build).
- Performance of fused 3x3 convs after the Winograd fused solver is gone.
- I did not compile anything: the F2x3 API-compat claims are from symbol greps of the 10.2 headers, not a build.
- Build of hipconv with `MIOPEN_USE_HIPCONV=On` for gfx803: not tried; the Off path was read (conv_hipconv.cpp:773-843 stubs).
- No "rocm-10.2" tag in the standalone ROCm/MIOpen repo was checked; the monorepo tag `therock-10.2` is the source used.
