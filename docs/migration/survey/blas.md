# rocBLAS / Tensile / SGEMM shim / rocSOLVER / rocSPARSE (rocPRIM, hipBLASLt): 6.4.4 -> ROCm 10.2 survey

Source survey only. No GPU, no docker, no builds, no repo edits. Nothing here was run on hardware, so every
"hardware check" below is a TO-DO, not a result.

Tree read: rocm-libraries tag therock-10.2 = commit 8faffed0f978198ccf6fcfbd57e8db6afc83f35f, clone at
workspace/scratch/rocm10/src/rocm-libraries (R = that path below; projects/rocblas = rocBLAS 5.8.0, rocsolver 3.38.0,
rocsparse 5.1.0, Tensile 4.49.0 at shared/tensile). 6.4.4 comparison trees fetched into
workspace/scratch/rocm10/src-old/{rocBLAS-6.4.4 (rocm-6.4.4), Tensile-6.4.4 (commit 7449c7f = rocBLAS 6.4.4's
tensile_tag.txt), rocSOLVER-6.4.4}. All "apply checks" used `git apply --check` / `patch --dry-run` and left the clones unmodified.

Paths abbreviated: RB = R/projects/rocblas, TL = R/shared/tensile/Tensile.

## 0. Headline findings

1. gfx803 is still a first-class Tensile ISA in 10.2 (TL/Common.py:333 SupportedISA starts with (8,0,3);
   TL/Common.py:405 `'gfx803':'r9nano'`; TL/AsmCaps.py:84 has the (8,0,3) block, byte-identical to 6.4.4;
   Tensile host AMDGPU.hpp:58/96/163 + AMDGPU.cpp:74 + PlaceholderLibrary.hpp:42/83). The gfx803 Logic files are
   byte-identical to 6.4.4 (`diff -rq` of asm_full/r9nano, asm_full/hip, asm_lite, hip_full, hip_lite: no differences).
   Nothing has to be regenerated or carried from 6.4.4. rocBLAS's own `TARGET_LIST_ROCM_10.2` (RB/CMakeLists.txt:93)
   omits gfx803, but that list only feeds the "all"/STRINGS property: an explicit `-a gfx803` is checked with
   `rocm_check_target_ids` against the compiler (CMakeLists.txt:146-154). rocSPARSE 10.2 even still lists gfx803 in its
   own default target list (R/projects/rocsparse/CMakeLists.txt:188,197,202).
2. The wgm-miscompute defect is still computed identically: the WGM block in KernelWriterAssembly.py (10.2 line 4224,
   `absWgm = abs(kernel["WorkGroupMapping"])` ... `blockId2`/`sMagicDiv`) is textually identical to 6.4.4 (diffed the block,
   0 differences); SolutionStructs.py:3211-3217 normalisation unchanged. wgm-miscompute.sh still matches 103,741 non-1
   entries in 10.2 (84,343 in 6.4.4), all of them match the sed regex.
3. Only one of our rocBLAS patches needs work: small-gemm-assembly-miscompute.patch does not apply (hunk 2 context
   moved + template signature changed). Schaka's re-diff applies cleanly to 10.2 (verified). That patch is, per our own
   FINDINGS 686-691, a candidate for retirement (cause = stale L1, fixed in CLR), so the decision "carry or drop" comes before the re-port.
4. NEW 10.2 defect for gfx803 that 6.4.4 did not have: rocSOLVER's `WarpSize` constexpr gates on `__GFX9__` only
   (lib_device_helpers.hpp:38-42) while the new DPP reductions are enabled for `__GFX8__` (:1378); LACN2 kernels
   (lapack_device_functions.hpp:3352,3390-3396,3454-3493,3649-3665) index the per-wave partials with `tid % WarpSize`
   (32 on gfx803) so every wave sum is stored twice. Reached only by rocsolver_*gecon (no 6.4.4 counterpart; not by
   hipSOLVER/torch.linalg). Schaka's one-line patch applies cleanly. Details in section 4.
5. Build plumbing breaks in predictable places: ROCm/rocBLAS, rocSOLVER, rocSPARSE standalone repos have no rocm-10.x
   tags (git ls-remote: newest is rocm-7.2.x), so the three `git clone --branch rocm-${ROCM_VERSION}` lines must become a
   sparse clone of rocm-libraries (projects/<lib> + shared); SOVERSIONs changed (librocblas 4.4 -> 5.8, librocsolver 0.4 -> 0.13;
   rocsparse stays 1.0), so every hard-coded `librocblas.so.4.4`, `librocsolver.so.0.4.*` in Dockerfile/scripts is stale.
6. The shim's four interception points keep identical public prototypes in 10.2 (see Q3). Behavioural gap that already
   exists and is not 10.2-specific: MIGraphX always calls `rocblas_gemm_algo_solution_index` (AMDMIGraphX
   src/targets/gpu/gemm_impl.cpp:271,280), which the shim treats as "explicit algo" and passes straight to rocBLAS.

## 1. Answers to the four questions

### Q1. Does Tensile in 10.2 still have gfx803 logic/architecture entry? What exists?

Yes, both. Architecture plumbing (all CONFIRMED by reading):
- TL/Common.py:333 `SupportedISA = [(8,0,3), (9,0,0), ...]`; :405 `architectureMap 'gfx803':'r9nano'`.
- TL/AsmCaps.py:84-127 (8,0,3) caps: same 44 keys/values as 6.4.4 (scripted compare: 0 differences). `HasSMulHi False` (:104),
  `HasDirectToLdsNoDest True`, no MFMA, no packed fp16.
- TL/Common.py GetArchCaps(): only 9.4.x/9.5.0 lines changed; adds `HasDTLx4` (False for gfx803).
- Tensile host: TL/Source/lib/source/AMDGPU.cpp (identical to 6.4.4), AMDGPU.hpp Processor::gfx803=803,
  Serialization/Predicates.hpp:218; rocBLAS side: RB/library/src/handle.cpp:376, tensile_host.cpp:238.
- Tensile CMake: TL/../next-cmake/cmake/TensileSupportedArchitectures.cmake:33 lists "gfx803" (and Source/cmake copy).
- Codegen drift: KernelWriterAssembly.py differs by 538 diff lines, all gfx12/gfx950-driven (syncStr property for gfx12
  `_s_barrier`, ttmp WG-id rehydration, f8 OCP, soffset literal 0 on gfx12). Components/MAC_F32.py: one `s_barrier` ->
  `writer.syncStr`. LocalRead.py/Signature.py: no change. SolutionStructs.py: new DirectToLds-b64 reject (:2627-2631) -
  irrelevant, the r9nano yaml has zero DirectToLds entries (grep). Expectation: ISA803 assembly is unchanged; UNVERIFIED
  until someone diffs generated .s for an ISA803 kernel between a 6.4.4 and a 10.2 build (no GPU needed).
- Logic files that exist for gfx803 or its fallback (RB/library/src/blas3/Tensile/Logic):
  - asm_full/r9nano/: 8 files, r9nano_Cijk_{Ailk,Alik}_{Bjlk,Bljk}_{SB,DB}.yaml (fp32 + fp64 only). asm_lite/r9nano_* = same 8.
  - asm_full/hip/: 108 files (Source/ISA000 fallback for all other types/layouts: H*, HHS, BBS, BSS, I8II, 4xi8II, C*, Z*, S/D too).
  - hip_full/, hip_lite/: fallback sets (ISA000 KLS). All of the above byte-identical to 6.4.4.
  - Rocblas picks `Tensile_LOGIC=asm_full` by default (cmake/build-options.cmake:79); the Dockerfile does not pass -l.
  - Non-r9nano asm files (vega10, vega20, ...) are not selected for gfx803 (architectureMap filter).
- hipBLASLt: no gfx803 logic (`find hipblaslt -iname '*r9nano*'` empty; Logic/asm_full has gfx9xx-gfx12xx dirs only), so it must stay off.
- Tensile build deps changed slightly: requirements.txt = pyyaml, msgpack, joblib, rich (rocBLAS's cmake venv installs them from
  PyPI at configure time, needs network); msgpack found as msgpack-cxx (6.x) or msgpackc-cxx/msgpack (<=5.x) (lib/CMakeLists.txt:93-102).
  Code object version default stays V4 (Common.py:2730 `getCOVFromParam('default') -> 4`).

### Q2. Is the wrong parameter that wgm-miscompute.sh corrects still computed the same way?

Yes. Evidence:
- Generation: `blockId = wg1 / WGM` via `sMagicDiv` with `magicNumberWgm = (1<<31)//absWgm + 1`, `smallNumMagicShift = 31`
  (KernelWriterAssembly.py:4224-4281; `awk` extraction of 6.4.4 vs 10.2: IDENTICAL).
- Parameter flow: SolutionStructs.py:3211-3217 (WGM normalisation: abs for non-Assembly or type Z, -1 -> 1) identical;
  r9nano yaml still carries WGM 8 (61x) and 4 (13x) next to 145x WGM1 (`grep -rh WorkGroupMapping: asm_full/r9nano`); asm_full/hip: 391x8 etc.
- Nothing new gates WGM for gfx803 in codegen.
- Possible deeper root cause (prior art, not verified here): gfx803 has no `s_mul_hi_u32` (AsmCaps.py:104 `HasSMulHi False`), so
  `s_mul_int_64_32` (KernelWriterAssembly.py:17119-17141) uses the vector fallback (`vgprPool.checkOut(2)`, v_mul_hi, v_readfirstlane)
  inside the WGM block; Schaka's tensile-gfx803-fp16-nond16.patch claims it clobbers live v0/v1 because `isInitCodeOptLW`
  (:857) moves the tile-assignment before the kernarg wait, and disables isInitCodeOptLW when HasSMulHi is False. Both pieces
  of code still exist in 10.2 (:857-868 unchanged, :17119 unchanged), so the claim is still checkable. If true it would let us
  restore WGM8 (L2 locality) instead of forcing WGM=1. Only matters for GEMMs that bypass the shim (dgemm, fp16 passthrough,
  MIGraphX algo=1). UNVERIFIED; low priority.

### Q3. Does rocBLAS 10.2 route sgemm/dgemm differently in a way that bypasses or breaks the shim?

Public ABI the shim hooks: UNCHANGED. Scripted compare of the prototype text of rocblas_sgemm, rocblas_gemm_ex,
rocblas_sgemm_strided_batched, rocblas_gemm_strided_batched_ex between R/.../include/internal/rocblas-functions.h (10.2) and
src-old rocBLAS-6.4.4 -> identical md5 for all four. `rocblas_get_stream`, `rocblas_get_pointer_mode` unchanged.
`ROCBLAS_BETA_FEATURES_API` still used in rocblas.h:37. rocblas-types.h dropped f8/bf8 datatypes and `rocblas_computetype`
(removal of gemm_ex3; MIOpen guards it with `MIOPEN_ROCBLAS_VERSION_FLAT < 5000000`, miopen/src/gemm_v2.cpp:36-39, rocBLAS
10.2 is 5.8.0 => MIOpen takes the plain rocblas_gemm_ex path, which the shim intercepts).

Dispatch path in 10.2 (all CONFIRMED by reading):
- runContractionProblem (RB/library/src/tensile_host.cpp:1329): hipBLASLt branch only `#ifdef BUILD_WITH_HIPBLASLT` (:1346-1380);
  with `rmake.py --no_hipblaslt` -> `-DBUILD_WITH_HIPBLASLT=OFF` (rmake.py:540) it is compiled out. Then Tensile (:1382-), whose
  `findBestSolution` is the same call our small-GEMM patch hooks (:1415-1421). If Tensile returns not_implemented, rocBLAS falls
  through to its HIP source GEMM (gemm_templates.cpp:~178-185); existed in 6.4.4 too.
- No gfx803-specific routing exists and no hipBLASLt route is possible for gfx803 (no logic). PyTorch 2.15 also protects itself:
  Context.cpp:575-625 (`blasDefaultBackend` returns Cublaslt only for hipBLASLt-preferred archs, and overrides to hipBLAS on unsupported archs).
  `TORCH_BLAS_PREFER_HIPBLASLT=0` is still honoured (Context.h:548-553); it is now belt-and-braces.
- NEW in 10.2 plain GEMM: gemm_templates.cpp:79-132 routes `batch_count == 1` problems with a unit free dimension to the GEMV
  kernels (`rocblas_use_gemv_in_gemm`). Not reached by shim-handled fp32/fp16 calls; it is reached by dgemm/zgemm/bf16/int8 and by
  every fp32 call when the shim is disabled. These are HIP gemv kernels (warpSize-branching), not Tensile: new code to cover with the GEMM sweep.
- 64-bit (ILP64) entry points (`rocblas_*_64`, src64/) are not intercepted by the shim in either version. hipBLAS 10.2 non-_64 entry points
  call the non-_64 rocBLAS ones (hipblas.cpp), PyTorch calls rocblas_gemm_ex / rocblas_gemm_strided_batched_ex
  (CUDABlas.cpp:592,1100), so the 4 hooks still cover them. UNVERIFIED for third-party users of `_64`.
- Gap (exists in 6.4.4 too, not new): MIGraphX gemm_impl.cpp:271,280 always passes `rocblas_gemm_algo_solution_index` and
  `solution_idx` = 0 by default; the shim's gate `algo != rocblas_gemm_algo_standard || solution_index != 0 -> passthrough`
  (sgemm_shim.cpp, gemm_ex block) sends these to stock rocBLAS (which treats index 0 as default via
  `rocblas_default_solution_index`, include/tensile_host.hpp:56-59, i.e. findBestSolution). So ORT-MIGraphX GEMMs run stock Tensile.
  That is correctness-neutral only if the CLR cache invalidate really cured the stock-GEMM wrongness (FINDINGS 686-691 says yes).
  This is the single most useful A/B: GFX803_SGEMM_SHIM_DISABLE=1 vs shim on the 10.2 build.
- Minor existing hazard: the shim does not look at the handle's device-memory size-query mode; in query mode rocBLAS returns sizes and does not run the GEMM, the shim would launch. Not triggered by PyTorch/MIOpen. SPECULATIVE.
- Ownership of solution indices changed (map_index_rocblas_to_tensile, tensile_host.cpp:631): the shim only handles index 0, nothing to do; repro tools that
  enumerate solutions via rocblas_gemm_ex_get_solutions use returned indices, so they keep working (UNVERIFIED).

### Q4. What do rocSPARSE/rocSOLVER need from the patched compiler in 10.2?

- rocSPARSE: still needs the patched clang. csrsort/coosort are `rocsparse::primitives::segmented_radix_sort_*`
  (rocsparse_csrsort.cpp:62-163) i.e. rocPRIM's segmented radix sort -> stable warp sort, same path as 6.4.4. rocPRIM 10.2 still supports gfx803
  explicitly (config.hpp:147 `ROCPRIM_TARGET_GCN3`, :211-213, config_types.hpp:170,242), so the saturating add/sub-with-literal bug
  can recur in whichever LLVM ships with 10.2. patches/rocsparse/check-clang.sh (compile probe) stays the gate; llvm/0004 must be
  ported to the 10.2 compiler. UNVERIFIED whether rocPRIM 10.2's sort code still contains the offending pattern; the probe + tools/correctness-suite/pytorch/rocsparse_csrsort_check.cpp decide.
  rocPRIM 10.2 headers use `__builtin_amdgcn_processor_is` (config.hpp:158,205-213), a very new builtin; the clang that compiles rocSPARSE
  (patched or not) must have it, or the macro fallback at config.hpp:286 is used. UNVERIFIED which branch is taken.
  Inline asm in rocPRIM has an explicit GCN3 branch (thread_load.hpp:84-113 `flat_load_* ... glc slc`, atomic.hpp ROCPRIM_TARGET_GCN3 block) so assembling for gfx803 is fine.
- rocSPARSE dynamic LDS: 5 `extern __shared__ char` kernels (csrgemm*, sellmv, csrmv_symm). Already compiled with the patched compiler: keep it that way.
- rocSOLVER/rocBLAS: our docs say both were checked built with both compilers and only M0 setup / dynamic LDS offsets differ.
  Re-audit for 10.2: rocSOLVER has 42 `extern __shared__` sites vs 39 in 6.4.4. The new byte-typed ones: roclapack_sytrs.hpp:348
  (`std::byte ldsmem[]`, cast to T*, but no static __shared__ in that kernel => base offset 0, looks safe) and
  rocauxiliary_sb2st_hb2st.hpp:649 (`char s_mem[]` cast to T*, preceded by static `__shared__ T` in inlined device functions at :153/:335/:423: base alignment = sum of static sizes,
  safe unless T=double and the statics are not 8-byte multiples). SPECULATIVE; cheapest answer is to build rocSOLVER with the patched clang like rocSPARSE.
  rocBLAS has only 2 `extern __shared__ rocblas_double_complex` (trsm_kernels.hpp:3196,3305), typed, fine.
- rocSOLVER 10.2 DPP: `__builtin_amdgcn_mov_dpp` and `__builtin_amdgcn_ds_swizzle` (lib_device_helpers.hpp:1405,1421) compile on gfx8; `row_bcast:15/31` (0x142/0x143) exists on GFX8/9; the CDNA branch is taken for gfx803 (:1450). OK in principle; correctness of `reduce_wave_sum` etc. on gfx803 is UNVERIFIED on hardware (only the consumers' WarpSize bug is shown below).
- MFMA kernels are compiled out for gfx803 (`ROCSOLVER_MFMA_ENABLED 0`; specialized/roclapack_gemm_specialized_kernels.hpp:159-185 empty stub kernel, runtime branch on arch name at :246-251 never selects it). No gfx9 intrinsics reach gfx803.
- rocBLAS 10.2 library sources contain no `__builtin_amdgcn_*` and no gfx9-only inline asm (grep): only `__gfx942__/__gfx90a__` guards and `llvm.fma.v2f16` via asm label (utility.hpp:44-46).
- The queue-pointer/`assert`/M0 fixes (patches/llvm 0001-0003) matter only for non-inlined device functions that call `assert`/printf; 10.2 rocBLAS/rocSOLVER were not grepped for device asserts: UNVERIFIED.

## 2. Per-patch verdicts

Legend: CARRY / RE-PORT / FIXED-UPSTREAM / UNKNOWN. Effort S/M/L. "Apply check" = what I ran against the 10.2 clone.

### P1. patches/rocblas/wgm-miscompute.sh  (and Dockerfile lines 163-170)
- What: sed rewrites every `WorkGroupMapping: N` (N != 1) to 1 under `$SRC/library/src/blas3/Tensile/Logic` before Tensile generates kernels. Fails the build if nothing matches or anything remains.
- Bug: gfx803 assembly WGM swizzle is not a bijection; silent wrong GEMMs (WGM8 asm 0/14 correct, WGM1 39/39). Class: correctness.
- Target in 10.2: RB/library/src/blas3/Tensile/Logic/**/*.yaml (1,709 files, 103,741 non-1 entries; r9nano asm_full: 61xWGM8 + 13xWGM4; hip fallback 391 WGM8 in hip_full, 274 in hip_lite).
- Apply check: simulated the script's grep logic (read-only): `total_non1=103741 sed_matches_non1=103741`; `WorkGroupMappingXCC` etc. do not match `WorkGroupMapping:`. Script path `$SRC/library/src/blas3/Tensile/Logic` is right if SRC = R/projects/rocblas.
- Verdict: **CARRY** (S). Change SRC for the monorepo layout only. Alternative equivalent that is not a text rewrite: Schaka's SolutionStructs.py gate (see S1), applies cleanly.
- Hardware check: tools/repros/rocblas_solution_scan.cpp / rocblas_verify_solution.cpp (enumerate rocblas_gemm_ex_get_solutions, run each) for 768x768x3072 plus dgemm/zgemm check; `strings`/nm of built TensileLibrary_*gfx803*.hsaco: zero `ISA803_KLA..._WGM8` kernels (WGM8 inside `ISA000_KLS` fallback kernels is expected and harmless, see 6.4.4 header).
- Note: sed touches every arch's logic, harmless for a one-arch build, ~10 s.

### P2. patches/rocblas/small-gemm-assembly-miscompute.{patch,sh}  (Dockerfile 172-182)
- What: in runContractionProblem prefer the lowest-index HIP source (`_KLS_`) solution for fp32 strided-batched problems with m,n,k <= 8 on gfx803; per-signature cache.
- Bug: assembly kernels returned wrong values for tiny problems. FINDINGS 686-691 now attributes the wrongness to stale L1 (fixed by patches/clr) and says the detour "is not needed"; kept because source kernels are faster there. Class: correctness (historic) / perf.
- Target in 10.2: RB/library/src/tensile_host.cpp, `runContractionProblem<Ti,To,Tc>` else-branch at :1415-1418, includes at :54-58.
- Apply check: `git apply --check --directory=projects/rocblas` -> `error: patch failed: library/src/tensile_host.cpp:46`; `patch -p1 --dry-run -d projects/rocblas` -> hunk 1 OK (offset 6, fuzz 2), **hunk 2 FAILED** at 1179.
- Drift (CONFIRMED): (a) the else body moved 4 columns deeper (6.4.4 tensile_host.cpp:1178-1181 vs 10.2 :1415-1418, now inside try{} inside `if(!hipblaslt_backend)`); (b) template signature collapsed: 6.4.4 `template <typename TiA, typename To, typename Tc, typename TiB, typename TcA, typename TcB>` (tensile_host.hpp:59-64) vs 10.2 `template <typename Ti, typename To = Ti, typename Tc = To>` (include/tensile_host.hpp:76), so the `std::is_same<TiA,float> && std::is_same<TiB,float>` gate does not compile. Members used (prob.m/n/k/batch_count/trans_a/trans_b/strided_batch) and `deviceProp` (:1392) still exist.
- Schaka's re-diff (patches/rocblas/small-gemm-assembly-miscompute.patch in the prior art) fixes both: `git apply --check --directory=projects/rocblas` OK, `patch -p1 --dry-run -d projects/rocblas`: hunk 2 succeeds at offset 39. Only the `Ti` gate and indentation differ from ours. I read both diffs; same logic.
- Driver: our .sh requires `[ -d "$SRC/.git" ]` and uses `git -C $SRC apply`; in a sparse monorepo subdirectory that fails or silently skips (AGENTS.md rule: use `patch -p1` for sparse checkouts; marker check stays). 
- Verdict: **RE-PORT** (S) if kept. Decision first: with the CLR packet in the 10.2 stack, run the ORT tests with and without this patch; if equal, retire it (it adds a mutex + std::map on the hot path of every small GEMM).
- Hardware check: onnxruntime_test_all (96 stock / 16 patched / 12 with strided_batch guard in 6.4.4), tools/tc-staleness/probe_rocblas.py (511 cases), 1x1x1 strided-batched repro.

### P3. patches/rocblas/sgemm-shim/ (original shim, built at /opt/rocm/lib/libgfx803_sgemm_shim.so; Dockerfile 303-312)
- What: first-generation interposer, only rocblas_sgemm/rocblas_gemm_ex; kept "for comparisons only".
- Class: correctness-fix attempt, now A/B tool. Target: public rocBLAS symbols (prototypes identical in 10.2, see Q3).
- Apply check: no source patch; only needs to compile against 10.2 headers (`#include <rocblas/rocblas.h>` still valid; same prototypes). Compile unverified (no build allowed).
- Verdict: **CARRY** (S); candidate to delete (nothing loads it by default).

### P4. patches/sgemm-shim-batched/{gfx803_sgemm.h, sgemm_shim.cpp}  (stage sgemm-shim-builder; ENV LD_PRELOAD)
- What: LD_PRELOAD interposer for rocblas_sgemm, rocblas_gemm_ex, rocblas_sgemm_strided_batched, rocblas_gemm_strided_batched_ex (f32; f16 via fp32 compute; small-n GEMV; padded TN copies). Replaces Tensile GEMMs with HIP kernels (3-4x stock speed on large GEMM, 15-25x on fp16 NT).
- Bug: header attributes it to unzeroed split-K scratch + CAS accumulate; FINDINGS 686-691 attributes the same symptom to stale L1 (fixed in CLR). Today its justification is performance (and fp16 layout slowness), correctness is to be re-proved. Class: perf (+ correctness hedge).
- Target in 10.2: the four public symbols; the shim uses only rocblas_get_stream, rocblas_get_pointer_mode and dlsym(RTLD_NEXT) on the same four. Prototypes: md5-identical to 6.4.4. HIP-side: `__launch_bounds__`, `amdgpu_waves_per_eu`, `__builtin_amdgcn_sched_barrier/fence/wave_barrier`, `__shfl_xor(...,64)` (gfx803_sgemm.h:360-1801) - all exist on gfx8 compilers; no asm.
- Apply check: n/a (built from source). Header-compat compare done; actual compile UNVERIFIED.
- Verdict: **CARRY** (S for build, M for re-verification). Link needs the 10.2 SONAME (`-lrocblas` resolves librocblas.so -> .so.5).
- Risks found: algo=solution_index bypass (Q3); `_64` entry points; size-query mode (Q3).
- Hardware checks to rerun: workspace/scratch/shim_equal.py (46 cases) vs shim-disabled; tools/correctness-suite/fp16_gemm_sweep.py (27 cases); conv_check16; gfx803_unet_check stages 1+2; attention_train_check.py; GFX803_SGEMM_SHIM_VERBOSE=N to confirm interception (the 4 symbol `nm -D` check in the Dockerfile still catches a dead build); A/B GFX803_SGEMM_SHIM_DISABLE=1 on stock 10.2 rocBLAS to learn whether the shim is still needed for correctness.

### P5. patches/rocsolver/build-rocsolver.sh  (Dockerfile rocsolver-builder 475-503; final COPY `librocsolver.so.0.4.*`)
- What: builds rocSOLVER for gfx803 only (the base's librocsolver has no gfx803 code; launches are dropped silently because rocSOLVER ignores launch errors, torch.linalg returns input unchanged then faults).
- Class: build/correctness. Target in 10.2: R/projects/rocsolver.
- Status of each cmake option used (all still exist, rocsolver/CMakeLists.txt): `BUILD_WITH_SPARSE` (:154), `BUILD_CLIENTS_TESTS/BENCHMARKS/SAMPLES` (:155-157), `BUILD_OFFLOAD_COMPRESS` (:164, cmake_dependent), `BUILD_COMPRESSED_DBG` (:162), `AMDGPU_TARGETS` (deprecated path -> GPU_TARGETS at :175-177), find_package(fmt REQUIRED) (:82), find_package(rocprim REQUIRED) (:249; rocPRIM must be installed in the base).
- Launch checking in 10.2: `ROCSOLVER_LAUNCH_KERNEL` (include/rocsolver_logger.hpp:100-123) validates grid/block limits but still calls bare `hipLaunchKernelGGL`; launch errors from a missing code object still pass silently, so the fatbin gate in the script stays essential.
- Drift (CONFIRMED): clone source (standalone repo has no 10.x tag); file name `librocsolver.so.0.4.$suffix` -> SOVERSION is 0.13 (library/CMakeLists.txt:29, rocm_set_soversion at library/src/CMakeLists.txt:491). SONAME check `librocsolver.so.0` should still pass (SONAME = major); read the real name from the built file instead of composing it. Grid size: launch-config check limits grid.y/z to 64*1024.
- Verdict: **RE-PORT** (S). Plus add the WarpSize patch (S2 below) and consider the patched compiler (Q4).
- Hardware check: tools/correctness-suite/pytorch/linalg_check.py (13 torch.linalg routines vs CPU), 204-case recycled-buffer torch.linalg set, batched eigh 4x33x33 x300.

### P6. patches/rocsparse/build-rocsparse.sh  (rocsparse-builder 594-619; final COPY `librocsparse.so.1.0.*`)
- What: builds rocSPARSE for gfx803 with the patched clang; fatbin check including zstd (CCOB) decode.
- Class: build/correctness. Target: R/projects/rocsparse.
- Option status: `BUILD_CLIENTS_*` exist (CMakeLists.txt:76-78). `-DBUILD_FILE_REORG_BACKWARD_COMPATIBILITY=OFF` no longer exists (grep: no occurrence in rocsparse CMake): unused-variable warning only; delete. gfx803 target accepted (rocsparse CMakeLists:188-202). Needs rocPRIM >= 4.0.0 (:234,253) and rocBLAS (BUILD_WITH_ROCBLAS ON by default, :119; the stage copies rocblas-export). Optional roctx (library/CMakeLists.txt:160-191) only warns if absent.
- Drift: clone source; SOVERSION stays 1.0 (CMakeLists.txt:233): final-stage glob `librocsparse.so.1.0.*` is still correct modulo the version-number suffix scheme of the new base (UNVERIFIED).
- 10.2 specifics read: rocsparse_common.hpp:38 `ROCSPARSE_USE_MOVE_DPP` for `__GFX8__||__GFX9__`; builtins `readfirstlane`, `s_sleep`, `s_waitcnt(0)`, `fence` all exist on gfx8; handle takes wavefront size from `properties.warpSize` (common/rocsparse_handle.cpp:57,190). `has_noncoherent_xcd_l2` paths (rocsparse_common.hpp:2850-2880) are for gfx942; gfx803 takes the `agent` acquire branch (SPECULATIVE: cross-workgroup flag kernels csrsv/ilu0/trsv are exactly the kind that depend on L1 behaviour; rerun their tests).
- Verdict: **RE-PORT** (S).
- Hardware check: rocsparse_csrsort_check.cpp (0 wrong rows), sparse_coalesce_check.py, torch.sparse.mm vs CPU; csrsv/ilu0 solves if used.

### P7. patches/rocsparse/check-clang.sh
- What: compile a saturating-subtract probe for gfx803 and fail if the literal fold drops the clamp. Class: build gate.
- Verdict: **CARRY** (S). Default CXX path `/opt/rocm/llvm/bin/clang++` is a parameter; 10.2 toolchain layout (`lib/llvm/bin`, clang version) from the other survey. The grep patterns (`v_subrev_u32_e32 ..., vcc, 0x3e8`, `v_sub_u32_e64 ... clamp`) depend on LLVM codegen and may need updating if the 10.2 compiler schedules differently (the script itself fails loudly if the probe stops testing the fold).

### Dockerfile inline logic (rocblas-builder and neighbours)
| # | Dockerfile lines | What | Class | 10.2 verdict | Effort |
|---|---|---|---|---|---|
| D1 | 156-162 | apt: cmake ninja build-essential pkg-config gfortran ccache libmsgpack-dev wget | build | CARRY; cmake>=3.24.4 (RB CMakeLists:23). msgpack: Tensile finds msgpack-cxx or msgpackc-cxx/msgpack; Schaka needed libmsgpack-cxx-dev + a cmake-config symlink on Ubuntu 26.04 only. Check on our base. | S |
| D2 | 163-167 | `pip3 install pyyaml joblib` | build | CARRY; Tensile 10.2 also wants `msgpack`, `rich` (shared/tensile/requirements.txt), pulled into rocBLAS's own virtualenv from PyPI at configure time (needs network) | S |
| D3 | 169-170 | `git clone --branch rocm-${ROCM_VERSION} ROCm/rocBLAS` | build | **RE-PORT**: no rocm-10.x tag in ROCm/rocBLAS (ls-remote: newest rocm-7.2.4). Need sparse clone of rocm-libraries tag `therock-10.2` with `projects/rocblas` + `shared` (Tensile at shared/tensile is located by `../../shared/tensile`, RB/CMakeLists.txt:213; shared/ctest only for tests, build-options.cmake:108-130) | S |
| D4 | 172-181 | wgm-miscompute.sh | correctness | CARRY (P1) | S |
| D5 | 183-193 | small-gemm patch | correctness/perf | RE-PORT or retire (P2) | S |
| D6 | 195-230 | `python3 ./rmake.py -i -a gfx803 -j N --no_hipblaslt` (no -d, no --cleanup) | build | CARRY: flags exist (rmake.py:49,100,106,133); `-a` forwarded as GPU_TARGETS (:493); `--no_hipblaslt` -> BUILD_WITH_HIPBLASLT=OFF (:540); install prefix still the relative `rocblas-install` (:378). Linux ROCM_PATH defaults to /opt/rocm (:373). Compiler default amdclang++ (toolchain-linux.cmake, identical otherwise): the base must ship `amdclang++` | S |
| D7 | 231-253 | `cp -a rocblas-install/. /opt/rocm/` | build | CARRY if base keeps real /opt/rocm dirs; Schaka had to copy per-directory through readlink (symlinked bin/lib/include/share). Re-check against the 10.2 base layout | S |
| D8 | 254-266 | land build as `librocblas.so.4.4.${suffix}` so the `librocblas.so.4` symlink resolves to it | build | **RE-PORT**: built file is `librocblas.so.5.8` (SOVERSION 5.8, library/CMakeLists.txt:172, SONAME librocblas.so.5); suffix scheme of the 10.2 base unknown (UNVERIFIED), derive from `readlink -f` of the base's librocblas.so.5 instead of composing from ROCM_VERSION | S |
| D9 | 273-285 | find `*TensileLibrary*gfx803*` | build gate | CARRY (10.2 names: TensileLibrary_lazy_gfx803.dat, fallback libs arch-suffixed, TensileCreateLibrary.py:1048-1072) | S |
| D10 | 286-298 | librocblas.so.4 size equals fresh build | build gate | RE-PORT name .so.5 | S |
| D11 | 299-312 | `.hip_fatbin` >= 1 MB | build gate | CARRY | S |
| D12 | 303-312 | original shim hipcc build | correctness aid | CARRY (P3) | S |
| D13 | rocsolver-builder 475-503 | libfmt-dev, clone, script | build | RE-PORT (P5) | S |
| D14 | rocsparse-builder 594-619 | zstd, clone, COPY clang-19, check-clang, script | build | RE-PORT (P6, P7). The `clang-19` file name is a compiler-survey item | S |
| D15 | sgemm-shim-builder 1037-1048 | hipcc build + `nm -D` check of 4 exports | build/correctness | CARRY (P4) | S |
| D16 | final stage 1056-1060 | `COPY librocsolver.so.0.4.*`, `librocsparse.so.1.0.*` | build | RE-PORT names (0.13 / 1.0 + suffix) | S |
| D17 | final-stage ENV 1126-1131 | `TORCH_BLAS_PREFER_HIPBLASLT=0` | correctness | CARRY; redundant on PyTorch 2.15 (Context.cpp:575-625) but harmless. int8 `_int_mm` path (patches/pytorch/gfx803-int8-gemm-rocblas) is a PyTorch-survey item | S |
| D18 | final-stage ENV 1181 | `LD_PRELOAD=/opt/rocm/lib/libgfx803_sgemm_shim_batched.so` | correctness | CARRY (P4) | S |
| D19 | rocblas-builder 143-150 (python-base) | PIP_BREAK_SYSTEM_PACKAGES | build | CARRY | S |

## 3. Tensile/rocBLAS items that are NOT in our patches but matter for the 10.2 build
- N1. Runtime dependency list changed: Tensile venv installs from PyPI during cmake configure (virtualenv.cmake:40-66). Offline builds need a wheel cache.
- N2. `TENSILE_VERSION 4.49.0` + `find_package(Tensile ... EXACT)` is satisfied by the local `shared/tensile` (CMakeLists.txt:196,238; `__version__ = "4.49.0"`). Logic MinimumRequiredVersion entries are <= 4.27.0: compatible (Common.py versionIsCompatible).
- N3. rocBLAS 10.2 builds hip fallback kernels for every dtype on gfx803 via amdclang++ HIP (ISA000 KLS). Their compile for gfx803 is UNVERIFIED; they were built in 6.4.4.
- N4. TheRock's own recipe (math-libs/BLAS/CMakeLists.txt:235-270) hardcodes BUILD_WITH_HIPBLASLT=ON and has no gfx803 target (cmake/therock_amdgpu_targets.cmake: first target gfx900); so we cannot lean on TheRock's rocBLAS build for gfx803, standalone rmake is the route.
- N5. rocBLAS 10.2 changelog "Resolved issues": Level-3 helpers (trsv/trsm/trtri/trmm/gemmt) now propagate internal GEMM/GEMV failures. On gfx803 this can surface previously swallowed failures as non-success statuses; useful for testing.

## 4. rocSOLVER WarpSize defect in 10.2 (new vs 6.4.4)
- 6.4.4: kernels use HIP `warpSize` (rocauxiliary_larfg_specialized_kernels.hpp:74-97 in 6.4.4: `sval[MAX_THDS / warpSize]`, `tid % warpSize`); no `WarpSize` symbol at all (grep: 0 hits).
- 10.2: `WarpSize` constexpr (lib_device_helpers.hpp:38-42): 64 only under `__GFX9__`, else 32. Used for LDS array sizing (harmless, oversized) in larfg, larf, latrd, lange (9 kernels) and, critically, for indexing in LACN2: `if(tid % WarpSize == 0) sval[tid / WarpSize] = sum;` and `for(k = 1; k < min(LACN2_BLOCKSIZE/WarpSize, (n+WarpSize-1)/WarpSize); k++) sum += sval[k]` (lapack_device_functions.hpp:3390-3396 lacn2_jump1, :3484-3493, :3659-3665 lacn2_jump5). `reduce_wave_sum` leaves the full 64-lane sum in every lane (shfl_bcast_T from warpSize-1, lib_device_helpers.hpp:1576), so with WarpSize=32 lane 32 stores wave 0's sum again; n=64 example: lane 0 sum S + sval[1] = S -> 2S. Only consumer: rocauxiliary_gecon.hpp (grep of `lacn2`); `gecon` is not in 6.4.4's public header (grep: 0 hits), i.e. new routine. CONFIRMED by reading; workload impact: none of PyTorch/hipSOLVER paths we know (hipSOLVER has no gecon), so correctness-only for direct rocSOLVER users.
- Patch: Schaka's `#if defined(__GFX9__) || defined(__GFX8__)`. `patch -p1 --dry-run -d projects/rocsolver` OK, `git apply --check --directory=projects/rocsolver` OK.
- Hardware check: rocsolver C API sgecon/dgecon vs LAPACK (needs a tiny C++ probe; torch does not reach it).

## 5. Schaka's rocBLAS / rocSOLVER patches without a counterpart in ours

Prior art directory: workspace/scratch/rocm10/schaka/patches/{rocblas,rocsolver}. All unverified claims; I only checked source state and apply status.

| Schaka item | Claims | 10.2 source shows the problem? | Apply check on 10.2 | Our counterpart |
|---|---|---|---|---|
| S1 wgm-miscompute-source.patch/.sh | Same WGM fix, done in Tensile SolutionStructs.assignDerivedParameters gated on `ISA == (8,0,3)` and `KernelLanguage == "Assembly"`, instead of tree-wide sed. Claims the 518 `_WGM8` names left in fallback libs are ISA000_KLS and harmless | Yes, WGM asm block identical; insertion site SolutionStructs.py:3211-3217 present | `git apply --check` OK at repo root (shared/tensile/Tensile/SolutionStructs.py) | Equivalent to P1; interchangeable. Our sed also zeroes KLS WGM (harmless) |
| S2 tensile-gfx803-fp16-nond16.patch/.sh + r9nano_Cijk_Ailk_Bljk_HB.yaml + TENSILE_GFX803_FP16_TODO.md | Adds `HasD16` cap and an unpacked "halfNoD16" fp16 codegen so Tensile can emit real fp16 asm kernels for gfx803 (HB = half accumulate, non-HPA), fixes MAC_F16_Plain, ResultFileReporter stoi crash; plus WGM-division fix (disable isInitCodeOptLW when HasSMulHi False). Claims 1.3-1.4x over fallback fp16 | Yes: no `HasD16` anywhere in 10.2 Tensile (grep), `HasSMulHi False` + `isInitCodeOptLW` still present | `git apply --check` OK, `patch -p1 --dry-run` all 26+ hunks succeed with offsets <= 13 (AsmCaps.py, Common.py, KernelWriterAssembly.py, Components/MAC_F16.py, client ResultFileReporter.cpp) | None. Our shim already takes fp16 gemm_ex / strided-batched calls with fp32 accumulate. The new Tensile kernels accumulate in fp16 (W4 risk: FINDINGS require fp32 accumulation, MIGraphX patch forces compute fp32). Not recommended; the isInitCodeOptLW half is the only interesting piece (Q2) |
| S3 gfx803_handwritten_gemm_v1/v2_doublebuffer.hip | Standalone fp16-in/fp32-acc HIP GEMM benchmarks (vLLM experiments) | n/a (not rocBLAS source) | n/a | Our shim's kernels already cover this; not needed |
| S4 sgemm-shim strided-batched interceptor (rocm7.14 MIGRATION_NOTES Layer 3) | New `rocblas_gemm_strided_batched_ex` interceptor for max(m,n,k)<=32, gate must not test algo==standard because MIGraphX passes algo=1 | Gap is real in 10.2: gemm_impl.cpp:271,280 passes `rocblas_gemm_algo_solution_index` always. But our shim already intercepts strided_batched(_ex) for ALL sizes with the algo gate | n/a | Ours covers the call but not MIGraphX's algo=1 form (the "easy to get wrong" gate). Consider dropping the algo gate for solution_index==0 (check `rocblas_default_solution_index`), after the A/B in Q3 shows whether MIGraphX GEMMs are wrong on stock |
| S5 rocsolver-wavesize-gfx8.patch/.sh | `WarpSize` must be 64 on `__GFX8__` | Yes (section 4); their ablation found no changed result on torch.linalg (consistent: only gecon reaches it) | OK (patch -p1 and git apply --directory) | None. CARRY as S, trivial |
| S6 small-gemm re-diff | see P2 | n/a | OK | Our P2 needs it |
| S7 docker/rocblas.Dockerfile choices | libmsgpack-cxx-dev + symlinked cmake config (msgpackc-cxx); sparse clone `cmake shared projects/rocblas`; cp per-directory via readlink; `.hip_fatbin` gate; no `.so.N.M.suffix` renaming | Partly (D1, D3, D7, D8) | n/a | Heads-up list used above |

Not found in the prior art (so nothing to compare): any patch to rocSPARSE or hipBLASLt.

## 6. Hardware-check checklist for the roadmap executor (all TO-DO, none run)
1. Build rocBLAS 10.2 gfx803; `find -iname '*TensileLibrary*gfx803*'`; `.hip_fatbin` >= 1 MB; count `ISA803_KLA_*_WGM8` = 0.
2. Optional, no GPU: diff generated ISA803 assembly (.s from `--keep-build-tmp` / KeepBuildTmp) 6.4.4 vs 10.2 for one SB and one DB kernel.
3. rocblas_solution_scan / rocblas_verify_solution at 768x768x3072 (fp32) + dgemm/zgemm + fp16 (all solutions).
4. shim_equal.py (46) with shim vs GFX803_SGEMM_SHIM_DISABLE=1; fp16_gemm_sweep.py (27); conv_check16; gfx803_unet_check 1+2; attention_train_check.py.
5. tc-staleness/probe_rocblas.py (511 cases) with the 10.2 CLR packet on and off, with and without the small-gemm patch.
6. onnxruntime_test_all failure count (6.4.4 baseline: 96 stock / 12 patched).
7. linalg_check.py + recycled-buffer torch.linalg (204 cases) + batched eigh x300; direct sgecon/dgecon probe for the WarpSize fix.
8. rocsparse_csrsort_check.cpp, sparse_coalesce_check.py, check-clang.sh against the 10.2 compiler.
9. MIGraphX path: run an ORT-MIGraphX GEMM/attention test with the shim loaded and VERBOSE logging to see which calls pass through.

## 7. Unverified / open
- Whether the 10.2 compiler (not read here) builds all rocBLAS/rocSOLVER/rocSPARSE gfx803 code objects without errors (rocPRIM's `__builtin_amdgcn_processor_is`, LLVM version, hipcc availability).
- Base-image layout of the 10.2 image (symlinked /opt/rocm dirs, version-suffix naming of shared objects, amdclang++ presence, rocm-cmake, rocPRIM headers).
- Ubuntu package names for msgpack on the chosen base.
- Whether stock 10.2 rocBLAS/Tensile still shows the gfx803 wrong-GEMM symptom without the shim (depends on CLR/runtime port).
- Schaka's v0/v1-clobber root cause of the WGM defect.

## 8. Files read (table)
| File / dir | Result |
|---|---|
| patches/rocblas/{wgm-miscompute.sh, small-gemm-assembly-miscompute.{sh,patch}, sgemm-shim/ (listing)} | read; verdicts P1-P3 |
| patches/sgemm-shim-batched/{sgemm_shim.cpp (head 200 + ex entry points), gfx803_sgemm.h (head 140 + grep of builtins/launch bounds)} | read; no source-level incompatibility found; compile unverified |
| patches/rocsolver/build-rocsolver.sh, patches/rocsparse/{build-rocsparse.sh, check-clang.sh} | read; P5-P7 |
| Dockerfile 139-325, 475-503, 594-621, 1037-1184 | read; D1-D19 |
| docs/FINDINGS.md 535-700 (stale-L1 section), 880-915 (rocSOLVER/rocSPARSE, PyTorch int8), docs/STACK.md 55-125, docs/KERNEL_BUGS.md 1-60,125-145 | read |
| R/projects/rocblas: CMakeLists.txt, rmake.py, toolchain-linux.cmake, cmake/build-options.cmake, library/CMakeLists.txt (SOVERSION), library/src/{CMakeLists.txt, tensile_host.cpp 225-260 + 1150-1500, handle.cpp 360-400, blas3/Tensile/gemm_templates.cpp, include/tensile_host.hpp}, library/include/internal/rocblas-{functions,types}.h, Logic tree diff vs 6.4.4, CHANGELOG.md | read |
| R/shared/tensile/Tensile: Common.py, AsmCaps.py, KernelWriterAssembly.py (WGM, s_mul_int_64_32, isInitCodeOptLW, diffs), SolutionStructs.py (diffs), Components/*, Source/lib AMDGPU.*, TensileCreateLibrary.py (fallback naming), requirements.txt | read |
| R/projects/rocsolver: CMakeLists.txt, library/CMakeLists.txt, lib_device_helpers.hpp, lapack_device_functions.hpp (LACN2), roclapack_gemm_*, rocsolver_logger.hpp, extern __shared__ sites | read |
| R/projects/rocsparse: CMakeLists.txt, rocsparse_common.hpp (DPP/builtins), csrmv_device.h, conversion/rocsparse_csrsort.cpp, handle.cpp | read |
| R/projects/rocprim config.hpp, thread/thread_load.hpp, intrinsics/atomic.hpp | read (gfx803 support confirmed) |
| R/projects/hipblaslt (Logic dirs, CMake, tensilelite Architectures.py) | grep only: no gfx803 logic |
| TheRock math-libs/BLAS/CMakeLists.txt + pre_hooks, cmake/therock_amdgpu_targets.cmake | read; no gfx803 target |
| AMDMIGraphX src/targets/gpu/gemm_impl.cpp; pytorch aten Context.{h,cpp}, CUDABlas.cpp; miopen gemm_v2.cpp; hipblas hipblas.cpp | grep/read for call sites |
| llvm-project (amd subtree only) | grep: gfx803 present in GCNProcessors.td, device-libs tests; compiler not surveyed |
| schaka/patches/rocblas/*, patches/rocsolver/*, docker/rocblas.Dockerfile, docker/rocsolver.Dockerfile, scripts/build/{rocblas,rocsolver,sgemm-shim}.sh, rocm7.14/MIGRATION_NOTES.md Layer 3, docker/sgemm-shim.Dockerfile | read; claims checked against 10.2 source where possible |
| src-old fetched: rocBLAS-6.4.4 (sparse), Tensile-6.4.4 (7449c7f, shallow), rocSOLVER-6.4.4 (shallow) | used for diffs |
