# Compiler survey: our gfx8 LLVM patches vs ROCm 10.2 (tag therock-10.2)

Source only. No builds, no GPU. The clone was not modified (`git status` clean after `patch --dry-run`).

## 0. Base versions

| | 6.4.4 | 10.2 |
|---|---|---|
| llvm-project | ROCm/llvm-project `rocm-6.4.4`, d366fa84, LLVM 19 | `therock-10.2`, HEAD bdc35841 (2026-10-13), `cmake/Modules/LLVMVersion.cmake:4-7` = LLVM 24.0.0git |
| default code object | v5 (from memory of LLVM 19, unverified for the fork) | COV6: `llvm/lib/Target/AMDGPU/Utils/AMDGPUBaseInfo.cpp:36-38` `DefaultAMDHSACodeObjectVersion ... init(AMDHSA_COV6)` |
| how built | our `patches/llvm/build-llvm.sh` (sparse clone, `patch -p1`) | TheRock `compiler/CMakeLists.txt`; `compiler/amd-llvm` is a submodule (empty in the clone). TheRock applies patches with `git am` from `patches/<tag>/<project>/*.patch` (`TheRock/patches/README.md`; today only `patches/amd-mainline/rocm-systems/` exists), or it can be built by us from `llvm-project` directly. Our patches are plain diffs, not `git am` mbox format. |

Jump = 5 LLVM majors. `revert_patches.txt` at the repo root shows the AMD fork reverting upstream "Remove xnack and sramecc subtarget features (#212792)". That change is in the release notes (`llvm/docs/ReleaseNotes.md:217`) but is reverted in this fork, so ignore it for gfx803 (gfx803 has no xnack feature anyway; only gfx801 `FeatureXNACKOnOffModes`, `AMDGPU.td:1960`).

## 1. gfx803 is still accepted

- `llvm/lib/Target/AMDGPU/GCNProcessors.td:98-103`: `GFX803 : AMDGPUProcessorModel<"gfx803", SIQuarterSpeedModel, FeatureISAVersion8_0_3.Features, [8,0,3]>` with aliases `fiji`, `polaris10`, `polaris11`.
- `AMDGPU.td:1966` `FeatureISAVersion8_0_3`; `AMDGPU.td:1726` `FeatureVolcanicIslands` generation still defined; ELF machine `EF_AMDGPU_MACH_AMDGCN_GFX803` in `llvm/include/llvm/BinaryFormat/ELF.h`; `AMDGPUUsage.rst:409` lists gfx803 as rocm-amdhsa. The target parser is now generated from the .td (no literal "gfx803" in `TargetParser/`).
- comgr: `amd/comgr/test-lit/parse-isa-name.c:2` still tests `amdgcn-amd-amdhsa--gfx803` SUCCESS.
- device-libs: `amd/device-libs/cmake/OCL.cmake:221` still builds `oclc_isa_version_803`.
- OPEN, not a compiler question: TheRock's own target list (`TheRock/cmake/therock_amdgpu_targets.cmake`) starts at gfx900 and contains no gfx803. The `amd-llvm` subproject is declared `USE_DIST_AMDGPU_TARGETS`. Whether TheRock's build of LLVM/device-libs/comgr/hipcc-driver blocks gfx803 (e.g. refuses `--offload-arch=gfx803` in HIP/CLR, rocr ISA tables) is a runtime/CLR question for the other surveys. The LLVM backend itself accepts gfx803.
- Verdict: yes, `-mcpu=gfx803` is accepted by LLVM 24 / this fork. Not run (no build): unverified by execution.

## 2. Per-patch verdicts

Apply check: `patch -p1 -d workspace/scratch/rocm10/src/llvm-project --dry-run < patch` (the patches use `patch -p1`).

### 0001-amdgpu-callee-implicit-kernarg.patch  -> RE-PORT (bug present, trivial drift), effort S

- Miscompile: `SITargetLowering::loadImplicitKernelArgument` builds the pointer with `lowerKernArgParameterPtr`, which in a non-kernel has no KERNARG_SEGMENT_PTR and returns the bare constant offset, so a callee does `s_mov_b64 s[6:7], 0xc8; s_load_dwordx2 s[0:1], s[6:7]` (queue ptr for s_trap) and loads private/shared aperture bases from 0xc0/0xc4.
- Target in 10.2: `llvm/lib/Target/AMDGPU/SIISelLowering.cpp:9274-9286` (function `loadImplicitKernelArgument`); callers: `lowerTrapHsaQueuePtr` (9288-9298, COV5+ path), `getBaseSegmentAperture` (~9476-9477, `loadImplicitKernelArgument(DAG, MVT::i32, DL, Align(4), Param)` when COV>=5 and no aperture regs; gfx803 has no aperture regs). Quoted bug:
  ```
  uint64_t Offset = getImplicitParameterOffset(MF, Param);
  SDValue Ptr = lowerKernArgParameterPtr(DAG, DL, DAG.getEntryNode(), Offset);
  ```
  and `lowerKernArgParameterPtr` (2539-2561): `if (!InputPtrReg) return DAG.getConstant(Offset, SL, PtrVT);`
- Upstream: same code in llvm/llvm-project `main` today (fetched `SIISelLowering.cpp` from main: lines 9310-9321 identical). Not fixed upstream.
- Drift: hunk fails at the context. The function now ends with `MachinePointerInfo PtrInfo = getKernargSegmentPtrInfo(...)` and `PtrInfo.getWithOffset(Offset)`; there is no local `Info`. The patch's added `getPreloadedValue(DAG, *Info, PtrVT, IMPLICIT_ARG_PTR)` still exists with that signature (`SIISelLowering.cpp:2794`), `getImplicitParameterOffset(MF, FIRST_IMPLICIT)` exists (`AMDGPUISelLowering.cpp:6026`), and `getImplicitArgPtr` (2563-2567) is still the same bare-offset form. The memory-operand PtrInfo should probably keep the kernarg-segment pseudo source value; a re-port should keep `getKernargSegmentPtrInfo` and add the `IMPLICIT_ARG_PTR` branch for `!Info->isEntryFunction()`.
- AMDGPUAttributor in 10.2 still keeps IMPLICIT_ARG_PTR live for queue_ptr users (`AMDGPUAttributor.cpp:96-107, 539-569`), so the callee gets s[8:9].
- GlobalISel path (`AMDGPULegalizerInfo.cpp:2475, 6419, 7935`) has the same pattern; unchanged by us; HIP selects with SelectionDAG (not re-verified for 10.2 default; `AMDGPUTargetMachine.cpp:1758-1762` shows SDAG is still the default pipeline unless -global-isel).
- Apply check: `Hunk #1 FAILED at 6884` (SIISelLowering.cpp).
- Reproducer to rerun on the card: noinline `__device__` function that calls `__builtin_trap()` or stores the address of a local to a global (PyTorch `torch.maximum(fp16, fp32)` at 1000 / 1052672 / 1048577 elements; failed `assert()` -> HSA_STATUS_ERROR_EXCEPTION, no VM fault).
- No-card check (llc): probe in `build-llvm.sh` (HIP file with noinline `callee` using `__shared__`) compiled with `--offload-arch=gfx803 --offload-device-only -S`; look for `s_load_dword sN, s[8:9], 0xc4` (good) vs `s_mov_b64 s[..], 0xc4` then `s_load_dword` (bug). Equivalent .ll: non-kernel function (`define void @f()` default CC), `addrspacecast ptr addrspace(3) @lds to ptr`, `!{i32 7, !"amdhsa_code_object_version", i32 600}` module flag, `llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx803`. Note default COV is now 6, so the probe tests COV6; `build-llvm.sh` check should also run once with `-mcode-object-version=5` if any consumer still uses 5.

### 0002-amdgpu-gfx8-flat-lds-m0.patch  -> RE-PORT (bug present, drift in 2 hunks), effort S-M

- Miscompile: FLAT load/store/atomic through a generic pointer that lands in LDS is range-checked against M0 on gfx6-8; ISel glues `s_mov_b32 m0,-1` only for LOCAL/REGION address-space accesses, so a flat access runs with whatever M0 holds, and the access is dropped (stores lost, loads 0).
- Targets in 10.2:
  - `AMDGPUISelDAGToDAG.cpp:456-470` `glueCopyToM0LDSInit`: still `if (AS == LOCAL_ADDRESS) {...ldsRequiresM0Init...} else if (AS == REGION_ADDRESS) {...}`; no FLAT arm. (Now uses `getSignedTargetConstant(-1, ...)`: that is the context drift in hunk 1.) Upstream main identical (fetched, lines 509-521).
  - `FLATInstructions.td:81`: `// TODO: M0 if it could possibly access LDS (before gfx9? only)?` followed by `let Uses = !if(is_flat_global, [EXEC], [EXEC, FLAT_SCR])`: M0 is still not an operand of FLAT instructions. Still present on upstream main (line 81).
  - `SIFixSGPRCopies.cpp`: the class method is now `SIFixSGPRCopies::run(MachineFunction &MF)` (line 627, new-PM port; was `runOnMachineFunction`). The merge call `hoistAndMergeSGPRInits(AMDGPU::M0, ...)` at 812-813 is still there and is now preceded by `while (!Relegalize.empty()) TII->legalizeOperands(...)`, which is the context that drifted. `ST`, `TII`, `TRI`, `MRI` are all in scope (lines 632-635). `isFLATGlobal`/`isFLATScratch` are static helpers (`SIInstrInfo.h:726,734`).
  - GlobalISel `AMDGPUInstructionSelector::initM0` (3123-3135) also only handles LOCAL/REGION; unchanged by us.
- Apply check: `Hunk #1 FAILED at 413` (DAGToDAG) and `Hunk #1 FAILED at 774` (FixSGPRCopies).
- Reproducer: noinline `lds_slot(int i)` returning pointer into `__shared__ int a[64]`, `*lds_slot(t)=v; __syncthreads(); x=*lds_slot(63-t)`; 64/64 values must read back (all 0 without the fix). Also PyTorch fp16/fp32 mixed ops (once 0001 is in, the callee stops faulting and returns zeros without 0002).
- llc check: noinline function returning `getelementptr` into an addrspace(3) global as a flat pointer, store in the kernel; expect `s_mov_b32 m0, -1` before `flat_store_dword`. In the unpatched build there is none (M0 may be set earlier only if other DS ops exist).
- Risk to rerun: M0 merge/hoist (`hoistAndMergeSGPRInits`) interplay: the patch's implicit M0 use is the load-bearing part; re-check with a kernel where the glued init sits behind a call.

### 0003-amdgpu-gfx8-dynamic-lds-align.patch  -> RE-PORT (bug present; file renamed), effort M

- Miscompile (not an instruction pattern; allocation): `extern __shared__ char shmem[]` is placed right after static LDS at the dynamic variable's own alignment (1 for char). gfx8 has no unaligned DS access, so CUDA-style casts to `unsigned` hit the aligned-down address (fp16 `torch.mode` returns an index). Passes: `AMDGPULowerModuleLDS` (representative dynamic variable) and the ISel-time allocator `setDynLDSAlign`.
- Targets in 10.2:
  - `AMDGPUMachineFunction.{h,cpp}` was renamed `AMDGPUMachineFunctionInfo.{h,cpp}` (class `AMDGPUMachineFunctionInfo`; the patch's 2 hunks in `AMDGPUMachineFunction.cpp/.h` find no file). `setDynLDSAlign` at `AMDGPUMachineFunctionInfo.cpp:216-229`: `Align Alignment = DL.getValueOrABITypeAlignment(GV.getAlign(), GV.getValueType()); if (Alignment <= DynLDSAlign) return; LDSSize = alignTo(StaticLDSSize, Alignment);`, the `std::max(MinDynLDSAlign, ...)` is absent. Member `DynLDSAlign` at `AMDGPUMachineFunctionInfo.h:47`. Upstream main identical (fetched).
  - `AMDGPULowerModuleLDSPass.cpp:806-847` `buildRepresentativeDynamicLDSInstance`: `Align MaxDynamicAlignment(1);` still there; call site at 874-875 `buildRepresentativeDynamicLDSInstance(M, LDSUsesInfo, func)`; param type is now `GVUsesInfoTy` (patch context says `LDSUsesInfoTy`), which breaks hunk context but not logic. `TM.getSubtarget<GCNSubtarget>(*func)` must still be reachable in that scope: not checked (unverified).
  - `SIMachineFunctionInfo.cpp:48-60` constructor now has `IsWholeWaveFunction` in the init list; `ST` is a local alias `const GCNSubtarget &ST = *STI;` (line 58). `hasUnalignedDSAccessEnabled()` still exists (`GCNSubtarget.h:339`). gfx9+ list `FeatureUnalignedDSAccess` (`AMDGPU.td:1766,1797,1832,1863`), VI does not (the VI feature list at 1726-1748 has `FeatureUnalignedBufferAccess` only), so the rule still hits exactly gfx8 and older.
  - A sibling consumer: the yaml MIR serialisation of `DynLDSAlign` (`SIMachineFunctionInfo.cpp:730,784`) is unaffected.
- Apply check: `can't find file AMDGPUMachineFunction.h` (skipped), `Hunk #1 FAILED at 44` (SIMachineFunctionInfo.cpp). The LowerModuleLDS and MachineFunction.cpp hunks were not reported as applying cleanly either (dry-run output truncated by the interactive prompt for the missing file); treat as 4 of 4 need rework.
- Reproducer: the `hipcc -O2 --offload-arch=gfx803` kernel in the patch header with `T=__half`; expected `out[0]` = mode, bug gives 5.96e-05 (0x03E8). Also PyTorch `torch.mode` of `[1,2,2,3,3,3,0.5]` fp16 = 3.
- llc check: kernel with a 2-byte static `addrspace(3)` global plus `@dyn = external addrspace(3) global [0 x i8], align 1` accessed as i32 (`store i32 ... getelementptr (i8, ptr addrspace(3) @dyn, i64 0)`), with `llc -mcpu=gfx803`: the `ds_write_b32` base address is the static size (2) without the patch, 16 with it; `.amdhsa_group_segment_fixed_size` also moves. Needs the `!absolute_symbol` handling of LowerModuleLDS if run through `opt -passes=amdgpu-lower-module-lds` first; run `llc` alone for the simple case.

### 0004-amdgpu-gfx8-carry-add-sub-clamp.patch  -> RE-PORT (bug present, one-hunk drift), effort S

- Miscompile: `llvm.usub.sat.i32(x, 1000)` / `uadd.sat` on gfx8 is selected as `V_SUB_CO_U32_e64 ... clamp`; `SIFoldOperands::tryAddToFoldList` folds the 32-bit literal by shrinking to the VOP2 form (`getVOPe32`), which has no clamp bit, giving `v_subrev_u32_e32 v, vcc, 0x3e8, v` and wrapping.
- Target in 10.2: `SIFoldOperands.cpp:980-1003`:
  ```
  if (!OpToFold.isOperandLegal(*TII, *MI, CommuteOpNo)) {
    if ((Opc != AMDGPU::V_ADD_CO_U32_e64 && Opc != AMDGPU::V_SUB_CO_U32_e64 &&
         Opc != AMDGPU::V_SUBREV_CO_U32_e64) || // FIXME
        (!OpToFold.isImm() && !OpToFold.isFI() && !OpToFold.isGlobal())) {
      TII->commuteInstruction(*MI, false, OpNo, CommuteOpNo);
      return false;
    }
    ...
    Op32 = AMDGPU::getVOPe32(MaybeCommutedOpc);
  ```
  Shrink is performed later at 668-678 (`TII->buildShrunkInst(*MI, Op32)`) with no clamp check. Upstream main still has the same code (fetched; lines 1012-1019). Drift: `OpToFold` is now a `FoldableDef` object (`OpToFold.isImm()` etc.; `OpToFold.isOperandLegal(*TII,*MI,CommuteOpNo)`, was `MachineOperand *`), and the hunk's context line changed (`OpToFold->isImm()` vs `OpToFold.isImm()`). The fix itself (`|| TII->hasModifiersSet(*MI, AMDGPU::OpName::clamp)`) still compiles: `SIInstrInfo.h:1415 hasModifiersSet` exists.
- Apply check: `Hunk #1 FAILED at 578`.
- Reproducer: `tools/correctness-suite/pytorch/rocprim_merge_sort_repro.hip` and `rocsparse_csrsort_check.cpp`; `__builtin_elementwise_sub_sat(5u,1000u)` must give 0.
- llc check (best card-free test, no GPU needed): `llc -mtriple=amdgcn-amd-amdhsa -mcpu=gfx803 -O2` on `%r = call i32 @llvm.usub.sat.i32(i32 %x, i32 1000)`; bug = `v_subrev_u32_e32 v, vcc, 0x3e8, v` (or `v_sub_u32_e32`) with no `clamp`; good = `s_movk_i32 s, 0x3e8` + `v_subrev_co_u32_e64 ... clamp`. Do the same for `uadd.sat` with 0x10000 and for i32 with a 64-bit-wide use.

### ockl signal patch (patches/device-libs/ockl-gfx8-signal-returning-atomics-6.4.4.patch; applied by `llvm-gfx8-codegen-6.4.4.sh`, and compiled into comgr) -> CARRY, effort S

- Not LLVM proper but part of this compiler build. `amd/device-libs/ockl/src/hsaqs.cl:19,94,102,110,118,135` still use `AF(long, add|and|or|xor|sub, ...)` with the result discarded; hostcall still rings its doorbell with `__ockl_hsa_signal_add(signal, 1, release)` (`hostcall.cl:83`). `#include "oclc.h"` is present so `__oclc_ISA_version` is available.
- Apply check: `patch -p1 --dry-run` clean (only "checking file amd/device-libs/ockl/src/hsaqs.cl", no failed hunk).
- The new-hostcall option (`USE_NEW_HOSTCALL_IMPL`, `hostcall_impl.cl`, TheRock `THEROCK_USE_NEW_HOSTCALL_IMPL` default OFF) does not touch signals directly (no `signal`/`doorbell` hits in `hostcall_impl.cl`); keep OFF or re-check before turning it on.
- Reproducer: kernel with one lane `printf("x\n")` then `hipDeviceSynchronize` (hangs without, prints with). The "user-kernel no-return atomic to fine-grained host memory" problem stays unfixed (FINDINGS.md ~755); still no compiler change for it in 10.2 (no source for it found).

### Summary table

| patch | bug in 10.2 source | applies | verdict | effort |
|---|---|---|---|---|
| 0001 callee implicit kernarg | yes, `SIISelLowering.cpp:9274-9286`; also in upstream main | no (1/1 hunk fails) | RE-PORT | S |
| 0002 flat LDS M0 | yes, `AMDGPUISelDAGToDAG.cpp:456-470`, `FLATInstructions.td:81` TODO; also upstream main | no (2/2 fail) | RE-PORT | S-M |
| 0003 dynamic LDS align | yes, `AMDGPUMachineFunctionInfo.cpp:216-229`, `AMDGPULowerModuleLDSPass.cpp:823`; also upstream main | no (file renamed) | RE-PORT | M |
| 0004 clamp fold | yes, `SIFoldOperands.cpp:980-1003, 668-678`; also upstream main | no (1/1 fails) | RE-PORT | S |
| ockl signal (device-libs) | yes, `hsaqs.cl:94-135` | yes | CARRY | S |

Counts: CARRY 1 (device-libs), RE-PORT 4, FIXED-UPSTREAM 0, UNKNOWN 0. Bugs 0001-0004 are all present in llvm-project main too (fetched files compared on 2026-11-29), so none will be fixed upstream by waiting.

## 3. Things that are not patched but matter for the move

1. **TensorTopK.hip compile blow-up on LLVM 24 for gfx803 (prior art, strongest hint).** The ROCm 10.1 project's `AGENTS.md`/`scripts/build/pytorch.sh:9-15` report that 10.1's clang 24 at -O1+ for gfx803 stays in SelectionDAG instruction selection ("16-bit BUILD_VECTOR lowering and the DAG combiner"), memory +20 MB/s, 19.5 GB after 17 min; same file at -O1 is fine on gfx900 with the same compiler and on 10.0's clang 23 for gfx803 (0.9 GB). 10.2 is the same major (LLVM 24, `LLVMVersion.cmake:4`), so we should expect the same unless the fork fixed it; unverified. This is a compile-time hang/OOM, not a runtime miscompile; no `torch.topk` fault on the GPU is described by that project (the notes say nothing about wrong topk results). It does NOT correspond to any of our 4 patches (those are runtime-wrong-code; topk uses radix select, not the saturating-sub merge sort).
   Suspect code (gfx803 only, no VOP3P): `SIISelLowering.cpp:837-838` marks `BUILD_VECTOR v2i16/v2f16/v2bf16` Custom when `!hasVOP3PInsts()` and `lowerBUILD_VECTOR` (10028-10077) rewrites it to `bitcast(or(zext(lo), shl(zext(hi),16)))` (new: `SDNodeFlags::Disjoint` on the OR at 10057-10058) and, for wider vectors, to nested `BUILD_VECTOR`s of 2-element parts. A DAG combine that rebuilds a BUILD_VECTOR from that or/shl pattern would ping-pong. This is a hypothesis only, not confirmed.
   Card-free check: compile `TensorTopK.hip` device-only for gfx803 with the 10.2 clang at -O1 under `ulimit -v` (e.g. 8 GB) and `-ftime-report`; if it blows, bisect with `-mllvm -debug-only=isel,dagcombine` on a reduced .ll (use `llvm-reduce`). If real, this needs a source fix in the backend (not `-O0` on the file, which is a workaround). Effort L.
2. **Schaka 10.1 patches contain no LLVM patch.** `workspace/scratch/rocm10/schaka/patches/` has `triton/` (gfx803-vdot-gate.patch, gfx803-isa-family.patch, gfx803-dpp-broadcast-warpreduce.patch, fold-true-cmpi-while-nested-in-for-hang.patch), `rocblas`, `rocsolver`, `miopen`, `migraphx`, `pytorch`, `kernel`, `rocm-systems`. The 'Cannot select: AMDGPUISD::FDOT2' abort is a Triton lowering choice (emits `llvm.amdgcn.fdot2` where the instruction does not exist), a Triton-side bug, not an LLVM bug. `_topk_topp_kernel` hang is the Triton MLIR while-nested-in-for fold (their patch), not an LLVM miscompile. "LLVM AMDGPU cold-compile is slow on gfx803" (MIGRATION_NOTES.md:441): Triton's bundled LLVM (SLPVectorizer + SIFixSGPRCopies, num_warps=4: 19-66 s per config) is slow compile, not a miscompile; relevant to any 10.2 hipRTC/Triton JIT time but separate from our patches.
   Do any of those symptoms match our patches? No: none of them (topk compile OOM, FDOT2 select abort, while-nested hang, slow SLP/SIFixSGPRCopies) is fixed by 0001-0004. Their sort/mode behaviour on 10.1 is not reported anywhere in their notes, so whether their torch.sort(fp16)/torch.mode returns wrong results on 10.1 (patch 0004's symptom) is simply unknown; they carry no 0004 equivalent, so on a stock 10.1/10.2 compiler the same wrong results should be expected. Worth a one-line test on their image if available: `torch.sort`/`torch.mode` on fp16 with 2,048+ elements.
3. **Consumer inventory for the patched compiler (`Dockerfile`)**: clang-19 + libamd_comgr are copied into three stages (`Dockerfile:610` rocSPARSE stage, `:867` PyTorch stage, `:1171-1172` final image with `check-comgr.sh`). In 10.2 the binary is not `clang-19`: version is 24 and install is `lib/llvm/bin/clang` (TheRock `INSTALL_DESTINATION lib/llvm`); `build-llvm.sh` hardcodes `clang-19`, `libamd_comgr.so.3.0.<ver>`, the stock-compare of `--version`/exports/NEEDED against the shipped binary, and `LLVM_FORCE_VC_*`. All of that must be re-derived; the "replace only two files" trick (clang + comgr) is likely invalid with `LLVM_BUILD_LLVM_DYLIB=ON` / `LLVM_LINK_LLVM_DYLIB=ON` (TheRock `pre_hook_amd-llvm.cmake`): the code generator lives in `libLLVM.so.24`, so a patched build must ship that library (and anything linked to it: lld, llc, opt, clang-linker-wrapper), not just clang. Unverified; check `artifact-amd-llvm.toml` for the file list.
4. **comgr embeds the compiler**: 10.2's comgr (`amd/comgr`, `LLVM_EXTERNAL_COMGR_SOURCE_DIR`) is built from the same tree (commit bdc35841 "Isolate static LLVM linkage in standalone and superproject builds"). Whether it links static LLVM or the dylib has changed; the patched codegen must be in whatever comgr loads. Re-check `check-comgr.sh` for it.
5. **Compiler-exposure audit (FINDINGS.md:870-876, STACK.md:70, Dockerfile:30-45)**: libs built with the patched clang: PyTorch (+torchvision/audio), rocSPARSE; hipRTC/MIOpen/MIGraphX JIT via patched comgr. Compared-not-rebuilt with stock compiler: rocBLAS, rocSOLVER, SGEMM shim, MIOpen cached kernels, llama.cpp (Ollama builds with AMD's stock rocm/dev image, no patches). Not checked: MIGraphX's and ONNX Runtime's precompiled kernels. In a 10.2 world most of these are rebuilt from source with the 10.2 compiler (TheRock), so the exposure set changes: every library built from source on 10.2 needs the patched compiler (or an audit) for 0004 especially (rocPRIM merge sort users: rocThrust, hipCUB, rocSPARSE, rocRAND?, PyTorch).
6. **VI feature list changed shape** (`AMDGPU.td:1726-1748` vs 6.4.4 `old-AMDGPU.td:1291-1303`): VI now carries `FeatureLDSAllocGranularity512`, `FeatureSupportsWave64`, `FeatureDPPWavefrontShifts`, `FeatureDPPBroadcasts`, `FeatureVmemWriteVgprInOrder`, `FeatureCubeInsts`, `FeatureLerpInst`, `FeatureSadInsts`, `FeatureQsadInsts`, `FeatureMsadInsts`, `FeatureMqsadPkInsts`, `FeatureMqsadInsts`, `FeatureCvtPkNormVOP2Insts`, `FeatureDX10ClampAndIEEEMode`, `FeatureInstCacheLineSize64`, `FeatureMTBUFInsts`, `FeatureFormattedMUBUFInsts`, `Feature32BitNumRecordsBufferResource`, `FeatureMaxWavesPerEU10`. These move formerly generation-derived behaviour into explicit features; they look like a refactor, not a removal for VI, but each is a place a wrong default could silently change gfx803 code (LDS granularity 512: affects `.amdhsa_group_segment_fixed_size` rounding and occupancy; DPP broadcasts/wavefront shifts: affects `__shfl`/wave reduce lowering; DX10 clamp). Unverified equivalence; diff gfx803 `llc` output (6.4.4 llc vs 10.2 llc) of a handful of kernels is the cheap check.
   `FeatureUnpackedD16VMem` and `FeatureLDSBankCount32` remain on gfx803 (`AMDGPU.td:1951-1954`).
7. gfx8 asserts: `SIInstrInfo.cpp:8114 assert(ST.getGeneration() < VOLCANIC_ISLANDS ...)` and `GCNSubtarget.cpp:150` are pre-existing; no new "unsupported on pre-GFX9" fatal error found in `SIISelLowering.cpp` (VI/gfx8 generation tests: 5 in 10.2 vs 5 in 6.4.4). `SIMemoryLegalizer.cpp` still handles GFX6-GFX9 (`buffer_wbinvl1_vol` for acquire on gfx8, 1090-1500); not re-read in detail; relevant to FINDINGS ~554-583 (L1 not invalidated by AQL scope bits) but no change observed.
8. 10.2 emits COV6 by default. Patches 0001/0002 assume `COV>=5` (fine). The images' HSA runtime/CLR must read COV6 code objects for gfx803 (runtime survey).
9. New in LLVM 24 that intersects gfx8 hazards: `llvm.amdgcn.icmp/fcmp` removed in favour of `llvm.amdgcn.ballot` (`ReleaseNotes.md:222`). Any gfx803 device code (ours, Triton, ROCm headers) that uses them directly breaks; `__ballot` HIP headers already use ballot. (C2: 64-bit ballot on wave64 is the only form on gfx803.)

## 4. What needs the card (cannot be answered by source)

- Re-port 0001-0004 and run, with the 10.2 clang: the four reproducers above, the PyTorch OpInfo CPU comparison, `rocprim_merge_sort_repro.hip` (1 to 300,000 items), `rocsparse_csrsort_check.cpp`, `torch.mode` fp16 (lengths 7-20,000), mixed fp16/fp32 elementwise at 1000/1052672/1048577.
- Check whether newly written LLVM 24 passes miscompile gfx8 in ways not yet found: the existing regression set (shim_equal 46, OpInfo fp16, `topk/rocprim ops 118/118, 798/798`) must run on a 10.2-built stack; no new miscompile can be ruled out from source.

## 5. Open questions

1. Does TheRock's build (or its HIP/CLR driver side) block `--offload-arch=gfx803` for reasons outside the LLVM backend (target list lacks gfx803)? If yes we keep our own LLVM build and `USE_DIST_AMDGPU_TARGETS` semantics.
2. Which files must be replaced when LLVM is built as a dylib (`libLLVM.so.24`): artifact list in `compiler/artifact-amd-llvm.toml`.
3. Does 10.2 clang still hang compiling `TensorTopK.hip` for gfx803 at -O1 (10.1 does)? Unverified; hypothesis in section 3.1.
4. 0003: confirm `TM` in scope at `AMDGPULowerModuleLDSPass.cpp:874` for `getSubtarget<GCNSubtarget>(*func)`.

## 6. Files read

| file | result |
|---|---|
| patches/llvm/0001..0004 *.patch, build-llvm.sh, llvm-gfx8-codegen-6.4.4.sh, check-comgr.sh (head) | read fully (check-comgr only head) |
| patches/device-libs/ockl-gfx8-signal-returning-atomics-6.4.4.patch | header + first hunk |
| Dockerfile 30-45, 555-610, 860-870, 1165-1175 | read |
| docs/FINDINGS.md 725-890, 99-108; docs/STACK.md:70 | read |
| 10.2: SIISelLowering.cpp (2539-2570, 2794, 9274-9322, 9440-9510, 10028-10077, 16320-16345, 830-840, 476-486), AMDGPUISelDAGToDAG.cpp 440-470, SIFixSGPRCopies.cpp 627-640/795-815, SIFoldOperands.cpp 960-1040, AMDGPUMachineFunctionInfo.cpp/.h, AMDGPULowerModuleLDSPass.cpp 800-880, SIMachineFunctionInfo.cpp 30-60, GCNSubtarget.h, AMDGPU.td (VI, ISA 8_0), GCNProcessors.td, FLATInstructions.td:76-84, AMDGPUInstructionSelector.cpp initM0, AMDGPUAttributor.cpp grep, AMDGPUBaseInfo.cpp COV, ReleaseNotes.md AMDGPU, revert_patches.txt | read / grepped |
| 10.2 device-libs ockl hsaqs.cl, hostcall.cl, hostcall_impl.cl, OCL.cmake | read / grepped |
| TheRock compiler/CMakeLists.txt, pre_hook_amd-llvm.cmake, artifact-amd-llvm.toml (head), patches/README.md, cmake/therock_amdgpu_targets.cmake | read / grepped |
| rocm-6.4.4 old files (src-old/): old-AMDGPU.td, old-SIISelLowering.cpp, old-SIFoldOperands.cpp | fetched; only AMDGPU.td compared |
| upstream main (fetched to scratchpad dl/): SIFoldOperands.cpp, SIISelLowering.cpp, AMDGPUISelDAGToDAG.cpp, AMDGPUMachineFunctionInfo.cpp, FLATInstructions.td | grepped |
| schaka: rocm7.14/MIGRATION_NOTES.md (topk, cold-compile), AGENTS.md, README.md, scripts/build/pytorch.sh, patches/triton/README.md + vdot patch head | read / grepped |
