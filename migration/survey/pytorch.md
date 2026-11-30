# PyTorch 2.8 (d618db8) -> 2.15.0 (31a77fc, v2.15.0) survey for gfx803

Source survey only. No GPU, no build. Every "applies" result below is `git apply --check` run inside
workspace/scratch/rocm10/src/pytorch (clone not modified). Old files for comparison:
workspace/scratch/rocm10/src-old/pt/ (ROCm/pytorch d618db8). Line numbers are v2.15.0 unless marked old.
Anything not read to the end is marked UNVERIFIED.

## 0. Headline

1. Our 8 patches: CARRY 1, RE-PORT 5, FIXED-UPSTREAM 1 (conditional), SUPERSEDED/UNKNOWN 1 (top-k).
2. Two NEW gfx803 bugs in 2.15 device code, same class as the top-k scan patch (host or 64-lane ballot vs
   32-lane C10_WARP_SIZE), both in code that replaced what our patch fixed:
   - TensorTopK.cu `orderedWarpOffset` (L206-233), the ROCm gatherTopK
   - SortingRadixSelect.cuh `countRadixAggregateCounts` (L466-528), the ROCm radixSelect
     (used by topk, kthvalue, median, mode, via Sorting.cu:62,169 and TensorTopK.cu:88,302)
3. New launch-limit bug (C1): SparseCUDAApplyUtils.cuh:245 `C10_LAUNCH_BOUNDS_1(C10_WARP_SIZE_UPPER_BOUND*4)`
   = 128 on gfx803 while SparseCUDATensor.cu:108-117 launches block(64,4)=256 (bool `coalesce()`).
4. Build breaks: `python setup.py bdist_wheel` no longer works (setup.py only forwards install/develop);
   CK GEMM defaults ON; hipBLASLt is a REQUIRED find_package; torchaudio 2.11 has no ffmpeg I/O and no ROCm GPU kernels.
5. Open design choice: Schaka's one-line flip of C10_WARP_SIZE to 64 for `__GFX8__` applies cleanly to 2.15
   (git apply --check OK) and would make all of the above consistent at once. See section 4.

## 1. Per-patch table (patches/pytorch/)

| # | Patch | What / class | 2.15 target | Applies | Verdict | Effort |
|---|-------|--------------|-------------|---------|---------|--------|
| 1 | gfx803-int8-gemm-rocblas | `torch._int_mm` goes to hipBLASLt only, no gfx803 kernels -> INVALID_VALUE. Route to rocblas_gemm_ex. correctness | aten/src/ATen/cuda/CUDABlas.cpp `int8_gemm` L2198; unchanged: still hipblasLt-only (L2214-2245 heuristic query then cublasLtMatmul) | NO (context at L1996 moved) | RE-PORT. Use Schaka's version (workspace/scratch/rocm10/schaka/patches/pytorch/gfx803-int8-gemm-rocblas.patch): it keys on `getHipblasltSupportedArchs()` (exists, CUDAHooks.cpp:565) and `CUBLAS_SM_CARVEOUT_GUARD` (empty macro on ROCm, CUDABlas.cpp:155-157); `git apply --check` OK on 2.15. Our 2.8 variant used the preferred-backend test; 2.15 Context.cpp:602-620 already forces Cublas on non-supported archs, either test works. Keep the marker/driver. | S |
| 2 | gfx803-layer-norm-warp-size | launches sized by hw warp 64, kernels reduce over C10_WARP_SIZE=32. correctness | layer_norm_kernel.cu: `launch_vectorized_layer_norm_kernel` (`const int warp_size = at::cuda::warp_size();` ~L1103) and `LayerNormBackwardKernelImplInternal` (~L1711). Device code still C10_WARP_SIZE-based (L228, L689, L722, L877-892). Backward gamma/beta now dispatches on warp_size 32/64 (L1786-1812) and asserts it is 32 or 64; a helper returning 32 stays legal. | NO (context: `#include <cstring>` hunk + sites moved) | RE-PORT: same helper, two call sites, re-diff. Rerun layer_norm check. If section 4's flip is adopted, drop this patch. | S |
| 3 | gfx803-topk-scan-warp-size | binary prefix scan voted over 64-lane wave, numbered warps by 32 -> wrong slots, assert -> trap -> GPU reset. correctness/crash | ScanUtils.cuh is textually unchanged (applies), but its only ROCm-reachable user is gone: gatherTopK on ROCm is the `#else` branch (TensorTopK.cu L184-395) using `orderedWarpOffset`; `exclusiveBinaryPrefixScan` is called only inside the `#ifndef USE_ROCM` branch (L126, L160). grep over aten finds no other caller. | YES, but dead on ROCm | SUPERSEDED. Do not count it as protection. The same bug reappears in two new places (section 3). New patch(es) needed. | M |
| 4 | gfx803-rocprim-private-namespace | `-Drocprim=at_hip_rocprim` so rocSPARSE's exported rocPRIM kernels (no gfx803 CO) stop shadowing torch's. correctness | cmake/Dependencies.cmake HIP_CXX_FLAGS block (L1048-1066) | YES (offset 41) | FIXED-UPSTREAM (conditional): ROCm 10's rocPRIM is 4.8.0 (rocm-libraries/projects/rocprim/CMakeLists.txt:196); rocprim/config.hpp:46-65 wraps everything in a versioned inline namespace `ROCPRIM_<ver>_NS`, and :97 `#define ROCPRIM_KERNEL __global__ __attribute__((__visibility__("hidden")))` (comment at :47-49 says all kernels have hidden visibility). Hidden kernels are not exported, so the rocSPARSE/libtorch_hip handle collision cannot happen. Not proven on our binaries: after the 2.15 build run `nm -D libtorch_hip.so | grep -c rocprim` and compare kernel names with librocsparse.so, then rocprim_ops_check.py (118 cases). Keep the patch until that is shown; it still applies and is harmless (macro does not touch ROCPRIM_* tokens). | S |
| 5 | gfx803-index-put-warp-size | index_put accumulate launch 64-wide, kernels 32-lane. correctness | Indexing.cu: helper in anonymous namespace (~L49), two launch sites L716 (`index_put_with_sort_kernel`) and L920 (`..._quantized`); kernels still use C10_WARP_SIZE (L74-486). | NO: `std::max<int>(1,nElemBefore)` became `std::clamp<int>(nElemBefore, 1, ...)` (L720, L924) and `<cstring>` context. Nothing else moved. | RE-PORT (mechanical). Also new: sliceSize<=warp_size test at L769 and `smem_dups_size = indices_per_block * warp_size * 8` at L727 use the same variable, so the helper covers them. ReduceAdd (L518-531) takes `fastAtomicAdd` on gfx803 (the gfx942/950 branch is guarded by `__builtin_amdgcn_processor_is`), CAS loop. | S |
| 6 | gfx803-embedding-backward-row-width | `embedding_backward_feature_kernel` smem rows 32 apart, launched 64 wide. correctness/crash | Embedding.cu L54-55 (`C10_WARP_SIZE*threadIdx.y`, `...*blockDim.y`), L118; launch L281-296 still `warp_size()` x BLOCKDIMY | YES | CARRY. (Dead kernel `embedding_backward_kernel` L131 has the sparse-coalesce pattern but has no launcher in 2.15.) | S (re-verify) |
| 7 | gfx803-sparse-coalesce-block-width | coalesceValuesKernel strides by C10_WARP_SIZE, block is 64 wide. correctness | SparseCUDAApplyUtils.cuh `startFeature + ii * C10_WARP_SIZE` L222, L232, L280, L290 (both kernels) | NO: ROCm branch added `blockIdx.z` startFeature (L206-210, L264-268) | RE-PORT; plus NEW C1: L245 launch bounds (above). Fix at source: `C10_LAUNCH_BOUNDS_1(num_threads())` like the numeric kernel (L186) or C10_WARP_SIZE_UPPER_BOUND is wrong for wave64 gfx8. Without it hipLaunch fails with invalid configuration for bool sparse tensors. | S |
| 8 | gfx803-logical-warp-smem | block-reduce smem sized block/64, device writes block/32; persistent softmax launched 64 wide. correctness | block_reduce.cuh (helper), SoftMax.cu 5 sites L1138,1148,1229,1239,1305 (still `block.x / at::cuda::warp_size()`), PersistentSoftmax.cuh L313, L381, MultinomialKernel.cu:91, Embedding.cu:396-407, DepthwiseConv2d.cu:638 | NO, only 2 of 7 files fail: block_reduce.cuh (include context: no `<thrust/tuple.h>` any more) and Embedding.cu (`static_cast<uint32_t>(cuda_utils::kCUDABlockReduceMaxThreads())` in the assert). The other 5 files apply with offsets. | RE-PORT (two context fixes). Note `kCUDABlockReduceMaxThreads()` is now a host function (warp_size^2 = 4096 on gfx803), L14-18; harmless. | S |

Counts: CARRY 1 (embedding), RE-PORT 5 (int8, layer_norm, index_put, sparse, logical-warp), FIXED-UPSTREAM 1 (rocPRIM namespace, conditional),
SUPERSEDED 1 (top-k scan, replaced by new work).

### Apply-check output summary
embedding OK; rocprim OK; topk-scan OK (dead); index-put FAIL Indexing.cu:703; int8 FAIL CUDABlas.cpp:1996;
layer-norm FAIL layer_norm_kernel.cu:1; logical-warp FAIL Embedding.cu:371 + block_reduce.cuh:3; sparse FAIL SparseCUDAApplyUtils.cuh:207.
Schaka gfx803-int8-gemm-rocblas.patch OK; Schaka gfx803-c10-warp-size-wave64.patch OK.

## 2. Dockerfile stage `pytorch-builder` (lines 790-925): every inline edit as if a patch

| Item | What | Verdict for 2.15 |
|------|------|------------------|
| apt: cmake ninja-build build-essential pkg-config ccache libopenblas-dev libdrm-dev libomp-dev ffmpeg libav*-dev libsndfile1-dev | toolchain; ffmpeg dev only for torchaudio USE_FFMPEG | RE-PORT: ffmpeg/libav*/sndfile dev no longer needed by torchaudio 2.11 (no ffmpeg code; load/save go through torchcodec, audio/src/torchaudio/__init__.py:9,18-120). Needs cmake >= 3.27 (CMakeLists.txt:46) and GCC >= 11.3 / clang >= 16 (L178-198), C++20 (L164). Ubuntu 26.04 gives cmake 4.x (LoadHIP.cmake:352-360 has a cmake>=4 hiprtc workaround) and a newer GCC: unverified with this torch. |
| venv /build-venv with numpy pyyaml typing_extensions requests six | build env | RE-PORT: add `build`, `scikit-build-core>=1.0`, `setuptools>=77,<82`, `packaging>=24.2`, `typing-extensions>=4.15` (requirements-build.txt, pyproject.toml:3-24). `--no-isolation` needs them present. |
| `pip install -r requirements.txt` | python deps | RE-PORT: now pulls `-r requirements-build.txt` plus lintrunner, spin, build[uv], hypothesis, etc. A smaller list (requirements-build.txt + filelock fsspec jinja2 networkx sympy optree psutil) is enough. |
| `git fetch ROCm/pytorch ${PYTORCH_REF}` + submodules `--depth 1` | source | CHANGE: pin is now an upstream tag v2.15.0 (ROCm/pytorch fork content for 2.15 not compared: UNVERIFIED). Submodules include composable_kernel, aiter, flash-attention, mslk (all unneeded with CK off; skip to save time). |
| 8 patch drivers | section 1 | see above |
| `python3 tools/amd_build/build_amd.py` | hipify | CARRY: still required (README.md:286, tools/amd_build/build_amd.py exists; no CMake hook found). |
| `COPY --from=llvm-export /clang-19 .../clang-19` | patched compiler (patches/llvm 0001-0004) | RE-PORT (other component). 2.15 uses `__builtin_amdgcn_processor_is` (Indexing.cu:527, layer_norm_kernel.cu:160, Atomic.h:369) and `__builtin_amdgcn_is_invocable` (KernelUtils.cuh:120, int4mm.cu:632): needs clang >= 21, so the 6.4.4 clang-19 cannot compile 2.15. ROCm 10 llvm in src/llvm-project is LLVM 24 (LLVMVersion.cmake:4). The four llvm fixes protect torch checks: fp16/fp32 mixed binary ops (0001), dynamic LDS alignment, `torch.mode` fp16 (0003), saturating add in rocPRIM merge sort (0004). Re-run those checks after the rebuild. |
| `USE_FLASH_ATTENTION=0 USE_MEM_EFF_ATTENTION=0` | avoid aotriton | CARRY. With FLASH off, CK SDPA is off too (aten/src/ATen/CMakeLists.txt:67,230). aotriton only included when either is ON (CMakeLists.txt:1192-1197). |
| (missing) `USE_ROCM_CK_GEMM` | CK GEMM | NEW MUST-SET: option is default ON for ROCm (CMakeLists.txt:392), builds `ck_gemm` for every PYTORCH_ROCM_ARCH except gfx1250 (aten/src/ATen/CMakeLists.txt:672-690, Dependencies.cmake:1077-1092) -> composable_kernel for gfx803 would be compiled. Set `USE_ROCM_CK_GEMM=0` (Schaka does, scripts/build/pytorch.sh). Source-level reason: CK has no gfx8 support; not a workaround. UNVERIFIED that the build otherwise fails. |
| `USE_DISTRIBUTED=0` | skip NCCL | CARRY decision: 2.15 still builds without it (RCCL is optional, LoadHIP.cmake:364); runtime/python stubs (accelerate DTensor, torch.distributed.is_initialized) are Python-level and still needed or not unknown: `torch/distributed/__init__.py:71` still gates everything behind is_available(). Schaka builds with USE_DISTRIBUTED=1. |
| `USE_MKLDNN=0 USE_CCACHE=1 USE_NINJA=1 BUILD_TEST=0 MAX_JOBS` | build knobs | CARRY (forwarded by cmake/EnvVarForwarding.cmake; MAX_JOBS aliased to CMAKE_BUILD_PARALLEL_LEVEL, pyproject.toml:32-36). |
| `python3 setup.py bdist_wheel` | wheel | BREAKS: setup.py (L1-60) only forwards `install`/`develop`; everything else exits with instructions. Use `python3 -m build --wheel --no-isolation` (Schaka's scripts/build/pytorch.sh does). |
| `ulimit -s unlimited` | deep template recursion | CARRY (Schaka keeps it). |
| `pip install dist/torch*.whl` then vision, audio | companions | see section 6 |
| final stage: `TORCH_BLAS_PREFER_HIPBLASLT=0`, `HSA_OVERRIDE_GFX_VERSION=8.0.3`, `ROC_ENABLE_PRE_VEGA=1` | runtime | PREFER_HIPBLASLT is now redundant on gfx803: Context.cpp:575-598 (`blasDefaultBackend`) picks Cublaslt only if every device is in `getHipblasltPreferredArchs`, and :602-620 overrides to Cublas for archs outside `getHipblasltSupportedArchs()` (gfx90a, gfx942, gfx908, gfx11xx, gfx12xx, gfx950, gfx115x; CUDAHooks.cpp:565-577). addmm Lt is also disabled by arch (Blas.cpp:122-125). Keep the env anyway. The others are runtime/ROCr, not torch. |
| wheel naming / pip constraints | image | CARRY |

## 3. New gfx803 hazards found in 2.15 device code (not in our patch set)

### N1. orderedWarpOffset (CONFIRMED by reading the whole path; not run)
aten/src/ATen/native/cuda/TensorTopK.cu:206-233, used by the ROCm gatherTopK at L336 and L376:
```
auto ballot = WARP_BALLOT(hasTopK);                 // 64-bit, whole wavefront on gfx803
int lane_id = at::cuda::getLaneId();                // hardware lane 0..63 (AsmUtils.cuh)
int warp_id = threadIdx.x / C10_WARP_SIZE;          // 32 on gfx803 (Macros.h:386-393)
int num_warps = blockDim.x / C10_WARP_SIZE;
if (lane_id == 0) warpCounts[warp_id] = __popcll(ballot);
```
Block is `ceil(n/64)*64` (launch, L415-416), so e.g. 64 threads: num_warps = 2 but only warpCounts[0] is written (lane 0 only),
warpCounts[1] is uninitialised LDS, `total = __shfl(incl, num_warps-1)` includes it, and threads 32-63 get prefix = whole-wave count
and then add `__popcll(ballot & LaneMaskLt)` (rank in 64 lanes) = double counting. writeIndex wrong -> CUDA_KERNEL_ASSERT (abort(), Macros.h:540-544)
-> s_trap -> on gfx803 a trapped wave never ends. Class: C2/C4/W2. Workload: LLM sampling top-k/top-p, Chatterbox TTS (the original trigger of patch 3), MoE router top-k (torch), SD samplers.
Which slices: sbtopk path = anything that is neither warp-topk (<=256, L1486-1496, needs ROCM_VERSION>=70000) nor multiblock.
Fix at source (same as patch 3): use the hardware width in this function: `warp_id = threadIdx.x / warpSize`, `num_warps = blockDim.x / warpSize`
(`warpSize` is non-constexpr in ROCm 7+, fine in device code), keep kMaxWarps = 1024 / C10_WARP_SIZE_LOWER_BOUND (32, still an upper bound).
GPU test: tools/correctness-suite/pytorch/topk_check.py (798 cases) with sizes 513..1M; AMD_SERIALIZE_KERNEL=3.

### N2. countRadixAggregateCounts (CONFIRMED by reading; not run)
SortingRadixSelect.cuh:466-528 (ROCm branch from L293, `#else`):
```
const uint WARP_BITS = __builtin_ctz(C10_WARP_SIZE);     // 5 on gfx803
const uint num_warps = blockDim.x >> WARP_BITS;           // 2x the real wave count
const uint warp_id = threadIdx.x >> WARP_BITS;
const int  lane_id = at::cuda::getLaneId();               // 0..63
if (lane_id == 0) smem[buffer_offset + warp_id*RadixSize + i] = counts[i];
...
if (warp_id == 0 && lane_id < RadixSize) { for (w < num_warps) sum += smem[... w*RadixSize + lane_id]; }
```
counts[] come from `__popcll(WARP_BALLOT(vote))` in countRadixLoop (L400-420), i.e. per 64-lane wave. Only waves whose lane 0 has even `warp_id` store;
the odd-index slots are never written, yet are summed. Result: radix bin counts include uninitialised LDS -> wrong k-th value -> wrong
topk/kthvalue/median/mode, or the writeIndex assert (N1) trapping. In 2.8 this function was the atomicAdd version (old SortingRadixSelect.cuh
`countRadixUsingMask`, lines ~177-240, no warp numbering), so this is a regression by upstream's ROCm-only rewrite. Same fix: hardware width.
Smem size `smem[256]` (TensorTopK.cu:272-277, Sorting.cu:37,121) already assumes 32 (LOWER_BOUND), so it is large enough.
GPU test: kthvalue / median / mode / topk on fp32/fp16/int64, slice sizes 33..100k; OpInfo sweep for those ops.

### N3. warp merge sort path newly enabled for ROCm (UNKNOWN on gfx803)
SortUtils.cuh:12-17 `HAS_WARP_MERGE_SORT() = ROCM_VERSION >= 70000` (old SortUtils.cuh:12: CUDA only). With ROCm 10 headers:
- torch.topk with slice <= 256 (TensorTopK.cu:1486-1496) runs `warptopk::warpMergeSortTopK` (L446-551) with WARP_SIZE template = 64 (L583-596),
  block = (64,1), hipCUB `WarpLoad/WarpMergeSort/WarpStore` (rocPRIM warp_sort / warp_exchange).
- torch.sort with size <= 128 (Sort.cu:229-251, 388) runs `warpMergeSortKVInPlace<..., 64>` (SortUtils.cuh:166-245).
I found no source defect in the torch part (WARP_SIZE is a template parameter, blockDim asserted equal). Whether rocPRIM 4.8 warp_sort works on gfx803 with our compiler is unknown.
This is the first suspect for the open Schaka report (torch.topk float32 [2,4], k=2 faults on RX 580): a [2,4] input is a 4-wide slice, goes to warptopk, and Schaka already applies the C10_WARP_SIZE=64 flip, which makes N1/N2 consistent. SPECULATIVE; second suspect: they compile TensorTopK.hip at -O0 (scripts/build/pytorch.sh) to dodge a clang 24 hang, so the faulting code is an unoptimised gfx803 binary.
GPU test (A/B): build once with HAS_WARP_MERGE_SORT forced 0, compare topk [2,4] k=2, sort sizes 2..128, fp16 sort. Also build TensorTopK.cu with the same -O level as production.

### N4. sparse bool coalesce launch bounds (C1), above (patch 7 row).

### N5. other host-64 / device-32 sites seen but not patched (PLAUSIBLE no wrong result; confirm with OpInfo)
- Normalization.cuh:855-861 (native batch_norm backward reduce): block_y = MAX_BLOCK_SIZE/warp_size(64), block_x >= 64; device reduces with C10_WARP_SIZE shuffles (L340-355). MIOpen normally takes BN on ROCm, so only reached when MIOpen is bypassed. UNVERIFIED.
- EmbeddingBag.cu:547 (`warps_per_block = 512/warp_size()`), Repeat.cu:51: over-launch only (grid-stride loops use C10_WARP_SIZE), no wrong result found.
- group_norm: kernels guard on `blockDim.x <= C10_WARP_SIZE` (L71,196,299...), launch with warp_size (L855,1065). `GammaBeta1dBackwardCUDAKernel2` now has an explicit "ReduceSum32" comment for wave64 (L395-398): upstream fixed the case our patch 2 header cited against flipping the macro.
- Reduce.cuh:103,186 uses warp_size() host side; was the same in 2.8; passes OpInfo today.

### N6. device asserts
CUDA_KERNEL_ASSERT is `abort()` on ROCm unless built with USE_ROCM_KERNEL_ASSERT=1 (Macros.h:540-557; CMakeLists.txt:462). Any remaining wrong-index path (N1/N2) therefore ends in a trap, not an error. Do not enable USE_ROCM_KERNEL_ASSERT (printf path) without the patched ockl.bc.

## 4. Design decision for the roadmap: per-site patches vs flipping C10_WARP_SIZE (Schaka patch)
Schaka's gfx803-c10-warp-size-wave64.patch changes torch/headeronly/macros/Macros.h L389 and L399 to `__GFX8__ || __GFX9__`
(applies cleanly to 2.15). Consequences, from the 2.15 source:
- Device `C10_WARP_SIZE` and `C10_WARP_SIZE_{LOWER,UPPER}_BOUND` become 64 on gfx8, equal to `at::cuda::warp_size()`, so patches 2, 5, 6, 7, 8 and N1, N2 and every site in N5 become consistent without edits. gfx803 then behaves like gfx900, the path AMD tests (MI300).
- Our patch-2 header refused the flip because group_norm's 32x16 tile kernel broke; 2.15 has explicit wave64 handling there (group_norm_kernel.cu:395-398, ReduceSum32).
- Costs: LDS arrays sized by UPPER_BOUND grow 2x (small); kernels with `C10_LAUNCH_BOUNDS_1(C10_WARP_SIZE_UPPER_BOUND*4)` (the sparse bool kernel) become correct with no edit; any kernel hard-coding 32 by design must be found by sweep.
- It does NOT explain or fix N3 (warp merge sort / hipCUB), and the Schaka tracker still shows a topk fault with the flip applied (UNVERIFIED: their report, not reproduced).
- Not tested by us on hardware. Schaka claims RX 570 verification for torch 2.14 (UNVERIFIED).
Recommendation: build both variants (A: flip only; B: our per-site patches re-ported + N1/N2/N4 patches), run the full OpInfo sweep and the correctness suite on each, keep whichever passes with fewer patches; A is S effort, B is M. Under AGENTS.md "fix at the source" both are source fixes; A is one line at the macro that is the root cause of this whole bug class.

## 5. Hardware checks to rerun (names from patch headers / FINDINGS)
- tools/correctness-suite/pytorch/rocprim_ops_check.py (118 cases: nonzero, masked index, unique, sorts to 3M, cumsum, topk, index_put, bincount, searchsorted, randperm, embedding backward): patches 3,4,5,6.
- topk_check.py (798 cases) + scan_repro.hip: N1, N2, N3. Add kthvalue/median/mode and sizes 1,2,4,33,64,65,256,257,512,513,1024,8194,151936.
- softmax_smem_check.py: patch 8. sparse_coalesce_check.py: patch 7 (add bool dtype). layer_norm native check (80 runs) + F.layer_norm over 11 shapes: patch 2.
- int8: torch._int_mm 18 cases vs int64 CPU (patch 1).
- tools/correctness-suite/pytorch/opinfo_compare_cpu.sh (fp32 and --fp16): whole op coverage, needed for N5 and for the flip decision.
- gfx803_unet_check stages 1+2, conv_check16, train_ab.sh 20 steps (~2.47 s/step fp16, loss 0.15-0.2): end to end.
- torch.maximum(fp16, fp32), torch.mode fp16, torch.sort fp16 (compiler patches 0001/0003/0004): after the llvm port.
- journalctl fault grep, AMD_SERIALIZE_KERNEL=3 HIP_LAUNCH_BLOCKING=1 for any trap.
- torchvision_ops_check.py (nms 1..20000, roi_align etc.).

## 6. Answers to the five questions

### (1) Build requirements that changed
- Python >= 3.11 (pyproject.toml:350), classifiers 3.11-3.15. CMake >= 3.27 (CMakeLists.txt:46). C++20 (L164). GCC >= 11.3, clang >= 16 (L178-198). HIP also builds `-std=c++20 --offload-compress -fclang-abi-compat=17 -fno-gpu-rdc` (Dependencies.cmake:1114-1130 region; was --offload-compress in 2.8? UNVERIFIED; compressed code objects must be decompressible by our ROCr/CLR/comgr).
- Build system: scikit-build-core PEP 517. `setup.py bdist_wheel` fails (deprecation schedule inside setup.py: 2.14-2.15 only install/develop forward; 2.16-2.17 all fail; 2.18 removed). Use `python -m build --wheel --no-isolation`.
- ROCm components REQUIRED by find_package (cmake/public/LoadHIP.cmake:338-375): amd_comgr, rocrand, hiprand, rocblas, hipblas, miopen, hipfft, hipsparse, rocprim, hipcub, rocthrust, hipsolver, rocsolver, hiprtc, **hipblaslt (REQUIRED, L361)**, hsa-runtime64 (L365). On ROCm >= 7.14 also hipfile and amd_smi (L368-371, only Linux). Optional: rocshmem, rccl, hipsparselt, libhipcxx, magma (MAGMA_HOME = $ROCM_PATH/magma; absent -> USE_MAGMA OFF, Dependencies.cmake:1559-1568; MAGMA linalg backend is deprecated, Context.cpp:571-573).
- hipBLASLt is a hard link-time and configure-time dependency even though it has no gfx803 kernels: the ROCm 10 image we build must carry libhipblaslt + headers (any arch). At runtime the supported-arch lists keep gfx803 on rocBLAS (Context.cpp:602-620, Blas.cpp:122-125). Only `int8_gemm` ignores this (patch 1). `hipblaslt` configure also compiles two probe programs (LoadHIP.cmake:388-430) against its headers.
- hipSPARSELt: optional; absent is fine (L375, Dependencies.cmake:1160-1170).
- MIOpen: REQUIRED, linked via `Caffe2_PUBLIC_HIP_DEPENDENCY_LIBS MIOpen` (Dependencies.cmake:1148). API compatibility with the MIOpen we build for ROCm 10: UNVERIFIED (not compiled).
- rocPRIM/hipCUB/rocThrust: from ROCm 10 tree (rocPRIM 4.8.0). Triton: not a build dependency; magma: optional; aotriton/CK: disabled by flags.
- New: `USE_ROCM_CK_GEMM` default ON (see section 2) must be set 0. `USE_MSLK` default off unless gfx942/950 (CMakeLists.txt:1171-1180).
- hipify: build_amd.py still separate and mandatory.
- TensorTopK.hip compile: Schaka reports clang 24 (ROCm 10.1) never finishes SelectionDAG for gfx803 at -O1+ (19.5 GB after 17 min; works with clang 23 at -O1 in 2 min), and wraps clang++ to compile that one file at -O0 (schaka/scripts/build/pytorch.sh, AGENTS.md "Every local build sets TENSOR_TOPK_OPT_LEVEL=-O0"). 2.15's TensorTopK.cu is larger (1621 lines, warptopk + mbtopk). The compiler in src/llvm-project is LLVM 24. This is a compiler defect and cannot be fixed in torch source; plan for clang-level fix or the wrapper, and judge any topk fault against an -O0 binary suspiciously (SPECULATIVE).

### (2) Python on Ubuntu 26.04
Ubuntu 26.04 (resolute) python3 = 3.14.3 (packages.ubuntu.com/resolute/python3 page, fetched). torch 2.15.0: requires >=3.11, classifiers 3.11-3.15 (pyproject.toml:350,435-439) -> supported. torchvision 0.29.2: `python_requires=">=3.10,!=3.14.1"` (vision/setup.py:454) -> 3.14.3 OK. torchaudio 2.11.1: `>=3.10`, classifiers to 3.15 (audio/setup.py:114-126); built `py3-none` limited-API wheel (extension.py `BdistWheelPy3None`, py_limited_api=True).
Caveats: the rest of the image pins Python 3.12 deliberately (Dockerfile:134-137: onnx/numpy resolution; ORT 1.22.2 and its wheel were built for 3.12). Triton 3.9.0 (pin aad2a60) and Schaka's patches were built on 3.12 (uv venv). Recommend keeping an explicit 3.12 (or 3.13) venv via uv rather than the 26.04 system interpreter. Free-threaded builds: not considered. Whether numpy/onnx/ORT wheels exist for 3.14: UNVERIFIED.

### (3) Triton
torch 2.15 pins Triton 3.9.0 (.ci/docker/triton_version.txt) at aad2a60d958f945420c5c40936b37d411fb02e89 (.ci/docker/ci_commit_pins/triton.txt); Schaka's patches were diffed against 675c5987 (docker-bake.hcl:165), so a re-diff is needed (their 9 patch files in patches/triton: ISA family, DPP broadcast, vdot gate, fold-true-cmpi hang). Not a build dependency and not in the wheel's install requires (tools/metadata/dependencies.py BASE_DEPENDENCIES: filelock, typing-extensions, setuptools, sympy, networkx, jinja2, fsspec). Needed only for `torch.compile` (inductor GPU codegen), flex_attention, and Triton-written libraries (Unsloth, Liger, SageAttention, FlashAttention-Triton, vLLM). Eager `import torch`, ComfyUI inference, sd-scripts/LoRA training, Chatterbox, torchvision/torchaudio do not need it. Caution: with a triton package installed `torch/utils/_triton.py has_triton()` becomes true for any HIP device (`is_triton_capable()` returns True when `torch.version.hip` is set, torch/_dynamo/device_interface.py:362-370), so libraries that auto-enable Triton will try and then fail on gfx803; with none installed they fall back cleanly. ComfyUI's `comfy_kitchen` int8 backend: Triton backend optional (UNVERIFIED which backend it picks). PT-3 in OPTIMIZATION_TARGETS stays a separate project.

### (4) Device code next to our patches that could reintroduce bugs (all CONFIRMED by reading unless stated)
- sort/topk: N1, N2, N3 above; plus mbtopk `computeBlockwiseWithinKCounts` (TensorTopK.cu:920-1083, ROCm branch) uses hipCUB BlockScan<uint32_t, RADIX_DIGITS> and logical-32 warp reductions that are self-consistent (L858-897 use 32-wide shuffles whose lane-0 result only needs lanes 0-31) - no finding.
- attention: with USE_FLASH_ATTENTION=0/USE_MEM_EFF=0 SDPA takes the math path = bmm + softmax: PersistentSoftmax (patch 8) and SoftMax.cu (patch 8) are the touch points; both unchanged in structure. Our gfx803 fused attention (tools/gfx803_fused_attention.hip, gfx803-train --sdpa) is an out-of-tree extension built against torch headers: its build against 2.15 (cpp_extension, stable-ABI changes, hipify) is UNVERIFIED and not part of this survey.
- pinned memory / copies: CachingHostAllocator.cpp still uses `cudaHostAlloc(..., cudaHostAllocDefault)` or `cudaHostRegister` option (L72-79, 197-250); Copy.cu uses cudaMemcpyAsync (L635). No ROCm-specific change found; the gfx803 "fine-grained host memory no-return atomic" and SDMA issues live in ROCr/CLR/ockl, not here (UNVERIFIED for 2.15 specifics).
- AMP: no gfx803-relevant change found in autocast; `at::ROCmBackwardPassGuard` (CUDABlas.cpp:590,1098) sets rocblas_gemm_flags_fp16_alt_impl on backward fp16 GEMMs: the flag is gfx90a-oriented; gfx803 rocBLAS (shim, own Tensile) behaviour with that flag UNVERIFIED (existing behaviour since 2.8: old CUDABlas.cpp has the same flag - not diffed in full).
- atomics: gpuAtomicAdd for Half/BFloat16 is CAS (Atomic.h:221-244), float `atomicAdd`; `gpuAtomicAddNoReturn` calls `unsafeAtomicAdd` (L367-375): on gfx803 resolved by HIP headers to CAS/hardware fallback (UNVERIFIED in ROCm 10 headers). reduction_template.cuh:665 and Reduce.cuh:829 use `__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent")` after the semaphore: relies on the compiler emitting L1 invalidate (buffer_wbinvl1_vol) on gfx8; the stale-L1 CLR patch is related. Check with large global reductions (OpInfo `sum/prod` on >1M elements; train_ab).
- No gfx8 handling anywhere in 2.15 (grep for gfx803/gfx8 finds nothing in aten/c10/cmake); `__GFX9__` appears only in Macros.h:389-399.

### (5) Schaka's PyTorch patches with no counterpart in ours
- gfx803-c10-warp-size-wave64.patch: claims C10_WARP_SIZE=32 on gfx803 makes every warp-reducing kernel drop half of each wave (sum of 64 ones returns 32.0 on RX 570). Reads the same as our root cause; 2.15 still has the `#if defined(__GFX9__) 64 else 32` in Macros.h:389-393, so the problem exists; applies cleanly. Our patches fix individual consumers instead; see section 4. No counterpart in ours because we rejected the flip (patch-2 header: group_norm), now addressed upstream (ReduceSum32).
- gfx803-int8-gemm-rocblas.patch: we already ported it (patch 1). Their version is the one that applies to 2.15. Claims 32/32 bit-exact int8 rocBLAS kernel calls on RX 570, 1.56 TOPS at 2048^3 (UNVERIFIED by us); our 2.8 numbers 4.05 TOPS for 2048^3 differ: the two claims should be re-measured.
- Build-environment items without counterpart: (a) TensorTopK.hip at -O0 via compiler wrapper (see compile note), (b) `python -m build`, (c) `USE_ROCM_CK_GEMM=0`, (d) `USE_DISTRIBUTED=1`, (e) ROCm/audio fork `release/2.11.0.2` and torchvision `release/0.28`: forks not diffed against upstream tags we use.
- Their open report: torch.topk fault on RX 580 with ROCm 10.1 / torch 2.14, float32 [2,4], k=2. Does 2.15 still show it? Source says the [2,4] case goes to warptopk (TensorTopK.cu:1486-1496 `should_use_warp_topk`: slice_size 4 <= 256); N1/N2 are not on that path. Cause unknown: candidates are hipCUB WarpMergeSort at wave64 on gfx803 or the -O0 compile of TensorTopK. rocm7.14/MIGRATION_NOTES.md documents only the compile-time memory (19.6 GB RSS in clang-23 at -O3, fixed with `set_source_files_properties -O1`), not the fault.

## 7. Vision and audio
- torchvision 0.29.2 (setup.py): stable ABI against torch 2.14 (`TORCH_TARGET_VERSION=0x020e...`, L84-87) -> works with 2.15. Hipifies `ops/cuda/*` itself (L180-212, `ensure_hipified`). GPU sources compile only if `torch.cuda.is_available()` or `FORCE_CUDA=1` (L37): keep `FORCE_CUDA=1` in Docker (no GPU at build). CARRY with new tag v0.29.2. No C10_WARP_SIZE/warpSize/shuffle use in torchvision/csrc (grep): the nms/roi kernels have no warp-size hazard of this class; atomicAdd on float in roi_align backward is CAS on gfx803 (slow, correct). `python setup.py bdist_wheel` still valid for vision.
- torchaudio 2.11.1: moved to maintenance; `load`/`save` need torchcodec (`__init__.py:9-120`); FFmpeg and sox extensions are gone, so `USE_FFMPEG=1` and the ffmpeg apt packages in our Dockerfile are obsolete; Chatterbox / ComfyUI audio nodes that call torchaudio.load/save will need torchcodec (itself needs an FFmpeg and a build) or soundfile: audit consumers before the swap. GPU C++ (iir_cuda.cu, rnnt/gpu, forced_align/gpu) is built only under `_USE_CUDA` (tools/setup_helpers/extension.py:36-37,80-113), never for ROCm in upstream 2.11.1; ROCm/audio fork may differ (Schaka uses `ROCm/audio release/2.11.0.2`): UNVERIFIED. Wheel is py3-none stable-ABI (`TORCH_TARGET_VERSION=0x020a...`).

## 8. Open questions / not verified
1. Does the ROCm 10.2 compiler still hang on TensorTopK.cu at gfx803 -O1+ (10.0 clang 23 fine, 10.1 clang 24 not)? Which compiler is 10.2?
2. ROCm/pytorch fork vs upstream v2.15.0: any ROCm-only commits we would miss (not compared).
3. Flip vs per-site decision needs the OpInfo sweep; no run done.
4. hipCUB/rocPRIM 4.8 warp_sort / warp_exchange on gfx803 (N3).
5. `--offload-compress` support in our ROCr/CLR/comgr stack.
6. MIOpen call-site API drift between torch 2.15 and the MIOpen we build.
7. Whether stub modules (accelerate/distributed) are still needed with a 2.15 USE_DISTRIBUTED=0 build.
8. Ubuntu 26.04 GCC/cmake versions with this torch; numpy/onnx wheels for 3.14.
