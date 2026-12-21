# The ROCm 10.2 stack for Polaris / gfx803: images, patches and services

> New here? The [front page](../README.md) gets you running with `./setup.sh`; this file is the detailed
> reference for how the images are built, run and checked.

Docker images for gfx803 cards: Polaris (RX 460, 470, 480, 540, 550, 560, 570, 580, 590) and the R9 Fury/Nano
generation that shares the gfx803 ISA. Everything runs on ROCm 10.2, with the parts AMD no longer builds for this
card rebuilt and patched.

| Image | Built from | What it holds |
| --- | --- | --- |
| `rocm-gfx803:rocm10.2-toolchain` | `Dockerfile`, `--target toolchain` | ROCm 10.2 with the patched runtime (ROCR, CLR), the patched device library and the patched compiler (LLVM 24, comgr). No math libraries, no PyTorch. The Ollama image compiles llama.cpp on it |
| `rocm-gfx803:rocm10.2` | `Dockerfile` | The base: the toolchain plus rocBLAS (with its Tensile kernels), rocSOLVER, rocSPARSE and MIOpen built for gfx803, PyTorch 2.15 with torchvision and torchaudio in `/opt/venv`, and the preloaded SGEMM shim |
| `rocm-gfx803-comfyui:latest` | `Dockerfile-ComfyUI` on the base | ComfyUI, six custom-node packs, sd-scripts, the gfx803 attention node and the LoRA training tools ([below](#comfyui-and-sd-15-lora-training)) |
| `rocm-gfx803-ollama:latest` | `Dockerfile-Ollama` on the toolchain | Ollama v0.40.21 with llama.cpp b12973 and the gfx803 patch set, plus llama.cpp's own `llama-server` and test tools ([below](#ollama-and-llamacpp-local-llms)) |

The [front page](../README.md) gives the results and where the project comes from;
[`FINDINGS.md`](FINDINGS.md) has the detail behind each fix, and
[`OPTIMIZATION_TARGETS.md`](OPTIMIZATION_TARGETS.md) the performance work. The phase-by-phase record of the move
to ROCm 10.2, with every gate result, is in [`migration/ROADMAP.md`](migration/ROADMAP.md) and
[`migration/results/`](migration/results/).

**Contents:** [Images and build stages](#images-and-build-stages) ·
[Why ROCm 10.2](#why-rocm-102) ·
[What gets rebuilt](#what-gets-rebuilt) ·
[The SGEMM shim](#the-sgemm-shim) ·
[What is switched off or not built](#what-is-switched-off-or-not-built) ·
[The compiler](#the-compiler) ·
[Building](#building) ·
[Running](#running) ·
[Verifying an image](#verifying-an-image) ·
[ComfyUI and SD 1.5 LoRA training](#comfyui-and-sd-15-lora-training) ·
[Ollama and llama.cpp (local LLMs)](#ollama-and-llamacpp-local-llms) ·
[Host caveats](#host-caveats) ·
[The ROCm 6.4.4 stack](#the-rocm-644-stack) ·
[Credit](#credit)

> **gfx803 is not a supported ROCm target.** AMD dropped it in ROCm 6.0. Everything here is best-effort and
> validated on one card, an RX 590 8 GB, on a host running Linux 6.18 LTS. The checks compare against CPU
> references: PyTorch op by op and the whole SD 1.5 and SDXL UNet, LoRA training, the library-level gates in
> [`tools/gate/`](../tools/gate/), and llama.cpp's own `test-backend-ops` and KL divergence against CPU logits.

## Images and build stages

`Dockerfile` is one multi-stage build. Each stage that compiles something writes its result into a small export
stage, and the stages below copy only that, so an edit to one patch rebuilds only the stages that depend on it.

| Stage | Source (pin) | What it builds | Patches |
| --- | --- | --- | --- |
| `rocr-builder` | `rocm-systems` tag therock-10.2, commit `43fa692e`, sparse `projects/rocr-runtime` | `libhsa-runtime64.so.1` (ROCR and its libhsakmt) | [`patches/rocr/`](../patches/rocr/) |
| `clr-builder` | `rocm-systems` `43fa692e`: `projects/clr`, `hip`, `hrr` | `libamdhip64.so.7`, `libhiprtc.so.7`, `libhiprtc-builtins.so.7` | [`patches/clr/`](../patches/clr/) |
| `devlibs-builder` | `llvm-project` tag therock-10.2, commit `bdc35841`, `amd/device-libs` | `ockl.bc` | [`patches/device-libs/`](../patches/device-libs/) |
| `llvm-builder` | `llvm-project` `bdc35841` (LLVM 24), SPIRV-LLVM-Translator `24a9abfe`, SPIRV-Headers `575b6512` | `libLLVM.so.24.0git`, `libLLVMAMDGPUCodeGen.a`, `libamd_comgr.so.3.5.0` with its embedded device libraries | [`patches/llvm/`](../patches/llvm/), plus the device-libs patch inside comgr |
| `llvm-check` | | compares the rebuilt compiler's gfx8 code with the stock compiler's on the probes | |
| `toolchain` | | the base image with every file above put in place, each checked for its SONAME, its patch markers and that no stock twin is left on the loader's path; `check-codegen-10.2.sh` and `check-comgr-10.2.sh` must report "fixed" | |
| `rocblas-builder` | `rocm-libraries` `8faffed0` (with `shared/tensile`) | `librocblas.so.5` and the gfx803 Tensile library | [`patches/rocblas/`](../patches/rocblas/) |
| `rocsolver-builder` | `rocm-libraries` `8faffed0` | `librocsolver.so.0` | [`patches/rocsolver/`](../patches/rocsolver/) |
| `rocsparse-builder` | `rocm-libraries` `8faffed0` | `librocsparse.so.1` | none; built with the patched compiler ([why](../patches/rocsparse/build-rocsparse-10.2.sh)) |
| `shim-builder` | this repository | `libgfx803_sgemm_shim_batched.so`, and the original shim for comparisons | [`patches/sgemm-shim-batched/`](../patches/sgemm-shim-batched/) |
| `miopen-builder` | `rocm-libraries` `8faffed0` (MIOpen 3.6.2) | `libMIOpen.so.1` and `MIOpenDriver` | [`patches/miopen/`](../patches/miopen/) |
| `pytorch-builder` | `ROCm/pytorch` release/2.15 `59c089ff`, `ROCm/vision` `e4290703`, `ROCm/audio` `5a0073f9`; uv 0.13.10, Python 3.12.16 | wheels for torch, torchvision, torchaudio | [`patches/pytorch/`](../patches/pytorch/) |
| final | | the toolchain plus the libraries above over the stock files, `/opt/venv`, the shim, the Python start-up modules, the end-state check | |

The base image is `rocm/dev-ubuntu-26.04:10.2.0-full`, pinned by digest as well as tag: AMD can re-push a tag, and a
moved base changes every stage below it. Ubuntu 26.04 ships Python 3.14; the images use Python 3.12 from uv, the
version the PyTorch fork and ComfyUI's node packs are tested against.

The LLVM stage builds in AMD's TheRock manylinux image (`gcc-toolset-13`), not on Ubuntu: the stock LLVM tools in the
base image import C++ library functions that only that toolchain provides, and a `libLLVM` built with Ubuntu's
GCC 15 does not export them.

The math, MIOpen and PyTorch stages start from `toolchain`, not from the final image, so that none of their build
steps runs with the preloaded SGEMM shim. The final stage copies the shim in and sets `LD_PRELOAD` after every build
step.

## Why ROCm 10.2

ROCm 6.4.4 was the last release this project built on ([below](#the-rocm-644-stack)). ROCm 10.2 brings a current
compiler, PyTorch 2.15 and the llama.cpp that newer models need (Qwen4-35B-A3B needs llama.cpp b12969 or later).
Only one stack is maintained, so the 10.2 images replace the 6.4.4 ones for every workload. On the LLMs measured, the
10.2 images meet or beat the last 6.4.4 image ([speed](#speed-of-the-shipped-image)); SD 1.5 steps and LoRA training
run at the same speed.

### What 10.2 dropped for gfx8, and what replaces it

Stock ROCm 10.2 does not run a gfx803 card at all. Each of these is fixed in the layer where it lives:

| What stock 10.2 does on gfx8 | Effect | Fix |
| --- | --- | --- |
| ROCR drops every GPU whose KFD doorbell type is 0 or 1 | the card is not an HSA agent | [`rocr-gfx8-legacy-doorbell-10.2.patch`](../patches/rocr/rocr-gfx8-legacy-doorbell-10.2.patch): accepts types 0 and 1 and rings them with their protocol |
| ROCR no longer maps a GFX7/8 AQL ring twice, back to back, as KFD expects | no queue larger than 64 packets | [`rocr-gfx8-double-mapped-aql-ring-10.2.patch`](../patches/rocr/rocr-gfx8-double-mapped-aql-ring-10.2.patch) |
| ROCR advertises the image extension for every agent, but its image address library no longer covers GFX8 | HIP's device setup fails and HIP rejects the card | [`rocr-gfx8-no-image-support-10.2.patch`](../patches/rocr/rocr-gfx8-no-image-support-10.2.patch): GFX7/8 report no image support. gfx803 has **no HIP image or texture objects** on this stack; no shipped workload uses them |
| ROCR creates SDMA copy engines only for ISA majors 9-12 | every host copy runs as a blit kernel on the compute units and competes with compute | [`rocr-gfx8-sdma-blit-10.2.patch`](../patches/rocr/rocr-gfx8-sdma-blit-10.2.patch): restores a GFX7/8 SDMA blit. Host-to-device 10.5 -> 12.3 GiB/s, copy and compute overlap 20% -> 100%, Gemma 4 2k prompt read 363.8 -> 460.7 tok/s ([`sdma.md`](migration/results/sdma.md)) |
| libhsakmt maps pinned host memory `MAP_SHARED`, which is shmem and stays in 4 KiB pages | host compaction migrates those pages, and every migration evicts the GPU queues for about a second | [`rocr-paged-host-mem-private-10.2.patch`](../patches/rocr/rocr-paged-host-mem-private-10.2.patch): `MAP_PRIVATE` when shmem cannot get huge pages ([host caveats](#host-memory-compaction-and-queue-eviction-stalls)) |
| The gfx8 command processor does not keep the shader caches coherent at a dispatch boundary (in every ROCm) | a kernel can read a page's old contents from the vector L1 after a copy refilled it | [`clr-gfx8-tc-invalidate-10.2.patch`](../patches/clr/clr-gfx8-tc-invalidate-10.2.patch): a PM4 wait and cache invalidate in front of each dispatch; HIP graphs on gfx7/8 replay through the classic per-command executor, whose launches carry it. [`clr-gfx8-tc-producers-only-10.2.patch`](../patches/clr/clr-gfx8-tc-producers-only-10.2.patch) then keeps it only where a stale line can exist: behind kernels with buffer instructions other than loads that the runtime proves to go through an MTYPE_NC descriptor (the gfx803 mat-vec kernels since llama.cpp patch 168), on every queue until that slot has retired, and after new memory |
| Device-side updates of an HSA signal never change its value on gfx8 | device `printf`, `assert()` and every other hostcall hang | [`ockl-gfx8-signal-returning-atomics-10.2.patch`](../patches/device-libs/ockl-gfx8-signal-returning-atomics-10.2.patch), also built into comgr so run-time compiled kernels get it |
| LLVM 24 generates wrong or slow gfx8 code in ten places | wrong results, faults, spills | ten compiler patches ([below](#the-compiler)) |
| rocBLAS, rocSOLVER and rocSPARSE carry no gfx803 code: their device code moved into per-architecture kpack archives, and there is none for gfx8 | rocBLAS aborts, rocSOLVER reports success and leaves its output unchanged, rocSPARSE cannot create a handle ([`a4.md`](migration/results/a4.md)) | rebuilt for gfx803 |
| MIOpen ships no gfx803 database or code objects | its run-time compiled kernels still work, but 3x3 convolutions have no fast path | rebuilt with a Winograd F(2x2,3x3) solver and four fixes |
| PyTorch's device code uses 32-lane warps on every AMD target that is not GFX9 | wrong top-k, k-th value and median on gfx803's 64-lane waves | [`gfx803-c10-warp-size-64-2.15.patch`](../patches/pytorch/gfx803-c10-warp-size-64-2.15.patch) |

## What gets rebuilt

| Component | Version and pin | Patch set | Why |
| --- | --- | --- | --- |
| ROCR-Runtime + libhsakmt | rocm-systems therock-10.2 `43fa692e` | [`patches/rocr/`](../patches/rocr/): legacy doorbell, double-mapped AQL ring, no image support on GFX7/8, SDMA blit for GFX7/8, private paged host memory | the card does not run without the first three; the last two are speed |
| CLR (HIP runtime, hipRTC) | rocm-systems therock-10.2 `43fa692e` | [`patches/clr/`](../patches/clr/): vector-L1 and scalar-cache invalidate ahead of a dispatch, placed only behind kernels whose code can leave a stale line (buffer, image or scalar-buffer instructions, calls; not plain buffer loads whose descriptor the scan proves to be MTYPE_NC) and after new allocations; HIP graph replay through the classic executor on gfx7/8 | stale reads between dispatches; graph replays read stale data in 999 of 1,000 steps without the routing ([`a2.md`](migration/results/a2.md)); the invalidate ahead of every dispatch cost 5-11% of each decoded token ([`launch.md`](migration/results/launch.md)) |
| Device library (ockl) | llvm-project therock-10.2 `bdc35841` | [`patches/device-libs/`](../patches/device-libs/) | hostcall hangs |
| LLVM, clang, lld, comgr | llvm-project therock-10.2 `bdc35841` (LLVM 24) | [`patches/llvm/`](../patches/llvm/) 0001-0010 | [below](#the-compiler) |
| rocBLAS + Tensile | rocm-libraries `8faffed0` (rocBLAS 5.8) | [`tensile-gfx803-wgm-vgpr-clobber-10.2.patch`](../patches/rocblas/tensile-gfx803-wgm-vgpr-clobber-10.2.patch) | the Tensile kernel writer lets the work-group-mapping block's multiply take the VGPRs of the tile assignment on gfx803, which has no `s_mul_hi_u32`; forced runs of the affected solutions are wrong in 823 of 824 cases without the patch, 0 with it ([`r1.md`](migration/results/r1.md)) |
| rocSOLVER | rocm-libraries `8faffed0` | [`rocsolver-gfx8-wavesize-10.2.patch`](../patches/rocsolver/rocsolver-gfx8-wavesize-10.2.patch) | the compile-time wave size was 64 only under `__GFX9__`; gfx8 got 32, which halves the condition estimate of `gecon` for n >= 33 |
| rocSPARSE | rocm-libraries `8faffed0` | none | needs the patched compiler: its stable warp sort relies on the saturating subtract that LLVM patch 0004 keeps |
| MIOpen | rocm-libraries `8faffed0` (MIOpen 3.6.2) | [`patches/miopen/`](../patches/miopen/): Winograd F(2x2,3x3) HIP solver for gfx8; the grouped fused direct convolution reads past its weights; the product reduction starts from 0; spatial batch-norm training variant 1 reads across channel planes when H*W is not a multiple of 4; MIOpenDriver's batch-norm reference adds epsilon twice | correctness, and a fast 3x3 path; the last one is a test-tool fix |
| PyTorch, torchvision, torchaudio | ROCm/pytorch release/2.15 `59c089ff`, ROCm/vision `e4290703` (0.29.2), ROCm/audio `5a0073f9` (2.11.1) | [`patches/pytorch/`](../patches/pytorch/): `C10_WARP_SIZE` 64 in GFX8 device code; `torch._int_mm` routed to rocBLAS where hipBLASLt has no kernels | 32-lane assumptions in reductions, top-k and sort; `_int_mm` failed on every call |
| SGEMM shim | this repository | [`patches/sgemm-shim-batched/`](../patches/sgemm-shim-batched/) | speed ([below](#the-sgemm-shim)) |

Every patch is applied by a `.sh` driver or a build script that then greps for a marker string, and the build stops
when the marker is missing. Each patch header says why the patch exists, what breaks without it, and on which image
and card it was verified.

Every other library (rocPRIM, hipCUB, rocRAND, rocFFT, hipBLAS, hipSOLVER, hipSPARSE and the rest) is the base
image's own. The header-only ones compile into the rebuilt libraries with the patched compiler.

## The SGEMM shim

[`patches/sgemm-shim-batched/`](../patches/sgemm-shim-batched/) is a library that replaces `rocblas_sgemm`,
`rocblas_gemm_ex` and their strided-batched forms with register-tiled gfx803 kernels, for standard-algo fp32 calls
and for fp16 calls with fp32 compute. The final stage preloads it for every process
(`LD_PRELOAD=/opt/rocm/core-10.2/lib/libgfx803_sgemm_shim_batched.so`), so every image built on the base inherits it.
MIOpen's GEMM-based convolutions and the GEMM inside its Winograd solver run through it, and so do llama.cpp's prompt
matrix products (Ollama patch 106).

With the CLR cache fix, rocBLAS's own Tensile kernels give the right result on every shape checked (138 of 138 calls
in [`a4.md`](migration/results/a4.md)). The shim stays because it is faster: on the five SD shapes in that file,
rocBLAS alone is 2.4-2.9x slower in fp32 and 1.7-2.3x slower in fp16. The shim runs those shapes at 3.2-4.7 TFLOPS
in fp32 and 3.9-6.0 in fp16 on an RX 590.

Switches, read at the first call:

| Variable | Effect |
| --- | --- |
| `GFX803_SGEMM_SHIM_DISABLE=1` | every call goes to rocBLAS |
| `GFX803_SGEMM_SHIM_NO_FP16=1` | fp16 calls go to rocBLAS |
| `GFX803_SGEMM_SHIM_NO_BATCHED=1` | strided-batched calls go to rocBLAS |

The original shim from [`patches/rocblas/sgemm-shim/`](../patches/rocblas/sgemm-shim/) is still built, at
`/opt/rocm/core-10.2/lib/libgfx803_sgemm_shim.so`, for comparisons only. It takes the fp32 entry points and not the
strided-batched calls, and on 10.2 it is slower than rocBLAS. Nothing loads it by default.

## What is switched off or not built

- **No MIGraphX and no ONNX Runtime.** No shipped workload needs them, and they are not built. The 6.4.4 images
  have both ([below](#the-rocm-644-stack)).
- **No HIP image or texture objects** on gfx803 (the ROCR image patch above). The image and texture calls return an
  error on this card.
- **No OpenCL.** Only HIP is built and tested.
- **hipBLASLt** has no gfx803 kernels. PyTorch needs it at configure and link time and keeps gfx803 on rocBLAS by
  itself; the image also sets `TORCH_BLAS_PREFER_HIPBLASLT=0`. MIOpen is built with `MIOPEN_USE_HIPBLASLT=Off`.
- **Composable Kernel, MLIR and hipConv** are off in MIOpen (`MIOPEN_USE_COMPOSABLEKERNEL=Off`,
  `MIOPEN_USE_MLIR=Off`, `MIOPEN_USE_HIPCONV=Off`); none supports gfx8. MIOpen's per-architecture CK plugins from
  the base stay on disk and are not used on gfx803.
- **PyTorch** is built with `USE_FLASH_ATTENTION=0` and `USE_MEM_EFF_ATTENTION=0` (both pull in AOTriton, which has
  no gfx8 kernels; scaled dot-product attention takes the math path), `USE_ROCM_CK_GEMM=0`, `USE_ROCM_CK_SDPA=0`,
  `USE_DISTRIBUTED=0` and `USE_MKLDNN=0`; the reasons are in
  [`build-pytorch-2.15.sh`](../patches/pytorch/build-pytorch-2.15.sh). sd-scripts trains through `accelerate`, which
  still calls into `torch.distributed` in a single-process run; the start-up modules in
  [`runtime/python/`](../runtime/python/) answer those calls.
- **Triton is not built.** `torch.compile` with its default inductor backend is not available; ComfyUI, sd-scripts
  and the training tools run in eager mode. A Triton build for gfx803 also has to lower dot products without the
  `v_dot` instructions gfx803 lacks; [`triton_dot_probe.py`](../tools/correctness-suite/triton_dot_probe.py) checks
  that on an image that adds it.
- **rocRAND and rocFFT are not rebuilt.** No tested workload reaches them on the card.

**Expectations.** gfx803 has no packed fp16 arithmetic and no dot-product instructions, MIOpen's convolutions run
untuned, and there is no kernel fusion from CK or MLIR. This stack makes an inexpensive unsupported card useful; it
does not make it competitive. Measure before you rely on it for a large model.

## The compiler

### LLVM patches

The compiler in the toolchain image is LLVM 24 from llvm-project therock-10.2 with ten AMDGPU patches. The same
`libLLVM` sits inside comgr, so kernels that MIOpen and hipRTC compile at run time get the fixes too.
[`llvm-gfx8-codegen-10.2.sh`](../patches/llvm/llvm-gfx8-codegen-10.2.sh) applies them;
[`check-codegen-10.2.sh`](../patches/llvm/check-codegen-10.2.sh) compiles one probe per patch and reports "fixed" or
"stock" for each, and the toolchain stage stops unless every probe reads "fixed". The card reproducers are in
[`tools/gate/compiler/`](../tools/gate/compiler/).

| Patch | Fixes | Without it |
| --- | --- | --- |
| [0001](../patches/llvm/0001-amdgpu-callee-implicit-kernarg-10.2.patch) | non-inlined callees read implicit kernel arguments through the implicit-argument pointer | they read the queue pointer or aperture from a null base and fault |
| [0002](../patches/llvm/0002-amdgpu-gfx8-flat-lds-m0-10.2.patch) | FLAT accesses on gfx6-gfx8 set M0 | a generic access that lands in LDS is dropped |
| [0003](../patches/llvm/0003-amdgpu-gfx8-dynamic-lds-align-10.2.patch) | dynamic LDS is 16-byte aligned where accesses must be aligned | an unaligned DS access rounds its address down; fp16 `torch.mode` is wrong |
| [0004](../patches/llvm/0004-amdgpu-gfx8-carry-add-sub-clamp-10.2.patch) | the clamp bit survives when a literal is folded into a carry-out add or subtract | saturating adds wrap; rocPRIM's merge sort, and rocSPARSE's sorts with it, move elements |
| [0005](../patches/llvm/0005-amdgpu-gfx8-m0-preserved-across-calls-10.2.patch) | a callable function that writes M0 gives the caller's M0 back | the caller's next LDS access after the call goes wrong; 64 of 64 lanes on the reproducer |
| [0006](../patches/llvm/0006-amdgpu-gfx8-no-i8-slp-vf-10.2.patch) | the SLP vectorizer does not group i8 values on gfx8 (upstream 3df36a2b1872 made it do so) | int8 kernels need twice the registers; `torch._int_mm` 2048^3 8.58 ms instead of 4.34 |
| [0007](../patches/llvm/0007-amdgpu-sched-remat-revert-spilling-region-10.2.patch) | the scheduler's rematerialization stage reverts a region whose new schedule spills (backport of upstream 5eaa4e7e0d68) | llama.cpp's IQ4_XS matrix kernel spills 1,856 bytes per lane; `MUL_MAT` IQ4_XS n=512 1,055 ms instead of 28.4 |
| [0008](../patches/llvm/0008-amdgpu-sched-revert-by-summed-excess-10.2.patch) | opt-in (`-mllvm -amdgpu-sched-spill-area-revert=1`): where both schedules spill, keep the one with less register excess summed over the region | off by default, because it makes some rocBLAS, rocSOLVER and ATen kernels worse; llama.cpp's attention kernels gain from it, so the Ollama image passes it ([below](#device-flags-for-llamacpps-hip-backend)) |
| [0009](../patches/llvm/0009-amdgpu-gfx8-half-cast-cost-10.2.patch) | the cost model prices 16-bit truncations and bitcasts on gfx8 as the hardware runs them | the vectorizer builds vectors gfx8 has to unpack; llama.cpp's Q2_K matrix kernel scratch 3,160 -> 1,636 bytes |
| [0010](../patches/llvm/0010-amdgpu-gfx8-mad24-shared-sdwa-extract-10.2.patch) | a 24-bit multiply-add whose byte operand is shared by several multiplies is selected as `v_mad_i32_i24` again (it stopped after upstream 797fc5dde02d) | llama.cpp's q4_K matrix kernels spill; 14336x4096 at 9-33 columns 9.6-29.8 ms instead of 1.0-2.6 ([`r4.md`](migration/results/r4.md)) |

0001-0005 are correctness fixes for everything compiled in the images; 0006 restores int8 speed. 0007, 0009 and 0010
recover llama.cpp kernel speed that LLVM 24 lost against the 6.4.4 compiler. Each header has the reproducer and the
measurements.

### Device flags for llama.cpp's HIP backend

`Dockerfile-Ollama` compiles llama.cpp's HIP device code with

```
HIP_DEVICE_FLAGS="-mllvm -amdgpu-sched-spill-area-revert=1 -Xarch_device -fno-slp-vectorize"
```

- **`-fno-slp-vectorize`**: with SLP vectorization, the gfx803 decode attention kernels (patches 102 and 144) grow
  from 71 to 245 VGPRs at head size 256 and spill at head 256 with 8 query heads per KV head and at head 512.
  Without it they keep 6.4.4's registers and run 3.0-3.9x faster per call at 8k-32k keys. End to end, Gemma 4
  generation after an 8k prompt is 5.9% faster and Qwen3.6 35B-A3B 1.2% faster; short answers and prompt reads do
  not change. The only kernels it makes worse (copies, set-rows, concat) lose one wave of 8-9 without spilling
  ([`a8.md`](migration/results/a8.md), sections 3 and 6.3).
- **`-amdgpu-sched-spill-area-revert=1`** (LLVM patch 0008): the head-256 and head-512 attention tile kernels drop
  below 6.4.4's scratch traffic; nothing else in llama.cpp changes.

The flags apply to llama.cpp only. The base image's libraries are built with the compiler's defaults.

## Building

`./setup.sh` is the easy way. It checks the machine, asks which images to build, builds them in order with one log
per image in `setup-logs/`, and at the end starts a container that asks PyTorch for the card.

```
./setup.sh               # check, then ask what to build
./setup.sh --check       # only the checks
./setup.sh --all --yes   # toolchain, base, ComfyUI and Ollama, no questions
./setup.sh --comfyui     # base + ComfyUI
./setup.sh --ollama      # toolchain + base + Ollama
```

It checks Docker and its buildx plugin, `/dev/kfd`, a gfx803 card by PCI ID, VRAM (a warning under 7 GB), the host
kernel (a warning on 6.12 and 6.13), RAM (a warning under 15 GB) and disk space (it stops under 40 GB free and warns
under 100 GB: a full build needs about 100 GB).

By hand, from the repository root:

```
docker build -t rocm-gfx803:rocm10.2-toolchain --target toolchain -f Dockerfile .
docker build -t rocm-gfx803:rocm10.2 -f Dockerfile .
docker build -t rocm-gfx803-comfyui:latest -f Dockerfile-ComfyUI --build-context tools=tools .
docker build -t rocm-gfx803-ollama:latest -f Dockerfile-Ollama .
```

No prebuilt images are published. Everything builds locally with plain `docker build`.

**Time.** A first full build takes several hours. LLVM and rocBLAS (Tensile) are the longest stages, then PyTorch
and MIOpen. Docker's layer cache keeps a stage until its inputs change, so the hours are a one-time cost: a MIOpen
patch rebuilds MIOpen and the final stage, a shim edit only the shim, and an Ollama patch only the Ollama image. The
PyTorch stage uses a ccache cache mount (`gfx803-pytorch-2.15-ccache`) that survives image deletion.

**Parallelism.** `BUILD_PARALLEL_LEVEL` (default 4) caps the compile jobs of every stage, and `LLVM_PARALLEL_LEVEL`
(default 4, at most 14) those of the LLVM stage, whose link steps need several GB of RAM each. At 4 the LLVM stage
alone takes hours. On a machine with RAM to spare and nothing else running, pass more:

```
docker build --build-arg BUILD_PARALLEL_LEVEL=12 --build-arg LLVM_PARALLEL_LEVEL=8 \
    -t rocm-gfx803:rocm10.2 -f Dockerfile .
docker build --build-arg JOBS=8 -t rocm-gfx803-ollama:latest -f Dockerfile-Ollama .
```

`Dockerfile-Ollama` takes `JOBS` (default 6) for its llama.cpp and Go builds.

**Disk.** About 100 GB for the full set: the base image, the build stages and the build cache. The images share
most of their layers.

## Running

Any ROCm container needs `/dev/kfd` and `/dev/dri` passed through and the groups that own them:

```
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video \
    rocm-gfx803:rocm10.2 \
    python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The image sets what gfx803 needs (`TORCH_BLAS_PREFER_HIPBLASLT=0`, the SGEMM shim in `LD_PRELOAD`,
`PYTORCH_ROCM_ARCH=gfx803`, and the pip and uv constraints that keep its torch build in place); no `-e` flags are
needed. No GFX version override is needed either: the patched runtime runs the card as gfx803.

`PYTORCH_ROCM_ARCH=gfx803` matters when you build a PyTorch extension on the image: a `docker build` has no card to
look at, and without the variable hipcc compiles for its own default target, which is not gfx803. The build gives no
error; the kernels fail only at launch. `/opt/pip-constraints.txt` pins torch, torchvision and torchaudio
(`PIP_CONSTRAINT`, `UV_CONSTRAINT`), so a package that depends on torch cannot swap in a generic wheel without gfx803
code; you get a resolution error instead.

[`container-args.sh`](../container-args.sh) holds what the start scripts pass to `docker run`, for reuse in your own
scripts (`. ./container-args.sh`):

| Function | What it gives |
| --- | --- |
| `gfx803_gpu_args` | `--device` for `/dev/kfd` and `/dev/dri`, `--group-add video`, the caller's uid and gid plus the groups that own the device nodes, `HOME=/home/gfx803`, the host's time zone. `GFX803_DEBUG=1` adds `AMD_SERIALIZE_KERNEL=3` and `HIP_LAUNCH_BLOCKING=1` |
| `gfx803_container_args DIR` | the above plus the data mounts under `DIR`, and MIOpen's user database and kernel cache in `DIR/miopen/` (`MIOPEN_USER_DB_PATH`, `MIOPEN_CUSTOM_CACHE_DIR`) |
| `gfx803_fit_target HEADROOM` | the VRAM other programs hold now (amdgpu's in-use figure minus what ROCm processes hold) plus `HEADROOM` MiB: the margin llama.cpp's fit should leave free |
| `gfx803_service_status NAME` | whether a start script's container runs |

`RUN_AS_ROOT=1` runs a start script's container as root instead of the caller.

| Script | Image | Serves |
| --- | --- | --- |
| [`start-comfyui.sh`](../start-comfyui.sh) | `rocm-gfx803-comfyui:latest` | ComfyUI on `127.0.0.1:8188` ([below](#start-comfyuish)) |
| [`start-ollama.sh`](../start-ollama.sh) | `rocm-gfx803-ollama:latest` | Ollama on `127.0.0.1:11434` ([below](#start-ollamash)) |
| [`start-qwen4.sh`](../start-qwen4.sh) | `rocm-gfx803-ollama:latest` | Qwen4-35B-A3B through llama-server on `127.0.0.1:8092/v1` ([below](#qwen4-35b-a3b-start-qwen4sh)) |

They share the card's 8 GB: run one model server at a time, and stop it before ComfyUI work.

## Verifying an image

Four layers of checks, from cheapest to most thorough.

1. **The end-state check, no card needed.** [`runtime/check-image.sh`](../runtime/check-image.sh) is the last build
   step of the base, ComfyUI and Ollama images and is installed at `/opt/gfx803/check-image.sh`. It checks: one torch,
   at the pinned versions; every HIP code object in the Python environment built for gfx803 only; each rebuilt library
   present once and found by the loader; the patch markers in the files that are loaded; the compiler and comgr still
   generating the patched gfx8 code; the start-up modules and the preloaded shim in place. Libraries named on its
   command line (an image's own HIP extensions) must carry gfx803 code only and resolve the HIP runtime to the rebuilt
   file. Run it again after you add packages to an image:

   ```
   docker run --rm rocm-gfx803-comfyui:latest /opt/gfx803/check-image.sh
   ```

2. **The smoke test.** [`verify.py`](../verify.py) runs a rocBLAS GEMM through PyTorch against the CPU, checks that the
   gfx803 Tensile tables carry the corrected work-group mappings, and runs a MIOpen convolution:

   ```
   docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video \
       -v "$(pwd)/verify.py:/verify.py:ro" rocm-gfx803:rocm10.2 python3 /verify.py
   ```

3. **The image gate.** [`tools/imgvalidate.sh`](../tools/imgvalidate.sh) `<image>` runs the end-state check, then, on
   the card, one process per fresh container: `verify.py`; the cache-coherence probes from
   [`tools/tc-staleness/`](../tools/tc-staleness/); the rocBLAS staleness probe with a control arm that must reproduce
   the corruption with the cache fix switched off; the fp16 GEMM and convolution sweep of the shim's routes; and the
   PyTorch op suite against the CPU. Logs go to `workspace/imgval/` (`IMGVAL_DIR` changes it). `IMGVAL_STEP` takes a
   wrapper that serialises the card with other users and checks the kernel log after each step.

4. **The layer gates.** [`tools/gate/`](../tools/gate/) holds the checks each layer was accepted with, each folder with
   a README: [`bringup`](../tools/gate/bringup/) (the card as an HSA agent, queues of 16384 packets, HIP and HSA vector
   adds), [`runtime`](../tools/gate/runtime/) (cache fix, device printf, doorbell and ring under queue eviction,
   copies, pageable memory), [`compiler`](../tools/gate/compiler/) (one card reproducer per LLVM patch),
   [`blas`](../tools/gate/blas/) (rocBLAS, the shim, rocSOLVER and rocSPARSE at library level, and the work-group
   mapping sweep), [`miopen`](../tools/gate/miopen/) (Winograd, fusion, reductions and batch norm against references)
   and [`pytorch`](../tools/gate/pytorch/) (warp-size checks, `int_mm`, first-contact cases).
   [`tools/correctness-suite/`](../tools/correctness-suite/) has the op sweeps and the PyTorch OpInfo comparison, and
   [`tools/sdxl-check/`](../tools/sdxl-check/) compares an SDXL run and a single UNet evaluation against a reference.

If a check hangs or a process dies without a traceback, read the host's kernel log (`journalctl -k`) before you
suspect the image, and see [Host caveats](#host-caveats).

## ComfyUI and SD 1.5 LoRA training

`Dockerfile-ComfyUI` builds on `rocm-gfx803:rocm10.2`, each part pinned to the commit it was verified with:

| Part | Pin |
| --- | --- |
| ComfyUI | `65787d66` |
| ComfyUI-Manager | `2a6cb164` |
| ComfyUI-GGUF (leejet) | `373048b8` |
| ComfyUI_essentials | `9d9f4bed` |
| ComfyUI-Impact-Pack / Impact-Subpack | `429d0159` / `50c7b71a` |
| sam2 | `2b90b9f5` |
| sd-scripts | `690ea7f9` |

```
docker build -t rocm-gfx803-comfyui:latest -f Dockerfile-ComfyUI --build-context tools=tools .
```

bitsandbytes is removed: it has no gfx803 build. The image starts ComfyUI with
`--listen 0.0.0.0 --lowvram --use-split-cross-attention --fp16-vae --disable-dynamic-vram`:

- `--fp16-vae`: a 1024 px SDXL decode in fp32 runs out of memory and falls back to tiling, 14.3 s against 3.4 s in
  fp16. The original SDXL VAE overflows in fp16; use the fp16-fix VAE with SDXL.
- `--disable-dynamic-vram`: ComfyUI's dynamic VRAM manager is untested on gfx803.

The container listens on all of its own interfaces; `start-comfyui.sh` publishes the port on the host's loopback
address only.

With the attention node below, an SDXL 1024 px image takes 2.9 s per sampler step at a whole-card peak of about
7.3 GB, and its latent matches the 6.4.4 stack's to fp16 rounding: one fp16 UNet evaluation is as close to a float32
CPU reference on 10.2 as on 6.4.4 ([`a7.md`](migration/results/a7.md), section 4).

### start-comfyui.sh

[`start-comfyui.sh`](../start-comfyui.sh) runs the image with the card passed through and the data next to the
script, in git-ignored folders: `ComfyUI/` (models, custom nodes, inputs, outputs), `miopen/` (MIOpen's find database
and kernel cache, which saves a long search and compile in every new container) and `workspace/` (training data, runs
and LoRA output).

```
./start-comfyui.sh            # ComfyUI on http://localhost:8188
./start-comfyui.sh bash       # a shell in the container instead
./start-comfyui.sh --status   # whether it runs
```

The container runs as the user who starts it, plus the host groups that own `/dev/kfd` and `/dev/dri/renderD*`, so
outputs, runs and LoRAs belong to that user. Folders left over from running as root need a one-time
`sudo chown -R "$(id -u):$(id -g)" workspace ComfyUI miopen`.

ComfyUI has no login, and its Manager can install and run custom code, so it accepts connections from this machine
only. `GFX803_COMFYUI_LISTEN=0.0.0.0` makes it reachable from the LAN at `http://<this machine>:8188`; do that only on
a network you trust.

### The gfx803 attention node

The image compiles three gfx803 kernels into `/opt/gfx803-attn` and stages the `ComfyUI-gfx803-attention` node: a
fused online-softmax attention for head sizes 40, 64 and 80 that reads fp16 in place, a vectorized GEGLU and a
vectorized GroupNorm. The attention kernel avoids the 2.3 GB score matrix that PyTorch's math attention allocates at
512 px. With the node, an SD 1.5 UNet step at 512 px takes 344.6 ms on 10.2 against 343.1 ms on 6.4.4
([`a7.md`](migration/results/a7.md)); on 6.4.4 the node took that step from 392 to 342 ms. GroupNorm and GEGLU take
fp32 inputs only, so at ComfyUI's default fp16 only the attention kernel runs. The node acts on inference only; calls
that need gradients go to PyTorch.

[`tools/ComfyUI-gfx803-attention/install.sh`](../tools/ComfyUI-gfx803-attention/install.sh) installs the node into a
ComfyUI folder on the host and compiles the kernels with the base image's `hipcc` when the host has none
(`GFX803_IMAGE` names another image). A library links the HIP runtime of the ROCm it was built with by soname
(`libamdhip64.so.6` on ROCm 6, `.so.7` on 10.2) and does not load against another: a copy built for the 6.4.4 stack
silently falls back to PyTorch's attention here. The script records which compiler built each library and rebuilds
it when that changes. Remove the node's folder from `ComfyUI/custom_nodes/` to turn it off.

### LoRA training

LoRA training uses `gfx803-train` ([`training/gfx803-train.sh`](../training/gfx803-train.sh)), inside the container:

```
gfx803-train                 # interactive menu (on a terminal)
gfx803-train --list-data     # datasets under /workspace/training_data
gfx803-train --data <set>    # train on one
gfx803-train --help          # every option
```

Run with no options on a terminal, it opens a menu: start a new run (dataset, base model, VAE, steps, learning rate,
LoRA rank, clip skip, VRAM limit, picked with the arrow keys) or resume an unfinished one. The menu hands its choices
to the same option parser as the command line and prints the equivalent command. `--menu` opens it explicitly;
`GFX803_TRAIN_NO_MENU=1` skips it.

A dataset is a folder under `workspace/training_data/` with sd-scripts' `<repeats>_<trigger>/` subfolders of images
and `.txt` captions. sd-scripts' WD14 tagger runs on ONNX Runtime, which these images do not have; caption on another
machine or by hand.

Defaults: the SD 1.5 base checkpoint at `ComfyUI/models/checkpoints/SD15/v1-5-pruned-emaonly.safetensors`,
`vae-ft-mse-840000-ema-pruned` from `ComfyUI/models/vae/`, fp16 mixed precision (the frozen model in fp16, the LoRA
weights in fp32, the loss scaled against underflow), AdamW at 1e-4, LoRA dim and alpha 8, 1200 steps with a checkpoint
and resume state every 100. Each run is recorded under `workspace/runs/<name>/` and can be resumed (`--resume-run`); a
run whose loss turns NaN stops, drops the NaN checkpoints and resumes from the last clean state. A healthy SD 1.5 LoRA
loss sits around 0.1-0.2. `--precision fp32` keeps everything in fp32. `--train-text-encoder` also trains LoRA
weights in CLIP at its own rate (`--te-lr`, default 5e-5); it costs about 10% per step and about 320 MiB of VRAM at
384 px, and overfits quickly. The UNet's attention runs through the fused kernels in
[`tools/gfx803_fused_attention.hip`](../tools/gfx803_fused_attention.hip), whose backward keeps no N x M matrices;
`GFX803_ATTN_TRAIN=0` uses PyTorch's attention instead.

Speed, SD 1.5, 512 px buckets, batch 1, gradient accumulation 4, fp16, dim 8, with a warm MIOpen database: 2.60 s per
step on 10.2, the same as on 6.4.4 ([`r4.md`](migration/results/r4.md), [`BASELINE.md`](migration/BASELINE.md)), at a
peak of about 3.5 GB. A cold MIOpen database adds a 50-100 s kernel search for each new bucket shape; the `miopen/`
folder keeps the results between containers.

`gfx803-train` caps PyTorch's VRAM. Uncapped, PyTorch keeps the memory it frees and grows until the card is full;
with a desktop on the card the driver then moves buffers to system memory and back, steps slow from seconds to a
minute, and the compositor fails to pin its framebuffers ("Failed to pin framebuffer with error -12"). By default the
cap leaves what the card's other users hold at startup plus 1 GB for the HIP runtime's context and loaded kernels,
measured from amdgpu's own VRAM counter, because ROCm's counts only compute allocations. It warns when a connected
display is left little headroom and stops only if the cap would be under 3 GB. `--vram-reserve MIB`,
`--vram-cap MIB|none`, `GFX803_VRAM_RESERVE` and `GFX803_VRAM_CAP` override it. fp16 training at 512 px fits beside
a desktop; fp32 without gradient checkpointing does not.

To check the card, the image and the shim together,
[`training/gfx803_unet_check.py`](../training/gfx803_unet_check.py) compares fp32 attention, linear, convolution and
normalization (forward and backward) and the whole SD 1.5 UNet against a float64 CPU reference:

```
python3 /opt/gfx803-training/gfx803_unet_check.py \
    --ckpt /opt/ComfyUI/models/checkpoints/SD15/v1-5-pruned-emaonly.safetensors
```

`pip check` in the build log reports conflicts around `opencv-python-headless`; they are harmless. If the card hangs
under load, [`tools/gpu-hang-capture/`](../tools/gpu-hang-capture/) records what it was running.

## Ollama and llama.cpp (local LLMs)

`Dockerfile-Ollama` builds [Ollama](https://github.com/ollama/ollama) v0.40.21 (commit `e0e73013`), which pins
llama.cpp b12973 (commit `59b71652`), on `rocm-gfx803:rocm10.2-toolchain`. The HIP backend is compiled for gfx803 only
(preset `rocm_v7_2_user_arch`, `AMDGPU_TARGETS=gfx803`) with the [device flags above](#device-flags-for-llamacpps-hip-backend),
against the toolchain's ROCm; Ollama's bundled ROCm libraries are removed, so the rebuilt runtime is the one that
loads. The scheduler and server patches are applied before the CPU build, because the scheduler lives in
`libggml-base`; the HIP patches after it. [`check-markers.sh`](../patches/ollama/check-markers.sh) then checks every
line of [`markers.tsv`](../patches/ollama/markers.tsv) in both trees and stops the build on a miss.

The image also carries llama.cpp's own tools in `/opt/llama/bin`: `llama-server`, `llama-bench`, `llama-perplexity`
(changed to parse special tokens, so a chat-formatted text scores the token stream a chat request produces) and
`test-backend-ops`, with the same `libggml-hip.so`.

### start-ollama.sh

```
./start-ollama.sh                   # start the server (no-op if it is running)
./start-ollama.sh pull qwen3:8b     # any other arguments run the ollama CLI in it
./start-ollama.sh --list            # the models in the store
./start-ollama.sh --logs            # follow its log
./start-ollama.sh --status          # whether it runs
./start-ollama.sh --stop            # stop it
```

The server listens on `http://127.0.0.1:11434`: the port is published on the host's loopback address. That address
serves Ollama's API and the OpenAI-compatible one under `/v1`. Models and Ollama's key live in `ollama/` next to the
script (git-ignored; `OLLAMA_DATA` moves it), mounted at `/home/gfx803/.ollama`. A server is ready about 25 s after the
start.

| Setting | Default | What it does |
| --- | --- | --- |
| `OLLAMA_KV_CACHE_TYPE` | `q8_0` | KV cache precision. q8_0 halves the context's VRAM and uses the gfx803 q8_0 decode attention kernel; Qwen3 8B at 16k needs 2.3 GB of f16 cache and spills layers to the CPU, but fits on the card with q8_0 |
| `OLLAMA_KEEP_ALIVE` | `-1` | a loaded model stays loaded until `./start-ollama.sh stop MODEL`; Ollama's own 5-minute default reloads large models between agent sessions |
| `OLLAMA_NUM_PARALLEL` | Ollama's | requests a model serves at once, each with its own cache of `num_ctx` tokens |
| `OLLAMA_PORT`, `OLLAMA_DATA` | `11434`, `./ollama` | where it listens and where the store lives |
| `GFX803_OLLAMA_HEADROOM_MIB` | `768` | VRAM kept free beyond what other programs hold when the server starts ([Fitting](#fitting-models-into-8-gb)) |
| `LLAMA_ARG_FIT_TARGET` | computed | the fit's whole margin in MiB, instead of the computed value |

When `ollama/moe-hot/` exists, the server gets `LLAMA_ARG_MOE_CACHE_LIST` pointing at it and
`LLAMA_ARG_MOE_CACHE_CPU_SHARE=1` ([hot experts](#hot-experts)).

### Environment defaults of the Ollama image

| Variable | Value | Why |
| --- | --- | --- |
| `OLLAMA_HOST` | `0.0.0.0:11434` | inside the container; the start script publishes it on loopback only |
| `OLLAMA_KV_CACHE_TYPE` | `q8_0` | as above |
| `HSA_ENABLE_SDMA` | `1` | copies on the DMA engine (the ROCR SDMA patch): host-to-device 10.5 -> 12.3 GiB/s and overlap with compute. The expert prefetch (patch 154) depends on it |
| `ROC_CPU_WAIT_FOR_SIGNAL` | `1` | the host waits for copy completion itself; without it an SDMA `POLL_REGMEM` wait can hang the engine ([`FINDINGS.md`](FINDINGS.md)) |
| `GGML_CUDA_DISABLE_GRAPHS` | `1` | HIP graphs off. Measured on the 6.4.4 stack, Qwen3.6 35B-A3B with hot experts: 39.2 tok/s without graphs, 36.6 with them. On 10.2, Qwen4-35B-A3B runs 20.2 tok/s without and 20.4 with, within noise, so the setting stays |

Patch-level switches, all on by default (set one to `0` for a comparison): `GGML_SCHED_PREFETCH_SLOTS` (2-4,
default 3), `GGML_SCHED_EARLY_HOST_INPUTS`, `GGML_SCHED_FILTERED_SLOTS`, `LLAMA_MOE_OVERLAP`, `LLAMA_MTP_DRAFT_VOCAB`,
`GGML_CUDA_GCN4_MMVQ_PAIRS`, `GGML_CUDA_GCN4_FA_DECODE_2TOK`, `GGML_CUDA_GCN4_BF16_MMVF`, `GGML_CUDA_GCN4_HC_FUSION`,
`GGML_CUDA_MOE_TAIL_POST_NORMS`, `GGML_CUDA_ATTN_OUT_NORMS`, `GGML_CUDA_MOE_REDUCTION_SINK`,
`GGML_CUDA_MMVQ_GLU_KEEP_INPUTS`, `GGML_CUDA_GCN4_MMVQ_SMALL_K`, `GGML_CUDA_GCN4_MMVQ_FUSE_COLS`,
`GGML_CUDA_GCN4_MMVQ_GROUP_COLS`, `GGML_CUDA_GCN4_MMVQ_MOE_PAIRS`, `GGML_CUDA_GCN4_FA_DECODE_Q4`,
`GGML_CUDA_GCN4_FA_SPARSE`, and in the HIP runtime `CLR_GFX8_TC_PRODUCERS_ONLY`. `GGML_CUDA_FUSED_NORMS_ROWS=1` limits
patch 196's fusions to one token, and `LLAMA_MOE_FIXED_MAX_TOKENS=4` gives patch 194's fixed tables 159's limit back.
Each patch header says what its switch changes.

### Hot experts

A MoE model too large for the card keeps its routed experts in system RAM, where the CPU computes them, and
llama.cpp's fit fills the VRAM left after the dense weights with whole layers of experts. A generated token selects a
few experts per layer, and some experts are selected far more often than others. Spent on every layer's most-used
experts instead, the same VRAM serves far more of a token's expert reads: for Qwen3.6 35B-A3B, 3.6 GB of whole layers
serve 20% of a chat's selections, and the same memory as a list of hot experts about half.

Patch 140 makes llama.cpp's MoE cache keep a calibrated list (`--moe-cache-list` or `LLAMA_ARG_MOE_CACHE_LIST`, with
`--moe-cache-cpu-share 1`): the listed experts fill the cache at load and stay, the card computes them, and the CPU
computes the rest. Patches 141 and 193 let the card skip the experts it does not hold, and patches 159 and 194 serve
every batch below the 32-token offload threshold the same way (speculative-decoding verify steps, short prompts). The cache alone took Gemma 4 26B-A4B from 20.7 to 25.1 tok/s and
Qwen3.6 35B-A3B from 24.6 to 27.1 ([`b3.md`](migration/results/b3.md)); the scheduler patches raise both further
([speed](#speed-of-the-shipped-image)).

A list is a text file of `layer expert` lines, most used first, named after the model's blob
(`ollama/moe-hot/sha256-<digest>.hot`). [`tools/moe_hot_calibrate.py`](../tools/moe_hot_calibrate.py) `MODEL` makes
one: with the Ollama service stopped, it has the model answer the chat prompts in
[`tools/moe_hot_prompts.json`](../tools/moe_hot_prompts.json), counts with llama-imatrix which experts each layer
selects over those transcripts, and writes the list (about 10 minutes for the 35B;
`--prompts tools/moe_hot_prompts_code.json` for a coding model). The list has to come from chat: one chosen on plain
document text serves about half as many of a chat's expert reads. Restart the service to use a new list. A model
without a list loads as before.

### Qwen4-35B-A3B: start-qwen4.sh

Ollama 0.40.21 cannot load Qwen4's architecture, so [`start-qwen4.sh`](../start-qwen4.sh) runs the Ollama image's own
`llama-server` in a container named `qwen4-server`, at `http://127.0.0.1:8092/v1`. Stop Ollama first.

```
./start-qwen4.sh            # start (replaces a running server); loading takes 1-3 minutes
./start-qwen4.sh --stop
./start-qwen4.sh --status
```

The measured files are the Q4_K_M upload of Hugging Face `OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF`
(`Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf` with its MTP draft head) and `mmproj-F16.gguf` from
`unsloth/Qwen4-35B-A3B-GGUF`. Another Q4_K_M of Qwen4-35B-A3B with an MTP head runs the same way (`QWEN4_MODEL`,
`QWEN4_MTP`). Settings, each measured on an RX 590 with no desktop against the same server without it:

| Setting | Default | Measured |
| --- | --- | --- |
| `CTX` | 32768 | |
| `KV` (KV cache type) | q8_0 | generation 8k tokens deep 19.6 instead of 16.4 tok/s; KL divergence against the CPU unchanged (0.0125) |
| `UB` (`-b/-ub`) | 2048 | a 2,976-token prompt reads at 392 instead of 281 tok/s: every batch copies the experts it uses to the card once |
| expert list (`QWEN4_HOT_DIR`, default `ollama/moe-hot`) | used when present | generation +7% with 2.9 GB of listed experts, +9.5% with 3.6 GB |
| `PRESET=long` | unset | `CTX=131072 KV=q4_0 UB=1024`: all layers stay on the card beside a light desktop (500 MiB); generation 26.6 tok/s at 127k tokens deep, headless ([`m3.md`](migration/results/m3.md)) |
| `DRAFT` (MTP head, one token per step) | 1 | short answers 31.5 instead of 27.1 tok/s (33.6 with the drafter on the shipped image) |
| `VISION` | 1 | the projector runs on the CPU (`--no-mmproj-offload`), which saves about 850 MiB of VRAM |
| `HEADROOM` / `FIT` | 1024 / unset | as in [Fitting](#fitting-models-into-8-gb) |
| `THREADS` | 8 | CPU threads for the experts in RAM: the physical core count |

Experts and the model's n-gram table are read into RAM at start (`-lm none -lzm off`); left memory-mapped they fall
out of the page cache, and every token waits on the disk (4-7 tok/s instead of 27-31). Sampling is the model card's
thinking preset (temperature 1.0, top-p 0.95, top-k 20, min-p 0), set in the script so that clients need no per-model
settings. `QWEN4_HOST=0.0.0.0` exposes the server to the network.

### Patches

Every patch is in [`patches/ollama/`](../patches/ollama/). Ollama applies `llama-cpp-server/` and `llama-cpp-sched/`
to its CPU tree and all three llama.cpp folders to its HIP tree, in file-name order, with `git apply`. Each header
states why before what, and how the patch was verified. "Generic" in a header means the code is not gfx803-specific
and was only measured on gfx803.

**Scheduler and graph** ([`llama-cpp-sched/`](../patches/ollama/llama-cpp-sched/)). Most of these matter when a MoE
model's experts sit in system RAM, where every layer of a token hands work from the card to the CPU and back.

| # | What | Why |
| --- | --- | --- |
| 112 | the device work of a MoE layer that does not depend on its routed experts (the shared expert) runs while the CPU computes the routed experts (`LLAMA_MOE_OVERLAP=0` off) | the card otherwise idles while the CPU works |
| 139 | a host split's results are handed to the next device split without blocking the host | the host waited for each copy. 151, 154 and 155 build on its events, so it stays even where it alone gains nothing |
| 140 | the MoE cache keeps a calibrated expert list ([hot experts](#hot-experts)) | whole layers on the card serve a fifth of the reads |
| 146 | Gemma 4's dense MLP runs on the card while the CPU computes the layer's experts | as 112, for Gemma 4 |
| 151 | a device split that produces the next CPU split's inputs is split in two, so the copies and the CPU experts start early (`GGML_SCHED_EARLY_HOST_INPUTS=0` off) | Gemma 4 generation 24.5 -> 31.7 tok/s, Qwen3.6 35B-A3B 29.7 -> 35.5 ([`b7.md`](migration/results/b7.md)) |
| 154 | prompt batches prefetch the next layers' host experts into slots on the copy stream (`GGML_SCHED_PREFETCH_SLOTS`, default 3) | without it every expert copy is exposed; Gemma 4 2k prompt 378 -> 454 tok/s, Qwen3.6 35B-A3B 475 -> 587 ([`b8p.md`](migration/results/b8p.md)) |
| 155 | batches of 32 to a few hundred tokens upload only the selected experts into 154's slots, overlapped with the previous expert product (`GGML_SCHED_FILTERED_SLOTS=0` off) | chat-length prompts take 5-20% less time ([`ov.md`](migration/results/ov.md)) |
| 158 | the MTP draft head computes only the first 98,304 vocabulary rows (`LLAMA_MTP_DRAFT_VOCAB=0` off) | the draft head's output product was a large share of a draft step ([`p3.md`](migration/results/p3.md)) |
| 159 | the list cache serves 2-4 token batches through its fixed tables | a speculative verify step read every expert from system RAM ([`m2.md`](migration/results/m2.md)) |
| 161 | Qwen4-35B-A3B's shared expert runs on the card while the CPU computes the routed experts | as 112, for layers without a cache lookup ([`p2.md`](migration/results/p2.md)) |
| 175 | the repetition-penalty sampler visits only the tokens it has seen while the candidate list is still the whole vocabulary | it looked up all 248,320 entries of a Qwen vocabulary in a hash map, 1.6 ms per token; Qwen generation through Ollama with presence penalty +5-8% ([`host.md`](migration/results/host.md)) |
| 194 | the list cache serves every batch below the offload threshold (5-31 tokens) through its fixed tables, for layers with quantized experts; replaces 159's 4-token limit (`LLAMA_MOE_FIXED_MAX_TOKENS` lowers it) | a short prompt read every expert from system RAM on the CPU although half of them sit in VRAM; 16-31 token prompts 10-27% faster on Qwen3.6 35B, Gemma 4 and Qwen4-35B, longer prompts and generation level ([`sp.md`](migration/results/sp.md)) |

**HIP kernels** ([`llama-cpp/`](../patches/ollama/llama-cpp/)):

| # | What | Why |
| --- | --- | --- |
| 100 | gfx803 MMQ tile table that drops the tiles which spill on gfx803 | the stock table picks Q4_K J=64, which spills hundreds of VGPRs ([`p100.md`](migration/results/p100.md)) |
| 101 | attention tile kernel at occupancy 1 for head 128 on gfx803 | at the stock occupancy 2 the prompt tiles spill 336-767 VGPRs |
| 102 | gfx803 decode attention kernel for q8_0 caches, one block per K/V head | generation slowed with context far more than the K/V traffic explains (Qwen3 8B 27.9 -> 20.9 tok/s at 8k deep) |
| 103 | quantized mat-vec (mmvq) computes two rows per warp on GCN | K-quant dot products are instruction-bound on gfx803, which has no integer dot product |
| 104 | dp4a emulated with SDWA byte selects on gfx803 | fewer instructions per emulated dot product |
| 105 | q5_K mat-vec loads its scales with one 16-byte load | four small loads per block |
| 106 | prompt matrix products run as fp32 GEMMs on the SGEMM shim, rows padded | MMQ emulates int8 dot products at about a third of the card's fp32 rate; the shim is faster and more precise |
| 107 | `CONCAT` with a transposed second source gets a direct kernel | 27 ms -> 1.14 ms per call |
| 111 | mat-vec reuses a q8_1-quantized input across products | the same input was quantized again for each product |
| 113 | mat-vec fuses an add that reaches it through a reshape | each decode dispatch costs about 4.3 us of command-processor time on gfx8 |
| 115 | the decode step of a Gated DeltaNet convolution is one kernel | dispatch count |
| 116 | the end of a MoE layer at one token (weighted sum, adds, next RMS norm, q8_1 quantize) is one kernel | dispatch count; with 165 it takes 39 of Qwen3.6 35B-A3B's 40 layers |
| 117 | Gated DeltaNet prompt batches at head size 128 run on a column kernel | the stock kernel took 26% of prompt GPU time on Qwen3.6 35B-A3B |
| 118 | MoE prompt experts as grouped fp32 GEMMs (Q4_K, Q6_K) | as 106, for MUL_MAT_ID |
| 119 | the MoE weighted reduction loads all expert rows before it accumulates, four columns per thread | it ran at 37 GB/s |
| 122 | single-token mat-vecs that read the same input run as one launch (gfx803 only) | dispatch count |
| 127 | 106's GEMM output is padded | output strides that are multiples of 8 KiB put every store in one DRAM channel |
| 128 | attention tile kernel with one query head per tile column on gfx803 | the vision encoder's attention ran at 0.21 TFLOPS |
| 129 | gfx803 prompt attention kernel for heads 40-80 | the vision encoder's attention ran at 1.2 of the card's 6.2 TFLOPS |
| 130 | the same for heads 96 and 128 | 0.9 TFLOPS at odd grouped-query ratios |
| 131 | the same for head 256 | 0.1-0.3 TFLOPS at grouped-query ratio 1 or odd |
| 132 | fp16 GEMMs through rocBLAS compute in fp32 on GCN | correctness: rocBLAS's fp16-compute kernels accumulate in fp16 |
| 133 | DPP butterfly reductions for max, any/all and half2 on GCN | each shuffle step is an LDS round trip; decode is made of small, latency-bound kernels |
| 135 | fp32 mat-vec (mmvf) unrolled by 8 | the router mat-vec waited out a memory latency per iteration (about 100 GB/s) |
| 136 | prompt attention blocks start in head order | large output strides put all stores in flight on one DRAM channel |
| 137 | 106's prompt GEMM pads the token count to 128 | the shim's fastest tile runs only on whole 128-column tiles |
| 141 | mat-vec skips an expert id of -1 | correctness: upstream indexes expert -1. The HIP part of 140 |
| 144 | gfx803 decode attention for head 512 (Gemma 4's global layers) | as 102 |
| 145 | prompt attention at head 512 as two fp32 GEMMs | the tile kernel spills about 6 KB per lane at head 512 and runs at 0.16 TFLOPS |
| 148 | 118's grouped GEMM for Q5_0 and Q8_0 experts | Gemma 4's down projections are Q8_0 and Q5_0 |
| 153 | prompt attention bounds of 129-131 re-tuned | the old bounds no longer sat at the crossover with the tile kernel |
| 156 | paired-dot mat-vec for q4_K, q5_K and q6_K at 2-4 columns (`GGML_CUDA_GCN4_MMVQ_PAIRS=0` off) | a two-token verify step costs 1.04-1.10x of one token instead of 1.23-1.41x; Qwen3.5 9B with MTP 34.1 -> 45.9 tok/s ([`p3.md`](migration/results/p3.md)) |
| 157 | gfx803 decode attention for two query tokens at once (`GGML_CUDA_GCN4_FA_DECODE_2TOK=0` off) | a verify pass went to the generic kernel: attention 519 us against 273 us for one token (Qwen3.5 9B) |
| 160 | BF16 mat-vec for Qwen4's hyper-connection products (`GGML_CUDA_GCN4_BF16_MMVF=0` off) | 7.8 ms of a ~48 ms Qwen4 token ([`p2.md`](migration/results/p2.md)) |
| 162 | Qwen4's hyper-connection ops fused, 8 kernels to 3 (`GGML_CUDA_GCN4_HC_FUSION=0` off) | dispatch count |
| 163 | the end of a Gemma 4 MoE layer at one token (expert sum, post-norms and adds, layer scale, next norm, q8_1) is one kernel instead of seven | dispatch count: each gfx8 dispatch leaves the card idle for a few microseconds |
| 164 | the norms of a Gemma 4 layer's attention output at one token are one kernel instead of five | as 163 |
| 165 | the MoE weighted sum moves next to its first reader, so 116 and 163 also take layers whose experts all run on the card | as 163. 163-166 together: Gemma 4 1,308 -> 958 dispatches per token, generation +7-9%, same bits ([`gfuse.md`](migration/results/gfuse.md)) |
| 166 | the dense MLP's input stays allocated until its GLU, so the gate/up/GLU mat-vec fusion is not refused | as 163 |
| 167 | an attention node that 102's decode kernel serves reserves no fp16 copies of K and V | the Gemma 4 drafter's context needed 939 MiB, now 434 ([`dft2.md`](migration/results/dft2.md)) |
| 168 | patch 156's mat-vec descriptors (reused by 176 and 177) use MTYPE_NC, the memory type of flat loads, instead of MTYPE_NC_NV; the HIP runtime's code scan proves the constant and puts no cache-maintenance slot behind those kernels | they were 21-27% of a MoE model's decode dispatches and the only decode kernels that still got a slot; same bits, generation +0.7-2.6% ([`b27.md`](migration/results/b27.md), [`r7.md`](migration/results/r7.md), [`m3.md`](migration/results/m3.md)) |
| 170 | one-token mat-vec rows shorter than two waves cover (MoE expert down projections) run one wave per block with four rows | up to two thirds of a block's lanes sat idle; those kernels 12-35% faster, generation up to 1%, same bits ([`mv.md`](migration/results/mv.md)) |
| 176 | the mat-vec's fused residual or bias add and 122's shared-input group also at 2-4 columns | a speculative verify batch lost the one-token fusions; Qwen3.5 9B with MTP +2.5%, same bits ([`mtok.md`](migration/results/mtok.md)) |
| 177 | 156's paired dot products in the small-batch MoE expert kernel | as 176, for the experts of a verify batch |
| 181 | the grouped fp32 MoE GEMM of 118/148 starts at a tokens-per-expert count per weight type (Q8_0 from 1, Q4_K and Q5_0 from 8, Q6_K 16) | chat-length prompts ran their experts on mmq's emulated int8 dot products ([`pk.md`](migration/results/pk.md)) |
| 182 | dense products with a Q4_K, Q5_0, Q8_0 or Q6_K weight at 16-512 columns run on the same fp32 tiles | the same, for attention, shared-expert and dense layers: Qwen3.5 9B chat turns 1.15-1.5x faster ([`pk.md`](migration/results/pk.md)) |
| 186 | 106's fp32 weight copies live in one buffer per device, shared by every llama context | each context (an MTP head runs in a second one) kept its own copies in a pool the fit does not count: about 400 MiB unplanned ([`mf.md`](migration/results/mf.md)) |
| 187 | the CPU's MUL_MAT_ID shares one-token expert products among its threads in 16 x 16 chunks taken from a counter (upstream #34600) | each expert was split statically, so one slowed thread held up the others at every layer; same bits, Gemma 4 generation +1.6%, Qwen3.6 35B +0.8% ([`ex2.md`](migration/results/ex2.md)) |
| 189 | opt-in `--moe-norm-cal`: with fewer experts per token than trained, the selected routing weights are divided by the trained top-k's sum (upstream draft #34752) | renormalizing over the surviving experts inflates the MoE output; Qwen3.6 35B at 5 of 8 experts KLD 0.114 -> 0.062; off by default, graph unchanged when off ([`ex2.md`](migration/results/ex2.md)) |
| 190 | 102's decode kernel also reads a q4_0 K and V cache (any mix with q8_0), and its K phase reads the query four values at a time (`GGML_CUDA_GCN4_FA_DECODE_Q4=0` off) | a q4_0 cache went to the generic vec kernel, and a two-token verify or a mixed cache converted the whole layer cache to fp16 on every step: Qwen4 at 128k with a q4_0 cache 12.0 -> 20.4 tok/s at 127k deep ([`kv4.md`](migration/results/kv4.md)) |
| 191 | projection adapters: `adapter.type = "projection"` holds one basis per layer output, and the graph applies `y - s B (B^T y)` to the token mixer's and the FFN's output (qwen4exp); loaded and switched per request like a LoRA, made by `tools/projection_adapter.py` | a directional-ablation edit as a LoRA costs Qwen4-35B-A3B 26-35% of its generation speed and turns off the expert list; as a projection 1.7-2.7%, same KL divergence ([`proj.md`](migration/results/proj.md)) |
| 193 | MUL_MAT_ID on MMQ and the fp32 tiles skips an expert id of -1 and zeroes that slot's row | correctness: the id helper counted -1 slots but stored them nowhere, so the matmul read rows chosen by unwritten memory (generic; the HIP part of 194, [`sp.md`](migration/results/sp.md)) |
| 196 | the fused decode norms of 116, 163 and 164 also for 2-4 tokens, one block per row (`GGML_CUDA_FUSED_NORMS_ROWS=1` off) | a speculative verify batch ran every layer's tail unfused: Gemma 4's verify step 1,318 -> 1,028 kernels, drafter-on generation +2.7-3.5%, same bits ([`dv.md`](migration/results/dv.md)) |
| 199 | when an indexer marks the mask as sparse (Qwen4's lightning indexer, `n_kv_max`), the gfx803 decode attention lists the kept rows first and reads only those (`GGML_CUDA_GCN4_FA_SPARSE=0` off) | the kernel read every cache row and added -inf for all but 2,051 of them: Qwen4-35B-A3B at 127k deep generates 20.5 tok/s, 26.0 with the listed read ([`sd.md`](migration/results/sd.md)) |

Patches 160-162 together: Qwen4-35B-A3B generation +18.6% under the plain fit, +22.7% with `start-qwen4.sh`'s
settings ([`p2.md`](migration/results/p2.md)).

**Server and Ollama:**

| Patch | What | Why |
| --- | --- | --- |
| [`090-mmproj-fit-target-device`](../patches/ollama/llama-cpp-server/090-mmproj-fit-target-device.patch) | the vision projector's fit target is indexed by the model's device list | it was indexed by registry position (generic) |
| [`192-slot-file-adapter-state`](../patches/ollama/llama-cpp-server/192-slot-file-adapter-state.patch) | a slot file records the adapter scales its cache was computed with; restore gives them back to the slot | with an adapter loaded, every restored conversation was read again in full, and a restore into a used slot could reuse a cache under the wrong adapter scale (generic; [`proj.md`](migration/results/proj.md#slot-save-and-restore-with-an-adapter-patch-192)) |
| [`draft-fit-pad`](../patches/ollama/ollama/draft-fit-pad.patch) | a Gemma 4 assistant drafter and a GPU vision projector count in the fit target, also when the user sets one | the fit planned without the drafter, which then overfilled the card |
| [`tool-parameters-empty-schema`](../patches/ollama/ollama/tool-parameters-empty-schema.patch) | a tool function without parameters is marshalled as an empty object schema | any OpenAI-compatible client that declares such a tool got HTTP 400 on every request |

**Kept but not built.** [`patches/ollama/unapplied/`](../patches/ollama/unapplied/) holds 109 (batched host copies; it
hung the SDMA engine before the image set `ROC_CPU_WAIT_FOR_SIGNAL=1` and has not been run with it) and 120, 121, 123,
124, 125 and 134, one-token fusions and a decode change written for llama.cpp b11232 that have no port to b12973. Its
[README](../patches/ollama/unapplied/README.md) has the details. The earlier prefetch patches 108, 126 and 143 live on
inside 154.

### Fitting models into 8 GB

llama.cpp fits each model to the VRAM that ROCm reports free and keeps a margin (`LLAMA_ARG_FIT_TARGET`). ROCm's free
figure leaves out the desktop's framebuffers and other programs' buffers. `start-ollama.sh` therefore reads the card's
in-use VRAM from amdgpu when it starts the server, subtracts what other ROCm processes hold (ROCm's figure already
leaves that out), and sets the margin to the rest plus `GFX803_OLLAMA_HEADROOM_MIB`. Start the server with your usual
programs open.

- **Headroom 768 MiB.** A MoE model on llama.cpp b12973 ends 550-750 MiB above the fit's plan: runtime, kernel scratch
  and pool allocations that the plan does not count ([`b3.md`](migration/results/b3.md)). The default leaves room for
  that and for the desktop to grow a little. `start-qwen4.sh` keeps 1024.
- **The Gemma 4 drafter.** `draft-fit-pad` gives the drafter a one-token batch and adds about 457 MiB to the target
  (its 434 MiB measured need with patch 167, plus a margin). The Gemma 4 Modelfiles ship with `draft_num_predict 0`
  (drafter off). With patch 196 it makes short answers 7-11% faster and wins after long prompts too, except at 64k
  beside a 950 MiB desktop, where it loses 2% after a 2k prompt: its fit pad takes VRAM from the expert list
  ([`dv.md`](migration/results/dv.md), [`dft2.md`](migration/results/dft2.md)).
- **Desktop VRAM.** A desktop on the card holds from a few hundred MiB to about 1 GB, depending on the compositor, the
  monitors and what is on screen. The fit counts it at the server's start, not later: a video or game opened after the
  model loaded comes out of the margin.
- **Measured with a desktop.** The shipped image was run with 950 MiB held by another process the way a desktop holds
  it ([`m3.md`](migration/results/m3.md)): every model fits; the tightest is Qwen4-35B-A3B with MTP, 437 MiB free at
  its peak. Qwen3.5 9B with its MTP head on peaks with 563 MiB free.
- **The Qwen3.5 9B MTP head.** Its Modelfile ships `draft_num_predict 0`. Patch 186 removed the VRAM step the head
  used to add on its first long prompt, so turning it on (`draft_num_predict 1` per request, or in a copy of the
  Modelfile) is a choice between faster generation and 7% slower prompt reads, not a fit risk.

A model's context length is part of its Ollama entry. To make a long-context entry from a model you have, write a
Modelfile in `ollama/import/` and create it inside the container:

```
# ollama/import/Modelfile-mymodel-32k
FROM qwen3:8b
PARAMETER num_ctx 32768
```
```
./start-ollama.sh create mymodel:32k -f /home/gfx803/.ollama/import/Modelfile-mymodel-32k
```

A new entry shares the original's weight files. Load it once and check `./start-ollama.sh ps`: a model that fits reads
100% GPU, a MoE with experts in RAM shows the split. Clients such as SillyTavern send their own context size with each
request, which replaces the entry's; set the client to the same value.

What decides how much context fits:

- **Architecture.** In hybrid models such as Qwen3.5, only every fourth layer keeps a growing KV cache, so context
  costs a fraction of what a dense-attention model of the same size needs.
- **Vision projectors.** A projector on the GPU and its worst case while encoding an image are reserved too (for
  Qwen3.5, 0.9 GB plus about 1.1 GB). An entry without the projector gets that memory back for context; keep a vision
  entry for images and a text entry for long conversations.
- **Full-precision output tensors.** Some uploads keep `output.weight` in bf16, and with a large vocabulary it can be a
  third of the model; every generated token reads it.
  [`ollama-tools/requant-output-head.py`](../ollama-tools/requant-output-head.py) converts just that tensor to q8_0 and
  copies the rest unchanged. Import the result with a Modelfile whose `FROM` is the new file.
- **Mixture-of-experts models.** A MoE far larger than the card still runs: attention, shared weights and the KV cache
  stay on the GPU and the routed experts in system RAM. Its speed follows system RAM speed and CPU cores. Set
  `PARAMETER use_mmap false` in its Modelfile so the experts are read into RAM once ([known issues](#known-issues)). A
  GGUF imported raw needs the `RENDERER` and `PARSER` lines of Ollama's own build of the model, or clients' tool calls
  are not recognised.

**Thinking.** Ollama turns reasoning on for models that support it unless the client sends `"think": false`.
SillyTavern's Text Completion mode builds the prompt itself, so there the switch is the reply prefix: **Start Reply
With** set to `<think>`, a blank line and `</think>` makes Qwen3 and Qwen3.5 answer directly.

### Verifying llama.cpp on hardware

`test-backend-ops` compares each GPU operation with llama.cpp's CPU backend, inside the image:

```
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video \
    --entrypoint /opt/llama/bin/test-backend-ops rocm-gfx803-ollama:latest test -b ROCm0 -o MUL_MAT
```

On the shipped image every case passes: `MUL_MAT` 2,845, `MUL_MAT_ID` 1,099, `FLASH_ATTN_EXT` 4,466, 4,858
two-token attention cases (`GGML_TBO_GCN4=eval2`) and 5,609 with a q4_0 cache; with the case patches in
[`patches/ollama/unapplied/`](../patches/ollama/unapplied/), `MUL_MAT` 2,901, `MUL_MAT_ID` 1,104, the 176/177
fusion groups 1,985, patch 196's fused norms 251 and patch 199's sparse decode cases 180
([`m3.md`](migration/results/m3.md)); all ops on ROCm0, 22,431 of 22,431 on the first b12973 build
([`b9.md`](migration/results/b9.md)). The risky sets pass as well: `MUL_MAT_ID` with skipped (-1) expert ids, 1,248
of 1,248, and the 193-194 set on MMQ and the fp32 tiles, 1,612 of 1,612; attention with fully masked rows, 6,517 of
6,517 (5,609 with a q4_0 cache), and the sparse decode cases with masked rows, 180 of 180. Run those only on a
headless host: a wrong result there is an out-of-range read that can fault the card.

KL divergence against CPU logits (`llama-perplexity --kl-divergence` against a saved CPU run, q8_0 KV cache),
headless:

| Model file | Text | Batch | Mean KLD |
| --- | --- | --- | --- |
| Qwen3.5-9B-Heretic-Q4_K_M | plain text, 2 x 2048 | default / `-ub 2` | 0.003779 / 0.003792 |
| Qwen3.6 35B-A3B heretic Q4_K_M | plain text, 2 x 2048 | `-ub 1` | 0.005219 |
| Gemma 4 26B-A4B heretic-ara i1-Q4_K_M | chat text with control tokens, expert list | `-ub 1` / `-ub 2` | 0.028398 / 0.029520-0.032920 |
| Qwen4-35B-A3B-Uncensored-Q4_K_M | `start-qwen4.sh` settings, `-c 512` | `-ub 1` | 0.014305 ± 0.001437 |

The shipped image repeats every digit of the image before it in the same session
([`m3.md`](migration/results/m3.md); the Qwen4 figure is from [`perf3.md`](migration/results/perf3.md)'s
configuration). For the MoE models the digits also depend on the VRAM free at load: the expert cache takes what the
fit leaves, so a desktop session, or another session's fit, moves which experts the card computes, and with them the
rounding. Gemma 4 at `-ub 2` gave 0.029520 on perf3 and 0.032920 on both images in the M3 session.

The Gemma 4 figure is higher for a known reason. On chat text with real control tokens, Gemma 4 is ill-conditioned
right after its turn markers: it amplifies differences of a few tenths of a percent, which every backend has against
exact arithmetic, into different distributions, with single tokens 15-25 nats apart. The CPU backend at another batch
size disagrees with itself as much (0.0373 mean, 14.1 nats at most), and a layer-by-layer float64 recomputation finds
no defect on either side ([`b2.md`](migration/results/b2.md), section 1). Figures around 0.012 for the 6.4.4 stack come
from a reference file in which those markers were tokenized as plain text, a different token stream
([`BASELINE.md`](migration/BASELINE.md)); compare only like with like.

Greedy text and speed: [`tools/llm-bench/llmbench.py`](../tools/llm-bench/llmbench.py) runs a fixed prompt set (six
short prompts, a 2k and an 8k prompt) through Ollama or llama-server and writes the texts and timings.

### Speed of the shipped image

Headless (no desktop), two rounds, thinking off, greedy. "Short" is the mean generation speed over six short
answers; "2k" and "8k" are the prompt read and the generation after it, in tok/s. Gemma 4 and Qwen3.6 35B-A3B run
through Ollama with `start-ollama.sh` and their expert lists, the 9B through Ollama, all with a q8_0 KV cache;
Qwen4-35B-A3B through `start-qwen4.sh` ([`m3.md`](migration/results/m3.md), which also has the figures of the image
before it, measured in the same session, and the same runs with 950 MiB held for a desktop).

| Model file, context | Short | 2k read | Gen after 2k | 8k read | Gen after 8k | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| Gemma 4 26B-A4B heretic-ara i1-Q4_K_M, 64k | 37.09 | 462.1 | 42.73 | 413.5 | 41.32 | 7,593 |
| Qwen3.6 35B-A3B heretic Q4_K_M, 32k | 41.53 | 601.1 | 47.18 | 571.6 | 45.86 | 7,598 |
| Qwen3.5-9B-Heretic-Q4_K_M, 32k | 36.14 | 281.4 | 35.65 | 273.8 | 34.80 | 6,215 |
| Qwen3.5-9B-Heretic-Q4_K_M, 32k, MTP (`draft_num_predict 1`) | 50.20 | 259.6 | 45.19 | 253.0 | 50.61 | 6,755 |
| Qwen4-35B-A3B-Uncensored-Q4_K_M, 32k, MTP (default) | 33.64 | 348.1 | 34.19 | 362.7 | 34.33 | 7,759 |

The 9B without its MTP head was last measured through Ollama on the perf3 image
([`perf3.md`](migration/results/perf3.md)); on llama-server, R7's test image with patch 168 generated 1.5% faster
than the image before M3 ([`r7.md`](migration/results/r7.md)). Qwen4's 2k read includes one slow read (332.7 tok/s; the other round read at
363.4). With `DRAFT=0`, Qwen4-35B-A3B last measured 27.09 short, 400.6 read at 2k and 402.8 at 8k on an earlier build
of the image ([`m2.md`](migration/results/m2.md)); the patches since then were measured with the drafter on.

With `PRESET=long` (128k context, q4_0 cache, `-b/-ub 1024`), Qwen4-35B-A3B generates 28.8 tok/s 8k tokens deep, 29.4
at 64k, 26.8 at 98k and 26.6 at 127k, headless, and finds a code planted at the start of the conversation at every
depth ([`m3.md`](migration/results/m3.md); patches 190 and 199).

Against the last 6.4.4 image, measured the same way ([`BASELINE.md`](migration/BASELINE.md); the 6.4.4 rows went
through Ollama 0.35.1, and its 9B row through llama-server rather than Ollama, so the comparison is good to a few
percent):

| Model | 6.4.4: short / 2k read / 8k read | 10.2: short / 2k read / 8k read |
| --- | --- | --- |
| Gemma 4 26B-A4B, 64k | 31.32 / 450.6 / 398.5 | 37.09 / 462.1 / 413.5 |
| Qwen3.6 35B-A3B, 32k | 36.19 / 596.9 / 568.3 | 41.53 / 601.1 / 571.6 |
| Qwen3.5 9B, 32k | 31.41 / 263.7 / 254.7 | 36.14 / 281.4 / 273.8 |
| Qwen3.5 9B, 32k, MTP | 31.89 / 254.6 / 244.7 | 50.20 / 259.6 / 253.0 |

Qwen4-35B-A3B does not run on the 6.4.4 stack's llama.cpp. On 10.2 the HIP build beats llama.cpp's Vulkan build on the
same card (2.6k prompt 280 against 171 tok/s, measured before patches 156-162; [`b9.md`](migration/results/b9.md)).

The Qwen3.5 9B Modelfile ships with `draft_num_predict 0`; setting 1 gives the MTP row above: +37% on short answers,
+25% and +44% after the 2k and 8k prompts, prompt reads 7% slower, about 550 MiB more VRAM. It fits beside a desktop
(563 MiB free at peak with 950 MiB held), so it is a per-use choice.

### Known issues

- A model read through mmap (Ollama's default unless the Modelfile sets `PARAMETER use_mmap false`) logs
  `amdgpu: init_user_pages: Failed to get user pages: -1` for large copies from the model file, thousands of lines per
  second while a MoE model reads a long prompt, enough to push older boots out of the journal. The runtime asks the
  kernel to pin the source pages as writable, the read-only file mapping refuses, and the copy falls back to a slower
  staged path; the output is still right. `use_mmap false` avoids it.
- Rare stalls of about a second on a host that has been up for a long time:
  [host caveats](#host-memory-compaction-and-queue-eviction-stalls).
- Patch 116 does not take Qwen3.6 35B-A3B's last layer, whose MoE tail ends in the output norm instead of the next
  layer's norm ([`gfuse.md`](migration/results/gfuse.md)).
- Patch 159 moves Qwen4-35B-A3B's one-token KL divergence from 0.013506 to 0.014305, within one standard error; which
  of its lookups sees more than one row per batch is not traced ([`m2.md`](migration/results/m2.md)).
- With Qwen Code, small models (Qwen2.5-Coder 7B, Qwen3 8B) call tools badly or not at all; the 35B MoE models read,
  edit and run files correctly.
- Images are slow to read: a 1080p image becomes about 2,000 tokens.

## Host caveats

None of these can be fixed inside an image.

### Kernel versions

Linux 6.12 and 6.13 are reported to crash ROCm on gfx803 (per the
[gfx803_rocm](https://github.com/robertrosenbusch/gfx803_rocm) project); `setup.sh` warns on them. This stack is built
and tested on Linux 6.18 LTS. If the stack crashes on an otherwise correct setup, check the host kernel before you
suspect the image.

### Host memory compaction and queue-eviction stalls

llama.cpp keeps a MoE model's host weights in one large pinned buffer (15-19 GB for Gemma 4 or Qwen3.6 35B-A3B), which
the kernel driver tracks as a userptr buffer. When the host migrates a page of that buffer, the driver stops the
process's GPU queues and faults the whole buffer in again before they restart: a stall of about a second, longer for
larger buffers. Stock 10.2 maps that memory as shared, which stays in 4 KiB pages that host compaction keeps moving.
The ROCR patch maps it private, so it gets transparent huge pages, which compaction does not move
([`hostmem.md`](migration/results/hostmem.md)). In the same speed set that took the requests with a stall of half a
second or more from 18 to 6 of 132, and the stalls inside prompt reads from 8 to 0. The 6.4.4 stack stalls the same
way on a long-up host: this comes from userptr host buffers under compaction, not from 10.2.

What is left comes from the 2% or so of a buffer that falls back to 4 KiB pages when the host cannot supply huge pages
at load, and from small pinned buffers. Host settings that bear on it, all sysctls the image cannot set:

- Transparent huge pages on (`/sys/kernel/mm/transparent_hugepage/enabled` at `always` or `madvise`) and enough free
  memory at model load, so the buffer gets huge pages. The stack was measured with `enabled=always`,
  `defrag=madvise` and no swap.
- `vm.compaction_proactiveness` (default 20) drives the background compaction that is the likely trigger of the
  remaining stalls. Setting it to 0 should remove them; that has not been measured as a fix here.
- `mlock` of the buffer together with `vm.compact_unevictable_allowed=0` keeps compaction off those pages; not
  measured here either.

`HSA_PAGED_MEM_SHARED=1` restores the shared mapping, for a process that forks and writes pinned memory a lot: with the
private mapping, a parent that writes pinned memory while a forked child lives pays a copy-on-write eviction (2.2 s
for 1 GiB written), as on 6.4.4.

### A desktop on the same card

When the card also drives the desktop, a single long GPU dispatch starves the compositor: its commands wait behind the
compute work until the driver declares a ring timeout and resets the GPU. Two such resets happened while this stack was
tested, each with a desktop session up and a test whose dispatches kept the card busy for a minute or more without a
break (an fp64 DGEMM loop, a large attention benchmark). The same work ran clean on a headless host. Ordinary use
(chat, image generation, LoRA training) keeps each dispatch short and runs fine beside a desktop.

- Run long benchmarks, stress tests and the risky `test-backend-ops` sets on a headless host (logged out, or the
  display manager stopped).
- Cap VRAM: a model or training run that fills the card leaves the compositor unable to pin its framebuffers ("Failed
  to pin framebuffer with error -12"), and windows stop updating. The start scripts and `gfx803-train` leave room for
  what the desktop holds when they start.
- After a reset storm, restarting the compositor from outside can end the desktop session; a reboot is the reliable
  recovery.

### PCIe ASPM

On at least one gfx803 host, PCIe ASPM (link power management) enabled in the BIOS caused rare stalls and hangs under
GPU load that look like a driver or kernel bug. Keep ASPM disabled in the BIOS until a board proves otherwise. If the
board never hands OS-level ASPM control to Linux, `pcie_aspm=off` does not help, because it leaves the bits the
firmware already programmed; [`tools/host-setup/`](../tools/host-setup/) has a `setpci`-based systemd unit that clears
them on both ends of the link.

### Mining-tuned VRAM clocks

Mining-edition cards often have no display outputs, which does not matter for compute; confirm the board is a genuine
8 GB Polaris 10 and not a 4 GB rebadge.

At least one card used with this stack (Sapphire RX 470 8GB Mining UEFI, Hynix `H5GQ8H24MJR` VRAM) shipped with a
mining VBIOS that runs VRAM (MCLK) at 2000-2100 MHz, above the rating of a 7 Gbps Hynix chip. Under
correctness-checked compute work this produced two symptoms that look like software bugs:

- an intermittent GPU VM fault at a deterministic address in about half the runs of
  `tools/correctness-suite/pool_sweep`;
- under sustained load, an unrecoverable hang where a wave waits forever in `s_waitcnt vmcnt(0)` for a vector-memory
  operation that never returns; killing the process then fails a KFD queue eviction, and only a reboot recovers.

A mining workload tolerates occasional VRAM bit errors; a long or correctness-checked workload shows them as faults,
hangs or wrong results. Flash a VBIOS whose VRAM clock matches the installed memory's rating, with `amdvbflash`'s
force-flash mode (`amdvbflash -f -p 0 <rom>`), and dump and keep the existing ROM first. Two tests on that card
confirmed the cause:

- its own mining VBIOS with MCLK capped at 1750 MHz through overdrive (`amdgpu.ppfeaturemask=0xffffffff` plus
  `pp_od_clk_voltage`): 64 of 64 clean runs, against repeated hangs and crashes at 2000 MHz in the same boot with every
  binary unchanged;
- a Sapphire RX 570 Nitro VBIOS with Hynix straps (`113-2E366AU-X56`,
  [TechPowerUp 212597](https://www.techpowerup.com/vgabios/212597/212597)), whose stock MCLK table ends at 1750 MHz:
  75 of 75 clean runs at stock settings.

Two RX 570 VBIOS files with Samsung straps, the wrong vendor for those Hynix chips, did not probe at all
(`SMU load firmware failed`, `probe with driver amdgpu failed with error -22`). Match the VBIOS memory-vendor strap to
the chips physically installed, not only to the card model and VRAM size.

Read the VRAM clock with `cat /sys/class/drm/card*/device/pp_dpm_mclk` and compare it with the card's rating before
you treat a gfx803 fault or hang as a software bug.

## The ROCm 6.4.4 stack

The previous stack (ROCm 6.4.4 with PyTorch 2.8, MIGraphX and ONNX Runtime built for gfx803), its patch set and its
documentation are kept on the [`rocm-6.4.4` branch](https://github.com/spy1134/rocm-gfx803/tree/rocm-6.4.4). The
kernel-level investigations that the project started from are in [`history/`](history/).

## Credit

The approach (current ROCm with the libraries rebuilt for gfx803) and much of the knowledge of what Polaris needs come
from Schaka's original setup and the community projects named under "Credit" on the [front page](../README.md).
