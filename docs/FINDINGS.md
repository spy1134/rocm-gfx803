# Findings: what breaks on gfx803, why, and what this project does about it

AMD removed gfx803 (Polaris: RX 470, 480, 570, 580, 590) from ROCm after 6.0.
The code still compiles for it, but much of the stack no longer produces
correct results, or runs far below what the hardware can do, and ROCm 10.2's
runtime does not even accept the card as a GPU. This document collects what
this project found while making SD 1.5 and SDXL LoRA training, ComfyUI and
Ollama work on a Polaris card, first on ROCm 6.4.4 and now on ROCm 10.2, and
what it did about each problem.

## How to read this document

**Audience.** People who debug GPU software: you are comfortable with
kernels, wavefronts, BLAS libraries and driver logs, but you may not know this
stack's internals. Sections give the background a finding needs and then the
evidence, so you can follow the reasoning and check it rather than take it on
trust. The [glossary](#glossary) covers the terms that recur.

**Shape of a finding.** Most sections follow one pattern: *symptom* (what you
see), *cause* (as far as it is known, and what was ruled out), *fix or
mitigation* (with the patch or file that holds it), *evidence* (how the
problem was reproduced and the fix confirmed, usually against a float64 CPU
reference) and *status*. Where the cause is not known the section says so.

**Which stack.** The images in this tree are built on ROCm 10.2 (LLVM 24,
MIOpen 3.6.2, PyTorch 2.15, llama.cpp b12973 through Ollama 0.40.21). The
earlier stack, ROCm 6.4.4 with PyTorch 2.8 and llama.cpp b11232 through Ollama
0.35.1, lives on the
[`rocm-6.4.4` branch](https://github.com/spy1134/rocm-gfx803/tree/rocm-6.4.4).
Each finding says which stack it applies to:

| Marker | Meaning |
| --- | --- |
| **Stack: 10.2** | Found on, and fixed in, the ROCm 10.2 stack of this tree. |
| **Stack: both** | The bug exists on both stacks and each carries a fix (the 10.2 patch file is named; the 6.4.4 one is on the branch). |
| **Stack: 6.4.4** | Fixed on the 6.4.4 stack only, because the code it fixed is gone on 10.2 or no longer reaches gfx803. These are collected in [section 11](#11-fixed-on-the-rocm-644-stack-only). |

Measurements carry the stack they were taken on. Where a section gives a
6.4.4 figure without a 10.2 one, the bug and the fix are the same on 10.2 but
that figure was not taken again; the 10.2 gate checks that confirm the fix are
named in the section.

**Using it with an AI agent.** The document is written to be searched as well
as read.

- Start from the index below. Each row is one problem: its status, the stack,
  the section that explains it, and the file that holds the fix. Status words
  are fixed (see the legend), and a patch or tool is always named in backticks
  with its path, so `grep` finds both the finding and its code.
- Paths are relative to the repository root. Files of the 6.4.4 stack are
  linked to the `rocm-6.4.4` branch.
- Treat a finding as a lead, not as a fact about your tree. Read the pinned
  source before trusting "broken" or "fixed": upstream may have changed the
  code, and a patch that applies cleanly proves nothing about correctness. The
  common failure on this hardware is a run that completes with wrong numbers,
  so every fix here was verified against a CPU reference, and so should yours
  be.
- Before writing a gfx803 patch for a bug, check whether another architecture
  with the same source also fails. If it does, the bug is upstream's, and a
  gfx803-only patch helps nobody else who hits it. Several rows below are
  marked "all GPUs" for that reason.
- Trace before you patch: `MIOPEN_ENABLE_LOGGING_CMD=1 MIOPEN_LOG_LEVEL=6`
  shows which MIOpen solver really ran, `AMD_SERIALIZE_KERNEL=3` names the
  kernel behind a GPU trap, and `rocprofv3 --kernel-trace` shows which
  llama.cpp kernel took the time.
- A fix that has been re-diffed but not run on a card says so in its patch
  header ("NOT YET RE-VERIFIED ON REAL HARDWARE") until the original
  reproduction has been run against the new binaries.

**Where the numbers come from.** All measurements are from one RX 590 8 GB
(Polaris 30, 36 CUs, MEC firmware 730) on a Ryzen 7 2700X host with DDR4-2800,
Arch Linux with the LTS kernel (6.18), on the images built from this
repository or, for 6.4.4 figures, from the `rocm-6.4.4` branch. Other Polaris
cards share the chip design and should behave alike; their clocks, memory and
firmware differ, and none has been tested. The record of each step of the move
to ROCm 10.2, with its gate checks, is in
[`docs/migration/results/`](migration/results/); the 6.4.4 reference numbers
it was measured against are in [`docs/migration/BASELINE.md`](migration/BASELINE.md).
Schaka's earlier investigation on the 6.4.4 stack (the rocBLAS Tensile bugs,
MIOpen's grouped-convolution out-of-bounds read, the allocator-recycling
analysis and more) is archived in
[`docs/history/KERNEL_BUGS-6.4.4.md`](history/KERNEL_BUGS-6.4.4.md); the
method and the root causes that still matter are summarised in
[section 1](#how-a-silent-gemm-bug-is-found) and
[section 4](#a-kernel-can-read-stale-data-from-its-cus-caches-across-dispatches).

**Status legend.**

| Status | Meaning |
| --- | --- |
| Fixed | The cause is addressed in source (a patch, or a changed default) and the check passes. |
| Faster | Correct before and after; the change is a performance one. |
| Improved | Partly addressed; the section says what remains. |
| Mitigated | The damage is contained without removing the cause (a cap, a disabled solver, a margin). |
| Worked around | Handled outside the faulty code; the source fix is still to do. |
| Checked | Examined and found correct; nothing was changed. |
| Open | Not solved, or the cause is not understood. |
| all GPUs | Not specific to gfx803: the same source fails or is slow on other architectures too. |

A recurring lesson: on this hardware the common failure is a correct-looking
run with wrong numbers, not a crash. "It runs" was never taken as evidence.

## Index

| Problem | Status | Stack | Section | Where |
| --- | --- | --- | --- | --- |
| ROCR 10.2 skips gfx803 at start-up ("doorbell type 1") | Fixed | 10.2 | 4 | `patches/rocr/rocr-gfx8-legacy-doorbell-10.2.patch` |
| ROCR 10.2: every queue larger than 64 packets fails | Fixed | 10.2 | 4 | `patches/rocr/rocr-gfx8-double-mapped-aql-ring-10.2.patch` |
| HIP sees no device on ROCR 10.2 (image support advertised, image library lacks gfx8) | Fixed; HIP image and texture objects unavailable on gfx8 | 10.2 | 4 | `patches/rocr/rocr-gfx8-no-image-support-10.2.patch` |
| ROCR 10.2 has no SDMA copy engine for gfx7/8: copies run on the compute units and never overlap a kernel | Fixed | 10.2 | 4 | `patches/rocr/rocr-gfx8-sdma-blit-10.2.patch` |
| 1-3 s stalls: host compaction migrates pinned host memory and evicts every queue | Improved (prompt stalls gone; residual evictions remain) | 10.2 | 4 | `patches/rocr/rocr-paged-host-mem-private-10.2.patch` |
| Kernels read stale data from the per-CU vector L1 and scalar cache after a freed address is reused (silent wrong results in rocBLAS, rocSOLVER, torch.linalg, MIOpen reductions) | Fixed | both | 4 | `patches/clr/clr-gfx8-tc-invalidate-10.2.patch` |
| Replayed HIP graphs read stale data (CLR 10.2's batched replay bypasses the cache slot) | Fixed (gfx7/8 graphs replay through the classic executor) | 10.2 | 4 | same |
| Device printf and assert() hang (hostcall's doorbell signal never changes) | Fixed (ockl.bc and comgr's embedded copy rebuilt) | both | 4 | `patches/device-libs/ockl-gfx8-signal-returning-atomics-10.2.patch` |
| No-return atomics on fine-grained host memory store their operand instead (user kernels) | Open (hardware; use the returned value) | both | 4 | none |
| Non-inlined device functions read implicit kernel arguments from address 0 | Fixed | both | 4 | `patches/llvm/0001-*` |
| Flat (generic-pointer) accesses to LDS are dropped when M0 is not set (gfx8) | Fixed | both | 4 | `patches/llvm/0002-*` |
| Dynamic LDS less aligned than CUDA code assumes | Fixed | both | 4 | `patches/llvm/0003-*` |
| A saturating add/sub with a 32-bit literal loses its clamp and wraps (rocPRIM merge sort, rocSPARSE csrsort) | Fixed | both | 4 | `patches/llvm/0004-*` |
| A non-inlined function that writes M0 returns without restoring it; the caller's LDS accesses are dropped (gfx6-8) | Fixed | 10.2 | 4 | `patches/llvm/0005-*` |
| LLVM 24 vectorizes int8 code on gfx8 and doubles its registers (`torch._int_mm` 2x slower) | Faster | 10.2 | 4 | `patches/llvm/0006-*` |
| LLVM 24's GCN scheduler keeps a schedule that spills (llama.cpp IQ4_XS prompts 46x slower) | Faster (upstream backport) | 10.2, all GPUs | 4 | `patches/llvm/0007-*` |
| GCN scheduler picks the schedule with the lower peak when both spill (flash-attention tile kernels 1.9x slower) | Faster (opt-in, llama.cpp only) | 10.2, all GPUs | 4 | `patches/llvm/0008-*` |
| SLP cost model credits 16-bit casts on gfx8 (Q2_K prompt kernel 2.7x slower) | Faster | 10.2 | 4 | `patches/llvm/0009-*` |
| LLVM 24 stops forming mad24 for byte products on SDWA targets (Q4_K at 9-127 columns 9x slower, chat prompts 1.2-1.9x slower) | Faster | 10.2 | 4 | `patches/llvm/0010-*` |
| Stock ROCm 10.2 rocBLAS, rocSOLVER and rocSPARSE carry no gfx803 code | Fixed (rebuilt for gfx803) | both | 4 | `patches/rocblas/`, `patches/rocsolver/`, `patches/rocsparse/` |
| rocSOLVER `gecon` returns half the condition estimate for n >= 33 (32-lane WarpSize on gfx8) | Fixed | 10.2 | 4 | `patches/rocsolver/rocsolver-gfx8-wavesize-10.2.patch` |
| Tensile assembly GEMMs with WorkGroupMapping > 1 return wrong results (register clash in the kernel writer) | Fixed | both (6.4.4: worked around) | 1 | `patches/rocblas/tensile-gfx803-wgm-vgpr-clobber-10.2.patch` |
| Attention gradients wrong (shim missed batched GEMMs) | Fixed | both | 1 | `patches/sgemm-shim-batched/` |
| Shim GEMMs 20x slow at power-of-two sizes | Fixed | both | 1 | same |
| Shim large GEMMs at 2.5-3 TFLOPS | Faster (3.8-4.8 TFLOPS, pipelined tiles) | both | 1 | same |
| Shim fp32 interior tiles slow under LLVM 24 (m=64, large k: 15.5 ms instead of 2.2) | Faster | 10.2 | 1 | same |
| rocBLAS fp32 and fp16 GEMMs 1.7-2.9x slower than the shim | Faster (the shim stays preloaded) | both | 1, 8 | same |
| MIOpen 3.6 offers gfx803 no Winograd solver for 3x3 convolutions | Fixed (new solver, fp32 and fp16) | both | 2, 8 | `patches/miopen/winograd-f2x3-hip-gfx803-10.2.patch` |
| BatchNorm training wrong when H*W is not a multiple of 4 | Fixed (all GPUs) | both | 2 | `patches/miopen/bn-spatial-variant1-unaligned-hw-10.2.patch` |
| Fused direct convolution reads past the weights for grouped convolutions | Fixed (all GPUs) | both | 2 | `patches/miopen/conv-direct-fwd-grouped-oob-10.2.patch` |
| MIOpen's product reduction returns zeros | Fixed (all GPUs) | 10.2 | 2 | `patches/miopen/reduce-prod-wrong-identity-10.2.patch` |
| MIOpenDriver reports correct batch-norm backward results as failed | Fixed (all GPUs) | 10.2 | 2 | `patches/miopen/miopendriver-bn-reference-epsilon-10.2.patch` |
| fp16 3x3 convolutions slow (GEMM only) | Fixed (same solver, fp16) | both | 8 | same as the Winograd solver |
| rocBLAS fp16 N/T GEMMs 15-25x slow | Fixed (shim fp16 route) | both | 8 | `patches/sgemm-shim-batched/` |
| rocBLAS fp16 GEMMs in the other layouts slower than the fp32 shim at equal arithmetic | Fixed (fp16 operands on the shim's fast tiles) | both | 8 | same |
| bf16 reported as supported (no bf16 hardware) | Checked: correct; convs 1.7x slower than fp16 | 6.4.4 measured | 8 | none needed |
| PyTorch kernels that assume 32-lane warps on gfx8: layer_norm, top-k, kthvalue/median, index_put, embedding backward, sparse coalesce, softmax, block reductions | Fixed (device-side `C10_WARP_SIZE` 64 on gfx8) | both (6.4.4: per-site patches) | 5 | `patches/pytorch/gfx803-c10-warp-size-64-2.15.patch` |
| PyTorch int8 matmul fails on every call (hipBLASLt has no gfx803 kernels) | Fixed | both | 5 | `patches/pytorch/gfx803-int8-gemm-rocblas-2.15.patch` |
| torchvision's roi_align, roi_pool, deform_conv2d and nms had no GPU kernel | Fixed (built with its GPU sources) | both | 5 | `Dockerfile` (`FORCE_CUDA=1`) |
| PyTorch extensions built during `docker build` target gfx906 | Fixed (`PYTORCH_ROCM_ARCH=gfx803`) | 10.2 | 5 | `Dockerfile` |
| PyTorch built without torch.distributed breaks accelerate and training scripts | Worked around | both | 5 | `runtime/python/` |
| A GPU-side assert resets the whole GPU instead of raising an error | Fixed (host setting: compute-wave save and restore on, the driver default) | both | 3 | host: `amdgpu.cwsr_enable` |
| GPU resets: `ring sdma0 timeout` with SDMA copies on | Fixed in the image (trigger removed) | both | 3 | `ROC_CPU_WAIT_FOR_SIGNAL=1` in `Dockerfile-Ollama` |
| Long unbroken compute beside a desktop session ends in a reset storm | Mitigated (no long single dispatches with a desktop up) | both | 3 | none |
| amdgpu workers hang for good after a process with a large userptr buffer is killed during load | Open (generic kernel bug, not fixed here) | both | 3 | none |
| VRAM exhaustion freezes the desktop | Mitigated (VRAM cap) | both | 7 | `training/gfx803-train.sh` |
| No fused attention in PyTorch on gfx803 | ComfyUI node (inference; its GroupNorm and GEGLU are fp32 only) | both | 6 | `tools/ComfyUI-gfx803-attention/` |
| llama.cpp prompt processing 10x slow (K-quant tiles spill) | Fixed | both | 9 | `patches/ollama/llama-cpp/100-*` |
| llama.cpp long-context prompts slow | Fixed | both | 9 | `patches/ollama/llama-cpp/101-*` |
| llama.cpp q8_0 generation slows with context | Fixed | both | 9 | `patches/ollama/llama-cpp/102-*` |
| llama.cpp generation at head size 512 (Gemma 4) on a spilling kernel | Fixed | both | 9 | `patches/ollama/llama-cpp/144-*` |
| llama.cpp prompt attention at head size 512 (Gemma 4) at 0.16 TFLOPS | Faster (fp32 GEMMs on the shim) | both | 9 | `patches/ollama/llama-cpp/145-*` |
| llama.cpp K-quant generation below memory bandwidth | Fixed | both | 9 | `patches/ollama/llama-cpp/103-*` |
| llama.cpp integer dot products built from byte unpacking | Faster (decode kernels) | both | 9 | `patches/ollama/llama-cpp/104-*`, `105-*` |
| llama.cpp prompts on emulated int8 (mmq) | Faster (fp32 GEMMs on the shim) | both | 9 | `patches/ollama/llama-cpp/106-*` |
| llama.cpp DeltaNet concat reads 32 KiB-strided | Fixed (all GPUs) | both | 9 | `patches/ollama/llama-cpp/107-*` |
| A fully masked attention row comes out NaN in the gfx803 attention kernels | Fixed | both | 9 | guards in `patches/ollama/llama-cpp/102-*`, `129-*` to `131-*`, `136-*`, `145-*`, `153-*` |
| MUL_MAT_ID reads the weights at expert -1 instead of skipping the slot | Fixed (all GPUs) | both | 9 | `patches/ollama/llama-cpp/141-*` |
| MoE prompts: the GPU idles while each layer's experts cross PCIe | Faster (all GPUs; needs SDMA copies on gfx803) | both | 9 | `patches/ollama/llama-cpp-sched/154-*` |
| MoE chat-length prompts copy the selected experts with nothing computing | Faster (all GPUs) | 10.2 | 9 | `patches/ollama/llama-cpp-sched/155-*` |
| MoE generation: the CPU experts start only after the whole GPU split (device slot map) | Faster (all GPUs) | 10.2 | 9 | `patches/ollama/llama-cpp-sched/151-*` |
| MoE list cache served only one-token batches; a drafter's 2-token verify ran every expert on the CPU | Faster | 10.2 | 9 | `patches/ollama/llama-cpp-sched/159-*` |
| Multi-token decode (MTP / drafter verify) costs nearly two single-token passes without an int8 dot | Faster | 10.2 | 9 | `patches/ollama/llama-cpp/156-*`, `157-*`, `llama-cpp-sched/158-*` |
| Qwen4-35B-A3B generation: BF16 hyper-connection mat-vecs, shared expert after the CPU experts, eight small dispatches | Faster | 10.2 | 9 | `patches/ollama/llama-cpp/160-*`, `162-*`, `llama-cpp-sched/161-*` |
| MoE generation: the GPU idles during the CPU experts, the shared expert waits for them | Faster (all GPUs) | both | 9 | `patches/ollama/llama-cpp-sched/112-*` |
| MoE generation: Gemma 4's dense MLP waits for the CPU experts | Faster (all GPUs) | both | 9 | `patches/ollama/llama-cpp-sched/146-*` |
| MoE generation: ~1,425 GPU dispatches per token at ~4.3 us each | Faster (all GPUs) | both | 9 | `patches/ollama/llama-cpp/113-*`, `115-*`, `116-*` |
| MoE prompts: the DeltaNet recurrence spends a wave per state column | Faster (all GPUs) | both | 9 | `patches/ollama/llama-cpp/117-*` |
| MoE prompts: expert matmuls on emulated int8 (mmq) | Faster (grouped fp32 GEMM) | both | 9 | `patches/ollama/llama-cpp/118-*`, `148-*` |
| A hot-expert list keeps calibrated experts on the card | Faster | both | 9 | `patches/ollama/llama-cpp-sched/140-*` |
| Ollama rejects argument-less tools | Fixed (all GPUs) | both | 9 | `patches/ollama/ollama/tool-parameters-empty-schema.patch` |
| llama.cpp reserves a vision projector's memory on the wrong device | Fixed (all GPUs) | both | 9 | `patches/ollama/llama-cpp-server/` |
| Ollama's fit does not count a draft model's memory | Fixed | 10.2 | 9 | `patches/ollama/ollama/draft-fit-pad.patch` |
| Ollama fills VRAM beside a desktop | Mitigated (margin from amdgpu's counter) | both | 9 | `start-ollama.sh` |
| Gemma 4 KL divergence: two token streams give 0.011 and 0.030-0.035 | Checked: the model is ill-conditioned at its turn markers, no backend defect | both | 9 | none needed |
| Fixed on the 6.4.4 stack only: MIOpen's binary Winograd kernels, MIGraphX, ONNX Runtime, the PyTorch 2.8 per-site warp patches, the rocPRIM symbol clash, the small-GEMM dispatch patch, the va-reuse-defer runtime, Gemma 4's scale placement (149, 150), patch 109 | see the list | 6.4.4 | 11 | `rocm-6.4.4` branch |

## Glossary

| Term | Meaning here |
| --- | --- |
| Wavefront, warp | The group of GPU lanes that execute together. GCN hardware (gfx803 included) runs 64-lane wavefronts; PyTorch's device-side `C10_WARP_SIZE` is 64 only for gfx9 upstream and 32 for other AMD targets, which is the root of the findings in section 5. |
| LDS | Local data share: the per-workgroup scratch memory on a compute unit (64 KiB on gfx803). |
| M0 | A scalar register that gfx6-gfx8 use as the upper bound of every LDS access; an access at or above it is dropped without a fault. |
| SDWA | Sub-dword addressing: gfx8 and gfx9 instruction operands that select a byte or half-word of a register. |
| Tensile | rocBLAS's kernel generator; its assembly kernels for gfx803 come from the r9nano logic. |
| Shim | `LD_PRELOAD` library that replaces rocBLAS GEMM entry points with gfx803-tuned kernels (`patches/sgemm-shim-batched/`). |
| MIOpen, Find | AMD's convolution library; Find benchmarks solvers for a shape and stores the winner in a find-db. |
| Winograd | A convolution algorithm that trades multiplications for transforms. |
| mmq, mmvq | llama.cpp's matmul kernels for prompts (quantized matrix times matrix) and for generation (matrix times a few vectors). |
| dp4a | Integer dot-product instruction; gfx803 has none, so llama.cpp's int8 paths emulate it. |
| KFD, BACO | The kernel's compute driver interface, and the GPU reset the driver falls back to when a queue cannot be preempted. |
| SDMA | The GPU's DMA copy engines, which move data without occupying compute units. |
| ROCR, CLR | `libhsa-runtime64`, ROCm's user-space HSA runtime (with libhsakmt, its kernel interface), and the HIP runtime above it (`libamdhip64`). The images build both from source (section 4). |
| comgr | `libamd_comgr`, the code-object manager that hipRTC and MIOpen compile through at run time; it embeds its own copy of the compiler and the device libraries. |
| kpack | ROCm 10's packaging of device code in archives beside the libraries, one per target; gfx803 has none. |
| userptr | System memory that KFD maps for the GPU; the kernel's MMU notifier evicts the owning process's queues whenever one of its pages moves. |

**Speed, start to finish** (RX 590 8 GB).

On the ROCm 6.4.4 stack, from the first correct setup to its final images:

- **SD 1.5 image, 20 denoising steps at 512 px**, ComfyUI fp32,
  `--use-split-cross-attention`, classifier-free guidance, timed on a second
  run in the same process: 1758 ms per step on an image from just after the
  first shim speed fix (batched GEMMs covered, the coalesced 16x16 kernel,
  binary Winograd disabled, convolutions on MIOpen's GEMM path), 644 ms at the
  end, 526 ms with the ComfyUI node (section 6): 35 s -> 12.9 s / 10.5 s.
- **SD 1.5 LoRA training step**, 512 px, 4 accumulated images: 12.1 s in the
  first setup with correct results (extended shim, binary Winograd disabled),
  about 2.5 s in fp16 mixed precision, `gfx803-train`'s default, and
  2.9 s in fp32 (section 8). The original stack ran about 8 s per step with
  wrong attention gradients, GPU hangs and corrupted latents.
- **Ollama / llama.cpp**, Qwen3 8B Q4_K_M, q8_0 KV cache, flash attention,
  `llama-bench` on llama.cpp b11232 as Ollama 0.35.1 fetches it, unmodified
  against patches 100-107: prompt (512 tokens) 14.0 -> 222.8 tokens/s; a
  12,288-token prompt 11.4 -> 172.7 tokens/s (1074 s -> 71 s); generation
  (128 tokens, short context) 27.3 -> 30.5 tokens/s. Qwen2.5-Coder 7B Q4_K_M:
  15.0 -> 230.5 and 29.7 -> 33.2.

On the ROCm 10.2 stack, against the final 6.4.4 images
([`BASELINE.md`](migration/BASELINE.md)):

- **SD 1.5 UNet step** with the attention node: 342.3 ms against 343.1 ms
  ([r1.md](migration/results/r1.md)). **LoRA training step**, SD 1.5, warm:
  2.60 s against 2.60 s (R5 gate, [ROADMAP.md](migration/ROADMAP.md)).
- **LLMs**, headless, Ollama with `start-ollama.sh` defaults (q8_0 KV cache,
  expert lists), `start-qwen4.sh` for Qwen 4; tok/s; "short" = the six greedy
  short answers, "2k" / "8k" = prompt read and generation after it
  ([perf3.md](migration/results/perf3.md); Qwen 4 without its drafter from the
  earlier M2 image, [m2.md](migration/results/m2.md); 6.4.4 figures from BASELINE.md):

| Model | short | 2k read | gen after 2k | 8k read | gen after 8k | 6.4.4: short / 2k read |
| --- | --- | --- | --- | --- | --- | --- |
| Gemma 4 26B-A4B heretic-ara Q4_K_M, 64k | 36.07 | 450.5 | 41.35 | 410.6 | 39.70 | 31.32 / 450.6 |
| Qwen3.6 35B-A3B heretic Q4_K_M, 32k | 40.58 | 602.8 | 45.63 | 572.5 | 44.21 | 36.19 / 596.9 |
| Qwen3.5-9B-Heretic-Q4_K_M, 32k | 36.14 | 281.4 | 35.65 | 273.8 | 34.80 | 31.41 / 263.7 |
| same, MTP head (one draft token) | 49.48 | 260.7 | 44.55 | 254.0 | 50.03 | 31.89 / 254.6 |
| Qwen4-35B-A3B-Uncensored-Q4_K_M, no drafter (M2) | 27.09 | 400.6 | 29.03 | 402.8 | 27.03 | (needs llama.cpp b12969 or newer) |
| same, MTP (one draft token) | 33.64 | 363.1 | 36.31 | 352.9 | 32.69 | |

The 6.4.4 rows ran through Ollama 0.35.1's own server and the 10.2 rows
through Ollama 0.40.21's, so differences of a few percent are method.

## 1. GEMM: rocBLAS, Tensile and the SGEMM shim

**Background.** On the 6.4.4 stack rocBLAS's Tensile fp32 GEMM kernels
returned wrong results on gfx803 (Schaka's finding, archived in
[`KERNEL_BUGS-6.4.4.md`](history/KERNEL_BUGS-6.4.4.md)), and Schaka's fix was
an `LD_PRELOAD` shim that replaces `rocblas_sgemm` and `rocblas_gemm_ex` with
a plain, correct kernel. Two causes were found behind those wrong results:
the stale per-CU caches of
[section 4](#a-kernel-can-read-stale-data-from-its-cus-caches-across-dispatches),
which every small rocBLAS kernel could hit, and a register clash in the
assembly kernels with WorkGroupMapping > 1 (below). With both fixed, rocBLAS's
own Tensile path returns the right products on every shape tried on 10.2
(138 of 138 GEMM cases with the shim disabled, every forced solution of the
sweeps below; [a4.md](migration/results/a4.md) sections 3-4). The shim stays
preloaded in the images because it is faster (end of this section).

### How a silent GEMM bug is found

Schaka's method for the 6.4.4 GEMM bugs is the one to reuse for the next
silent wrong answer in a BLAS library (full write-up with code in the
[archive](history/KERNEL_BUGS-6.4.4.md#how-we-found-the-pervasive-gemm-bug)):

1. **Minimal repro, no framework.** Call the library entry point directly
   (`rocblas_gemm_ex`) with fixed operands and compare against a CPU product
   computed in double. Debugging through PyTorch, MIOpen or ONNX Runtime adds
   four layers of possible causes.
2. **Enumerate every solution, not just the default pick.**
   `rocblas_gemm_ex_get_solutions` (beta API) lists every solution index that
   can solve a problem; run each one by index
   (`rocblas_gemm_algo_solution_index`), many times each. A bug in one kernel
   class shows as a pattern over the list.
3. **Correlate the index with the kernel.** Map the failing indices to kernel
   names (assembly or source, tile, WorkGroupMapping, GlobalSplitU) and look
   for the parameter they share.
4. **Rule out the obvious by experiment.** Shapes that are exact multiples of
   every tile size (not a remainder bug), split-K forced to 1 (not
   GlobalSplitU), fresh buffers against recycled ones (not stale memory), one
   process per call.
5. **Force the suspect solutions on many shapes, against the CPU in double.**
   `tools/repros/rocblas_sweep.cpp` does that for fp32 NN shapes;
   `tools/gate/blas/wgmsweep.cpp` and `tools/gate/blas/smallgemm.cpp` are the
   10.2 versions for the WorkGroupMapping and small-shape cases. Refill the
   buffers before every call and free and reallocate them between shapes, or
   the stale-cache bug either hides or appears where it does not belong.

The method found the WorkGroupMapping bug below; the same sweeps showed on
10.2 that the small-shape failures had no cause beyond the stale caches.

### Tensile assembly GEMMs with WorkGroupMapping > 1 return wrong results

**Stack: both** (6.4.4: worked around; 10.2: fixed in the generator).

*Symptom.* Tensile's assembly (KLA) GEMM kernels for gfx803 with
WorkGroupMapping (WGM) > 1 return wrong results at every problem size, down to
a single workgroup, with `rocblas_status_success`. The same solutions built
from source (KLS) are right, and so are assembly kernels with WGM 1.

*Cause.* A register clash in Tensile's kernel writer, not the WGM
arithmetic. The WGM block (`graWorkGroup`) divides the workgroup ids with
`sMagicDiv`, whose 64-bit multiply uses `s_mul_hi_u32` where the ISA has it
(gfx9 and newer). gfx803, the one ISA of the assembly writer without it, falls
back to `v_mul_hi_u32` / `v_mul_lo_u32` / `v_readfirstlane_b32` on two VGPRs
it checks out of the VGPR pool and back in. The "init code optimization"
(`isInitCodeOptLW`) moves the global-read tile assignment and the local-write
address code ahead of `graWorkGroup` in the emitted kernel, while the writer
still generates `graWorkGroup` first, so the tile assignment is handed the
same pool VGPRs the WGM block has just returned, and in the emitted order the
WGM block runs between the code that sets them and the code that reads them.
In `Cijk_Ailk_Bljk_SB_MT64x64x16_..._WGM8` the row of A each thread loads
(`groA0I`, in `v4`) receives the magic number, so every thread loads A from
the same wrong row and K offset. The emitted WGM instructions themselves map
workgroups to tiles one to one on gfx8. In gfx803's assembly logic (rocBLAS
`asm_full/r9nano`) 74 of 219 assembly solutions have WGM > 1 (fp32: 53 WGM 8
and 13 WGM 4; fp64: all 8, WGM 8).

*Fix.* [`tensile-gfx803-wgm-vgpr-clobber-10.2.patch`](../patches/rocblas/tensile-gfx803-wgm-vgpr-clobber-10.2.patch)
turns the init-code optimization off when `graWorkGroup` emits the WGM block
on an ISA without `s_mul_hi_u32`, as the writer already does where
`graWorkGroup`'s registers are needed before that code. Kernels with WGM 1,
and every kernel for other GPUs, are generated as before. The 6.4.4 stack
rewrote every solution's WGM to 1 in the logic files instead
([`wgm-miscompute.sh`](https://github.com/spy1134/rocm-gfx803/blob/rocm-6.4.4/patches/rocblas/wgm-miscompute.sh)
on the `rocm-6.4.4` branch). That rewrite also reaches the source-kernel logic
and costs speed: on 10.2 it made the default fp64 NT/TT GEMMs at 2048 2.0x
and 2.6x slower and fp32 TT 18% slower (raw timing log not published), while
the fixed WGM 8 kernels run as fast as WGM 1 (0.98-1.10x the time, patch
header).

*Evidence.* Every WGM > 1 assembly solution rocBLAS can run (the 53 fp32 WGM 8
ones in `tools/gate/blas/wgm-solutions-gfx803.txt`), forced by index with
`tools/gate/blas/wgmsweep.cpp` on 17 shapes from 1x1x1 to 1024^3 and
768x768x3072, all four transposes, 3 calls each, against a CPU reference in
double (the GlobalSplitU > 1 ones with atomics allowed): stock generator 823
of 824 shape/solution pairs wrong, this patch 0 of 824.
`tools/repros/rocblas_sweep.cpp` (21 fp32 NN shapes): 0 of 235 wrong (stock
95, exactly the five WGM 8 assembly solutions on every shape they apply to).
The images built with the patch repeat 0 of 824
([r4.md](migration/results/r4.md), R5 row of
[ROADMAP.md](migration/ROADMAP.md)).

*Status.* Fixed. 21 of the 74 WGM > 1 solutions (13 fp32 WGM 4 and all 8
fp64) have empty size tables, so rocBLAS never selects them and they were
never run.

### The shim

**Stack: both.** The source is
[`patches/sgemm-shim-batched/`](../patches/sgemm-shim-batched/); the four
hooked prototypes are unchanged in ROCm 10.2's headers and the shim builds
against them unmodified. On 10.2 it is checked against the CPU on 46 shapes x
three entry-point families (138 of 138 right, every call taken by the shim),
and bit for bit against the 6.4.4 shim's outputs ([a4.md](migration/results/a4.md)
section 3, [r1.md](migration/results/r1.md)). The findings below were made and
measured on the 6.4.4 stack.

**Gap: strided-batched GEMMs.** PyTorch's `bmm`/`baddbmm`, which attention uses,
call `rocblas_sgemm_strided_batched` and `rocblas_gemm_strided_batched_ex`.
The original shim did not intercept them, so they still ran on the broken
Tensile kernels. Attention backward was wrong in 4 of 5 runs, and SD 1.5 LoRA
training loss sat at 3-4 instead of the healthy 0.1-0.2: the model learned from
garbage. The extended shim intercepts both batched entry points. With it, every
op and the whole UNet match a float64 CPU reference, and training loss is
0.12-0.18. Check: `training/gfx803_unet_check.py` (forward and backward of
attention, linear, convolution and normalization, then the full UNet).

**Partition camping.** The shim kernel ran at about 0.7 TFLOPS on most shapes
but collapsed when a leading dimension was a power of two: attention scores at
4096 tokens took 214 ms against 11.8 ms at 4100 tokens. Lanes of a wavefront,
and workgroups dispatched together, strided by the leading dimension, so at
4096 or 8192 floats every access landed in one DRAM channel. The fix makes
threadIdx.x walk the contiguous dimension of each operand, pads the LDS tiles
to 16x17, and orders the grid by row tiles. Results are bit-identical to before
(46 cases: all transposes, plain and batched, beta paths, odd sizes); that
attention GEMM went from 214 to 11 ms.

**Speed.** A profile of training put 88% of GPU time in the shim. Register-tiled
kernels (64x64 and 32x32 output tiles, 4x4 or 2x2 outputs per thread, register
prefetch of the next K slice) handle the larger shapes, chosen per shape by
tile count and K; the 16x16 kernel remains for small outputs. Very wide GEMMs
(more than 65535 column tiles) split across the grid instead of falling back to
rocBLAS. For fp32 with B not transposed, which is most of what PyTorch issues,
faster variants of the two tiles issue the LDS reads for the next K step
before the multiply-adds of the current one, so LDS latency overlaps
arithmetic, and fetch A with float4 or float2 loads. Large GEMMs went from
2.8-3.3 to 3.9-4.8 TFLOPS (2048^3: 3.3 -> 4.8; SD 1.5's linear layers 2.8 ->
3.9-4.3; the 1280-channel convolution at 16x16 as a GEMM 2.5 -> 3.6), and
transposed-B shapes gain 10-25%; LoRA's rank-8 GEMMs and transposed-A shapes
stay within 5% of before. A 20-step SD 1.5 LoRA training run takes 4.0 s per
step against about 4.1 before: the GEMMs are no longer most of a step.
All variants are bit-identical to the reference kernel (46 reference cases and
300 random GEMMs with odd sizes, leading dimensions and offsets).

The transposed layouts got their own tile, `gfx803_sgemm_tile_g`: nn.Linear
reaches rocBLAS with A transposed (40% of an SD 1.5 step's GEMM FLOPs) and its
weight gradient with B transposed. Each operand is staged by its contiguous
index (float4 runs, or single floats where that measured faster), a
transposed A gets a 32-deep K slice, and when A is larger than the 2 MiB L2
the tiles go out in groups of 8 column tiles. Linear layers went from 2.2-3.2
to 3.2-4.5 TFLOPS and weight gradients from 2.5-3.2 to 3.8-5.3. An SD 1.5 step
with the node went from 557 to 526 ms, and a training step from 3.63 to 3.37 s.
Results are bit-identical to the previous kernels on 3000 random GEMMs and on
every one of the 12,000+ GEMM calls of two SD 1.5 runs. One limit the kernel
cannot remove: a leading dimension that is a multiple of 8 KiB (2048 or 4096
floats) puts every row of a K-contiguous operand in one DRAM channel (2048^3
with A transposed: 3.4 TFLOPS against 4.95 untransposed). Such shapes keep the
older kernels, and the fix belongs where the matrix is allocated: padding the
rows by 16 floats takes them to 3.6-4.1. llama.cpp's prompt path does that
(section 9).

fp16 is covered too; see section 8.

**Interior tiles under LLVM 24.** **Stack: 10.2.** The fp32 NN kernel of the
32x32 tile (`gfx803_sgemm_p2_fast_kernel`) ran 44-93% slower when built with
LLVM 24: MIOpen's forward GEMM at 8x8 (m=64, n=1280, k=11520 or 23040) took
1.67 against 1.16 ms and 5.06 against 2.62 ms, with the same source and 36
instead of 34 VGPRs ([a5.md](migration/results/a5.md) section 6). Interior K
slices of the tile now load A and B without bounds checks, back to back, and
only edge tiles keep the guarded loads: m=64 n=1280 k=23040 15.3-15.8 ->
2.15-2.17 ms, outputs bit-identical on the 46 `shim_equal` shapes and the 138
gate cases ([r1.md](migration/results/r1.md) section 1). Why that shape ran
bimodally slow before is not explained.

**Speed against rocBLAS on 10.2.** `tools/gate/blas/gemm.py speed`, the five
`blas4` shapes as `torch.mm(x, w.t())` (rocBLAS TN), median of 20 calls
([a4.md](migration/results/a4.md) section 8):

| M,N,K | 6.4.4 shim fp32 / fp16 TFLOPS | 10.2 shim fp32 / fp16 | 10.2 rocBLAS alone fp32 / fp16 |
| --- | --- | --- | --- |
| 2560,8192,320 | 4.29 / 5.20 | 4.72 / 5.99 | 1.72 / 3.23 |
| 5120,2048,640 | 4.24 / 5.36 | 4.25 / 5.91 | 1.73 / 2.95 |
| 640,2048,2560 | 3.57 / 4.76 | 3.83 / 4.96 | 1.31 / 2.90 |
| 1280,512,5120 | 3.19 / 3.71 | 3.23 / 3.93 | 1.27 / 1.69 |
| 10240,512,1280 | 4.08 / 4.88 | 4.09 / 6.01 | 1.73 / 2.79 |

Without the shim rocBLAS's fp32 TN is 2.4-2.9x slower and fp16 1.7-2.3x
slower, so the images preload it.

**The small-GEMM dispatch patch is not needed.** **Stack: 10.2** (the 6.4.4
stack carries it; [section 11](#11-fixed-on-the-rocm-644-stack-only)).
`tools/gate/blas/smallgemm.cpp` forces every rocBLAS solution for fp32
strided-batched GEMMs (NN at m, n, k = 1..16 and NT/TN/TT at 1..8, batch 4),
with buffers freed and allocated again per shape and refilled before every
call, against exact integer products: 0 wrong of 159,928 calls with the cache
fix, 151,573 wrong with `CLR_GFX8_TC_INVALIDATE=0`
([a4.md](migration/results/a4.md) section 4). The small shapes that patch
steered away from the assembly kernels are exact once the caches are
maintained.

## 2. MIOpen

The images build MIOpen 3.6.2 (rocm-libraries 8faffed0, `projects/miopen`)
from source with five patches (`patches/miopen/`, built by
`build-miopen-10.2.sh`; hipBLASLt, hipconv, Composable Kernel and MLIR off).
The stock library runs on gfx803, because MIOpen compiles nearly all of its
kernels at run time from embedded HIP source through hipRTC and comgr, but it
carries no gfx803 code, find-db or kernel database, and the run-time compiles
go through comgr's embedded copy of the compiler, so the rebuilt comgr of
section 4 is what makes MIOpen's kernels correct on this card
([a5.md](migration/results/a5.md) sections 1, 5).

### No Winograd solver for 3x3 convolutions

**Stack: both.**

*Symptom.* Every 3x3 convolution runs on MIOpen's GEMM solvers
(`GemmFwdRest`, `GemmBwdRest`: an im2col copy that expands the input nine
times, then one large GEMM). With Winograd off, fp32 forward convolutions over
the 17 `conv_check16` shapes take 44.2 ms against 29.5 ms with the solver
below, and fp16 forward 35.6 against 19.4 ms ([a5.md](migration/results/a5.md)
section 6).

*Cause.* MIOpen 3.6 offers gfx803 no Winograd solver: the binary solvers
(`ConvBinWinograd3x3U`, `ConvBinWinogradRxS`) list gfx900, gfx906 and gfx908
only and their gfx8 kernel sources are gone, and the multi-pass and Fury/Rage
solvers are gfx9 and newer. Forced, the binary solvers report not applicable
on every shape. On the 6.4.4 stack the binary solvers were applicable to
gfx803 and corrupted memory and hung the GPU; that finding and its fix
(disabling them) are in [section 11](#11-fixed-on-the-rocm-644-stack-only).

*Fix.* [`winograd-f2x3-hip-gfx803-10.2.patch`](../patches/miopen/winograd-f2x3-hip-gfx803-10.2.patch)
adds `ConvHipWinogradF2x3`: F(2x2,3x3) for 3x3 stride-1 pad-1 fp32 and fp16
convolutions, forward and backward data, as three small HIP transform kernels
around one strided-batched GEMM (filter transform into U[16][K][C], input
transform into V[16][C][P], 16 GEMMs, output transform). The GEMM runs on the
SGEMM shim in fp32 and fp16. The solver is in the Winograd list, so Find
measures it against the GEMM solvers and keeps the faster one per shape; the
registration goes after the last solver, so existing solver ids do not move.
For fp16 the workspace is fp16 and the transforms compute in fp32. Weight
gradients are not implemented: LoRA training freezes convolution weights.
After installing a build with it, delete MIOpen's user find-db
(`*.ufdb.txt`) once, or old records keep the GEMM choice.

*Evidence.* MIOpenDriver with the CPU reference (`-V 1`), the solver forced,
forward and input gradient: 34 of 34 in fp32 (error 2.2e-8 to 2.5e-7) and in
fp16 (1.3e-4 to 3.9e-4); `conv_check16` shapes through Find 51 of 51 in each
type ([a5.md](migration/results/a5.md)). On 6.4.4 it was correct on 17 of 17
shapes in both directions, had lower rounding error than the GEMM path, and
cut SD 1.5 training from 4.75 to 4.05 s/step. Sums over the 17 shapes, ms:

| | 6.4.4 | 10.2 | 10.2 without F2x3 |
| --- | --- | --- | --- |
| fp32 forward | 27.05 | 29.51 | 44.22 |
| fp32 input gradient | 22.92 | 23.37 | 36.82 |
| fp16 forward | 19.05 | 19.35 | 35.56 |
| fp16 input gradient | 18.32 | 18.48 | 30.84 |

The fp32 forward gap was the shim's 8x8 GEMM under LLVM 24
([section 1](#1-gemm-rocblas-tensile-and-the-sgemm-shim)); after the shim fix
the R1 gate reads the fp32 forward total at 28.7 ms ([r1.md](migration/results/r1.md)).
Weight gradients run `GemmWrwUniversal` on both stacks at equal per-kernel
times in fp32 and 3-14% faster in fp16 on 10.2; MIOpen 3.6 removed
`ConvOclBwdWrW2` and `ConvOclBwdWrW1x1`, which 6.4.4's Find never picked for
these shapes. `MIOPEN_DEBUG_CONV_HIP_WINOGRAD_F2X3=0` gives the GEMM-only path
for comparisons.

*Status.* Fixed (new solver).

### Batch-norm training wrong when H*W is not a multiple of 4

**Stack: both. all GPUs.**

*Symptom.* MIOpen's spatial batch norm, variant 1 (NCHW, H*W above 1024 and
N*H*W below 32M: one workgroup per channel looping over N*H*W), gives wrong
statistics and outputs when H*W is not a multiple of 4. On 10.2 forward
training at H*W >= 4096 is off by 5.6e-4 to 1.2e-3 in the output and up to
2.2e-2 in the mean, and backward with recomputed statistics by up to 0.25 in
dx and 0.30 in dscale. On 6.4.4 the weight and bias gradients at 33x33 and
65x65 were off by 1.3e-2 to 1.4e-1, and forward training at 65x65 and 129x129
by up to 4e-3.

*Cause.* Index arithmetic in architecture-independent kernel source. Forward
training (`MIOpenBatchNormFwdTrainSpatial.cpp`) reads four elements at a time
for H*W >= 4096, lane l starting at 4*l, so the last read of a plane runs into
the next channel's plane. Backward without saved statistics
(`MIOpenBatchNormBwdSpatial.cpp`, `MIO_BN_USESAVED == 0`, H*W >= 4096) already
reads one element per lane when H*W is not a multiple of 4, but each lane
still starts at 4*l: elements at positions that are not a multiple of 4 are
never read and others are read several times. MIOpen 3.6 fixed the 6.4.4
backward defects and kept these two. PyTorch passes saved statistics and does
not reach the second; direct MIOpen callers that pass none do.

*Fix.* [`bn-spatial-variant1-unaligned-hw-10.2.patch`](../patches/miopen/bn-spatial-variant1-unaligned-hw-10.2.patch)
takes the four-wide forward branch only when `hw % 4 == 0` and starts each
backward lane at `lid * read_size`, as the dscale/dbias loop of the same
kernel does. Aligned shapes and NHWC compile to the same code as before.

*Evidence* ([a5.md](migration/results/a5.md) sections 3.5, 4):
`tools/gate/miopen/bn_fwd_train.cpp` (11 shapes against float64) 6 wrong
without, 11 of 11 with (at most 3.7e-7); `bn_bwd_sweep` (45 shapes, saved and
recomputed) 3 wrong without, 90 of 90 with; `tools/gate/miopen/bn_drv.sh`
(30 MIOpenDriver commands) 5 fail without, 30 of 30 with.

*Status.* Fixed.

### MIOpenDriver reports correct batch-norm backward results as failed

**Stack: 10.2. all GPUs.** MIOpenDriver's host reference for batch-norm
backward without saved statistics (`batchNormSpatialHostBwdTrain` and
`batchNormPerActHostBwdTrain` in `test/fusionHost.hpp`) computes the inverse
variance as 1/sqrt(variance), while the GPU computes 1/sqrt(variance +
epsilon) with the driver's epsilon of 1e-3. Every `-s 0` run differs by about
epsilon/2 relative on any GPU (dx and dscale 4.6e-4 to 7.8e-4 against a
tolerance of 1e-4) and reports "verification FAILED" for a correct result.
[`miopendriver-bn-reference-epsilon-10.2.patch`](../patches/miopen/miopendriver-bn-reference-epsilon-10.2.patch)
adds epsilon in the reference: 30 of 30 commands pass, with `-s 0` errors of
1e-8 to 1.4e-7 ([a5.md](migration/results/a5.md) section 3.6). The 6.4.4
driver passed these commands with errors of about 2e-3 under a looser
tolerance. Fixed; it changes the test tool, not the library.

### The product reduction returns zeros

**Stack: 10.2. all GPUs.** `miopenReduceCalculationForward` with
`MIOPEN_REDUCE_CALCULATION_PROD` returns all zeros for every input.
`src/kernels/MIOpenReduceCalculation.cpp` implements Sum and Prod with one
kernel template, and both kernels (`CalculationFwdContiguous`,
`CalculationParallelFwdContiguous`) seed the accumulator with 0, so a product
never leaves 0. The kernels are the same in MIOpen 3.4 (ROCm 6.4.4), where the
bug went unseen: the correctness suite's `cos_sim` returned 1 when either
vector was all zeros, so an all-zero result counted as a match. The suite now
returns 1 only when both are zero.
[`reduce-prod-wrong-identity-10.2.patch`](../patches/miopen/reduce-prod-wrong-identity-10.2.patch)
seeds the accumulator with the op's identity, 1 for Prod: `reduce_sweep`
(Sum and Prod, reduced length 1 to 1000, against float64) all 8 Prod cases 0
without, 16 of 16 right with. Fixed.

### Grouped convolutions read past the weights in the fused direct solver

**Stack: both. all GPUs.**

*Symptom.* A grouped or depthwise convolution run through a fusion plan
(convolution with bias, batch norm or an activation) reads up to G times past
the end of the weights buffer: a GPU page fault when the read leaves the
allocation, a wrong result when it does not. On 6.4.4 a depthwise 3x3
convolution with 240 groups faulted on the first execute (ONNX Runtime's
`ConvActivationFusion`); Schaka's investigation of it is in the
[archive](history/KERNEL_BUGS-6.4.4.md#miopen-convactivationfusion-investigation).

*Cause.* `fusion::ConvHipDirectFwdFused` (`conv_hip_dir2Dfwd_fused.cpp`) runs
`MIOpenConvUniBatchNormActiv`, which indexes the weights as if every filter
spanned all input channels, while its applicability check delegates to
`ConvHipDirectFwd`, which accepts grouped convolutions. The plain kernel
handles groups. `ConvHipDirectFwd` is applicable on gfx8, gfx90x and gfx103x
only, so the fused path reaches these GPUs. On 6.4.4 the same kernel was
OpenCL C under `ConvOclDirectFwdFused`.

*Fix.* [`conv-direct-fwd-grouped-oob-10.2.patch`](../patches/miopen/conv-direct-fwd-grouped-oob-10.2.patch)
makes `ConvHipDirectFwdFused::IsApplicable` reject a group count other than
1; the fusion plan then fails to compile, the caller runs the operations
separately, and grouped convolutions on their own keep `ConvHipDirectFwd`.
`tools/gate/miopen/fusion_grouped.cpp` (convolution + bias + ReLU through a
fusion plan against a float64 host reference, the weights followed by NaN so
an out-of-bounds read shows as NaN): without the patch the 4 grouped shapes
(depthwise 240 groups, 2, 4 and 8 groups, 3x3 and 5x5) return NaN; with it
they are not fused, and the 3 plain shapes are fused and right (error at most
5.6e-7) ([a5.md](migration/results/a5.md)). Fixed.

## 3. Host crashes, GPU resets and host caveats

### Host crashes under training load (6.4.4)

**Stack: 6.4.4.** Before the Winograd cause of
[section 11](#miopens-binary-winograd-kernels-memory-corruption-and-gpu-hangs) was found, the machine also crashed outright under
the same load: an instant black screen with GPU power still normal and no
kernel message, once ending in a data-fabric sync flood (the next boot logged
"an uncorrected error caused a data fabric sync flood event" with fatal machine
checks in the data fabric). One run on AMD's stock runtime showed both pictures
in one event, the GPU stall and then the host freezing within seconds, so the
host crash is most likely the same failure with the host dying too fast to see
the stall.

Ruled out, each by a run that crashed anyway: the memory overclock (the RAM
had been running at 2733 MT/s against a JEDEC 2133; still crashed at 2133),
PCIe Gen3 (crashed on Gen2), the shim's batched kernel, the patched runtime,
and a 150 W power cap (delayed it, did not prevent it). Steady graphics load at
full power (glmark2, 45 minutes) was clean, so sustained power alone is not the
trigger. Capping the shader clock at 1365 MHz (`pp_dpm_sclk` states 0-4)
prevented it in both the stress test and a full training segment, but only
made the failure rarer; disabling the binary Winograd kernels is what removed
it, at full clocks and power.

### GPU resets from the SDMA engine (`ring sdma0 timeout`)

**Stack: both.** The deadlock below was traced and its fix measured on the
6.4.4 stack. ROCm 10.2's runtime has no SDMA copy engine for gfx8 until the
images' ROCR patch restores one ([section 4](#rocr-102-has-no-sdma-copy-engine-for-gfx78));
with it the Ollama image again runs copies on user SDMA queues
(`HSA_ENABLE_SDMA=1`) and keeps `ROC_CPU_WAIT_FOR_SIGNAL=1`, which removes the
trigger described here. The reproduction below has not been run on 10.2.

With `HSA_ENABLE_SDMA=1`, which runs ROCm's copies on user SDMA queues,
loading a model in Ollama can deadlock SDMA engine 0. Ten seconds later the
kernel logs `amdgpu: ring sdma0 timeout, signaled seq=N, emitted seq=N+2`
(sometimes N+1 or N+3) and
resets the card through BACO. VRAM is lost, every ROCm process on the card
loses its work, and the desktop session usually goes with it. The `Failed to
suspend process` and `cp is busy, skip halt cp` lines that follow come from
the reset itself: the driver's queue-suspend path cannot take the reset lock
that the reset already holds, so they say nothing about the state before the
stall.

The deadlock has three parts, all read from the registers, rings and queues
of the stalled GPU and from a kernel trace of the seconds before it:

1. A kernel on one of the runner's compute queues needs more scratch memory
   than the queue has. The CP stops the queue in front of that dispatch and
   asks ROCr for more; ROCr's event thread allocates and maps the memory and
   then restarts the queue (`DynamicQueueEventsHandler`,
   `AcquireQueueMainScratch`). On an RX 590 the first such request is
   36 CUs x 32 waves x 2 KiB = 2,359,296 bytes of VRAM.
2. Mapping that memory is a page-table update, and amdgpu runs page-table
   updates on an SDMA engine's own ring. Each process's page-table jobs go to
   whichever of the two engines the drm scheduler scores lower, and the score
   counts the job queues of every process that has used that engine.
3. Engine 0 is busy with the runner's user SDMA queue, which sits on a
   dependency wait: when HIP issues a copy that must wait for a kernel that is
   still running, CLR hands the kernel's completion signal to ROCr, and ROCr
   writes a POLL_REGMEM packet that polls until the signal reaches zero and
   never gives up. The kernel it waits for is queued behind the dispatch from
   step 1. The engine stays in the poll even after the queue's time slice has
   expired (`SDMA0_RLC0_CONTEXT_STATUS` shows the expired bit) and never runs
   its own ring, so the page-table update never runs, the scratch never
   arrives, and the poll never ends.

A second process decides where step 2 lands. With Ollama alone on the card,
engine 0 also carries the driver's buffer-move queues, so the runner's
page-table jobs go to engine 1, the scratch is mapped, and nothing stalls
(a traced run sent all 42 of the scratch thread's jobs to engine 1). Any other
process with a GPU address space, even one that only called `hsa_init`,
leaves its page-table queues on engine 1 and raises that engine's score. The
runner's jobs then lean to engine 0, and the scratch mapping lands behind the
poll. That is why the size and activity of the other process do not matter: a
queue-less, memory-less process triggers it as reliably as a text-to-speech
server holding 3.8 GB.

The reset therefore reproduces when all of these hold:

- Ollama loads a model entirely into VRAM, and the model has a kernel that
  needs scratch (Gemma 4 E2B does);
- `HSA_ENABLE_SDMA=1`;
- another ROCm process exists on the card;
- the KFD hardware scheduler runs the queues (`amdgpu.sched_policy=0`, the
  default). Without it the queue-less neighbour did not trigger a stall in
  120 loads; a neighbour holding 3.8 GB still caused two in about 200, one of
  which ended in an SDMA write fault (`VM protection fault`, client SDM0, no
  PASID) and the other in a reset when the stall returned after the driver
  restored the queues.

Without the fix below, all 21 such runs reset the card, 17 of them on the
first load, with compute-wave save and restore on and off
(`amdgpu.cwsr_enable`). Ollama alone ran 80 loads without a reset, and loads
that leave part of the model on the CPU ran 260. CLR passes a dependency to
the GPU only while it is still pending at submit, so the hang depends on
timing: with `AMD_LOG_LEVEL=4` the host is slow enough that no wait reaches
the SDMA queue, and a logged run does not reproduce it. ROCm itself leaves
user SDMA queues off on gfx8 ("User SDMA queues are unstable on gfx8", ROCr
`GpuAgent::InitDma`); `HSA_ENABLE_SDMA=1` overrides that default.

Ruled out, each by a run that reset anyway: the memory clock (pinned at its
top level, automatic, and forced to its lowest), the amount of VRAM in use and
where buffers land, eviction (GTT use stays flat up to the hang), the failed
pins of read-only mmap'd model pages (`use_mmap: false` resets too), a NOP
before ROCr's own POLL_REGMEM and FENCE packets (a rebuilt ROCr resets the
same way), a larger CLR signal pool (`ROC_SIGNAL_POOL_SIZE=512`), and this
repository's CLR cache-invalidate packets (`CLR_GFX8_TC_INVALIDATE=0`).
Polaris SDMA also has a separate, documented hang on POLL_REGMEM and FENCE
packets in the driver's ring, made rarer by a NOP before each such packet
(mainline c343a27ed908, tagged for stable); the resets above occur with that
workaround in the running kernel. Kernel 6.18.57 also stops putting two
POLL_REGMEM packets on sdma0 for every KFD VRAM clear (stable 30dacb56f072,
upstream 87ceb8cba73d), which on 6.18.55 reset the card during the MoE runs
in section 9 (about one heavy prompt run in ten to fifteen; generation with
patch 109, two of two); on 6.18.57 both run clean. The devcoredump does not
show the stall: its ring contents and pointers are read after the reset.

The fix: Dockerfile-Ollama sets `ROC_CPU_WAIT_FOR_SIGNAL=1` next to
`HSA_ENABLE_SDMA=1`. With it CLR waits for every pending dependency on the CPU
and submits the copy without one, so no poll ever holds an SDMA engine, and
the scratch mapping in step 2 runs whichever engine it lands on. The setting
is CLR's own; it is CLR's default when HIP does not dispatch directly. With it
the reproduction ran 720 loads without a reset:

- beside the queue-less process;
- beside a process churning 256 MiB of VRAM every 50 ms;
- beside the text-to-speech server;
- with MoE loads;
- with the image as built, beside the text-to-speech server and the
  queue-less process together, and with compute-wave save and restore on.

Greedy output is identical with and without it on four models
(Qwen3.6-35B-A3B, Qwen3 8B, Gemma 4 E2B, Gemma 3n E2B). Qwen3.6-35B-A3B with
its experts in host memory (2.8k-token prompt, medians of two interleaved
sets of five requests) keeps its prompt speed, 338 tokens/s, and generates
24.3 tokens/s against 24.5, inside the run-to-run spread.

The alternatives cost more or cover less:

- `HSA_ENABLE_SDMA=0` drops that prompt speed to 263 tokens/s (-22%).
- Waiting on the CPU only for copies' dependencies also avoids the reset, but
  drops it to the same 262. Why CLR's switch keeps the overlap and the
  narrower wait does not is not known.
- Moving copies up to 4 MiB onto blit kernels (`GPU_FORCE_BLIT_COPY_SIZE=4096`)
  avoids this reproduction only because every copy of these loads is smaller
  than 4 MiB. Larger copies keep their GPU-side waits.
- Running Ollama alone on the card avoids it only by the scheduler's choice of
  engine, not by design.

The engine's refusal to leave a polling queue is in the SDMA hardware or
firmware and cannot be fixed here; the image keeps dependency waits out of
the SDMA queues, which removes the third part of the cycle.

To reproduce, without the setting: start an idle ROCm process (for example a
program that calls `hsa_init` and sleeps). Then send chat requests to the
Ollama image that alternate between Gemma 4 E2B and Gemma 3n E2B (both fit
in VRAM) with `keep_alive: 0`, so that every request loads a model. The reset
comes on a Gemma 4 E2B load, usually the first. With
`ROC_CPU_WAIT_FOR_SIGNAL=1` added to the container the same requests run
clean.

### A device-side trap resets the GPU when compute-wave save and restore is off

**Stack: both** (a host setting; measured on 6.4.4).

A kernel that executes a trap should end only its own process: a failed
`CUDA_KERNEL_ASSERT` in PyTorch (which ROCm builds as `abort()`) or a
`__builtin_trap()` makes the HIP runtime report `HSA_STATUS_ERROR_EXCEPTION`
and exit. With `amdgpu.cwsr_enable=0` the card is reset as well. The kernel logs
`SQ instruction intr detected ... trap true` and the process exits. About ten
seconds later come `qcm fence wait loop timeout expired`,
`unsuccessful queues preemption`, `Failed to evict process queues`, a BACO
reset and `VRAM is lost`, and every ROCm process on the card loses its work.

ROCm's trap handler for gfx8 (ROCr `amd_trap_handler_v1.h`) signals the error
to the runtime and then halts the wave (`s_sethalt 1`), so the wave never
finishes. When the process exits, the driver has the hardware scheduler
preempt its queues. A queue can be preempted only when its waves finish or are
saved by compute-wave save and restore (CWSR). With CWSR off, the scheduler
waits for the halted wave until the driver's 9-second preemption timeout runs
out. gfx8 has no per-queue reset, so the driver's only recovery is to reset
the whole GPU. With CWSR on, the halted wave is saved like any other, the queue
is removed and the card keeps running.

The same one-wave trap program, on the same kernel (6.18.57) and stock
runtime, reset the card on its first run with `cwsr_enable=0`. With CWSR on,
none of seven trap shapes reset it: one lane; every lane of 64 blocks; a trap
while the rest of its workgroup waits at a barrier; a trap while the other
blocks keep running for seconds; a trap while a second ROCm process keeps the
card busy; every lane on the patched runtime; and an out-of-range PyTorch
index in a process with rocBLAS loaded. Each ended with
`HSA_STATUS_ERROR_EXCEPTION` in the process, no driver message after the trap
line, and the other process finishing normally.

CWSR is the driver's default. Leave it on:
`/sys/module/amdgpu/parameters/cwsr_enable` should read 1. If it reads 0,
remove `options amdgpu cwsr_enable=0` from `/etc/modprobe.d/` (or
`amdgpu.cwsr_enable=0` from the kernel command line), rebuild the initramfs
and reboot. To check, run a HIP kernel in which one lane calls
`__builtin_trap()`. The process should report `HSA_STATUS_ERROR_EXCEPTION`,
and `journalctl -k` should show no `qcm fence` line after the trap.

### Long unbroken compute beside a desktop session ends in a reset storm

**Stack: both. Mitigated.** When this card also drives the display, a compute
job that keeps it busy without a break for tens of seconds can starve the
desktop's own GPU work: the compositor's or a client's ring times out
(`ring gfx timeout` or `ring comp timeout`), the driver resets the card, and
the desktop then times out and resets it again every ten seconds or so until
the session ends. Two such storms were seen on the 10.2 stack, each with a
desktop session up: 204 back-to-back fp64 DGEMM calls at 4096^3 (about 68 s
of unbroken GPU work), and a single `test-backend-ops perf` attention case
whose one dispatch ran about two minutes. Headless, the same fp64 DGEMM ran 1,
5 and 50 calls clean (341 ms per call, results exact to 8.7e-13), so the
kernels are not at fault; starvation of the desktop is the best reading, not
proven. Ending the session while a reset was in progress once left the
amdgpu reset worker deadlocked, and only a reboot recovered the card. Keep
long GPU runs, and anything whose single dispatch takes more than a few
seconds, to a machine without a desktop session on that card. (Raw logs not
published.)

### amdgpu workers hang after a process with a large userptr buffer is killed

**Stack: both. Open, generic, not fixed here.** Killing a llama.cpp server
while it loads a MoE model into a large pinned host buffer (a userptr
allocation of many GB) left three amdgpu kernel workers in uninterruptible
sleep for good (`restore_userptr_worker` and the page-table fence work), the
dead process's 1.5 GB of VRAM still allocated, and a load average floor of
about 3; only a reboot cleared it. The restore path that revalidates userptr
buffers after an MMU-notifier eviction updates the page tables of a VM whose
process is being torn down; the kernel's `amdgpu_vm_ready` entity check
guards the unmap path but not this one, in 6.18.57 and on upstream master
(source reading). It is a kernel bug, not gfx803-specific, and nothing in this
repository changes it. Avoid killing a server during a model load; stop it
after the load finishes. (Raw logs not published.)

## 4. The runtime, the compiler and the math libraries

The images build their own runtime (ROCR with libhsakmt, CLR), compiler (LLVM
24 with comgr and the device libraries) and the gfx803 builds of rocBLAS,
rocSOLVER and rocSPARSE. `docs/STACK.md` describes the stages; this section
describes the bugs that made each rebuild necessary.

### ROCR 10.2 does not accept gfx803 as a GPU

**Stack: 10.2. Fixed** by three patches to ROCR-Runtime (rocm-systems tag
therock-10.2, commit 43fa692e), applied in order by `patches/rocr/build-rocr.sh`
([a1.md](migration/results/a1.md)).

1. *Doorbell type.* KFD reports doorbell type 1 for Carrizo, Fiji, Polaris and
   Vegam (0 for Kaveri, Hawaii and Tonga, 2 for Vega and newer). The 10.2
   `GpuAgent` accepts only type 2, so the stock runtime prints
   `ROCm/HSA: Skipping unsupported GPU: Polaris10 (node 1). The GPU node uses
   unsupported doorbell type 1 (only type 2 is currently supported).`,
   `rocminfo` lists only the CPU and every HIP program sees zero devices.
   Accepting the type is not enough: a legacy CP takes a 32-bit doorbell value
   as its new write pointer and reloads it from
   `max_legacy_doorbell_dispatch_id_plus_1` after preemption, which the device
   library's own doorbell code updates under `legacy_doorbell_lock`; legacy
   doorbells are 4 bytes wide and packed 4 bytes apart, and 10.2's 8-byte store
   also rings the neighbouring queue.
   [`rocr-gfx8-legacy-doorbell-10.2.patch`](../patches/rocr/rocr-gfx8-legacy-doorbell-10.2.patch)
   accepts types 0 and 1 and rings them with that protocol on the host side.
   Only type 1 has run.
2. *Double-mapped ring.* A gfx7/8 CP masks its pointers to the ring size, so
   KFD gives it a ring of twice the size whose upper half maps the same pages,
   and requires the ring's mapping to be exactly half the queue size. ROCR 10.2
   no longer allocates it that way (`AllocateDoubleMap` is deprecated and never
   reaches KFD), so only a one-page ring passes KFD's check: every
   `hsa_queue_create` above 64 packets fails with
   `HSA_STATUS_ERROR_OUT_OF_RESOURCES`.
   [`rocr-gfx8-double-mapped-aql-ring-10.2.patch`](../patches/rocr/rocr-gfx8-double-mapped-aql-ring-10.2.patch)
   allocates gfx7/8 rings double-mapped again (`AllocateDoubleMap`, which
   sets libhsakmt's `AQLQueueMemory`) and gives KFD the doubled size: every
   size from 64 to 131,072 packets is created, and rings of 64, 128 and 1,024
   packets filled exactly to capacity complete.
3. *Image support.* With the first two, the card is an HSA agent but HIP
   reports no device (`populateOCLDeviceConstants failed for HSA device
   gfx803`). ROCR advertises `HSA_EXTENSION_IMAGES` for every GPU, CLR then
   reads the image limits, and every query fails because the image library's
   address library lost its SI/CI/VI code (only gfx9-gfx12 remain), so the
   image manager for a gfx8 agent cannot be built.
   [`rocr-gfx8-no-image-support-10.2.patch`](../patches/rocr/rocr-gfx8-no-image-support-10.2.patch)
   makes gfx7/8 agents report no image support and lets the image runtime keep
   serving other GPUs when one agent has no manager. Porting the old address
   library back was not done: no workload of these images uses HIP images.
   **Consequence:** on gfx803, `hipMallocArray`, `hipCreateTextureObject` and
   the other image and texture calls return 801 (`hipErrorNotSupported`), and
   the texture size limits read 0.

*Evidence.* `tools/gate/bringup/gate.sh`, two rounds, each step in a fresh
container, kernel log clean after every step: `rocminfo` lists gfx803 as a
`KERNEL_DISPATCH` agent; vector adds through HSA alone and through HIP are
right in every element for one dispatch over 16M elements and for 100 and
10,000 dispatches; `tools/gate/bringup/notex.hip` gets 801 from the image
calls and a kernel runs right afterwards. Not run: a gfx9 or newer GPU in the
same system, gfx7.

### ROCR 10.2 has no SDMA copy engine for gfx7/8

**Stack: 10.2. Fixed.**

*Symptom.* Every host-to-device and device-to-host copy runs as a blit kernel
on the compute units, even with `HSA_ENABLE_SDMA=1`; the process has compute
queues only. Copies compete with the computation instead of running beside it,
and are slower on their own. Pinned buffer, two non-blocking HIP streams,
1 GiB in 3.5 MiB pieces against a 400 ms kernel on the other stream
([sdma.md](migration/results/sdma.md)):

| | H2D 64 MiB | H2D 256 KiB | D2H | copy hidden behind the kernel |
| --- | --- | --- | --- | --- |
| ROCm 6.4.4, SDMA | 12.42 GiB/s | 10.76 | 13.33 | 99% |
| ROCm 6.4.4, blit kernel | 10.52 | 6.22 | 8.03 | 2-33% |
| ROCm 10.2 stock, `HSA_ENABLE_SDMA=1` | 10.47 | 6.06 | 7.88 | 20-23% |
| ROCm 10.2 with the patch | 12.47 | 10.42 | 13.32 | 99-100% |

A program that prefetches on a second stream gains nothing without it:
llama.cpp's MoE expert prefetch (patch 154, section 9) reads a 2,000-token
Gemma 4 26B-A4B prompt at 363.8 tok/s against 451.6-457.6 on ROCm 6.4.4. The
6.4.4 runtime with `HSA_ENABLE_SDMA=0` reproduces the 10.2 numbers.

*Cause.* `GpuAgent::CreateBlitSdma` covers ISA majors 9 to 12 only. ROCm
6.4.4 created `BlitSdmaV2V3` for majors 7 and 8: the SDMA template with
32-bit ring offsets that wrap at the end of the ring and a count field equal to
the byte count. 10.2 rewrote the blit around 64-bit monotonic pointers and
doorbells and a count of bytes - 1, and dropped that instantiation.

*Fix.* [`rocr-gfx8-sdma-blit-10.2.patch`](../patches/rocr/rocr-gfx8-sdma-blit-10.2.patch)
creates an SDMA blit for gfx7/8 again (`BlitSdmaV2V3`): 32-bit wrapped byte
offsets for the write pointer and the doorbell, through 32-bit stores, the read
index recovered as ROCm 6.4.4 did, and byte counts in the copy and fill
packets. The default for gfx8
stays off; the Ollama image sets `HSA_ENABLE_SDMA=1` (together with
`ROC_CPU_WAIT_FOR_SIGNAL=1`, [section 3](#gpu-resets-from-the-sdma-engine-ring-sdma0-timeout)).

*Evidence.* 2,800 byte-exact copies (H2D, D2H and D2D, pinned and pageable,
1 byte to 64 MiB + 7, both sides of the 0x3fffe0 packet limit, offsets 0-7 and
4093, sync and async, 16 guard bytes on each side), three 1 GiB + 13 byte
copies, 100,000 round trips on two SDMA queues, 20,000 round trips that wrapped
the 1 MiB ring twice: 0 wrong bytes. The bring-up gate and the runtime probes
pass as with the stock library. Gemma 4 2,000-token prompt with prefetch
363.8 -> 460.7 tok/s, Qwen3.6 35B-A3B 492.8 -> 587.3 (6.4.4: 583.2-587.9); 66
of 66 generated texts identical. Not run: gfx7, rect copies, P2P.

### Stalls of 1-3 s: compaction evicts the queues of a process with a large pinned buffer

**Stack: 10.2** (the patch); the residual stalls below occur on both stacks.
**Improved; all GPUs.**

*Symptom.* A llama.cpp server that keeps 18.9 GB of expert weights in pinned
host memory stops for 0.9 to 3.2 s in random requests, short prompts as well
as 2,000-token ones: 18 of 132 requests of a benchmark. Each time KFD's
eviction counter of the process
(`/sys/class/kfd/kfd/proc/<pid>/stats_*/evicted_ms`) rises by about a second,
and the host's compaction counters (`pgmigrate_success`, `compact_isolated` in
`/proc/vmstat`) jump by thousands of pages in the same window
([hostmem.md](migration/results/hostmem.md)).

*Cause.* On a dGPU without recoverable page faults, `hipHostMalloc` memory is
paged host memory that libhsakmt registers with KFD as a userptr buffer. The
kernel keeps an MMU notifier on it, and whenever one of its pages moves it
evicts the buffer and with it every user queue of the process until the
restore worker has faulted the whole buffer in again: about a second for
tens of GB. libhsakmt 10.2 maps that memory `MAP_ANONYMOUS | MAP_SHARED`
(rocm-systems 53ba025a2e, so that a forked child can reach the parent's pinned
memory). Shared anonymous memory is shmem, which gets transparent huge pages
only under `/sys/kernel/mm/transparent_hugepage/shmem_enabled`, "never" by
default, so the buffer is millions of 4 KiB pages, and compaction migrates
them whenever the host needs contiguous memory. ROCm 6.4.4 mapped the same
memory `MAP_PRIVATE`; private memory gets the huge pages it asks for (the
Gemma 4 server's 15.4 GB buffer is 98% huge pages), and compaction does not
move those. Nothing here is specific to gfx803: every GPU that takes the
userptr path for paged memory pays it.

*Fix.* [`rocr-paged-host-mem-private-10.2.patch`](../patches/rocr/rocr-paged-host-mem-private-10.2.patch)
maps paged memory `MAP_PRIVATE` when shmem cannot get huge pages, and keeps
`MAP_SHARED` where it can. `HSA_PAGED_MEM_SHARED=1` or `=0` forces either
choice. With `MAP_PRIVATE` a raw `fork()` child sees the buffer as it was at
the fork, and the parent's next writes evict its queues (2.2 s for 1 GiB,
4.6 s for 4 GiB; 4.8 s on 6.4.4); `system()` and `popen()` cost nothing.

*Evidence.* The same 12 server runs (132 requests), without and with the
patch: requests with 0.5 s or more of eviction 18 -> 6; eviction time inside
requests 30.2 -> 7.5 s; prompt phases with 0.5 s or more of eviction 8 -> 0;
the slowest greedy generation of 72 rose from 15.5 to 26.1 tok/s. Prompt speed
is within 1.5% of ROCm 6.4.4 or above it, generation 2-3% above (2k prompts
454 / 592 tok/s, generation 34.2 / 39.3 tok/s, Gemma 4 26B-A4B / Qwen3.6
35B-A3B). Model load time is the time to read the file on both stacks (83-84 s
from disk, 8-10 s from the page cache).

*Status.* Improved. Evictions of about a second still occur, in generation
rather than prompts: the ~2% of the buffer left in 4 KiB pages and the small
pinned buffers can still be migrated. ROCm 6.4.4 shows them too (3 in 26
minutes of the same benchmark under the same load); forcing all transfers
through pinned staging (`GPU_PINNED_MIN_XFER_SIZE=1`) does not remove them.
Setting `vm.compaction_proactiveness=0` turns off the proactive compaction
that most likely triggers them; it is a host setting, not part of the images,
and its effect is not measured. (The 6.4.4 count and the staging result: raw
logs not published.)

### A kernel can read stale data from its CU's caches across dispatches

**Stack: both. Fixed.** The account below was worked out and measured on the
6.4.4 stack; the 10.2 runtime has the same defect plus one more path (HIP
graph replay), and the 10.2 results follow at the end. The patch is
[`clr-gfx8-tc-invalidate-10.2.patch`](../patches/clr/clr-gfx8-tc-invalidate-10.2.patch).

Symptom: a rocBLAS call returns `rocblas_status_success` with wrong numbers.
`rocblas_sgemm_strided_batched` with m=n=k=8 and batch 4 comes out with a
relative error of 0.94, bit-identical on every run, at the same point of a
sequence of about 500 small GEMM, GEMV and TRSM calls that each
`hipMalloc`, copy in, compute, copy out and `hipFree`. The same sequence with
`hipFree` turned into a no-op passes every case. A single set of buffers that is
refilled with `hipMemcpy` before each call, with no `hipFree` at all, fails as
well for small operands (see the measurements below). `torch.linalg` (LU, solve,
inverse, QR, SVD, eigh) goes through the same calls and returned wrong factors
that varied from run to run, and MIOpen's reduce kernels returned wrong sums in
a sequence of calls on recycled buffers.

Cause: at a dispatch boundary the command processor of gfx803 (MEC firmware
730) leaves cache lines valid that ROCm's contract says it drops. ROCm
expresses cross-dispatch coherence only through the fence scopes in the AQL
packet header, and the LLVM memory model for GFX6 to GFX9 relies on the packet
processor to act on them, so compiled code never invalidates a cache itself.
Which lines survive depends on how they were fetched.
`tools/tc-staleness/loadpaths.hip` refills a recycled 4 KiB buffer 1,000 times,
reads it back each time through one load path, and empties both caches before
each path. With the packet described below switched off:

| Load path | Stale reads of 1,000 |
| --- | --- |
| `flat_load` (every global load the compiler generates for gfx8) | 0 |
| `s_load` (the compiler's scalar loads of kernel arguments and uniform data) | 0 |
| `buffer_load` through a descriptor with word3 bit 27 clear | 993 to 996 |
| `s_buffer_load` through such a descriptor | 989 |
| either buffer load with bit 27 set | 0 |

Bit 27 of a buffer descriptor's word3 is the low bit of the memory-type field
(MTYPE) in ROCr's gfx8 register layout; AMD's GCN3 ISA guide calls it NV. A line
that a buffer instruction fetched through a descriptor with the bit clear
survives the boundary, in the vector L1 and in the scalar cache alike. Once a
line survives, any later load of its address hits it, whatever path that load
takes. The compiler's own loads fetch no such lines. Its register spills do,
through the scratch descriptor ROCr builds with the bit clear, but every reload
follows the same wave's store. Hand-written assembly and code built on buffer
intrinsics fetch them all the time: Tensile's gfx803 assembly GEMM kernels,
MIOpen's assembly convolutions and its composable-kernel reductions all build
descriptors with the bit clear. That is why every failure in the table below goes through
rocBLAS's assembly kernels or MIOpen's reductions, and why probes through
PyTorch's own kernels stay clean. At kernel entry, `buffer_wbinvl1` cures the
vector case and `s_dcache_inv` the scalar one;
`buffer_wbinvl1_vol`, the invalidate LLVM emits for an acquire on gfx8, cures
neither.

A kernel on a CU whose caches still hold such lines of a page that something
else has rewritten since then reads the old bytes. The rewrite is a copy: copies
of 16 KiB or less are shader copies that write through L2, and an address comes
back either because the application refills the same buffer or because ROCr's
fragment heap hands a freed 4 KiB page to the next `hipMalloc` of the same size,
with no ioctl, unmap or TLB flush in between. Operands much larger than the 16
KiB L1 push the old lines out on their own, which is why big GEMMs were never
affected. The wrong values are what was last at that address (a zero-padded and
a NaN-padded buffer give different garbage at the same case, so this is not an
out-of-bounds read), serialising launches does not cure it, and neither do SDMA,
the SGEMM shim or the workspace size.

Fix: the images rebuild `libamdhip64` (CLR) with one PM4 `ACQUIRE_MEM`
packet, published in its own AQL ring slot ahead of every kernel dispatch,
that invalidates the vector L1 and the scalar cache (`CP_COHER_CNTL` =
`TCL1_ACTION_ENA | SH_KCACHE_ACTION_ENA`); the same slot also goes inside
`releaseGpuMemoryFence()` and ahead of an event-record barrier. On 10.2 the
slot is reserved together with the dispatch packet in one ring reservation,
because with `GPU_MAX_HW_QUEUES` 4 several streams share a hardware queue.
`CLR_GFX8_TC_INVALIDATE=0` switches the packet off in the same binary, which
is how the fix is measured against itself; `CLR_GFX8_TC_RECORD_FENCE` controls
the event-record site alone.

The slot starts with an `EVENT_WRITE CS_PARTIAL_FLUSH`. The CP runs a PM4 slot
as soon as it reaches it, without waiting for the dispatch ahead of it (only
the next kernel packet carries the AQL barrier bit), and `ACQUIRE_MEM` waits for
nothing either. Without the flush the invalidate can run while the previous
kernel's last workgroups are still loading, and the lines they load then
survive into the next kernel. Batched `torch.linalg.eigh` showed it: in
rocSOLVER's divide-and-conquer (`stedc`), a split-K Tensile GEMM loads C
through descriptors with bit 27 clear while partner workgroups add to the same
elements in L2, and `stedc_mergeUpdate` reads the result next. The last matrix
of a batch of 4x33x33, whose workgroups run last, came out wrong in about a
quarter of calls on identical input (never with `AMD_SERIALIZE_KERNEL=3`,
never unbatched), and a rocBLAS strided-batched sgemm of that shape followed by
a reader kernel saw about 1,800 stale elements in 300 iterations. With the
flush both are 0 (eigh 0 of 300 calls). An empty dispatch costs the same with
the flush (4.1 against 4.2 us), but a dispatch that follows a running kernel now
waits for it to drain before the invalidate. llama-server generation through
the Ollama image, ten chat prompts of 400 tokens, two runs each: Qwen3 8B 30.85
-> 30.35 tok/s (1.6%), Qwen3.6 35B-A3B with hot experts, about 1,000
dispatches per token, 38.0 -> 36.8 tok/s (3.3%).

The invalidate sits in the HIP runtime because the runtime issues the dispatch
packets whose fence scopes promise it. Two other placements were measured and
not taken. Setting bit 27 in every gfx8 buffer descriptor leaves no line to go
stale and costs nothing measurable inside a kernel (within 0.3% for re-reads of
4 KiB to 16 MiB). With Tensile's descriptors patched that way, the rocBLAS probe
passes all 727 cases with the packet off. But correctness would then depend on
no kernel anywhere building a descriptor without the bit, which nothing
enforces, and on undocumented firmware behaviour. A scan of every gfx803 code
object in the images finds two that build one: Tensile's assembly kernels and
the attention backward kernel in `tools/`. MIOpen builds more of them at run
time. An invalidate at every kernel's entry keeps the contract instead, and
`s_dcache_inv` there costs next to nothing except on very large grids (3.5 us on
an empty kernel of 16k waves). But it needs a compiler change, every library
rebuilt and the assembly kernels edited, and it leaves precompiled code
uncovered. Either would save only the packet's cost per dispatch (RT-1 in
`OPTIMIZATION_TARGETS.md`).

Measured on the 6.4.4 stack (RX 590, stock HSA runtime, the same binary and
only `CLR_GFX8_TC_INVALIDATE` toggled):

| Test | Packet off | Packet on |
| --- | --- | --- |
| rocBLAS probe, 511 free-and-reallocate cases | stops at case 225 | passes |
| `torch.linalg` through the rebuilt rocSOLVER, 204 cases up to n=257 | wrong | 204 of 204 |
| MIOpen reduce kernels, 52 shapes (`tools/reduce-harness`) | 12 fail | 0 fail |
| same, with every call on one recycled address | 12 fail | 0 fail |
| stock rocBLAS sgemm, fixed buffers, 40x72x800, 500 iterations | 499 iterations corrupt (about 6,000 wrong elements each) | 0 |
| same, 32x32x32 | 499 iterations corrupt | 0 |
| llama.cpp `test-backend-ops -o SOLVE_TRI` (triangular solve), 24 cases | 6 fail (matrices over 64x64) | 0 |
| same, 16x16x16 | 492 iterations corrupt | 0 |
| same, 768x768x3072 | 0 | 0 |

The regression set (shim bit identity, conv checks, UNet check, rocPRIM and top-k
ops, 20 training steps) passes without a GPU fault, and six 300-step LoRA training
runs and the LLM generation canaries (dense and MoE, temperature 0) give the same
results with the packet on and off. Decode on a 7B Q4_K model drops by 2.3% to 2.7% (33.5 to
about 32.7 tokens/s) and prompt processing is unchanged. Which caches the packet
touches matters: the vector L1 alone, the L1 plus scalar cache, and the L2 write-back
plus invalidate pair all cure the probe at about the same decode cost; an L2
invalidate without the write-back does not, with or without the L1 bit, and an
empty word does not, and the full amdgpu set (adding the instruction cache)
costs 7.3% of decode.

The cost is per dispatch, not per byte: back-to-back empty kernels on one
stream take 4.3 us each with the packet and 2.65 us without it, the same in a
replayed HIP graph, and a 4096-block kernel pays the same 1.5 us. Workloads
made of many small kernels pay the most: MoE decode issues about 1,450
dispatches per token, an fp16 SD 1.5 step about 1,430 in ~400 ms.

Open: why the L1-plus-L2-invalidate word fails while its neighbours pass, and
why fp64 never fails. The probes in `tools/tc-staleness/` that go through
PyTorch (`probe.py`, `soak.py`, the copy-engine and graph-replay probes) are
clean on this stack with the packet off as well, because PyTorch's kernels load
through flat instructions. `loadpaths.hip` and the rocBLAS probe isolate the
bug, together with the rocBLAS and reduce programs in the table.
That MIOpen's reduce failures and rocBLAS's wrong results on small fp32 GEMMs
(the [archive](history/KERNEL_BUGS-6.4.4.md)) are this bug follows from the
table, and the changes written for them before its cause was known have
nothing left to fix. On the stock runtime with the packet, the MIOpen reduce
programs pass every shape in five runs each (10 and 11 of 52 shapes fail with
it off), so the va-reuse-defer runtime change is not needed
([section 11](#11-fixed-on-the-rocm-644-stack-only)). Every rocBLAS solution for
fp32 strided-batched GEMMs of 1 to 16 cubed (batch 4), forced one at a time by
index on buffers refilled before each call, returns the exact product in 300
of 300 calls; with the packet off nearly all of them are wrong in most calls,
including the assembly kernels that the 6.4.4 small-shape rocBLAS patch steers
away from, so its detour is not needed either; the 10.2 images do not carry it
([section 1](#1-gemm-rocblas-tensile-and-the-sgemm-shim)). The intermittent
training fault in section 10 has not recurred with the fix in 25 runs of the
setup it occurred in; whether this bug caused it is still open.

**On ROCm 10.2.** The contract and its gap are unchanged: nothing in CLR 10.2
emits `TCL1_ACTION_ENA`, and ROCR 10.2 has no SDMA engine for gfx8 without the
patch above, so every copy reaches the page through L2. One more path appears.
CLR 10.2 replays an instantiated HIP graph through a segmented executor that
writes the recorded packets in bulk (`dispatchAqlPacketBatchFlat`), past the
per-dispatch code that publishes the slot, so replayed kernels read stale data
with the flag on. The patch builds the classic executor for graphs on gfx7/8,
so every replayed kernel node goes through the per-dispatch path; graph
replays then cost what direct launches cost. Results on one binary with the
flag toggled ([a2.md](migration/results/a2.md), [a4.md](migration/results/a4.md)):

| Probe | flag on | flag off |
| --- | --- | --- |
| `tools/tc-staleness/loadpaths.hip`, buffer and scalar buffer loads with bit 27 clear, 1,000 trials | 0 stale | 999 and 989 |
| `tools/gate/runtime/splitk.hip`, split-K style atomic accumulation read on every CU, 300 iterations | 0 of 5,529,600 elements wrong | all wrong |
| `tools/gate/runtime/tcgraph.hip`, 1,000 steps, direct launches and graph replays | 0 and 0 | 999 and 1,000 |
| same, the patch without its graph routing | replays 999 of 1,000 (0 with `DEBUG_HIP_GRAPH_CLASSIC_PATH=1`) | |
| `tools/gate/runtime/tccross.hip`, reader on another stream after an event, 4 KiB | 0 | 494 of 500 |
| `tools/tc-staleness/probe_rocblas.py`, free-and-reallocate cases | 511 of 511 | stops at case 61 (sscal n=3) |
| batched `torch.linalg.eigh` loops | 0 bad calls | 300 of 300 NaN |
| `tools/gate/blas/smallgemm.cpp`, every rocBLAS solution, fp32 strided-batched 1..16 | 0 of 159,928 wrong | 151,573 wrong |

On 10.2 the packet's slot costs about 1.4 us per dispatch: back-to-back tiny
kernels run 4.80 us apart with a slot ahead of each and 3.36 us apart with none.
Most kernels cannot leave a stale line, so the shipped runtime adds a second
patch, `clr-gfx8-tc-producers-only-10.2.patch`: it scans each gfx8 kernel's code
once at load and puts the slot only behind kernels that use buffer, image or
scalar-buffer instructions or make calls, on every queue until that slot has
retired, and after the runtime allocates or maps memory
(`CLR_GFX8_TC_PRODUCERS_ONLY=0` restores a slot ahead of every dispatch). The
stale-cache probes and the base image's full gate pass with it; LLM generation
gains 3.6-8.7% with the same text ([launch.md](migration/results/launch.md),
[r6.md](migration/results/r6.md)). A buffer load leaves no such line when its
descriptor's memory type is MTYPE_NC, the type flat loads use (bit 27 set), so
the scan does not count a kernel whose every plain buffer load it can trace, on
all paths from the kernel entry, to an MTYPE_NC constant in the descriptor's
word3. llama.cpp patch 168 gives the gfx803 mat-vec kernels such descriptors,
which drops the slot from 21-27% of a MoE model's decode dispatches: generation
another 0.7-2.6%, same bits ([b27.md](migration/results/b27.md),
[r7.md](migration/results/r7.md)).

### Device printf and assert() hang: no-return atomics on host memory

**Stack: both. Fixed** (printf and assert); **Open** for user kernels (hardware).

A HIP kernel that calls `printf`, or an `assert()` that fails (it prints its
message the same way before trapping), never finishes on gfx803. Nothing is
printed, `hipDeviceSynchronize` never returns, the GPU stays 100% busy, and
killing the process is the only way out. PyTorch is not affected because its
ROCm build turns `CUDA_KERNEL_ASSERT` into `abort()`, which traps without
printing.

The cause is how atomics on host memory execute. On this RX 590 (Ryzen 7
2700X host, PCIe atomics enabled), a system-scope atomic read-modify-write on
fine-grained host memory runs as a plain store of its operand when the
instruction does not return the old value (`flat_atomic_add_x2` without
`glc`). Whether other Polaris hosts or newer GPUs behave the same is not
tested; the patch below changes code generation for gfx8 only. One such atomic applied to a
`hipHostMallocCoherent` word holding 1 gives these results:

| Operation | Correct result | Result on gfx803 |
| --- | --- | --- |
| add 5 | 6 | 5 |
| sub 1 | 0 | 1 |
| or 2 | 3 | 2 |
| and 3 | 1 | 3 |
| xor 3 | 2 | 3 |

A later GPU read sees the same values, so nothing is held back in L2. The
returning add and swap are correct. Plain `atomicAdd()` with its result unused
gives the same wrong value on `hipHostMalloc`'s default allocation, which is
fine-grained too. A no-return add is correct on `hipHostMallocNonCoherent`,
`hipMallocManaged`, fine-grained device memory (`hipExtMallocWithFlags`) and
`hipMalloc`.

HSA signals live in fine-grained host memory, and ockl's
`__ockl_hsa_signal_add` and its siblings discard the old value, so the compiler
picks the no-return instructions. Device printf goes through hostcall: the wave
pushes a packet onto a stack in host memory and rings a doorbell signal with
`__ockl_hsa_signal_add(doorbell, 1)`. The doorbell starts at 1, and 1 + 1 is
stored as 1. CLR's listener thread waits for the doorbell's value to change, so
it never looks at the packet. Read from the process while it hangs, the
hostcall buffer shows the packet on the ready stack with its ready bit set and
the doorbell still at its initial value.

[`ockl-gfx8-signal-returning-atomics-10.2.patch`](../patches/device-libs/ockl-gfx8-signal-returning-atomics-10.2.patch)
makes ockl's signal updates keep the old value on ISA versions below 9, which
selects the returning instruction. A Dockerfile stage builds `ockl.bc` from
the device-libs source at the commit the image's compiler was built from and
installs it in the final image. Code compiled with hipcc or clang in the final
image links the new bitcode. Kernels compiled at run time through hipRTC and
MIOpen link the copy that `libamd_comgr` embeds, so the image's comgr is
rebuilt from a tree that carries the same patch; without that, a
hipRTC-compiled kernel that prints still hangs. Libraries built in the earlier
stages keep the copy they were linked with.

*Evidence* (10.2, [a2.md](migration/results/a2.md),
[a3.md](migration/results/a3.md)): `tools/gate/runtime/hostcall.hip`, printf
from one lane and from 64 lanes, three launches each: every line printed and
every `hipDeviceSynchronize` returned; its code object has the returning
`flat_atomic_add_x2 ... glc` in every hostcall path, built against the stock
ockl the no-return form. A hipRTC-compiled printf kernel through the rebuilt
comgr has the returning form at all 4 sites and returns from 1 and 64 lanes
(6 launches, 195 lines). On 6.4.4, a failed `assert()` printed
`Device-side assertion ... failed` and ended the process.

One problem remains: a user kernel that applies a no-return atomic to
fine-grained host memory (including `atomicAdd()` on memory from a plain
`hipHostMalloc`) still gets the wrong value. Use the returned value, or keep
such counters in device memory. A compiler change that selects the returning
atomic for user code on gfx8 would fix it everywhere; the image's compiler
patches do not include one.

To check, build a kernel in which one lane calls `printf("x\n")` and
synchronize. Without the patched `ockl.bc` the program hangs; with it the line
prints and the call returns.

### Non-inlined device functions read implicit kernel arguments from address 0

**Stack: both. Fixed.** This and the three compiler bugs that follow were
found on the 6.4.4 compiler (LLVM 19); the 10.2 compiler (LLVM 24,
llvm-project therock-10.2 at bdc35841) still has all four, and the images
carry them re-ported as `patches/llvm/0001-*` to `0004-*`. The reproducers in
[`tools/gate/compiler/`](../tools/gate/compiler/) (`kernarg.hip`,
`flatlds.hip`, `dynlds.hip`, `clamp.hip`) fail with the stock 10.2 compiler
and pass with the patched one: stock `kernarg` faults at address 0, stock
`flatlds` faults through the first bug and, built with only 0001, reads 64 of
64 zeros once M0 is 0; stock `dynlds` through a function returns 5.96e-05
instead of the stored value; stock `clamp` gets 28 of 64 saturating subtracts
and 16 of 64 saturating adds wrong ([a3.md](migration/results/a3.md)).
`patches/llvm/check-codegen-10.2.sh` compiles one probe per patch and stops
the image build if any of them comes out with the stock code. The numbers
below are from the 6.4.4 stack unless marked.

Symptom: with AMD's compiler, a PyTorch binary elementwise op on an fp16 and an
fp32 tensor (`torch.maximum`, `atan2`, `fmod`, `hypot`, `logaddexp`,
`mse_loss`, `sigmoid_backward`, `gelu_backward` and others) ends the process
with `Memory access fault ... on address (nil)` whenever the element count is
not a multiple of 16384; at an exact multiple it is correct. A failed
`assert()` faults at its trap the same way.

Cause: on gfx8 a few values come from the kernel's implicit arguments that
gfx9 and newer read from hardware registers: the queue pointer the trap
handler expects in `s[0:1]`, and the private and shared aperture bases
needed to turn a stack or LDS address into a generic pointer. LLVM's
`SITargetLowering::loadImplicitKernelArgument` computes their address from
the kernel-argument pointer, which a function that is not inlined does not
have, and then uses the bare offset: the callee loads the queue pointer from
address 0xc8 and the apertures from 0xc0 and 0xc4. The kernel already passes
the implicit-argument pointer to such callees (in `s[8:9]`); only this
lowering ignores it. Upstream LLVM has the same code. It reaches only
pre-gfx9 targets with code object v5 or later, which the images use.
PyTorch's vectorized elementwise kernel runs its last, partial block through
a non-inlined `elementwise_kernel_helper` whose prologue builds a generic
pointer to its stack; that is the fault above. A scan of every gfx803 code
object in the images finds this load in 155 functions of `libtorch_hip.so`
(64 aperture loads, the rest on assert and unsupported-cast paths), on trap
paths only in llama.cpp, and nowhere in rocBLAS, rocSOLVER, rocSPARSE,
MIOpen's cached kernels, MIGraphX, ONNX Runtime or the SGEMM shim.

Fix ([`0001-amdgpu-callee-implicit-kernarg-10.2.patch`](../patches/llvm/0001-amdgpu-callee-implicit-kernarg-10.2.patch)):
in a callee, take the implicit-argument pointer the kernel passes. The image
builds the compiler and `libamd_comgr` (which embeds its own copy of the
compiler for hipRTC and MIOpen's run-time kernels) with the patches, builds
every gfx803 library and PyTorch with that compiler, and ships both. The callee then emits
`s_load_dwordx2 s[0:1], s[8:9], 0xc8` where AMD's compiler loads from a null
base. On the card: the 8 mixed-dtype ops above at 1000, 1052672 and 1048577
elements are correct in 24 of 24 runs (24 faults before), a non-inlined
stack-pointer cast passes, a failed `assert()` ends with
`HSA_STATUS_ERROR_EXCEPTION`, and the SDXL UNet output is bit-identical at
the same step time. A failed device-side
assert now reaches `s_trap`, which with compute-wave save and restore off
resets the GPU (section 3).

A second gfx8 bug sits behind the first for LDS: a flat (generic-pointer)
access that lands in LDS is bounds-checked against M0, and LLVM sets M0 only
for direct LDS instructions. A kernel that reaches LDS only through a
generic pointer, as a non-inlined function returning a pointer into a
`__shared__` array makes it, runs with M0 unset: its stores are dropped and
its loads return 0, with no error. With the first fix alone such a callee
stops faulting and starts returning zeros.
[`0002-amdgpu-gfx8-flat-lds-m0-10.2.patch`](../patches/llvm/0002-amdgpu-gfx8-flat-lds-m0-10.2.patch) selects
`s_mov_b32 m0, -1` for every generic access on gfx6-gfx8, as for direct LDS
accesses, and records the M0 use on the instruction so that later passes
keep the initialisation in front of it; the probe then reads back every
value. In one PyTorch source file it adds four `s_mov_b32` instructions to
7,484 flat accesses.

To check: `torch.maximum(torch.randn(1000, device="cuda").half(),
torch.randn(1000, device="cuda"))` returns the elementwise maximum; with
AMD's compiler it faults (with 1048576 elements it does not).

Dynamic LDS (`extern __shared__ char shmem[]`) starts right after a kernel's
static LDS, aligned only to the dynamic variable's own alignment: 1 for a
char array. CUDA aligns dynamic shared memory to 16 bytes, and CUDA code
casts the buffer to wider types. gfx9 and later have unaligned LDS access,
so the cast is harmless there; gfx8 has none, and a 4-byte LDS access at an
address that is not a multiple of 4 uses the address rounded down. PyTorch's
`torch.mode` keeps the mode in a 2-byte static `__shared__` variable for
fp16, the dynamic buffer then starts at byte 2, and the kernel's 4-byte
scratch stores there overwrite the mode with the low half of an index:
`torch.mode` of `[1, 2, 2, 3, 3, 3, 0.5]` in fp16 returned 2.98e-07 (bit
pattern 0x0005) instead of 3.
[`0003-amdgpu-gfx8-dynamic-lds-align-10.2.patch`](../patches/llvm/0003-amdgpu-gfx8-dynamic-lds-align-10.2.patch) starts dynamic LDS at a
multiple of 16 on targets without unaligned LDS access.

Longer fp16 slices were wrong for a second compiler reason. Above 2,048
elements `torch.mode` sorts with rocThrust's `sort_by_key`, which takes
rocPRIM's merge sort for a key type that is not a plain number (`c10::Half`,
any struct), and that sort left every full 1,024-item tile unsorted: keys out
of order, values detached from their keys. gfx8 has only the carry-out forms
of the 32-bit integer add and subtract, so a saturating add or subtract
(`llvm.usub.sat`, which InstCombine makes of `a < b ? 0 : a - b`) is that
instruction with the clamp bit set. When the other operand is a 32-bit literal
rather than an inline constant (up to 64), SIFoldOperands folds it in by
shrinking the instruction to its VOP2 form, which has no clamp bit, and the
result wraps: `__builtin_elementwise_sub_sat(5u, 1000u)` gives 4294966301.
rocPRIM's merge path starts its search at `diag < input2_size ? 0 :
diag - input2_size` with a compile-time half-tile size of 128 or more, so half
the threads of every full tile merged from a wrapped index. gfx9 and later use
the carry-less add and subtract and keep the clamp.
[`0004-amdgpu-gfx8-carry-add-sub-clamp-10.2.patch`](../patches/llvm/0004-amdgpu-gfx8-carry-add-sub-clamp-10.2.patch)
declines that fold when clamp is set; gfx900 and gfx1030 output is unchanged.
Plain-number keys take the radix sort and were never affected.
Reproduction: `tools/correctness-suite/pytorch/rocprim_merge_sort_repro.hip`.

The same fold sat in rocSPARSE, which is compiled ahead of time. Its segmented
radix sort, behind `rocsparse_csrsort`, `rocsparse_coosort` (PyTorch's
`hipsparseXcsrsort` and `hipsparseXcoosortByRow`) and the adaptive `csrmv`,
sorts segments of up to 4,096 entries with rocPRIM's stable warp sort, whose
merge step subtracts from the literal 4,096 with saturation. Built with the
shipped compiler it moved column indices between rows: `csrsort` returned
nearly every row of 1 to 4,096 entries wrong, rows of a single entry
included, and rows longer than that right. The rocSPARSE stage builds with
the patched compiler and stops when that compiler still drops the clamp
(`patches/rocsparse/check-clang.sh`); on 10.2 `csrsort` is right at row
lengths 1 to 65,536 ([a4.md](migration/results/a4.md)). PyTorch's own sparse operations
(`coalesce`, conversion to CSR, CSR addition and products) do not reach this
sort and were right either way. Check:
`tools/correctness-suite/pytorch/rocsparse_csrsort_check.cpp`, 0 wrong rows on
every line.

On the 6.4.4 stack only PyTorch, rocSPARSE and comgr were built with the
patched compiler, and the other libraries were checked for exposure instead:
compiled with both compilers, the gfx803 code of rocBLAS's own kernels,
rocSOLVER, the GEMM shim, the kernels MIOpen had cached and llama.cpp had no
clamp site, and llama.cpp read implicit arguments from address 0 only on its
device-abort path. On the 10.2 stack every gfx803 library and llama.cpp are
built with the patched compiler.

To check: `torch.mode(torch.tensor([1., 2., 2., 3., 3., 3., 0.5],
device="cuda").half())` returns 3.

### A function that writes M0 returns without restoring it (gfx6-gfx8)

**Stack: 10.2. Fixed. Generic gfx6-gfx8.** On gfx6-gfx8 every LDS
instruction is range-checked against M0 (see above), and the AMDGPU calling
convention makes M0 preserved across calls on those targets, so the compiler
sets `M0 = -1` once and lets it serve the LDS accesses on both sides of a
call. Nothing implements the callee's half of that rule: a function that is
not inlined and writes M0 (through `s_sendmsg`, a `movrel` index or its own
LDS set-up) returns with its own value in M0, and the caller's later LDS
loads return 0 and its stores are lost, with no fault. The stock 10.2 compiler
and the 6.4.4 one emit the same code. No shipped kernel was found exposed.
[`0005-amdgpu-gfx8-m0-preserved-across-calls-10.2.patch`](../patches/llvm/0005-amdgpu-gfx8-m0-preserved-across-calls-10.2.patch)
saves M0 in such a callee and restores it before it returns.
`tools/gate/compiler/m0call.hip`: 64 of 64 lanes wrong with the stock 10.2
compiler, 0 of 64 with the patch; with 0001-0004 alone the kernel and its
callee are the stock code ([r1.md](migration/results/r1.md)). The patch
changes the expected output of 33 lit tests for gfx6-gfx8, all of them M0
saves and restores or register renumbering.

### LLVM 24 builds slower code for gfx803

**Stack: 10.2. Faster.** Five changes to the code LLVM 24 generates made
gfx803 kernels slower than the 6.4.4 compiler's, some by an order of
magnitude, with correct results. None is a wrong-code bug; each was found by
timing the same source built by both compilers and bisecting the compile.

| Patch | What LLVM 24 does on gfx803 | Effect, before -> after |
| --- | --- | --- |
| [`0006-amdgpu-gfx8-no-i8-slp-vf-10.2.patch`](../patches/llvm/0006-amdgpu-gfx8-no-i8-slp-vf-10.2.patch) | Upstream 3df36a2b1872 (#134934) lets the SLP vectorizer group i8 values on every target with 16-bit instructions, gfx8 included. gfx8 scalarizes the vectors again through byte extracts; rocBLAS's int8 Tensile fallback kernel needs 196 VGPRs instead of 95 and runs at half occupancy. The patch keeps i8 vectorization to gfx9 and newer. | `torch._int_mm` 2048^3 kernel 8.58 -> 4.34 ms (6.4.4: 4.44); 4.27-4.30 ms per call in the images, 18 of 18 shapes exact |
| [`0007-amdgpu-sched-remat-revert-spilling-region-10.2.patch`](../patches/llvm/0007-amdgpu-sched-remat-revert-spilling-region-10.2.patch) | Upstream cf60af88b4d3 (#177205) made the GCN scheduler's rematerialization stage judge regions only as a whole, so a region whose new schedule spills is kept. The patch is upstream's fix 5eaa4e7e0d68 (#233979), unchanged. All GPUs. | llama.cpp IQ4_XS prompt kernel (J=64) scratch 1,856 -> 0 bytes per lane; MUL_MAT IQ4_XS n=512 1,055 -> 28.4 ms (6.4.4: 22.8), n=8 12.3 -> 0.48 ms (0.87) |
| [`0008-amdgpu-sched-revert-by-summed-excess-10.2.patch`](../patches/llvm/0008-amdgpu-sched-revert-by-summed-excess-10.2.patch) | When a region spills both before and after scheduling, the scheduler keeps the order with the lower peak, not the one with less spilling. llama.cpp's flash-attention tile kernels run with 128 VGPRs and their main loop needs 500-700 on gfx8, so both orders spill. Opt-in (`-mllvm -amdgpu-sched-spill-area-revert=1`), used only for llama.cpp's device code in `Dockerfile-Ollama`; default on, it made Tensile and rocSOLVER kernels worse. All GPUs. | `fattn_tile` head 256 loop 10,566 -> 8,241 instructions (6.4.4: 8,692), head 512 12,809 -> 9,192 (9,072); compile level only, card timings with and without equal within noise ([a8.md](migration/results/a8.md)) |
| [`0009-amdgpu-gfx8-half-cast-cost-10.2.patch`](../patches/llvm/0009-amdgpu-gfx8-half-cast-cost-10.2.patch) | The cost model prices 16-bit truncations and bitcasts on gfx8 as free, so the SLP vectorizer forms horizontal reductions whose partial results stay live together. Targets without packed 16-bit instructions. | Q2_K prompt kernel scratch 3,160 -> 1,636 bytes per lane (6.4.4: 1,204); the kernel took 446 ms per call on 10.2 against 165 on 6.4.4 before the patch. bf16 AbsMax/AbsMin reductions go from 48 to 52 VGPRs (5 -> 4 waves), not timed |
| [`0010-amdgpu-gfx8-mad24-shared-sdwa-extract-10.2.patch`](../patches/llvm/0010-amdgpu-gfx8-mad24-shared-sdwa-extract-10.2.patch) | Upstream 797fc5dde02d (#193033) stops forming `v_mad_i32_i24` when an operand is a byte or half-word extract, to fold the extract into an SDWA multiply instead. In llama.cpp's Q4_K kernel each extract feeds two to four multiplies, so the fold never happens and the inner loop spills. The patch forms mad24 again when the extract has more than one distinct user. | MUL_MAT q4_K 14336x4096 at 9 / 16 / 17 / 32 / 33 columns 9,595 / 9,618 / 20,309 / 20,321 / 29,945 -> 1,023 / 1,039 / 1,843 / 1,836 / 2,580 us (6.4.4: 1,070 / 1,088 / 2,016 / 2,039 / 2,963); chat prompts of 19-58 tokens had read 1.2-1.9x slower |

Sources: the patch headers, [r1.md](migration/results/r1.md),
[r3.md](migration/results/r3.md), [r4.md](migration/results/r4.md),
[a8.md](migration/results/a8.md). llama.cpp's device code is also compiled
with `-fno-slp-vectorize` (`HIP_DEVICE_FLAGS` in `Dockerfile-Ollama`): with
SLP on, its head-256 decode attention kernel needs 245 VGPRs instead of 71 (3
waves per SIMD -> 1) and the head-512 and 8-query-heads variants spill;
without it the decode attention runs 3.0-3.9x faster at 8k-32k keys, and
Gemma 4's generation after an 8k prompt rises from 25.5 to 27.05 tok/s
([a8.md](migration/results/a8.md)). Still slower on 10.2 and not fixed:
decode attention at short context, head 256 with 6 query heads per KV head
and 1,024 keys, 59.8 against 48.6 us on 6.4.4 (+23%).

### The stock math libraries carry no gfx803 code

**Stack: both. Fixed** (the images build rocBLAS, rocSOLVER and rocSPARSE for
gfx803).

*Symptom on 10.2* ([a4.md](migration/results/a4.md) section 1). ROCm 10
keeps the device code of its math libraries in per-target kpack archives
beside the libraries (`.kpack/{blas,solver,sparse}_lib_<arch>.kpack`), 25
targets from gfx908 to gfx1250, none for gfx8:

| Call | Stock ROCm 10.2 on gfx803 |
| --- | --- |
| `rocblas_sgemm`, `rocblas_dgemm` | the process aborts inside rocBLAS ("Cannot read .../TensileLibrary.dat: Illegal seek for GPU arch : gfx803") |
| `rocblas_sscal` | `rocblas_status_internal_error`, HIP error `hipErrorInvalidKernelFile` |
| `rocsolver_sgetrf` | reports success (status 0), the matrix is left as it was, `hipGetLastError` returns 98 (invalid device function) |
| `rocsparse_create_handle` | fails |

The `getrf` row is the dangerous one, and it is the same failure ROCm 6.4.4's
prebuilt `librocsolver` and `librocsparse` had: a kernel launch with no code
object for the card is dropped without an error, rocSOLVER does not check the
launch status, and hipSOLVER returns success. On 6.4.4 the info and pivot
arrays then kept whatever the allocator handed out (an `info` of 1094295552 is
the bit pattern of 12.0f), PyTorch's pivot unpacking indexed with the garbage
until the GPU faulted, and `torch.sparse.mm` returned a result with relative
error 1.0.

*Fix.* Dockerfile stages build the three libraries for gfx803 with the
patched compiler and replace the shipped files
(`patches/rocblas/build-rocblas-10.2.sh`,
`patches/rocsolver/build-rocsolver-10.2.sh`,
`patches/rocsparse/build-rocsparse-10.2.sh`; rocBLAS with the Tensile patch of
[section 1](#tensile-assembly-gemms-with-workgroupmapping--1-return-wrong-results)).
The final stage checks that one regular file per library family exists and
carries gfx803 code: rocBLAS 67, rocSOLVER 261 and rocSPARSE 342 gfx803 code
objects, 126 Tensile files for gfx803. `torch.linalg` (LU, solve, inverse, QR,
SVD, eigh; `tools/gate/blas/solver.py linalg`) is right in 224 of 224 cases,
`torch.sparse.mm` has a relative error of 1.4e-7 (6.4.4), and `csrsort` is
right at row lengths 1 to 65,536. Cholesky and `lstsq` need MAGMA, which this
PyTorch is built without, and are not supported.

### rocSOLVER's condition estimate is half the right value for n >= 33

**Stack: 10.2. Fixed.** rocSOLVER sets its compile-time `WarpSize` to 64
only under `__GFX9__`, so gfx803, which runs 64-lane waves, gets 32, while the
same file's DPP wave reductions take their 64-lane sequence on gfx8 and leave
the sum of all 64 lanes in every lane. The condition-number estimator
(`lacn2_jump1`, `lacn2_jump5`, run by `rocsolver_<t>gecon`) stores one partial
sum per `WarpSize` lanes, so lane 32 stores its wave's sum a second time: for
n of 33 and more every wave is counted twice and rcond comes out exactly half,
with no error (n = 33 float32: 4.381031e-05 against LAPACK's 8.762063e-05).
`gecon` is the only routine that reaches that indexing; ROCm 6.4.4's rocSOLVER
has no `gecon`, and hipSOLVER and PyTorch do not call it.
[`rocsolver-gfx8-wavesize-10.2.patch`](../patches/rocsolver/rocsolver-gfx8-wavesize-10.2.patch)
sets `WarpSize` 64 under `__GFX8__` as well. `tools/gate/blas/solver.py gecon`
(n = 16 to 1000, float and double, against LAPACK on the same LU factors): 10
of 14 wrong without, 14 of 14 within 1.2e-6 with; the 224 linalg cases are the
same either way.

## 5. PyTorch

The base image builds PyTorch 2.15 from AMD's fork (ROCm/pytorch
release/2.15, commit 59c089f) with torchvision and torchaudio, for gfx803
only, with the patched compiler of section 4 (`patches/pytorch/build-pytorch-2.15.sh`).
The checks quoted here are in [`tools/gate/pytorch/`](../tools/gate/pytorch/)
and [`tools/correctness-suite/pytorch/`](../tools/correctness-suite/pytorch/);
results in [a6.md](migration/results/a6.md).

### Kernels that assume 32-lane warps on 64-lane hardware

**Stack: both. Fixed.** On 10.2 by one patch,
[`gfx803-c10-warp-size-64-2.15.patch`](../patches/pytorch/gfx803-c10-warp-size-64-2.15.patch);
on 6.4.4 by per-site patches ([section 11](#11-fixed-on-the-rocm-644-stack-only)).

*Cause.* Device code takes its warp size from `C10_WARP_SIZE`
(`torch/headeronly/macros/Macros.h` in 2.15, `c10/macros/Macros.h` in 2.8),
which is 64 only under `__GFX9__` and 32 for every other AMD target, gfx803
included, although gfx803 runs 64-lane wavefronts only. Host code sizes
launches and shared memory with `at::cuda::warp_size()`, which reports the
hardware's 64. Kernels whose launch is sized on the host and whose device
code numbers warps, reduces per warp or sizes shared memory with
`C10_WARP_SIZE` then disagree with themselves on gfx8, and ballots and
`__popcll` counts span 64 lanes while the warp arithmetic assumes 32. The
same pattern, code that checks for gfx9 when it means "64-lane GPU", recurs
across libraries (rocSOLVER's `WarpSize` in section 4 is another instance).

*Symptoms*, each reproduced on the card (6.4.4 figures from the 2.8 build;
10.2 counts in the table below):

- **layer_norm.** Called directly in fp32, forward and backward disagreed
  with a float64 CPU reference in 80 of 80 runs across SD 1.5's shapes, with
  forward errors up to 8.5 on unit-scale outputs. The vectorized forward
  kernel ran 64-wide rows of threads in which only lanes 0-31 reached the
  cross-warp reduction, so the mean and variance left out half of each row;
  the backward kernel allocated shared memory for 4 warps where its block
  reduction writes 8. Every transformer block uses it.
- **top-k.** `torch.topk` hung the GPU and the driver reset it
  (`SQ instruction intr detected ... trap true`, then `qcm fence wait loop
  timeout`, `Failed to evict process queues`, a BACO reset and `VRAM is
  lost`). Any sampler that filters tokens with top-k or top-p on the GPU hits
  it on its first token. `gatherTopK` finds each kept element's output slot
  with a binary prefix scan (`aten/src/ATen/cuda/ScanUtils.cuh`) that votes
  with a 64-bit ballot and has lane 0 store its count, but numbers warps by
  `C10_WARP_SIZE`: lanes 32-63 form a warp whose count nobody writes, thread
  0 sums uninitialized shared memory into the offsets, and the kernel's
  `CUDA_KERNEL_ASSERT(writeIndex < outputSliceSize)` traps. With compute-wave
  save and restore off that trap also resets the card
  ([section 3](#a-device-side-trap-resets-the-gpu-when-compute-wave-save-and-restore-is-off)).
  The radix select behind `topk`, `kthvalue`, `median` and `mode` has the same
  defect in `countRadixAggregateCounts`. The scan as written gets 100 of 100
  random blocks wrong on the card, and 0 with the hardware's warp width
  (`scan_repro`).
- **index_put with accumulate.** `x[idx] += v`-style scatters and the
  backward of advanced indexing returned wrong sums whenever indices
  repeated: off by up to 4.9 with 1000 indices into 1000 slots and by 175 with
  3 million. The launcher sizes blocks by the hardware width while its kernels
  index in 32-lane warps, so half of each block's sorted indices are never
  summed.
- **embedding backward.** With at most 3072 indices (every text encoder and
  token-embedding LoRA) the weight gradients were off by 2.7 to 26 in fp32,
  and some shapes (31 indices, dim 64) read out of bounds and ended the
  process with a GPU memory fault: rows are laid out 32 apart but written 64
  wide.
- **sparse `coalesce()`.** The kernel strides over features by 32 in a
  64-wide block, so features 160 and up of every 256-wide tile are never
  written; on 2.15 the bool kernel's launch bound (4 x 32 = 128) is also below
  its 256-thread launch, so the launch fails.
- **softmax and log_softmax backward, block reductions.** Shared memory sized
  per 64-lane warp is indexed per 32-lane warp, so some large dimensions read
  uninitialised shared memory (`log_softmax` in fp16 at dimension 9672:
  backward error 0.11, row sums off by 0.12).

*Fix on 10.2.* Device-side `C10_WARP_SIZE` and its bounds are 64 under
`__GFX8__` as under `__GFX9__`; host code, CUDA builds and wave32 targets are
unchanged. With 64, gfx8 compiles the same device code as GFX9, which runs
64-lane wavefronts too. The kernels that need 32-lane groups on 64-lane
hardware state that themselves in 2.15: group norm's 1D gamma/beta backward
reduces its fixed 32x16 tile with `ReduceSum32` whatever `C10_WARP_SIZE` is.
(On 2.8 that kernel reduced with full-wavefront shuffles, so defining the
macro as 64 broke group_norm's weight and bias gradients for spatial size 1
and more than 128 rows; that is why the 6.4.4 stack patched each site
instead.)

*Evidence* ([a6.md](migration/results/a6.md)), against the CPU, the image's
`torch/lib` replaced by a build of the same tree without the patch and by
one with it:

| Check | without | with |
| --- | --- | --- |
| reductions (sum, max, argmax, var, logsumexp, norm) | 161 of 206 (sum of 64 fp32 values off by 6.3) | 206 of 206 |
| layer norm, forward and gradients | 170 of 248 (forward off by up to 4.4) | 248 of 248 |
| index_put with accumulate | 12 of 20 | 20 of 20 |
| embedding backward | GPU memory fault | 42 of 42 |
| sparse COO coalesce fp32/fp16/bool, widths 1-1024 | 23 of 45 wrong | 0 wrong |
| softmax/log_softmax (shared-memory sizes) | 13 of 64 wrong (row sums off by up to 1.2) | 0 wrong |
| `torch.topk`, 13 sizes to 1M | device assert in `sbtopk::gatherTopK` | 180 of 180 |
| `topk_check.py` (798 + 150 cases, incl. Hugging Face top-k/top-p/min-p filters) | device assert | 798 of 798, 150 of 150 |
| `torch.kthvalue`, 13 sizes | 0 of 108 | 108 of 108 |
| median | 40 of 78 | 78 of 78 |
| `torch_op_suite.py` | 110 of 118 | 118 of 118 |

Group norm (88 cases, including the 1x1 shapes with more than 128 rows),
batch norm in training mode (336), `torch.mode` (39) and the warp merge-sort
paths are right either way. With the patch the image passes the OpInfo
`test_compare_cpu` sweeps (fp32: 606 passed, 72 skipped, 22 expected
failures; no operator that passed on ROCm 6.4.4 fails), `rocprim_ops_check.py`
118 of 118, the SD 1.5 UNet check and the convolution checks.

### int8 matmul fails on every call

**Stack: both. Fixed.** `torch._int_mm` (int8 x int8 -> int32, used by
anything that quantizes linear layers to int8, such as ComfyUI's int8
backends) failed with `HIPBLAS_STATUS_INVALID_VALUE` from
`hipblasLtMatmulAlgoGetHeuristic`: on ROCm, PyTorch sends it to hipBLASLt
unconditionally, and hipBLASLt has no gfx803 kernels.
`TORCH_BLAS_PREFER_HIPBLASLT=0` does not help, because this path never checks
it. [`gfx803-int8-gemm-rocblas-2.15.patch`](../patches/pytorch/gfx803-int8-gemm-rocblas-2.15.patch)
sends `int8_gemm` to `rocblas_gemm_ex` (i8 in, i32 out and compute) when the
device is not in `getHipblasltSupportedArchs()`, the test `Blas.cpp` uses for
`addmm`, so GPUs hipBLASLt serves keep it whatever backend a user selects. The
2.8 version came from Schaka's ROCm 10 line (Schaka/rocm-gfx803 commit
5061404). Check (`tools/gate/pytorch/int_mm.py`): 18 of 18 shapes and
transpose layouts bit-exact against an int64 CPU product. Speed at 2048^3:
4.30 ms per call on 10.2 with LLVM patch 0006 (section 4), 4.44 ms on 6.4.4.

### Other build and runtime fixes

- **rocPRIM symbol clash.** **Stack: 6.4.4.** On 6.4.4 the prebuilt
  rocSPARSE exported 31 rocPRIM kernel handles that libtorch_hip also
  exported, HIP kept rocSPARSE's registration, and rocSPARSE had no gfx803
  code, so `nonzero`, boolean-mask indexing, `unique`, `randperm` and others
  failed with `invalid device function`
  ([section 11](#11-fixed-on-the-rocm-644-stack-only)). On 10.2 no library
  exports rocPRIM kernel symbols (librocsparse 0; libtorch_hip only weak host
  templates in the versioned `ROCPRIM_400800_NS`), and `rocprim_ops_check.py`
  is 118 of 118 without that patch.
- **torchvision GPU ops.** **Stack: both.** torchvision's setup compiles its
  GPU sources only when it can see a GPU, which it cannot during `docker
  build`; without them `roi_align`, `roi_pool`, `ps_roi_align`,
  `deform_conv2d` and `nms` fail on GPU tensors. The image builds it with
  `FORCE_CUDA=1`. `torchvision_ops_check.py` compares them with the CPU,
  forward and backward; `nms` and `batched_nms` match from 1 to 20,000 boxes.
  On 10.2 the torchaudio fork builds its GPU kernels too (`lfilter`, RNN-T,
  forced alignment; `tools/gate/pytorch/audio_check.py`).
- **Extensions built for the wrong GPU.** **Stack: 10.2.** PyTorch 2.15's
  `torch.utils.cpp_extension` takes its targets from `PYTORCH_ROCM_ARCH` or
  else from the cards the build can see (2.8 used the targets PyTorch was
  built for). A `docker build` sees no card, so a HIP extension built there
  (sam2's `_C.so` in the ComfyUI image) was compiled for hipcc's default
  target, gfx906, without an error. The base image sets
  `PYTORCH_ROCM_ARCH=gfx803` ([a7.md](migration/results/a7.md)).
- **No torch.distributed.** **Stack: both. Worked around.** The build has no
  distributed support. accelerate imports `torch.distributed.tensor`
  unconditionally, and training scripts call `torch.distributed.is_initialized`,
  `get_rank`, `get_world_size` and `destroy_process_group`, which such a
  build lacks. Two modules in [`runtime/python/`](../runtime/python/),
  loaded into every Python process through `sitecustomize` from
  `/opt/gfx803/python`, stub them (a model on such a build cannot hold
  distributed tensors). The source fix, building with distributed support,
  is still to do.

## 6. ComfyUI node with gfx803 kernels for attention, GroupNorm and GEGLU

**Stack: both.** The kernels and the measurements below are from the 6.4.4
stack unless marked; the kernels fix the wave size at 64 in their own source,
so PyTorch's warp-size change of section 5 does not touch them. On 10.2 an SD
1.5 UNet step with the node takes 342.3-344.6 ms against 343.1 ms on 6.4.4
([a7.md](migration/results/a7.md), [r1.md](migration/results/r1.md)).

PyTorch has no fused attention on gfx803, so every SD 1.5 attention call
stores its full score matrix (8 x 4096 x 4096 floats at the 64x64 level).
[`tools/ComfyUI-gfx803-attention/`](../tools/ComfyUI-gfx803-attention/) is a
ComfyUI custom node that replaces three operations of ComfyUI's SD 1.5 and SDXL
UNets with HIP kernels from [`tools/`](../tools/):

- attention for head sizes 40, 64 and 80, in one pass with an online softmax
  (`gfx803_fused_attention.hip`: a block of four waves shares each 32-key K/V
  tile across 128 query rows), hooked into `F.scaled_dot_product_attention`
  and ComfyUI's split and optimized attention (fp16 inputs are computed in
  fp32); head size 160 and calls that need gradients stay on PyTorch;
- GroupNorm with float64 accumulation (`gfx803_group_norm_silu.hip`), fp32
  and up to 128 channels per group;
- GEGLU, the split, exact-erf GELU and product in one pass
  (`gfx803_geglu.hip`), fp32 like the GroupNorm: at ComfyUI's default fp16
  only the attention runs.

All three match a CPU float64 reference (attention within 3.5e-6 relative,
GroupNorm and GEGLU within 1e-5, over odd shapes, 2-D/3-D and non-contiguous
inputs). A full ComfyUI SD 1.5 fp32 txt2img, 512 px and 20 steps, sent 400
attention, 320 GEGLU and 1220 GroupNorm calls through the node, and its image
differs from a CPU run's by at most 1/255 (mean 0.001/255). The same
workflow at fp16 takes 8.5 s per warm image with the node and 10.5 s
without it. With the node, a 512 px fp16
denoising step (ComfyUI's default precision on this card) takes 342 ms
instead of 392, and its attention 79 ms instead of 129. The kernel reads the
fp16 projections in ComfyUI's [b, tokens, heads*D] layout and writes its
output there, with no transposed or fp32 copies around the call. Per call, with
classifier-free guidance (batch 2, 8 heads): self-attention at 64x64 12.5 ms
against 50 ms for ComfyUI's split attention and 58 ms for PyTorch's SDPA,
which also allocates 2.3 GB for it (the fused kernel 10 MB); SDXL's
self-attention at 4096 tokens (head size 64, 10 heads) 10.6 ms per batch
item; GEGLU 1.6-1.7x faster; GroupNorm 1.0-1.35x faster. At head size 160 the
fused kernel is slower than split attention (0.79 against 0.34 ms), so that
level is left to ComfyUI.

The attention kernel's multiply-adds are written as `a * b + c`, never
`fmaf()`. gfx803 issues the fused `v_fma_f32` at a quarter of the rate of
`v_mac_f32` and `v_mad_f32` (measured: 894 against 3,540 G operations per
second over the card), and the compiler turns `a * b + c` into `v_mac_f32`
because fp32 denormals are flushed on gfx8. With `fmaf()` in its two inner
products the same kernel runs 2-3x slower. The unfused form rounds each
product, which shows only on ill-conditioned inputs: with logits scaled 50x
the kernel lands 2e-4 to 1.1e-3 from a float64 reference, within 2.5x of
what a CPU fp32 computation of the same inputs gets (2e-4 to 4.5e-4); at
realistic magnitudes every head size stays within 3e-6.
`tools/correctness-suite/pytorch/attention_check.py` checks both.

The ComfyUI image compiles the three libraries with the base image's
`hipcc`, checks their entry points, and stages the node in
`/opt/staging_nodes` with links to the libraries; the container copies it
into `custom_nodes/` at start, so the node always loads the libraries of the
image it runs in. A copy of the node whose libraries were built against
ROCm 6.4.4 links `libamdhip64.so.6`, which the 10.2 image does not have; the
node then prints "Native library not found or GPU not available." and
ComfyUI runs without it, with no other error. Rebuild such a copy, or let the
image's staged node replace it.

## 7. VRAM on an 8 GB card that also drives a display

**Stack: both. Mitigated** (measured on 6.4.4). Uncapped, PyTorch keeps freed memory and grows until the card is full: an SD
1.5 run that needs about 6.1 GB took 7.99 of 8 GB. The driver then moves
buffers to system memory and back (steps slowed from 4.3 to 60 seconds), and
the compositor fails to place its framebuffers ("Failed to pin framebuffer with
error -12"), which can freeze a monitor until a reboot. `gfx803-train` caps
PyTorch at what the card's other users hold at startup plus 1 GB for the HIP
runtime, measured from amdgpu's own VRAM counter (ROCm's count misses the
desktop's framebuffers). Even capped at 90% training caused brief pin failures
on a busy desktop, and 512 px SD 1.5 training does not fit beside a typical
desktop at all, so training needs the display manager stopped.

## 8. fp16, and what it makes possible (SDXL LoRA training)

**Stack: both.** The work below was done and measured on the 6.4.4 stack; the
shim, the Winograd solver and the node carry it to 10.2 unchanged. 10.2
results: the fp16 GEMM sweep, `conv_check16` and the OpInfo fp16 sweep match
the 6.4.4 baseline (OpInfo fp16: 512 passed, 128 skipped, 54 failed, 9 errors
of 703 on 10.2, against 501 / 130 / 54 / 8 and one crashed test of 694 on
6.4.4; of the 27 operators that were wrong against the CPU on 6.4.4, 26 still
fail the same way and one passes, and the new non-passing tests are a
tolerance case and a CPU-only operator); SD 1.5 LoRA training warm 2.50-2.60 s/step against 2.60 on
6.4.4, cold (MIOpen searching) 2.70-3.20 against 6.90; SDXL sampling at 2.86
s/it against 2.83 ([a7.md](migration/results/a7.md), R5 row of
[ROADMAP.md](migration/ROADMAP.md)). An SDXL image from the same seed is not
bit-identical across the stacks, and 3 of 3 runs on 10.2 are bit-identical to
each other. One fp16 SDXL UNet evaluation is as close to a float32 CPU
reference on 10.2 as on 6.4.4 (relative L2 4.35e-4 against 4.49e-4 at the
first sigma, 5.99e-4 against 6.10e-4 at sigma 0.5; 0.90-1.00x in each of the
19 blocks), so the difference is two different fp16 roundings, not a new
error ([a7.md](migration/results/a7.md) section 4,
[`tools/sdxl-check/`](../tools/sdxl-check/)).

**Correctness.** fp16 computes correctly on this stack: 63 operation cases
(every GEMM layout, batched, SD1.5's convolutions forward and backward data,
norms, softmax, attention) match a float64 CPU result from the same fp16
inputs to 2-9e-4, and rocBLAS accumulates fp16 GEMMs in fp32. The SD1.5 and
SDXL UNets in fp16 match fp32 to about 1e-3.

**Three slow paths, all fixed.**

- fp16 3x3 convolutions had only MIOpen's GEMM path, 1.2-1.75x slower than
  fp32 Winograd forward and far slower backward. `ConvHipWinogradF2x3` now
  takes fp16 too (fp16 workspace, fp32 transform math): fp16 convolutions run
  at fp32's speed, and the SD1.5 UNet forward in fp16 takes 394 ms against
  452 ms before (fp32: 390 ms).
- rocBLAS's fp16 GEMMs with op(A) = N, op(B) = T run 15-25x slower than the
  other layouts on gfx803 (20 ms against 1 ms for 1280x4096x320; 510 ms against
  23 ms for a 16-batch attention GEMM). That layout is the backward pass of
  1x1 convolutions, MIOpen's other GEMM-based backward convolutions and
  attention, and fp16 SD1.5 training ran at 7.7 s/step because of it. The SGEMM
  shim now takes those calls (and all strided-batched fp16 calls) onto its own
  kernels with fp16 storage; fp32 results are unchanged, bit for bit.
- rocBLAS's fp16 GEMMs in the other layouts (TN, NN and TT: `nn.Linear` and its
  relatives) run a Tensile kernel that widens each fp16 operand to fp32 inside
  the inner loop, about 1.6 times the vector instructions per multiply-add of the
  shim's fp32 tiles, so they ran 1.3-1.9x slower than fp32 GEMMs of the same
  shape on the shim. The shim's fast tiles now read fp16 operands directly (a
  wide load, one widening convert, fp32 accumulation, one rounding at the
  store) and take all four layouts and the batched calls. Across 31 GEMM
  cases they are 1.0-2.4x faster than before (median 1.5x) with the same error
  against float64 (4.2e-4 at worst); an fp16 product that overflows gives
  infinities in the same places as rocBLAS. The fp16 SD1.5 UNet step (512 px,
  CFG batch of 2, the attention node loaded) takes 483 ms against 602 ms: the
  convolutions go from 228 to 147 ms (their Winograd GEMMs are fp16 batched
  GEMMs) and the linear layers from 176 to 137 ms; attention does not run on
  these tiles (section 6). A seeded UNet step differs from a fp32 run by 0.6-0.9%
  before and after. Two of the shim's dispatch rules were tuned on fp32
  operands and lost at fp16, so they now apply to fp32 only: single-float
  staging of B for op(A) = T with K >= 2048 (SD1.5's feed-forward output
  projections, 1280x512x5120: 2.1 -> 3.5 TFLOPS) and the 64x64 tile for
  M = 32 (the Winograd GEMMs at the smallest latent: 0.86 -> 0.63 ms). The
  outputs are bit-identical; the fp16 step goes from 415 to 399 ms. `tools/unet_breakdown.py` prints the split by operation.
- An fp16 operand widened right after its global load makes the compiler wait
  for that load inside the fetch, one load at a time, so each K slice of the
  fp16 tiles paid four or five memory round trips that nothing overlapped.
  The shim keeps the fetched values fp16 until the next slice's LDS store, and
  a one-wavefront 64x64 tile (an 8x8 block per thread, no barriers) takes the
  fp16 strided-batched NN calls with batch >= 8 and M >= 512. Outputs are
  bit-identical on 478 cases. fp16 GEMM time over the SD call logs drops 12%
  (SDXL 2426 -> 2120 ms); the fp16 UNet step goes from 392 to 360 ms at
  SD 1.5 and from 3.34 to 2.98 s at SDXL. The same tile on single GEMMs runs
  up to 3.3x slower (nothing in its workgroup hides its loads), and at fp32 it
  is erratic, so it takes only those batched fp16 calls.
  A two-wavefront 64x128 tile takes the fp16 TN calls with at least three
  rounds of its tiles over the CUs: both TN operands are contiguous in K, the
  one-wavefront tile's 8-deep pieces read a quarter of each 64-byte line, and
  the two wavefronts share 16-deep slices instead (SDXL TN 10240x2048x1280
  12.4 -> 10.2 ms at the sustained clock; 5120x8192x640 13.9 -> 10.1 ms in
  a short timing at the boost clock). Bit-identical; fp16 UNet
  step SDXL 2.98 -> 2.84 s, SD 1.5 359 -> 355 ms. It takes fp32 TN calls
  too, with 8-deep slices (the same 32 bytes per row; 16-deep fp32 slices
  spill), 8-23% faster than the 64x64 tile on llama.cpp's prompt GEMMs and
  SD's fp32 linears. Its stores of an output whose columns lie a multiple
  of 32 KiB apart all hit one DRAM channel (8192x2048x2048 19.0 ms against
  17.6 on the 64x64 tile), so such fp32 calls keep the 64x64 tile, and
  llama.cpp patch 127 gives its 8192-row outputs padded columns (14.7 ms).
  Calls with too few 64x128 tiles run that kernel at 64x64, and at fp32 that
  form is slow (8-deep slices give it half the multiply-adds per barrier,
  and it fetches each row of A twice as often): 2.9-4.0 TFLOPS on
  llama.cpp's prompt matmuls where 64x128 reached 4.3-5.0 (4096x512x12288,
  a 512-token batch's down projection, 17.5 -> 10.3 ms). fp32 calls with
  whole 64x128 tiles take 64x128 there instead (bit-identical): Qwen3.5 9B's
  13,513-token prompt 63.1 -> 54.8 s, Qwen2.5-Coder 7B's 65.7 -> 59.1 s at
  512-token batches. fp16 keeps 64x64 there; its 16-deep slices ran within
  4% of 64x128.
- The node's fused attention runs one wave per SIMD, so every instruction
  besides its multiply-adds costs it time, and fetching the softmax
  probabilities from other lanes with `ds_bpermute` (128 per 32-key tile)
  cost 10% of the kernel. The lanes now hold the score tile so that each
  row's probabilities lie in one 16-lane DPP row, and the P*V multiply-adds
  read them through a DPP row rotation (`v_mac_f32_dpp`) at no instruction
  of their own. Attention time per step: SDXL 504 -> 416 ms (step 2.84 ->
  2.75 s), SD 1.5 91 -> 79 ms (step 355 -> 342 ms). The log-sum-exp the
  training backward uses is bit-identical; outputs differ by at most one
  fp16 rounding step, at the same distance from a float64 reference.

**Training.** SD1.5 LoRA, 512 px, batch 1 with gradient accumulation 4,
steps 5-20 of a 20-step run with a warm find-db, card peak VRAM:

| | gradient checkpointing | without |
| --- | --- | --- |
| fp32 | 2.87 s/step, 5.8 GB | 2.07 s/step, 7.1 GB |
| fp16 mixed precision (`gfx803-train`'s default) | 2.47 s/step, 3.6 GB | 1.73 s/step, 4.9 GB |

gfx803 runs fp16 arithmetic at the fp32 rate, so the 14-16% comes from the
halved memory traffic of the fp16 GEMM tiles and the widening deferred to the
LDS store; the 2.2 GB saved is enough to train without gradient
checkpointing beside a desktop. The 20-step losses of the four runs
(0.16-0.22) are within run-to-run variation. Over a full-length run (1200
steps at 512 px, the same dataset and seed) the two precisions track each
other step for step: the paired losses correlate at 1.0000, fp16's is lower by
0.0007 on average (0.0001 over the first 100 steps, 0.0013 over the last),
against a step-to-step spread of 0.10, and neither run has a non-finite loss.
The LoRA weights end as far apart (median per-tensor cosine 0.968, relative
difference 0.26) as one run's step-800 and step-1200 checkpoints are from each
other, and images rendered with the two at 1200 steps show the same subject
and style, for most prompt and seed pairs the same composition. fp16 costs no
measurable training quality. `gfx803-train` trains in fp16 mixed precision
(the frozen model in fp16, fp32 LoRA weights, loss scaling) unless given
`--precision fp32`.

**Attention in training.** PyTorch's attention keeps the full score and
probability matrices for the backward pass: one SD1.5 self-attention at the
64x64 level (8 heads, 4096 tokens) holds 2.6 GB extra, and an fp32 UNet
forward and backward at 512 px runs out of 8 GB on that alone, which is why
512 px training needs gradient checkpointing (an extra forward per step).
The node's attention library now has a backward that recomputes the
probabilities from Q, K and the forward's per-row log-sum-exp, so its memory
grows with the token count. One kernel computes S and dP once per tile pair
and accumulates dK and dV in registers; gfx803 has no global float atomic add,
so each key block writes its dQ partial sums to a scratch slab (336 MB for the
64x64 level at batch 1, from PyTorch's allocator) and a second kernel adds the
slabs in a fixed order. At 4096 tokens, head size 40, it takes 17.6 ms against
59 ms for PyTorch's forward and backward with 2.6 GB of matrices. Its
gradients match a float64 reference within 1e-5 (fp32) and 5e-4 (fp16
inputs). `gfx803-train` runs sd-scripts with `--sdpa`, which routes every
attention with head size 40, 64 or 80 through it
(`training/gfx803_attn_launch.py`; `GFX803_ATTN_TRAIN=0` turns it off). SD1.5
LoRA, fp32, 512 px, batch 1, 4 accumulated, 40 steps, seed 42: 3.37 s/step at a
7.6 GB card peak before, 2.87 s/step at 5.6 GB with it, and 2.03 s/step at
6.9 GB with `--no-checkpointing`, which the fused attention makes possible;
the loss matches the previous run at every step.

**SDXL.** With fp16, SDXL LoRA training fits in 8 GB on a headless machine.
Measured training steps (LoRA dim 8, gradient checkpointing, cached text
encoder outputs unless noted, ~7 GB PyTorch cap):

| setup | per image | card VRAM |
| --- | --- | --- |
| 768 px, fp16 UNet | 5.9 s | 6.9 GB |
| 768 px, fp8 UNet (`--fp8_base`) | 5.9 s | 4.6 GB |
| 1024 px, fp8 UNet | 10.7 s | 6.4 GB |
| 768 px, fp8, text encoders trained too | 7.0 s | 6.0 GB |

1024 px with an fp16 UNet, and 1024 px with the text encoders trained, do not
fit. fp8 weight storage changes the UNet output by about 6% against fp32;
that is fp8's rounding, identical on any GPU (the GPU matches a CPU run with
the same fp8-rounded weights to 1e-3). A real 12-step `sdxl_train_network.py`
run at 768 px in fp16 completed with loss 0.20 and a 7.9 GB card peak.

**bf16.** **Stack: both; measured on 6.4.4.** gfx803 has no bf16 hardware, but PyTorch reports compute capability
8.0 and `torch.cuda.is_bf16_supported()` returns True, so ComfyUI, sd-scripts
and other tools may choose bf16 on their own. On this stack that is safe:
casts, elementwise math, reductions, softmax, matmuls (plain, batched,
linear), 3x3 convolution, group and layer norm and attention all match the CPU
to bf16's own rounding (about 2e-3), with no faults or hangs. Schaka's
ROCm 10 line reported bf16 hanging the card under vLLM (Schaka/rocm-gfx803,
`vllm/NOTES.md` there); that does not reproduce here. bf16 matmuls run at fp16/fp32
speed, but 3x3 convolutions take about 1.7x as long (2.54 ms against 1.43 ms
fp16 for 320 channels at 64x64), because the Winograd solver above covers fp32
and fp16 only. Prefer fp16 for half precision on this card.

## 9. llama.cpp and Ollama

**Stack: both.** The Ollama image of the 10.2 stack builds Ollama 0.40.21,
which fetches llama.cpp b12973, with the base image's compiler and the patches
in [`patches/ollama/`](../patches/ollama/) (`check-markers.sh` stops the build
when a patch did not land). The 6.4.4 stack built Ollama 0.35.1 with llama.cpp
b11232. On both, llama.cpp's HIP backend compiles for gfx803 with no source
changes and computes correctly: `test-backend-ops` passes against the CPU
backend (16,503 of 16,503 cases on b11232, 22,431 of 22,431 on b12973 with the
patches, [b9.md](migration/results/b9.md)), and the KL divergence of model
outputs against the CPU is at the same level on both stacks (Qwen3.5-9B-Heretic
0.003818 against 0.003833, Qwen3.6 35B-A3B 0.005219,
[m2.md](migration/results/m2.md)). It was slow for gfx803-specific reasons
that share a theme: kernels tuned for GPUs with more instructions spill
registers, or run out of instruction throughput, on gfx803.

The bullets below were found and measured on b11232 (6.4.4 stack) and are
carried to b12973 under the same patch numbers unless a bullet says otherwise;
their headers give the b12973 measurements. The first five bullets are the
original findings (patches 100-105); the rest build on them. What is new on
b12973 and ROCm 10.2 follows in
[its own subsection](#on-llamacpp-b12973-and-rocm-102), and the Gemma 4 KL
divergence figures are explained in
[the last subsection](#gemma-4-kl-divergence-two-token-streams).

- **Prompt processing at 15 tok/s** (Qwen3 8B Q4_K_M). The quantized matrix
  multiply used the GCN tile table, sized for GPUs with `v_dot4`. gfx803 has
  no integer dot instructions, the emulated dot products need more registers,
  and the wide K-quant tiles spilled hundreds of VGPRs (565 for Q4_K at 64
  columns). A gfx803 table drops those tiles: 157 tok/s. Rejected on
  measurement: hand-written dp4a emulation (the compiler's version already uses
  fewer instructions), routing through the fp32 shim (1.84 TFLOPS, below the
  fixed path's 2.41), and rocBLAS's fp16 GEMM (+10%, but fp16 accumulation and
  unvalidated kernels).
- **Long-context prompts 4x slower than short ones.** The flash-attention tile
  kernel uses packed half2 arithmetic on every AMD GPU. gfx803 has fp16 but no
  packed half2 instructions, so the path gains nothing and its extra registers
  made the wide tiles spill (648 VGPRs for the 16x4 tile). On the kernel's fp32
  path they spill 43. Qwen3 8B, 8k tokens deep: 34 -> 127 tok/s.
- **Image prompts 6x slower than text** (a 1080p image, 2061 tokens, 50.4 s
  against 8.8 s for 2028 text tokens, Qwen3.5 9B). 38.7 s of it was the
  vision encoder's attention at 0.21 TFLOPS. A vision encoder gives every
  query head its own K and V, and those tiles (ncols2 == 1, also used by
  text models with an odd GQA ratio) stayed on the half2 path at 64 columns,
  where they spill for every head size (305 VGPRs at head size 72, 817 at
  112). Moving them to the fp32 path made them slower; occupancy 1 at 64
  columns only halved the time. At most 32 columns (16 for head sizes 72,
  112, 128, 256), at occupancy 1 where it helps, they run 1.9-5.7x faster:
  the image 50.4 -> 18.7 s, and Qwen2.5-Coder 7B (GQA 7) prompts 8k deep
  60 -> 123 tok/s (patch 128). A gfx803 kernel for prompt-sized attention at
  head sizes 40-80 (patch 129), the layout of the ComfyUI node's multi-wave
  attention (a 4x4 block of scores per lane from registers, fp32, softmax
  weights passed by DPP inside the multiply-adds), runs the encoder's
  attention at 3.5 TFLOPS: 254 -> 88 ms per call, the image 18.6 -> 14.2 s,
  and Qwen3.6 35B-A3B through Ollama 14.0 -> 9.6 s. Loading the mask values
  inside the softmax spilled 200-590 VGPRs; loaded ahead of Q*K^T they fit.
- **Long prompts at head size 128 spent up to 44% of their time in attention**
  (Qwen2.5-Coder 7B, 13,316 tokens: 42.6 of 97.3 s). The tile kernel runs
  prompt attention at 2.0-2.5 TFLOPS where it serves the query heads of one
  K/V head together, and at 0.9 where the GQA ratio is odd (Coder 7B: 7), so
  it cannot. Patch 129's kernel does not fit there: 128 query rows of Q in
  fp32 take 67.6 KB of shared memory alone. Patch 130 keeps Q in registers
  instead, split over the eight lanes that share a set of query rows, and Q*K^T
  takes each lane's slice through the same DPP rotation that P*V uses for the
  softmax weights, so reading Q costs no instruction; blocks of 64 or 96 query
  rows, picked per batch. Prompt attention runs at 3.4-3.8 TFLOPS: Coder 7B's
  13k-token prompt 97.4 -> 65.8 s (attention 42.6 -> 10.7 s; through Ollama
  90.3 -> 56.5 s), Qwen3 8B's 78.3
  -> 74.6 s (attention 21.1 -> 17.1 s; at 512-token batches its 32 heads leave
  part of the last wave of blocks idle). At head size 96 the tile kernel's grouped tiles are 10-20x
  slower still. llama.cpp splits a head's keys over several blocks to fill the
  last wave; for this kernel the partial results and their combination cost
  more than that tail (a 2048-query batch over 512 keys: 2.8 ms unsplit, 9.4
  ms split), so it splits only when one block per output tile would leave over
  a quarter of the GPU idle. Why the partial-result stores are that slow is
  not understood: wider stores, another layout and half the writers changed
  nothing.
- **Prompt attention at head size 256** (the full-attention layers of
  Qwen3.5, Qwen3.6 and Qwen3-Coder-Next) ran on the tile kernel at 1.5-2.1
  TFLOPS, and at 0.1-0.3 where it serves one query head per tile. Patch
  130's kernel does not fit there: split over eight lanes, two query rows
  hold 64 floats of Q and 64 of output per lane, and a 32-key K/V tile pair
  takes 66.5 KB of shared memory. Patch 131 splits each set of query rows
  over a whole 16-lane row (16 floats of Q and of output per row and lane,
  DPP rotation over 16 lanes) with 16-key tiles (33 KB): 3.0-3.5 TFLOPS,
  Qwen3.5 9B's 13,513-token prompt 65.7 -> 62.5 s (attention 6.16 -> 3.57
  s). Against an fp32 reference its error is the fp16 rounding of K and V
  (3-4.5e-8 NMSE), the tile kernel's up to 4.8e-5. Checks against the CPU
  backend with f16 K and V measure distance to a reference that itself
  accumulates the output in fp16 and rounds Q to fp16.
- **Prompt attention at head size 512** (Gemma 4's full-attention layers) ran
  on the tile kernel at 0.16 TFLOPS: its 32-column tile spills about 6 KB per
  lane at the 128 VGPRs its 512 threads leave, and still 1433 VGPRs at 256
  threads; a 16-key fp32 K/V tile pair in patch 131's layout would take 66 KB
  of shared memory. Patch 145 runs it as two fp32 SGEMMs on the shim with an
  exact softmax between them (scores for the query heads of one K/V head,
  softmax per column, V times the weights written straight into the output),
  scratch reserved in the compute buffer: 2.0-2.2 TFLOPS, a 512-token batch
  at 16k keys 1711 -> 132 ms per layer. Gemma 4 26B-A4B prompts: 220 -> 305
  tok/s at ~2,000 tokens, 74 -> 265 tok/s at 19,500. KL divergence against
  the CPU unchanged (0.304 -> 0.300 over positions 1024-2048 of plain prose,
  a stream on which this model's figures run high; see the
  [Gemma 4 subsection](#gemma-4-kl-divergence-two-token-streams)).
- **Prompt attention wrote its output at a few GB/s.** Patch 130's kernel
  split a head's keys over blocks only where the GPU would otherwise idle,
  because the split's partial results cost far more than their size (a
  2048-query batch over 512 keys: 3.06 ms unsplit, 8.55 ms split), and even
  unsplit its stores took 0.67 ms for 16.8 MB. Consecutive query rows of a
  head lie n_head x D floats apart in the output, 8 KiB at 16 heads and head
  size 128, and a stride that size maps every row to the same DRAM channel;
  blocks start with the query tile fastest, so all blocks in flight wrote
  rows of one head into that channel. Writing the same rows head-major
  (consecutive lanes 512 B apart, wrong output, timing only) took 2.42 ms.
  `136-gcn4-fattn-prompt-head-order.patch` starts the heads of one K/V head
  side by side, whose rows lie D floats apart and who read the same K and
  V: 2.47 ms unsplit, 3.96 ms split, same bits. At long contexts a block's
  compute outweighs its stores, so real prompts gain little (Qwen3.6's
  head-256 attention 10.03 -> 9.76 ms per call at 8k depth).
- **Prompt batches that are not a multiple of 64 tokens missed the fast
  SGEMM tile.** The shim's 64x128 two-wavefront tile needs whole 128-column
  tiles, and the columns of a prompt matmul are the batch's tokens, so the
  last batch of a prompt (752 tokens of a 2,800-token prompt in 2,048-token
  batches) went to an older tile. `137-gcn4-prompt-gemm-pad-tokens.patch`
  rounds such a batch up to 128 columns when that adds at most a sixteenth
  and drops the zero columns afterwards: Qwen3 8B at 752 tokens 256 -> 267
  tok/s, at 1,000 tokens 245 -> 262, Qwen3.5 9B at 752 tokens 252.5 ->
  266.7; same bits.
- **fp16-weight matmuls accumulated in fp16** (the vision encoder of an
  image model, any F16 GGUF). llama.cpp runs a matmul with fp16 weights
  through cuBLAS in fp16 compute on every AMD GPU but CDNA and RDNA4;
  rocBLAS takes that on Tensile kernels that accumulate in fp16
  (`Cijk_Alik_Bljk_HB`): 2-9e-5 NMSE against the CPU at K = 1152-4304 (about
  1% RMS), against 4e-8 accumulated in fp32, at ~3.3 TFLOPS. gfx803 has no
  packed fp16 math, so fp16 accumulation gains it nothing. Patch 132 asks for
  fp32 compute on gfx803, which the base image's SGEMM shim runs on its fp16
  tiles: Qwen3.5 9B's vision encoder projections 1.3-1.6x faster, a 1080p
  image prompt 14.19 -> 13.61 s.
- **Generation with an 8-bit KV cache slowed with context** (27.9 tok/s empty,
  20.9 at 8k). The vec kernel that generates with a quantized cache needs 229
  VGPRs on gfx803, so one wave runs per SIMD and its memory latency goes
  unhidden; time followed the number of query heads, not the bytes read. It
  could not be narrowed (spills) or extended to share K/V loads across the
  query heads of a grouped-query model (spills, slower). A new gfx803 kernel
  serves all query heads of a K/V head from one read: one lane per K row for
  the scores, one lane per output dimension for the weighted sum, 66-104 VGPRs.
  Generation 8k deep: Qwen3 8B 20.9 -> 24.4 tok/s, Qwen2.5-Coder 7B 24.8 ->
  27.2. With it, the 8-bit cache is as fast as f16 or faster from about 4k
  tokens, at half the VRAM, which on 8 GB decides whether a 16k context fits.
- **Generation at head size 512 fell off the gfx803 kernel** (Gemma 4's five
  full-attention layers, 16 query heads over 2 K/V heads). The vec kernel has
  no head-512 instance, so with a q8_0 cache one query token went to the tile
  kernel, which converts all of K and V to fp16 first and then spills about 4
  KB per lane: 635 us per layer at 512 tokens of context, 16.5 ms at 32k.
  Patch 144 runs patch 102's kernel there, always with 2 query heads per block:
  at head size 512 a lane holds 8 output dimensions per head, and only the
  2-head block stays within 128 VGPRs, where a second wave per SIMD hides the
  loads better than wider K/V sharing does (48 us at 512 tokens, 887 us at
  32k). Gemma 4 26B-A4B generation: 18.5 -> 21.4 tok/s at ~2,000 tokens of
  context, 10.6 -> 20.0 at 19,500. KL divergence against the CPU with every
  token through the kernel (-ub 1) 0.436 -> 0.416 on plain prose (see the
  [Gemma 4 subsection](#gemma-4-kl-divergence-two-token-streams)).
- **Generation below the memory bandwidth for K-quant models.** Generating a
  token reads every weight once, so it should run at the card's bandwidth, and
  for q8_0 and f16 weights it does (222-229 GB/s for a single-token matmul).
  The K-quants that make up a Q4_K_M model reached 127-165 GB/s, with few
  registers in use (34 VGPRs): without integer dot instructions their dot
  products are long ALU sequences, and the kernel is instruction-bound. One
  warp over two rows per block instead of two warps per row halves the per-row
  reduction and launch overhead: q4_K +11-27%, q3_K +31%, q6_K +9%. q5_K, q8_0,
  iq4_xs and q5_1 measured slower that way and keep the old shape. Generation:
  Qwen3 8B 27.9 -> 31.4 tok/s empty and 24.2 -> 26.5 at 8k, Qwen2.5-Coder 7B
  30.3 -> 34.6 and 27.0 -> 30.1.
- **Integer dot products assembled from unpacked bytes.** Every quantized
  dot product goes through `ggml_cuda_dp4a`, which newer GPUs run as one
  instruction. gfx803 has none, so the compiler unpacks four bytes of each
  operand and multiplies them one at a time; in the decode kernels keeping
  those bytes live pushes the 2-8 token variants (speculative or parallel
  decoding) to 120-256 VGPRs, and the q8_0 flash-attention kernels spill.
  gfx803's SDWA operand selects let `v_mul_i32_i24` multiply byte i of one
  register by byte i of another directly. `104-gfx803-sdwa-dp4a.patch` uses
  that in the decode kernels: those above 128 VGPRs go from 56 to 1, spills
  from 2 to 0, and 4-8 token decode matmuls get up to 1.6x faster. Single
  tokens are unchanged and 2 tokens lose 1-11%. In the prompt kernels (mmq)
  and in the dot products whose operand comes from a 16-entry table (IQ4_NL,
  IQ4_XS, MXFP4, NVFP4) SDWA measured slower (q8_0 prompt tiles 21%, IQ4_XS
  decode up to 2.6x), so those keep the compiler's code; why SDWA loses there
  is not known. In Ollama at a 5.2k-token
  context, Qwen3 8B and Qwen2.5-Coder 7B (Q4_K_M) generate 6-7% faster
  (24.9 -> 26.6 and 28.4 -> 30.5 tok/s) with prompt speed unchanged, and
  Qwen3.5 9B IQ4_XS is unchanged (151 tok/s prompt, 29 tok/s generation);
  output is bit-identical in all three. Where the Q4_K_M generation gain comes
  from is not measured, since their single-token matmuls are unchanged; the
  q8_0 flash-attention kernels losing their spills is the likely candidate.
  `105-gfx803-q5k-decode.patch` loads q5_K's scales with one 16-byte load
  instead of four small ones (q5_K decode matmul 233 -> 224 us, measured with
  104).
- **Prompts on emulated int8.** Even with the tile table, mmq runs q4_K at
  about 2.4 effective TOPS, a third of the card's fp32 rate, and rounds the
  activations to 8 bits. `106-gfx803-cublas-prompt.patch` sends quantized
  matmuls with 128 or more columns to cuBLAS in fp32, which the base image's
  SGEMM shim runs. Upstream picks fp16 compute with fp16 accumulation for
  quantized weights on every AMD GPU, which on gfx803 goes to rocBLAS; the
  patch uses fp32 there. Weight rows of 4096 or 14336 floats (multiples of
  8 KiB) put a whole GEMM tile in one DRAM channel, so the weights are
  dequantized straight into rows padded by 16 floats (14336 x 512 x 4096:
  2.8 -> 4.1 TFLOPS). Weights whose fp32 copy would exceed 512 MiB keep mmq:
  an output head over a 152k vocabulary (reached only when every token's
  logits are computed) needs 2.5 GB, and that run ended in a GPU memory fault
  on the stock runtime while the SGEMM alone at that shape ran clean. Results:
  llama-bench pp512 Qwen3 8B 163.5 -> 222.8, Qwen2.5-Coder 7B 166.9 -> 230.5;
  Ollama with a ~5.2k-token prompt 149 -> 215 and 107 -> 136 tok/s;
  generation unchanged. KL divergence against the CPU backend drops (Qwen2.5-
  Coder 0.00152 -> 0.00094, Qwen3 0.0103 -> 0.0086). MoE expert matmuls
  (MUL_MAT_ID) keep mmq: each expert sees too few tokens per batch.
- **DeltaNet's convolution input read 32 KiB apart.** Qwen3.5/3.6 and
  Qwen3-Next build it as concat(conv state, transpose(qkv)), and llama.cpp's
  generic concat kernel read the transposed operand with every lane one row
  (32 KiB) from the next: 27 ms per call, 0.83 s of a 2048-token batch of
  Qwen3.6 35B-A3B. `107-concat-transposed-src1.patch` moves it through 32x32
  shared-memory tiles (1.14 ms). This is not specific to gfx803. With 106 and
  107, Qwen3.6 35B-A3B (experts in system RAM) in Ollama reads a ~5.5k-token
  prompt at 236 tok/s against 189 before, and generates at 23.8 tok/s against
  22.2.
- **Decode re-quantized the same input for every product.** Each quantized
  matrix-vector product converts its fp32 input to q8_1 in its own kernel, and
  most layers start with several products of one input. A dispatch costs at
  least 4.3 us on this card however small the kernel, so the repeats add up
  over the ~1,450 dispatches of a MoE token. `111-mmvq-reuse-quantized-src1.patch`
  keeps the converted input until a node writes over it: generation +1-2%
  (Qwen3 8B 30.1 -> 30.3-30.8 tok/s), identical outputs. Not specific to
  gfx803.
- **MoE prompts waited for every layer's expert copy.** With most experts
  in system RAM, each MoE layer of a prompt batch runs on the GPU after the
  scheduler copies that layer's experts there, and the GPU sat idle for the
  whole PCIe transfer: removing the copies (timing only) took Qwen3.6
  35B-A3B from 295 to 376 tok/s at 2048-token batches and from 167 to 388
  at 512. Patch 108 (on b12973 part of
  [`154-moe-expert-prefetch.patch`](../patches/ollama/llama-cpp-sched/154-moe-expert-prefetch.patch))
  copies the next MoE layer's
  experts into a second device slot on a second stream while the current
  layer computes, for batches large enough that nearly every expert is
  used. On gfx803 that overlap needs `HSA_ENABLE_SDMA=1`: ROCm's runtime
  otherwise copies host to device with blit kernels, which serialize with
  compute (a 512 MiB copy next to a GEMM loop: no overlap at all, against
  37 ms of 41 hidden with SDMA). Dockerfile-Ollama sets it, together with
  `ROC_CPU_WAIT_FOR_SIGNAL=1`, which keeps dependency waits out of the SDMA
  queues (section 3). On ROCm 10.2 the runtime has no SDMA engine for gfx8
  without the images' ROCR patch (section 4). llama-bench
  pp2048 with all experts in RAM: 193 / 250 / 295 -> 243 / 321 / 367 tok/s at
  512 / 1024 / 2048-token batches. In Ollama with Chatterbox loaded beside
  it (3.2 GiB of the model on the card), prompts of 2k and 8k tokens went
  124 -> 144 and 122 -> 135 tok/s. Generation is unchanged. Logits are
  unchanged too (llama-perplexity with and without: PPL 12.1753, mean KLD
  0), and 767 GiB of byte-compared SDMA round trips next to running GEMMs
  found no mismatch. The scheduler is compiled into `libggml-base`, which
  `Dockerfile-Ollama` installs from its CPU build, so the patch is applied
  before that build (`patches/ollama/llama-cpp-sched/`) and the build checks
  the installed library for it. In the image, through Ollama with its own
  batch choice (from the context length and free VRAM, 512 to 2,048 tokens;
  see docs/STACK.md), a 3,100-token prompt reads 165 -> 196 tok/s and a
  11,900-token prompt 174 -> 193 tok/s, with no GPU fault. On a short prompt
  the greedy text with prefetch on follows the text with it off for 295
  characters and then diverges at a near-tie; with prefetch off the text is
  identical to the unpatched scheduler's.
- **The expert prefetch corrupted prompts of MoE models that read a view of
  a host weight.** Gemma 4 26B-A4B with its experts in system RAM scored a
  mean KL divergence of 4.5 against the CPU backend over 4,096 tokens of
  prose (same top token 35%) with the model memory-mapped, and 9.8 (9%)
  with it in pinned memory as Ollama loads it, against 0.41 with
  `GGML_SCHED_EXPERT_PREFETCH=0` and 0.43 for stock llama.cpp b12340 on the
  same card (all plain-prose figures). Two faults in the prefetch, both
  fixed by patch 143, which `154-*` carries on b12973:
  1. The prefetch tests "is this input a host weight" by the tensor's
     buffer, once when it assigns the slots and again at compute time, when
     it skips the normal copy of the inputs it handles. A view gets its
     buffer only when the graph allocator initializes views, after the slot
     assignment. Gemma 4 scales each expert's down projection by a reshaped
     view of `blk.N.ffn_down_exps.scale`; that view got no slot, so its copy
     went to the compute buffer, but at compute time its normal copy was
     skipped and the prefetch wrote it there on the copy stream, ordered only
     against the slot events while the compute buffer held other live
     tensors. The patch records the assignment's decision and uses it in
     both places.
  2. A quantized tensor's allocation ends with padding that MMQ reads when a
     row is not a whole number of its K blocks (Gemma 4's down projections
     are 704 wide, Qwen3.8-Flash's 640). The slots were zeroed only when
     allocated and then reused with other layouts, so the padding held other
     tensors' bytes, some of which decode as inf or NaN block scales. The
     patch zeroes each slot copy's padding after the copy.
  With the patch the logits are byte-identical to the run without prefetch,
  pinned or memory-mapped. The fault depended on timing (slot count, SDMA on
  or off, serialization) but not on the HIP runtime: reproductions of the
  slot schedule in plain HIP were correct, and AMD's stock `libamdhip64`
  failed the same way. Qwen3.6 35B-A3B, which has no such view and 512-wide
  expert rows, is unaffected: its next-token distributions after 20-1,200
  words of prose agree with the CPU's to a KL divergence of 0.046, as close
  as two CPU code paths (0.051), with and without the patch, and its speed
  is unchanged (generation 39.75 / 39.53 tok/s, prompts 545 / 548 tok/s with
  its hot list). To check: `llama-perplexity --kl-divergence` against a CPU
  base on a Gemma 4 GGUF with `--load-mode none` and a fit that keeps the
  experts in RAM.
- **Each GPU tensor a CPU expert split reads cost a full round trip.** In
  generation with experts in RAM, every layer hands its hidden state, router
  weights and expert ids to the CPU, and the scheduler copied each with a
  synchronous copy: about 25 us per 4 KB copy-and-wait on an RX 590, about
  130 per token.
  [`unapplied/109-sched-batched-host-copies.patch`](../patches/ollama/unapplied/109-sched-batched-host-copies.patch)
  queues those copies
  and waits once per split: Qwen3.6 35B-A3B tg128 23.8 -> 24.4 tok/s, logits
  unchanged. It is not applied: with the scheduler patched in `libggml-base`
  and `HSA_ENABLE_SDMA=1`, generation with the experts in host memory ends in
  `ring sdma0 timeout` and a GPU reset (two reproductions, with expert prefetch
  on and off), and it gives no speedup in the image (28 to 31 tokens/s with and
  without it). The reset is the SDMA engine hang in section 3; this patch's
  reproduction runs clean on kernel 6.18.57, and the image avoids that hang
  with `ROC_CPU_WAIT_FOR_SIGNAL=1`, but the patch has not been run with that
  setting. The rest of a
  generated token's time is in docs/OPTIMIZATION_TARGETS.md (LLM-8).
- **The GPU idled through every CPU expert split, and the shared expert
  waited for it.** In the same generation, each layer runs attention and
  the router on the GPU, then the routed experts on the CPU (about 0.44 ms),
  and the scheduler synchronizes the GPU stream before the CPU starts. The
  Qwen3.5/3.6 and Qwen3-Next graphs built the shared expert after the routed
  experts, so it ran after them, about 80 us per layer, although its input
  is the router's. Leaving it out of the graph (timing only) took Qwen3.6
  35B-A3B from 23.8 to 25.2 tok/s. `112-moe-shared-expert-overlap.patch`
  adds the gated shared expert to the graph right after the router weights,
  and the scheduler computes such a GPU split in two parts: an event after
  the last node the CPU split reads (with views resolved to the tensor they
  point into, and the consuming nodes right after it kept in the same part
  so the fused top-k routing kernel stays fused) lets the CPU copy its
  inputs and start while the GPU runs the shared expert. The next GPU split
  waits for an event recorded after that part rather than synchronizing the
  stream, which on HIP costs about 15 us more right after a graph launch.
  llama-bench with every expert in RAM, tg128: 24.5 -> 25.2 tok/s with
  `HSA_ENABLE_SDMA=0`, 24.6 -> 25.6 with SDMA; through Ollama 25.3 -> 26.2.
  Logits are unchanged: llama-perplexity at 1- and 16-token batches gives
  the same PPL to the last digit with the overlap on and off, mean KLD 0,
  same top token 100% (with SDMA on, the 1-token batches give the same),
  and Ollama's greedy output is identical. Unlike 109, it keeps the
  scheduler's synchronous copies and changes only what they wait for (an
  event instead of the whole stream); no SDMA fault occurred in any run.
  On b12973 the graph half stays in 112 (`LLAMA_MOE_OVERLAP=0` leaves the
  shared expert where the model builds it) and the scheduler half is
  patch 151 (`GGML_SCHED_EARLY_HOST_INPUTS=0`, see below).
- **Gemma 4's dense MLP waited for the CPU experts.** Gemma 4 runs a dense
  MLP beside the MoE in every layer, both fed from the attention output, but
  build_moe_ffn expands the router and the routed experts into the graph
  first, so the MLP (about 130 us of GPU work) ran after the CPU's experts
  on each of the 22 layers whose experts sit in RAM. Patch 146 hands it to
  112's `moe_expand_after_weights`, with the experts' input norm expanded
  before the router so that the GPU split's head still ends there: Gemma 4
  26B-A4B generation 20.6 -> 22.0 tok/s, the waits on the CPU 26.2 -> 21.9
  ms per token, the same greedy text and the same KL divergence against the CPU
  to every printed digit.
- **A hot-expert list keeps calibrated experts on the card.** With most
  experts in system RAM, llama.cpp's fit fills the VRAM left after the dense
  weights with whole layers of experts, and those serve only the reads that
  land in them: 8 of Qwen3.6 35B-A3B's 40 layers (3.6 GB) serve 20% of a
  chat generation's expert reads, while the same memory spent on the most
  often selected (layer, expert) pairs of all layers serves about half.
  [`140-moe-hot-experts.patch`](../patches/ollama/llama-cpp-sched/140-moe-hot-experts.patch)
  fills llama.cpp's MoE cache at load from a list calibrated on chat
  transcripts ([`tools/moe_hot_calibrate.py`](../tools/moe_hot_calibrate.py))
  and keeps it fixed (`LLAMA_ARG_MOE_CACHE_LIST`, `LLAMA_ARG_MOE_CACHE_CPU_SHARE=1`):
  a one-token batch maps its selected ids through two fixed tables, the
  device computes the cached experts and skips the others (id -1, patch
  141), the CPU computes the rest, and nothing is read back or uploaded per
  token. llama.cpp's own cache, which picks experts while it runs, uploads
  100 to 270 GiB per benchmark run over PCIe 3.0 and runs level with the
  fit's whole layers. Per-expert scales (Gemma 4's `ffn_down_exps.scale`)
  are kept in scale banks beside the weights; on b11232 the hot path skipped
  every layer with such scales, so a Gemma 4 list only cost VRAM until patch
  150 (section 11). On b12734 (header): generation 20.66 -> 25.13 tok/s
  (Gemma 4 26B-A4B, 4,116 MiB of listed experts) and 24.60 -> 27.08 (Qwen3.6
  35B-A3B), prompt reading unchanged; KL divergence at one-token batches
  against the CPU on the plain-text-marker stream below, Gemma 4 0.010896
  against 0.011815 with the fit's whole layers, Qwen3.6 35B 0.005204
  against 0.005053. A cached expert's input is quantized as q8_1 and a CPU
  expert's as q8_K, so the two outputs differ slightly, as for experts in
  resident layers.
- **Every dispatch costs ~4.3 us on gfx803, and a MoE token issued ~1,425.**
  The command processor needs ~2.65 us per kernel launch, plus 1.65 us for
  the vector-L1 invalidate slot (section 4), however small the kernel; a
  Qwen3.6 35B-A3B token launched ~1,425 kernels, ~1,064 of them on the
  critical path, about 4.6 ms of a 39 ms token. Four fusions remove up to 300
  of them: the DeltaNet output and alpha projections take their following
  ADD into the matrix-vector kernel through the reshape between them
  (`113-mmv-fuse-add-through-reshape.patch`), the DeltaNet recurrence reads
  its 2 MiB state from the cache row instead of a copy (`114`, upstream in
  b12973 as 7b74cb92d), the one-token
  convolution step and its state update run as one kernel (`115`), and the
  end of each MoE layer (expert sum, shared-expert and residual adds, the
  next RMS norm and its q8_1 quantize) runs as one kernel (`116`). Each is
  taken only where its guards hold (one sequence, one token, no other writer
  of the bytes it reads late) and falls back to the separate kernels
  otherwise. llama-bench with every expert in RAM, tg128: 25.60 -> 27.51
  tok/s; through Ollama 22.7 -> 24.2 tok/s with prompt speed unchanged.
  Arithmetic is unchanged: greedy output byte-identical on four models, and
  llama-perplexity at 1-token batches gives the same PPL in every digit with
  KL divergence 0. On b12973, 116's matcher does not fire on Qwen3.6 35B
  (0 calls in a kernel trace): b12973 builds the shared expert between the
  expert sum and the layer's tail, so the 35B runs patch 119's reduction
  instead; re-matching it is open ([b9.md](migration/results/b9.md)).
- **Decode kernels waited on latency, not bandwidth.** After those fusions a
  Qwen3.6 35B-A3B token runs ~730 kernels with ~10.2 ms of GPU time, and the
  small ones between the GPU splits and the CPU experts mostly wait. Every
  warp reduction in ggml (the norms, the q8_1 quantizer, the matrix-vector
  epilogues, the DeltaNet recurrence) and the MoE top-k's argmax did its
  xor-butterfly steps with `ds_bpermute`, a round trip to the LDS unit per
  step. `133-gcn4-dpp-butterfly.patch` takes them from DPP row rotations and
  quad permutations instead, which is exact because in a butterfly that
  starts at the widest offset the rotated lane already holds the xor
  partner's value (top-k 14.9 -> 12.2 us a call). The one-token DeltaNet
  recurrence kept two loads of its 2 MiB state in flight per wave and then
  waited out two reductions; with four columns per wave (`134`, not applied
  on b12973: `patches/ollama/unapplied/`) a call takes
  23.4 us instead of 34.6 (about 180 GB/s). The fp32 router's matrix-vector
  loop waited for each load before issuing the next; unrolled on gfx803
  (`135`) the router takes 17.6 us instead of 20.5. Together about 0.8 ms of
  GPU time per token, all bit-identical: llama-perplexity's logits files
  compare equal on the MoE model, Qwen3 8B and Qwen3.5 9B, and Ollama's
  greedy output is byte-identical on three models. Generation through
  Ollama: medians 28.4 -> 29.2 tok/s over six generations each (the CPU
  expert split makes single runs vary by about 2 tok/s on a desktop).
- **The DeltaNet recurrence spent a wave per state column on prompts.** In a
  2048-token prompt batch of Qwen3.6 35B-A3B, GATED_DELTA_NET took about 44
  ms per call, 30 calls and 1.71 s of about 6.6 s of GPU kernel time (26%),
  for about 225 GFLOP, under 2% of the card's fp32 rate. The kernel gives
  each 128-float state column one wave and walks the tokens in order; per
  token every lane loads k, q, v, the gate and beta from global memory and
  the wave does two wave-wide reductions around a few multiply-adds per
  lane. `117-gdn-prefill-column-kernel.patch` runs batches of more than one
  token with head size 128 on a kernel in which two neighbouring lanes hold
  a column (64 rows each in registers) and finish each dot product with one
  DPP add, a block of 128 threads covers 64 columns, and the token vectors
  are staged in LDS in chunks of 16 tokens (8 with KDA). On gfx803 its token
  loop is v_mac_f32 and v_mul_f32 only, at 159-165 VGPRs with no scratch.
  llama-bench with every expert in RAM, pp2048 at 2048-token batches: 361
  -> 455 tok/s (+26%); single-token decode keeps the old kernel, so
  generation is unchanged. The 128-long sums are added in a different
  order, so outputs are not bit-identical: test-backend-ops passes 47/47
  GATED_DELTA_NET cases against the CPU at NMSE 1e-7 with either kernel,
  and against CPU logits (llama-perplexity, 512-token batches, q8_0 KV
  cache) mean KLD is 0.0107 +- 0.0005 against 0.0104 +- 0.0005 with the old
  kernel, PPL 13.384 against 13.381 (CPU 13.355), same top token 95.3%
  against 95.8% (+- 0.45). The recurrence carries rounding forward through
  every token, and both GPU kernels sit about 0.01 KLD from the CPU.
  Through Ollama a 2,800-token prompt reads 334 -> 401 tok/s (+20%); greedy
  output is unchanged on models without DeltaNet layers, and on Qwen3.6 it
  follows the old text for 220 characters and then diverges at a near-tie
  (an em dash against a comma).

Upstream llama.cpp has no equivalent of the third fix; issue
[#27796](https://github.com/ggml-org/llama.cpp/issues/27796) reports the same
quantized-cache slowdown on RDNA4 and was closed as expected behavior.

Three more bugs are not specific to gfx803 but matter most on a small card
that also drives the display (patches in `patches/ollama/ollama/` and
`patches/ollama/llama-cpp-server/`):

- **Ollama re-encodes a tool with no arguments** as `"properties": null`, which
  llama.cpp's server rejects with HTTP 400. Coding agents that declare such
  tools, Qwen Code among them, fail on their first request.
- **llama.cpp's server misplaces a vision projector's memory reservation.**
  When fitting a model it adds the projector's worst-case memory under the
  backend registry's device index rather than the model's. Ollama loads the
  CPU backend first, so on a one-GPU machine the reservation is inverted: a
  projector on the GPU gets none (the model fills the card and image encoding
  then needs memory that is not free), and a projector on the CPU holds back
  about 1.1 GB of VRAM for nothing. With Qwen3.5 9B on the RX 590, a 1080p
  image took the card to 8074 of 8192 MiB; the compositor could no longer pin
  its framebuffers and applications lost their GPU contexts.
- **Ollama 0.40.21's fit does not count a Gemma 4 assistant drafter.** The
  fit sizes a draft model by creating a context for it alone; a Gemma 4
  assistant (the MTP drafter of Gemma 4 26B-A4B) reads its target's KV cache
  and cannot, so the fit plans as if no drafter were loaded and the drafter
  goes on the GPU on top of the plan. On the RX 590 at 64k context the
  drafter takes 425 MiB of weights and a 397-728 MiB compute buffer, and the
  server aborts at every batch size (8,169 MiB in use at the first decode).
  Ollama also skips its vision projector pad when `LLAMA_ARG_FIT_TARGET` is
  set. [`draft-fit-pad.patch`](../patches/ollama/ollama/draft-fit-pad.patch)
  adds the drafter's tensors plus 448 MiB plus 224 KiB per batch token, and
  the projector pad, to the fit target in every case.

ROCm's own free-memory figure also leaves out the display's framebuffers on
this card, so llama.cpp's 1 GiB fitting margin is mostly taken by the desktop
before a model loads. `start-ollama.sh` sets the margin from amdgpu's in-use
VRAM counter plus 768 MiB of headroom (`GFX803_OLLAMA_HEADROOM_MIB`). The fit
does not count the HIP runtime's own memory and the kernels' scratch: at 512
MiB of headroom the card reached 8,167-8,175 of 8,192 MiB during long prompts
on b12734 (header of patch 140).

Model choice matters as much as kernels on 8 GB. A hybrid model such as
Qwen3.5 9B (one full-attention layer in four) runs a 64k context fully on the
GPU beside a desktop; and some uploads keep the output tensor in bf16, which
for a 248k-token vocabulary is 2 GB of a 6.4 GB model, read for every token.
Converting only that tensor to q8_0
([`ollama-tools/requant-output-head.py`](../ollama-tools/requant-output-head.py))
freed 0.95 GB and made generation 11% faster, with the same top token as the
original 98% of the time (KL divergence 0.0014).

A mixture-of-experts model goes further on the same card. Qwen3.6 35B-A3B
(Q4_K_M, 22 GB) activates about 3B parameters per token: llama.cpp keeps its
attention, shared weights and a q8_0 KV cache for the full 262k context on
the GPU and most routed experts in system RAM. Before patches 106-108, on a
5.5k-token prompt it read 189 tok/s and generated 22 tok/s with DDR4-2800 (158
and 19 at 2133); the bullets above give the later figures.
What decided those numbers:

- **The bundled MTP draft head costs speed.** Checking a draft runs the
  experts of every drafted token, and those are read from system RAM, so
  generation fell from 19.3 to 18.4 tok/s with it on; its f16 draft cache
  (512 MiB at this context) also took VRAM from the experts.
- **Batch size trades prompt speed for expert VRAM.** Prompt processing
  copies the RAM-resident experts to the card once per batch, so 1024-token
  batches read prompts 31% faster than 512 at a 1% decode cost; at 2048 the
  compute buffer pushes experts off the card and decode drops to 12 tok/s.
- **Load MoE models without mmap.** With `use_mmap false` the experts sit in
  pinned host memory and each batch's expert copies go straight to the copy
  engine. From a memory-mapped model file every copy first asks the kernel to
  pin the file's pages for the GPU; KFD registers user memory as writable, the
  read-only mapping refuses, the kernel logs `amdgpu: init_user_pages: Failed
  to get user pages: -1`, and the copy falls back to a staged path, one failed
  pin per 1 MiB chunk. With patch 108's prefetch (154 on b12973) that is about 6000 failed pins
  a second during a long prompt. Qwen3.6 35B-A3B on 13,227-token prompts:
  192 tok/s mapped, 229 tok/s with `use_mmap false`, generation 1.5-2% faster,
  the same output, no kernel messages. The cost is RAM that cannot be swapped
  or reclaimed: 16 GB of pinned experts for this model.
- **Threads: one per core.** 16 threads on the 8-core CPU dropped decode to
  2.7 tok/s.

Averaged over a whole token, generation moves about 15 GB/s from RAM, but the
CPU expert phase is not compute-bound: its 609.5 MB of expert weights per token
(Q4_K gate, up and down, Q6_K down in half the layers) are read in about 16.7 ms,
36.5 GB/s, about 90% of the practical DDR4-2800 read rate. The rest of the token
is GPU work and the roughly 80 GPU/CPU handoffs, the part the decode fusions
(patches 113-116 and 122; 120 and 121 on b11232 only) shorten. Against the CPU backend the model's logits
differ by a KL divergence of 0.014 (same top token 93.9%), in line with dense models
that are known to be right on this stack (Qwen3 8B 0.010, Qwen3.5 9B 0.007).
It is the first local model here that completes Qwen Code's tool-calling
tasks.

On gfx803 the quantized-integer matmul kernel (mmq) is the slow path for MoE
prompts. Without an int8 dot instruction each multiply-add of mmq's int8 dot
products costs about three instructions, so the expert matmuls of a
2048-token Qwen3.6 35B-A3B batch ran at 1.6-2.1 TFLOPS and took 62% of the
batch's GPU time. Dequantizing the Q4_K/Q6_K weights into shared memory and
multiplying in fp32 (v_mac_f32, one per lane per clock) is faster and also more
accurate, because the activations are no longer rounded to 8 bits: patch 118
does that for prompt batches as one grouped GEMM per call, 1.56-2.65x per call,
pp2048 450 -> 547 tok/s, mean KL divergence against CPU logits 0.0097 against
mmq's 0.0107. Patch 148 adds Q5_0 and Q8_0, the types of Gemma 4 26B-A4B's
down experts, which had stayed on mmq at 0.6-1.0 TFLOPS: Gemma 4 prompts
+20-28% (299-307 -> 368-383 tok/s at ~2,000 tokens). Chips with a native
dot instruction keep mmq.

Each patch header in `patches/ollama/` has the full measurements and
a reproduction.

### On llama.cpp b12973 and ROCm 10.2

**Stack: 10.2.** Moving to b12973 and the 10.2 base brought the bugs of
section 4 to the surface (the missing SDMA engine, the paged-memory
evictions, LLVM 24's Q4_K spills of 0010) and changed llama.cpp's own MoE
code underneath the b11232 patches. Patch 138 (the masked-row division in
`flash_attn_combine_results`), 114 and 149 are upstream in b12973; 142 is
folded into 116, 108, 126 and 143 into 154; 109, 120, 121, 123, 124, 125 and
134 are not applied (`patches/ollama/unapplied/`, with the reason in its
README). The results files of each step are
[b1.md](migration/results/b1.md) to [b9.md](migration/results/b9.md),
[ov.md](migration/results/ov.md), [p2.md](migration/results/p2.md),
[p3.md](migration/results/p3.md) and [m2.md](migration/results/m2.md).

- **MoE generation: the CPU experts started only after the whole GPU
  split.** **all GPUs.** With experts in system RAM a token alternates per
  layer between a GPU split and a CPU split that reads two of the GPU
  split's results, the expert input and the selected ids. llama.cpp copies a
  next split's inputs to the host before the current split runs, but skips
  those the current split itself writes; they were copied only after the
  whole GPU split. Once patch 140's slot map lives on the device, the norm,
  ids, cached experts and shared expert or dense MLP form one split, and the
  card sat between its last kernel of a layer and the first that reads the
  CPU's result for 406 us per layer on Gemma 4 26B-A4B (31 waits, 12.6 ms of
  a ~40 ms token; 190 us on b11232). [`151-sched-early-host-inputs.patch`](../patches/ollama/llama-cpp-sched/151-sched-early-host-inputs.patch)
  computes such a split as a head that ends after the last node the next
  split reads and a tail, and issues the device-to-host copies between them.
  On the 6.4.4 base: generation 24.9 -> 31.8 tok/s on Gemma 4 and 29.5 ->
  36.6 on Qwen3.6 35B-A3B, 4.8-5.9 tok/s more after 2k and 8k prompts, prompt
  reads unchanged, greedy texts identical, KL divergence on and off 0
  ([b7.md](migration/results/b7.md)). `GGML_SCHED_EARLY_HOST_INPUTS=0` turns
  it off.
- **MoE prompts: every layer's experts crossed PCIe with the GPU idle.**
  **all GPUs; needs SDMA on gfx803.** b12734 and b12973 copy a prompt
  batch's experts in the copy callback, on the compute stream, after reading
  the router's ids back: about 10 GiB per 1024-token batch of Gemma 4 and
  13.4 GiB per 2048-token batch of Qwen3.6 35B, all exposed.
  [`154-moe-expert-prefetch.patch`](../patches/ollama/llama-cpp-sched/154-moe-expert-prefetch.patch)
  carries b11232's patches 108, 126 and 143 over: whole expert tensors of
  batches that use almost every expert (tokens x experts per token >= 4 x
  experts) go into device slots outside the graph allocator, copied by a
  second backend instance on its own stream while the previous split
  computes. Three slots by default (`GGML_SCHED_PREFETCH_SLOTS`): with
  `ROC_CPU_WAIT_FOR_SIGNAL=1` HIP waits for events on the host, and with two
  slots the device queue never holds more than one split. 2k / 8k prompt
  reads, tok/s ([b8p.md](migration/results/b8p.md); 10.2 with the SDMA
  and paged-memory patches: [hostmem.md](migration/results/hostmem.md), first
  round):

  | | prefetch off | 3 slots | 6.4.4 baseline (2k) |
  | --- | --- | --- | --- |
  | Gemma 4, 6.4.4 base | 378.5 / 362.3 | 454.6 / 427.1 | 450.6 |
  | Gemma 4, 10.2 without the SDMA patch | 359.2 / 347.4 | 363.8 / 346.0 | |
  | Gemma 4, 10.2 with it | 375.5 / 362.5 | 454.3 / 428.2 | |
  | Qwen3.6 35B, 6.4.4 base | 475.0 / 462.6 | 585.5 / 571.8 | 596.9 |
  | Qwen3.6 35B, 10.2 without the SDMA patch | 451.4 / 438.8 | 492.8 / 484.0 | |
  | Qwen3.6 35B, 10.2 with it | 472.8 / 463.1 | 591.6 / 572.8 | |

  The slots take VRAM from the MoE cache (Gemma 4's cache 3,373 -> 2,556 MiB
  at 3 slots) and cost generation about 1-2%. KL divergence and texts are
  identical with the prefetch on, off and at two slots.
- **Chat-length MoE prompts copied the selected experts with nothing
  computing.** **all GPUs.** Below 154's threshold (128 tokens of Qwen3.6
  35B, 64 of Gemma 4) llama.cpp copies only the selected experts, on the
  compute stream: in a 41-token Qwen3.6 35B prompt (816 ms) the uploads take
  366 ms and all kernels 255 ms, none overlapping.
  [`155-moe-filtered-expert-slots.patch`](../patches/ollama/llama-cpp-sched/155-moe-filtered-expert-slots.patch)
  uploads them into 154's slots on the copy stream one expert tensor ahead of
  the computation (the up experts cross PCIe while the gate MUL_MAT_ID runs),
  uploads before the device-to-device copies from the MoE cache so the copy
  engine changes once per tensor, and moves the whole-tensor threshold to 8 x
  experts. Prompts of 36-263 tokens take 5-20% less time, long reads and
  generation are unchanged, KL divergence and texts are bit-identical
  ([ov.md](migration/results/ov.md)). `GGML_SCHED_FILTERED_SLOTS=0` turns it
  off.
- **The expert list served only one-token batches.** Patch 140's fixed
  tables served one-token batches; every other batch of up to 32 tokens ran
  all its experts on the CPU, although 2-3 GB of them sat in VRAM. A
  drafter's verify pass with one draft token is a 2-token batch, so Gemma 4's
  assistant drafter made generation slower at 76-93% acceptance (25.3 against
  31.9 tok/s through Ollama).
  [`159-moe-fixed-tables-small-batches.patch`](../patches/ollama/llama-cpp-sched/159-moe-fixed-tables-small-batches.patch)
  serves 1 to 4 tokens through the tables (4 because the -1 skip of patch 141
  exists in `mul_mat_vec_q` and `mul_mat_vec_q_moe`, which GCN uses up to 4
  tokens): drafter on 20.86 -> 32.38 tok/s short, 19.03 -> 29.69 after 2k;
  through Ollama 25.3 / 20.4 / 18.6 -> 32.49 / 29.93 / 24.82 (short / after
  2k / after 8k). The drafter still loses after long prompts beside a
  desktop, so `Modelfile`s ship it off ([m2.md](migration/results/m2.md)).
- **MUL_MAT_ID read the weights at expert -1.** **all GPUs.** ggml
  documents that an id of -1 skips the slot and zeroes the row, and the CPU
  backend does that, but the HIP kernels take -1 as an index and read memory
  before the expert tensor: patch 140's split sends the GPU -1 for every
  expert it does not hold.
  [`141-mmvq-skip-unselected-expert.patch`](../patches/ollama/llama-cpp/141-mmvq-skip-unselected-expert.patch)
  writes zero rows for -1 in `mul_mat_vec_q` and `mul_mat_vec_q_moe` and
  reads no weights. The skipped-id test set (MUL_MAT_ID with -1 ids, also
  with per-expert scales): 1,248 of 1,248 on b12973; without the patch, NaN
  rows and a GPU memory fault (read from TC) ([b3.md](migration/results/b3.md),
  [b9.md](migration/results/b9.md)).
- **A fully masked attention row came out NaN in the gfx803 kernels.**
  b12973's own kernels divide through `fattn_normalize`, which writes 0 for
  an empty row (the fix of b11232's patch 138, upstream). The gfx803
  attention kernels of patches 102, 129-131, 136, 145 and 153 have their own
  final division and carry the same guard. `test-backend-ops` with every
  seventh query row fully masked (gfx803 cases included): 6,517 of 6,517
  ([b5.md](migration/results/b5.md), [b9.md](migration/results/b9.md)).
- **Multi-token decode without an int8 dot.** An MTP or drafter verify pass
  of one draft token is a 2-token batch, and gfx803 builds every byte
  product of a K-quant dot from `v_mul_i32_i24` and an add: from two columns
  on the mat-vec is instruction-bound (MUL_MAT q4_K 4096 x 14336: 176 us for
  one column, 248 for two, 429 for four), and a Qwen3.5 9B verify pass cost
  1.50x a plain token, so MTP gained 2%. Three patches:
  [`156-gcn4-mmvq-paired-dot.patch`](../patches/ollama/llama-cpp/156-gcn4-mmvq-paired-dot.patch)
  packs two weights into 16-bit fields so one `v_mad_i32_i24` makes two byte
  products (bit-identical; `GGML_CUDA_GCN4_MMVQ_PAIRS=0` turns it off);
  [`157-gfx803-fattn-decode-two-tokens.patch`](../patches/ollama/llama-cpp/157-gfx803-fattn-decode-two-tokens.patch)
  lets patch 102's decode attention read each K/V row once for both tokens
  (`GGML_CUDA_GCN4_FA_DECODE_2TOK=0`);
  [`158-mtp-draft-vocab-prefix.patch`](../patches/ollama/llama-cpp-sched/158-mtp-draft-vocab-prefix.patch)
  has the MTP draft head read only the first 98,304 rows of the output
  matrix (a draft only proposes, and 99.5-99.9% of chat and prose tokens
  have smaller ids; `LLAMA_MTP_DRAFT_VOCAB=0`). Qwen3.5 9B with MTP 34.1 ->
  45.9 tok/s, plain decoding 33.3 -> 34.7, Qwen4 MTP 24.5 -> 26.0, Gemma 4
  with its drafter 26.3 -> 27.5 ([p3.md](migration/results/p3.md)).
- **Qwen4-35B-A3B generation.** Qwen4 needs b12969 or newer (it is why the
  stack moved to b12973). A kernel trace of its one-token decodes on the RX
  590 put 7.4 ms of a 52.5 ms token in 161 BF16 hyper-connection mat-vecs
  per token at about 90 GB/s, 16.3 ms in the card waiting for the CPU
  experts while the shared expert waited behind them, and 11.7 ms in launch
  gaps between ~2,050 small dispatches.
  [`160-gcn4-bf16-mmvf.patch`](../patches/ollama/llama-cpp/160-gcn4-bf16-mmvf.patch)
  gives gfx803 a BF16 mat-vec that sizes a row's lanes by its length
  (`GGML_CUDA_GCN4_BF16_MMVF=0`);
  [`161-moe-shared-expert-host-overlap.patch`](../patches/ollama/llama-cpp-sched/161-moe-shared-expert-host-overlap.patch)
  runs the shared expert while the CPU computes the routed experts, also in
  layers without a cache lookup (all GPUs; `LLAMA_MOE_OVERLAP=0`);
  [`162-gcn4-qwen4-hc-fusion.patch`](../patches/ollama/llama-cpp/162-gcn4-qwen4-hc-fusion.patch)
  runs each hyper-connection mix and combine as three kernels instead of
  eight, same bits (`GGML_CUDA_GCN4_HC_FUSION=0`). Together: 20.56 -> 24.38
  tok/s under `-fit` (+18.6%), 22.09 -> 27.10 at `start-qwen4.sh`'s
  settings ([p2.md](migration/results/p2.md)). On the b12973 image Qwen4
  through HIP beats the Vulkan backend of the same llama.cpp in the same
  session: generation 20.6 against 20.2 tok/s, with MTP 24.5 against 23.4,
  a 2.6k prompt 280 against 171 tok/s, KL divergence against the CPU 0.0125
  against 0.0132 ([b9.md](migration/results/b9.md)).
- **Patch 100's table on LLVM 24.** With the Q4_K spills fixed in the
  compiler (0010, section 4), the gfx803 MMQ tile table of patch 100 drops
  the Q5_K and Q6_K tiles wider than 32 columns again: on the 10.2 base the
  narrow table takes 0.59-0.99x the time at 48-127 columns and is equal
  elsewhere, KL divergence unchanged ([p100.md](migration/results/p100.md)).

### Gemma 4 KL divergence: two token streams

**Stack: both. Checked: no backend defect.**

The KL divergence of Gemma 4 26B-A4B's next-token distributions against the
CPU backend reads about 0.011 in some places of this repository and
0.030-0.035 in others. Both are right; they measure different token streams,
and only figures from the same stream compare.

- **Turn markers as plain text.** The reference texts are chat transcripts
  in Gemma 4's template. The b11232 `llama-perplexity` used on the 6.4.4
  stack tokenized the turn markers as text: `<|turn>user` became six
  ordinary tokens (2, 236820, 236909, 887, 236813, 2364). On that stream
  (CPU perplexity 1.6432) the 6.4.4 stack read 0.012253 at the default
  batch, 0.013736 with one token per batch and 0.010364 with its hot-expert
  list; b12734 read 0.011192 at the default batch and 0.011815 with one
  token per batch, and the expert-list figures above (0.010896 with the
  list) are on this stream too.
- **Turn markers as control tokens.** The newer `llama-perplexity` parses
  them as the model's control tokens (2, 105, 2364), as the model sees them
  in real use. On that stream both stacks read 0.030-0.035 (6.4.4: 0.035;
  b12734: 0.034021 at the default batch, 0.030069 with one token per batch;
  b12973: 0.029214 with one token per batch), with single tokens at 15-25
  nats; CPU perplexity 2.1593, the card's 2.2461.

The control-token figure is higher because the model is ill-conditioned at
its turn markers, not because the GPU is wrong. On that stream the 119
positions within three tokens of a marker average 0.794 and carry 47% of the
total, while the other 6,019 positions average 0.0178. The CPU backend
disagrees with itself as much: the CPU at one token per batch against the CPU
at its default batch reads 0.0373, with a single token at 14.07. Followed
layer by layer, the GPU's error against a float64 computation is about half
the CPU's at layer 0, and the MoE of layer 14 amplifies whatever input
difference it gets about tenfold at those positions
([b1.md](migration/results/b1.md), [b2.md](migration/results/b2.md),
[BASELINE.md](migration/BASELINE.md)). Plain prose (no chat template) gives
figures higher again, 0.30-0.46 against the CPU; those are
quoted above only to compare a patch with its own absence on the same text.

To check a change on Gemma 4, compare it against the figure of the same
stream at the same batch size: the plain-text-marker stream with the old
reference, or the control-token stream with the new one.

## 10. Open questions

Each item names the stack it was seen on.

- **both.** Why llama.cpp's SDWA dot product (patch 104) is slower than the compiler's
  code in the prompt kernels, for table-lookup operands and for 2-token decode.
- **both.** Whether the decode kernels (mmvq) beat the prompt kernels (mmq) for 9-16
  tokens on gfx803; llama.cpp switches at 8.
- **both.** fp16 LoRA training in ComfyUI (only short runs so far).
- **6.4.4.** An intermittent GPU memory fault in SD 1.5 LoRA training on AMD's
  stock HSA runtime. Two of sixteen runs of 120-300 steps (same image and data) died, at
  steps 32 and 74, with `Memory access fault ... Page not present` and amdgpu
  `VM fault ... read from 'TC'` lines, without a GPU reset; the loss was healthy up
  to that point and nothing was NaN. To reproduce, run 300-step
  `gfx803-train` jobs on the SD 1.5 dataset in the setup the faults occurred
  in: `--precision fp32` with PyTorch's attention (`GFX803_ATTN_TRAIN=0`),
  about 3.5 s/step at a 7.2-7.6 GB peak. Check `journalctl -k` for `VM fault`
  afterwards; expect to need several runs.
  Ruled out or not supported: the card's power mode (one fault in manual mode, one
  in auto mode, with the PCIe link at 2.5 GT/s during training, which is the
  driver's choice under low bus traffic); VRAM pressure (three 300-step runs under
  a 6800 MiB PyTorch cap, which forces the allocator to free cached segments and
  retry one to three times per run, all completed with no fault). Runs with
  `AMD_SERIALIZE_KERNEL=3 HIP_LAUNCH_BLOCKING=1`, with full `AMD_LOG_LEVEL=3`
  logging (both about 6.3 s/step) and with kernel-name-only logging
  (`AMD_LOG_LEVEL=3 AMD_LOG_MASK=0x80`, 3.9 s/step) also all completed, but they
  change timing, so they do not show where the fault comes from.
  What the faults look like: the faulting reads come from several compute units at
  once, at addresses whose low 36 bits look like one device pointer (in one fault,
  consecutive pages) while bits 36-39 differ from lane to lane; in the
  first fault two of the addresses were exactly 8 GiB minus one page apart.
  That points at a kernel that builds a pointer from a wrongly read or stale
  upper half, or at a mapping that is briefly absent, and not at a plain
  out-of-bounds index. The kernel is not identified. Sections 4 and 11 describe
  the known sources of faults of this kind on this card; the stale vector L1 of
  section 4 would produce a stale upper half. With that fix, 25 300-step runs
  in the setup the faults occurred in completed without a fault (six
  earlier, and nineteen with no desktop on kernel 6.18.57: sixteen with
  compute-wave save and restore on and three with it off). At the old rate of 2
  in 16, 25 clean runs in a row happen about 4% of the time, so the fault is
  either gone or several times rarer. The faulting runs were on an older
  kernel (6.18.55), so the clean runs do not single out the fix as the cure. The
  default setup has changed since: `gfx803-train` now runs the fused attention
  kernels, and in it fourteen 300-step and two 1200-step runs (fp32 and fp16)
  completed without a fault. Those runs do not execute PyTorch's attention
  kernels, so they show that the default setup has not reproduced the fault,
  not that the fix cured it.
- **both.** Why images are slow to read: a 1080p image (about 2000 tokens) takes 56 s
  with Qwen3.5 9B, against about 15 s for 2000 text tokens (measured on
  b11232).
- **10.2.** The queue evictions left after the paged-memory patch (section 4):
  a few requests in a hundred still lose about a second when host compaction
  moves pages of the model's pinned host buffer. The 6.4.4 stack stalls the
  same way. Whether turning off proactive compaction
  (`vm.compaction_proactiveness=0`) removes them is not measured.
- **10.2.** Why the shim's fp32 GEMM at m=64, n=1280, k=23040 was bimodally
  slow under LLVM 24 before the interior-tile change (section 1).
- **10.2.** Whether LLVM patch 0009 costs speed in PyTorch's bf16 AbsMax and
  AbsMin reductions: they grow from 48 to 52 VGPRs, which crosses gfx8's
  occupancy step from 5 to 4 waves per SIMD (static count,
  [r3.md](migration/results/r3.md)); not timed on the card.
- **10.2.** 21 of the 74 Tensile solutions with WorkGroupMapping above 1 (13
  fp32, all 8 fp64) have empty size tables, so rocBLAS never selects them and
  the WGM fix of section 1 is not exercised on them.
- **10.2.** Gemma 4's assistant drafter beside a desktop: it wins short
  answers but halves the expert list cache the fit leaves, and after long
  prompts it loses (64k context: -7.6% after 2k, -4.7% after 8k), so the
  Modelfiles ship it off ([m2.md](migration/results/m2.md)). Headless it wins
  at every length (64k +7.8% short).
- **10.2.** Patch 116's fusion does not match the b12973 graph of Qwen3.6
  35B-A3B (section 9), and the short-context decode attention at head size 256
  is 23% slower under LLVM 24 (section 4).

## 11. Fixed on the ROCm 6.4.4 stack only

**Stack: 6.4.4.** The fixes below live on the
[`rocm-6.4.4` branch](https://github.com/spy1134/rocm-gfx803/tree/rocm-6.4.4).
The code each one fixed is gone on 10.2, no longer reaches gfx803 there, or
is not part of the 10.2 images, so it has no counterpart in this tree. They
stay here because the 6.4.4 images still carry them, and because the same
bug can come back where the old code is used again.

### MIOpen's binary Winograd kernels: memory corruption and GPU hangs

**Symptoms.** Two, from one cause:

- *Corruption.* Some cached SD 1.5 latents were garbage (standard deviation
  from 80 up to 6.6 million, against a healthy 4.5), and training on them gave
  a loss of 0.6-1.2. Encoding the same images again corrupted a different
  subset; on the CPU, none.
- *Hangs.* Under sustained training load the GPU stalled: 100% busy while power
  fell from about 170 W to 95 W, one dispatch in flight that never completed,
  then a driver timeout and reset that often failed to recover the display.
  The host crashes of [section 3](#3-host-crashes-gpu-resets-and-host-caveats)
  are most likely the same failure.

**Cause.** MIOpen 3.4's two binary Winograd solvers, `ConvBinWinogradRxS` and
`ConvBinWinograd3x3U`, are its first choice for nearly every fp32 3x3
convolution on gfx803. Both run hand-written GCN assembly with a persistent
launch (one 512-thread workgroup per CU, all 64 KiB of LDS each, raised wave
priority).

- Every decoded hang ([`tools/gpu-hang-capture/`](../tools/gpu-hang-capture/))
  had `ConvBinWinogradRxS` as the stuck dispatch, with identical code bytes
  across captures, while the shader clock jumped to its top state and power
  fell: the waves were waiting, not executing.
- In the corruption, memory last written by the Winograd kernel *reverts to
  that kernel's data* after later kernels overwrite it. In the VAE encoder, when
  PyTorch's caching allocator reused the encoder output's block for the log-
  variance, every wrong element equaled the old encoder value at the same
  address (333 of 333, 335 of 335, 328 of 328 in three runs); keeping the
  encoder output alive made everything correct. The errors come in runs of 4
  floats, one 16-byte store.
- `MIOPEN_DEBUG_CONV_WINOGRAD=0` removes both: 0 of 10 corrupt encodes, and a
  45-minute full-load stress run that had crashed 5 times out of 5 ran clean.
  Disabling only `ConvBinWinogradRxS` is not enough (7 of 10 still corrupt),
  because MIOpen falls back to `ConvBinWinograd3x3U` from the same family.

What it is not: not a copy race (still wrong after a full synchronize, and wrong
when read by a GPU kernel), not the shim, not the patched runtime, not kernel
ordering (same with `AMD_SERIALIZE_KERNEL=3`). Bounding the kernel's output
buffer descriptor to the real size, and marking its stores `glc`, changed
nothing; every MIOpen gfx8 assembly kernel uses the same descriptor format, so
the persistent launch is what sets these two apart. The kernel-level root cause
is unknown (candidates: the persistent launch, or wrong cache or release fields
in their converted code-object metadata on gfx8).

**Fix.** [`winograd-bin-gfx803-disable.patch`](https://github.com/spy1134/rocm-gfx803/blob/rocm-6.4.4/patches/miopen/winograd-bin-gfx803-disable.patch)
makes both solvers not applicable on gfx803, so MIOpen uses its GEMM solvers
(which run on the shim), and the HIP Winograd F(2x3) solver of
[section 2](#2-miopen) takes the 3x3 convolutions back. MIOpen 3.6.2 on 10.2
offers the binary solvers to gfx9 and newer only.
[`winograd-fused-conv-miscompute.patch`](https://github.com/spy1134/rocm-gfx803/blob/rocm-6.4.4/patches/miopen/winograd-fused-conv-miscompute.patch)
narrows `ConvBinWinogradRxSFused`, the fused variant behind the
convolution-activation fusion, to true 3x3 filters: it was selected for a 1x1
pointwise convolution of an audio encoder and returned output with a cosine
similarity of 0.79-0.86 to the CPU's. That solver is gone in MIOpen 3.6.2.

**Check.** Encode a few images with the SD 1.5 VAE on GPU and CPU and compare
`latent_dist.std`, not only the mean: the corruption showed only in the std.

### PyTorch 2.8: one patch per kernel that assumed 32-lane warps

The 10.2 stack fixes the whole class with one patch (section 5); PyTorch 2.8
on the 6.4.4 stack had one patch per kernel, each reproduced on the card
before the fix and clean after it. A global `C10_WARP_SIZE` of 64 was not an
option on 2.8: group_norm's weight and bias gradients then came out about 100%
wrong for a spatial size of 1 and more than 128 rows
(`GammaBeta1dBackwardCUDAKernel2` reduced a fixed 32x16 block with
full-wavefront shuffles; 2.15 reduces it with `ReduceSum32`).

- [`gfx803-layer-norm-warp-size.patch`](https://github.com/spy1134/rocm-gfx803/blob/rocm-6.4.4/patches/pytorch/gfx803-layer-norm-warp-size.patch):
  the vectorized forward kernel ran 64-wide rows of threads in which only lanes
  0-31 reached the cross-warp reduction, so the mean and variance left out half
  of each row; the backward kernel allocated shared memory for 4 warps where
  its block reduction writes 8. After it, layer_norm matches the CPU in 80 of
  80 runs (forward error 2.5e-6, backward 2.7e-7).
- [`gfx803-topk-scan-warp-size.patch`](https://github.com/spy1134/rocm-gfx803/blob/rocm-6.4.4/patches/pytorch/gfx803-topk-scan-warp-size.patch):
  `torch.topk` hung and reset the GPU. gatherTopK's binary prefix scan votes
  with a 64-bit ballot but numbers warps by `C10_WARP_SIZE`, so lanes 32-63
  formed a warp whose count nobody wrote, and the kernel's
  `CUDA_KERNEL_ASSERT(writeIndex < outputSliceSize)` trapped (a reset with
  compute-wave save and restore off, see
  [the trap section](#a-device-side-trap-resets-the-gpu-when-compute-wave-save-and-restore-is-off)).
  After it, 798 of 798 cases match the CPU, and Hugging Face's top-k, top-p
  and min-p filters keep the same tokens in 150 of 150 trials.
- [`gfx803-index-put-warp-size.patch`](https://github.com/spy1134/rocm-gfx803/blob/rocm-6.4.4/patches/pytorch/gfx803-index-put-warp-size.patch):
  `index_put_(..., accumulate=True)` lost half of each block's sorted
  indices: off by up to 4.9 with 1000 indices into 1000 slots and by 175 with
  3 million, against a CPU error below 3e-4.
- [`gfx803-embedding-backward-row-width.patch`](https://github.com/spy1134/rocm-gfx803/blob/rocm-6.4.4/patches/pytorch/gfx803-embedding-backward-row-width.patch):
  the backward of `F.embedding` with at most 3072 indices returned weight
  gradients off by 2.7 to 26 in fp32, and some shapes ended the process with
  a GPU memory access fault: rows laid out 32 apart in a launch 64 wide.
- [`gfx803-sparse-coalesce-block-width.patch`](https://github.com/spy1134/rocm-gfx803/blob/rocm-6.4.4/patches/pytorch/gfx803-sparse-coalesce-block-width.patch):
  sparse `coalesce()` never wrote features 160 and up of every 256-wide tile
  (23 failing cases before, none after).
- [`gfx803-logical-warp-smem.patch`](https://github.com/spy1134/rocm-gfx803/blob/rocm-6.4.4/patches/pytorch/gfx803-logical-warp-smem.patch):
  softmax and log_softmax backward read uninitialised shared memory at some
  large dimensions (`log_softmax` fp16 at 9672: backward error 0.11; 13
  failing cases before, none after).
- [`gfx803-rocprim-private-namespace.patch`](https://github.com/spy1134/rocm-gfx803/blob/rocm-6.4.4/patches/pytorch/gfx803-rocprim-private-namespace.patch):
  `nonzero`, boolean-mask indexing, `unique`, `randperm`, integer
  `cumsum`, `searchsorted` and long sorts failed with `invalid device
  function`. ROCm 6.4.4's rocSPARSE, which has no gfx803 code, exported 31
  rocPRIM kernel handles that libtorch_hip exports too; HIP kept rocSPARSE's
  registration, so the launch found no kernel. The patch compiles torch's HIP
  code with `-Drocprim=at_hip_rocprim`; a check of these ops went from 67 to
  118 of 118. On 10.2 no library exports rocPRIM kernel symbols.

### The small-GEMM dispatch patch

[`small-gemm-assembly-miscompute.patch`](https://github.com/spy1134/rocm-gfx803/blob/rocm-6.4.4/patches/rocblas/small-gemm-assembly-miscompute.patch)
makes Tensile prefer a HIP source kernel for strided-batched fp32 GEMMs whose
every dimension is small (the assembly kernels were right from about 48x48x48
up). It was written while gfx803's
assembly kernels returned wrong results at those sizes, before the cause was
known: the stale vector L1 of section 4, which the runtime's cache invalidate
fixes. It took ONNX Runtime's test failures from 96 to 12, and stays on 6.4.4
because the source kernels are faster there at those sizes. On 10.2 every
solution is right at those sizes without it (section 1). Investigation:
[`docs/history/KERNEL_BUGS-6.4.4.md`](history/KERNEL_BUGS-6.4.4.md).

### The WorkGroupMapping rewrite

[`wgm-miscompute.sh`](https://github.com/spy1134/rocm-gfx803/blob/rocm-6.4.4/patches/rocblas/wgm-miscompute.sh) rewrites every
WorkGroupMapping above 1 in rocBLAS's gfx803 logic files to 1 before Tensile
builds them. It avoids the register clash of section 1 instead of fixing it,
and costs speed in the source-kernel solutions that the same edit reaches; the
10.2 stack fixes the kernel writer instead
([`tensile-gfx803-wgm-vgpr-clobber-10.2.patch`](../patches/rocblas/tensile-gfx803-wgm-vgpr-clobber-10.2.patch)).

### MIGraphX and ONNX Runtime

The 10.2 images build neither. The 6.4.4 images carry:

- [`dpp-int32-sum-gfx8.patch`](https://github.com/spy1134/rocm-gfx803/blob/rocm-6.4.4/patches/migraphx/dpp-int32-sum-gfx8.patch):
  MIGraphX's DPP reduction for int32 emitted `v_add_u32 ... row_shr`, which
  does not assemble for gfx8, so every int32 `reduce_sum` failed to compile.
- [`rocblas-compute-fp32-gfx803.patch`](https://github.com/spy1134/rocm-gfx803/blob/rocm-6.4.4/patches/migraphx/rocblas-compute-fp32-gfx803.patch):
  MIGraphX asked rocBLAS for fp16 compute on gfx803, so fp16 `dot`
  accumulated in fp16 and was off by 0.7% to 1% instead of 0.02%.
- [`parse-resize-fixes.patch`](https://github.com/spy1134/rocm-gfx803/blob/rocm-6.4.4/patches/migraphx/parse-resize-fixes.patch):
  two Resize parser fixes from upstream `develop` that the release branch
  lacked (`keep_aspect_ratio_policy="stretch"` was rejected whenever the
  attribute was present).
- [`topk-safe-small-k-smem-bound.patch`](https://github.com/spy1134/rocm-gfx803/blob/rocm-6.4.4/patches/onnxruntime/topk-safe-small-k-smem-bound.patch):
  ONNX Runtime's TopK with `sorted = 0` asked for shared memory that grows
  with K and failed with `hipErrorInvalidValue` above K of about 7,800; the
  patch sends those requests to the radix kernel (20 of 20 cases pass).
- [`topk-radix-tiebreak-nondeterministic.patch`](https://github.com/spy1134/rocm-gfx803/blob/rocm-6.4.4/patches/onnxruntime/topk-radix-tiebreak-nondeterministic.patch):
  the small-K TopK picked a different winner among exactly tied candidates
  from run to run on identical input; the patch replaces that dispatch with a
  self-contained kernel.
- [`mha-basic-mode-no-viable-op.patch`](https://github.com/spy1134/rocm-gfx803/blob/rocm-6.4.4/patches/onnxruntime/mha-basic-mode-no-viable-op.patch):
  MultiHeadAttention's generic pipeline, the only one without Composable
  Kernel, refused to run whenever the query length was above 1; the patch
  transposes Q, K and V into the layout its GEMMs need.

MIGraphX's and ONNX Runtime's precompiled kernels were never checked for the
gfx8 code generation bugs of section 4.

### The va-reuse-defer runtime change (not built)

Schaka's gfx803 tree patches the HSA runtime with a "va-reuse-defer" change to
how freed GPU virtual addresses are reused
([`patches/rocr/va-reuse-defer.sh`](https://github.com/spy1134/rocm-gfx803/blob/0e67b7d/patches/rocr/va-reuse-defer.sh)
at commit `0e67b7d`), written for MIOpen's reduction kernels reading stale
data when a freed address was reused at once. Neither stack builds it. The
bug it was written for is the stale vector L1 of section 4, which the CLR
patch fixes. And it page-faults on this card ("Page not present", writes from
the texture cache) where the stock runtime passes: a GEGLU op test
(`gfx803_unet_check.py --only GEGLU`), wide GEMMs followed by a
4.9M-element transposed copy, and llama-server mid-prompt (a 17k-token request
on Qwen3.5 9B: ten `VM fault ... write from 'TC*'` lines, then an interrupt
ring overflow); a storm of such faults in several processes froze the desktop
until a reboot. The GEGLU test still faults with the CLR fix in place, so the
faults are the patch's own; why it faults on gfx803 is not known.

### llama.cpp b11232 patches with no b12973 counterpart

- **Gemma 4's per-expert scales went to system RAM**
  ([`149-moe-expert-scales-in-vram.patch`](https://github.com/spy1134/rocm-gfx803/blob/rocm-6.4.4/patches/ollama/llama-cpp-sched/149-moe-expert-scales-in-vram.patch)).
  llama.cpp's pattern for experts in RAM, matched with `std::regex_search`,
  also caught `blk.N.ffn_down_exps.scale`, so each of the ~24 layers with
  experts in RAM made a blocking 512-byte upload (about 66 us); the patch ends
  the patterns with `(?!\.scale)`: Gemma 4 26B-A4B generation 22.0 -> 22.6
  tok/s, same greedy text. b12973 places the scales with their weights.
- **A hot-expert list made Gemma 4 slower**
  ([`150-moe-hot-expert-scales.patch`](https://github.com/spy1134/rocm-gfx803/blob/rocm-6.4.4/patches/ollama/llama-cpp-sched/150-moe-hot-expert-scales.patch)).
  Patch 140 on b11232 took the hot path only for layers without expert
  scales, and every Gemma 4 layer has one, so a list moved all 30 layers'
  experts to RAM and filled the VRAM with copies nothing read (21.3 tok/s
  against 22.6 without a list). The patch applies the scale once, by the
  selected ids, after the GPU and CPU outputs are added: at a 64k context,
  22.2 -> 24.7 tok/s with 1.7 GB of hot experts beside KDE, 24.9 -> 29.5
  with 3.0 GB. On b12973 patch 140 keeps scale banks beside the weights
  instead (section 9).
- **Ollama kept stale free-memory figures on GPUs that start slowly**
  ([`gpu-refresh-timeout.patch`](https://github.com/spy1134/rocm-gfx803/blob/rocm-6.4.4/patches/ollama/ollama/gpu-refresh-timeout.patch)).
  Ollama 0.35.1 refreshed free memory before each load with a 3-second
  deadline and kept the old values on a miss; on gfx803 a refresh took about
  8 s, so it counted the memory of unloaded models. The patch set the deadline
  to twice the first discovery's duration (3-30 s). Its problem does not occur
  on Ollama 0.40.19 and later ([b2.md](migration/results/b2.md)).
- **Batched host copies**
  ([`unapplied/109-sched-batched-host-copies.patch`](../patches/ollama/unapplied/109-sched-batched-host-copies.patch)):
  section 9; measured on b11232 and kept in this tree, not applied on b12973
  (the README of that directory gives the reason).

### Other 6.4.4 versions

The 6.4.4 stack's own builds of fixes that 10.2 carries as `-10.2` files
(the four LLVM patches, the CLR cache invalidate, the ockl atomics, MIOpen's
BatchNorm, reduction and grouped-convolution patches, the HIP Winograd solver,
the int8 GEMM routing) are on the branch under the same directories.

## Tools

[`tools/README.md`](../tools/README.md) lists every tool with where it runs.
The ones this document cites:

- [`tools/gate/`](../tools/gate/): the checks each step of the move to ROCm
  10.2 had to pass, by layer: `bringup/` (rocminfo, HIP and HSA vector adds,
  queue sizes, image calls), `runtime/` (cache maintenance across dispatches,
  device printf, queue eviction, copies under churn, pageable memory),
  `compiler/` (one card reproducer per patch in `patches/llvm`), `blas/`
  (rocBLAS, the shim and rocSOLVER without PyTorch, the WorkGroupMapping
  sweep, the small-GEMM sweep), `miopen/` (fusion, BatchNorm, convolutions,
  which comgr MIOpen loads) and `pytorch/` (warp-size kernels,
  `torch._int_mm`, the compiler reproducers, torchaudio). Each has a README.
- [`tools/llm-bench/`](../tools/llm-bench/): LLM speed and greedy text
  through Ollama or llama-server (`llmbench.py`: a fixed greedy prompt set,
  2k and 8k prompts), per-position KL divergence between two
  `llama-perplexity` base files with the worst positions in context
  (`kldpos.py`, used for the Gemma 4 turn-marker analysis), and a comparison
  of two runs' greedy texts (`textcmp.py`).
- [`tools/sdxl-check/`](../tools/sdxl-check/): a fixed SDXL run against a
  baseline (`sdxl.py`, `sdxl_compare.py`), and one UNet evaluation compared
  block by block against a float32 CPU reference (`unet_eval.py`,
  `unet_compare.py`).
- [`tools/copy-overlap/bwprobe.hip`](../tools/copy-overlap/bwprobe.hip):
  host-to-device bandwidth and copy/compute overlap on two streams, the
  measurement behind the SDMA findings of section 4.
- [`tools/tc-staleness/`](../tools/tc-staleness/): probes for the stale vector
  L1 of section 4; `probe_rocblas.py` is the one that fails without the fix.
- [`tools/correctness-suite/`](../tools/correctness-suite/): the operation
  checks, including the BatchNorm and activation backward sweeps and
  `pytorch/linalg_check.py`.
- [`training/gfx803_unet_check.py`](../training/gfx803_unet_check.py):
  the op-by-op and whole-UNet check against a float64 CPU reference.
- [`tools/unet_breakdown.py`](../tools/unet_breakdown.py): an SD 1.5 UNet step
  broken down by operation type.
- [`tools/moe_hot_calibrate.py`](../tools/moe_hot_calibrate.py): chooses an
  Ollama MoE model's expert list (patch 140) from chat transcripts.
- [`runtime/check-image.sh`](../runtime/check-image.sh): the image's own
  end-state check, without a GPU: one torch, gfx803-only code objects, each
  rebuilt library found once, patch markers, the compiler still generating the
  patched gfx8 code.
- [`tools/gpu-hang-capture/`](../tools/gpu-hang-capture/): a 2-second GPU
  monitor, a watcher that captures a stuck compute queue's registers and
  in-flight dispatch packets within seconds (before the driver's reset erases
  them), and a decoder that names the stuck kernel. This is how the binary
  Winograd kernels of section 11 were identified. Never read
  `/sys/kernel/debug/kfd/mqds` while queues are active: on this kernel it
  oopses and turns a GPU hang into a host lockup.
- [`tools/ComfyUI-gfx803-attention/`](../tools/ComfyUI-gfx803-attention/): the
  ComfyUI node with gfx803 attention, GroupNorm and GEGLU kernels
  (section 6); its kernel sources are in `tools/`.

