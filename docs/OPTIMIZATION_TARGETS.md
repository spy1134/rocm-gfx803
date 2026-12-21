# Optimization targets for gfx803

Performance work on this repository's ROCm 10.2 stack (PyTorch 2.15, llama.cpp
b12973 through Ollama 0.40.21): Stable Diffusion 1.5 and SDXL in ComfyUI, SD
1.5 LoRA training with sd-scripts, and llama.cpp with dense and MoE models, on
Polaris (gfx803). This file says where the time goes, which targets are worth
taking on next and in what order, what each is expected to gain and why, how
to measure and verify the work, and what has already been done or ruled out.
All measurements are from one RX 590.

Most of the work below was done on the earlier ROCm 6.4.4 stack (llama.cpp
b11232, PyTorch 2.8), which lives on the
[`rocm-6.4.4`](https://github.com/spy1134/rocm-gfx803/tree/rocm-6.4.4) branch.
The move to 10.2 re-measured the workloads against a frozen 6.4.4 baseline
([`migration/BASELINE.md`](migration/BASELINE.md)). The gaps that cost the
measured workloads speed are closed ("Gaps of the move to ROCm 10.2,
closed"); kernel-level regressions of the 10.2 compiler that no workload
figure shows yet are open targets LLVM-1 to LLVM-5. A section measured only on
6.4.4 says so at its top, and the status table gives each target's 10.2
figure or "not re-measured on 10.2". Patch numbers are those of the llama.cpp
patch set in [`patches/ollama/`](../patches/ollama/); where a 6.4.4 patch was
folded into another, dropped because upstream llama.cpp now does its job, or
left unported, the section names what replaced it.

Correctness comes first here. A faster kernel counts only once its results are
bit-identical to the kernel it replaces, or match a CPU float64 reference, and
the full checks in "Verifying a change" pass. Correctness problems and their
fixes are documented in [`FINDINGS.md`](FINDINGS.md).

## The card

| | RX 590 (Polaris 30) | What it means for kernels |
| --- | --- | --- |
| fp32 | 36 CUs, 2304 lanes, ~1.55 GHz: ~7.1 TFLOPS (FMA) | The card's real strength. Measure GEMM-shaped work against it. |
| Power | 185 W board limit, which is also the most the driver accepts without overdrive | GEMM and attention load hold the clock at ~1.34 GHz (173-176 W): ~6.2 TFLOPS of multiply-adds sustained. The first ~0.1 s of load runs at the 1.56 GHz boost, so short timings read 10-20% fast. |
| fp32 multiply-add | `v_mac_f32` / `v_mad_f32` full rate; the fused `v_fma_f32` a quarter of it (894 against 3,540 G operations per second) | Write `a * b + c`, never `fmaf()`: the compiler contracts it to `v_mac_f32` because fp32 denormals are flushed on gfx8. The fused form remains in division and transcendental sequences, outside inner loops. |
| fp16 | same rate as fp32 | No packed fp16 math (`v_pk_*`): fp16 halves memory traffic and storage, not arithmetic time. |
| Integer dot products | none | No `v_dot4`/`dp4a`. Quantized dot products are ALU sequences; 24-bit integer multiplies (`v_mul_i32_i24`) are full rate, and SDWA byte/word operand selects are free. |
| Matrix cores | none | Every GEMM is plain FMA from registers. |
| Memory | 256 GB/s GDDR5 nominal, ~225 GB/s reached by streaming kernels (q8_0 and f16 single-token matmuls: 222-229 GB/s) | Single-token LLM decode, norms and elementwise ops are bound here. 28 FLOP per byte separates compute-bound from memory-bound work. |
| DRAM channels | 16 | Power-of-two leading dimensions can put a wavefront's accesses on one channel (partition camping; it cost the shim 20x). |
| Per CU | 64 KiB LDS; 4 SIMDs with 64 KiB of VGPRs each (256 VGPRs per lane); 64-lane wavefronts | Up to 128 VGPRs a SIMD holds 2+ waves, above it one; above 32 KiB of LDS per block a CU holds one block. |
| L2 | 2 MiB | |
| VRAM | 8 GB, shared with the desktop if the card drives it | Desktop framebuffers are invisible to ROCm's free-memory figure. |
| Host link | PCIe 3.0 x16, ~13 GB/s | Bounds anything that streams weights from system RAM (MoE experts, offloaded layers). |
| Kernel dispatch | back-to-back empty kernels take 4.3 us each, 2.65 us without the vector-L1 invalidate the rebuilt HIP runtime issues before every dispatch (FINDINGS section 4); the same in replayed HIP graphs (measured on 6.4.4). On 10.2 the gap between back-to-back tiny kernels is 4.80 us with the slot and 3.36 us without; the shipped runtime puts the slot only behind kernels that can leave a stale line, which brings most decode gaps to about 3.2-3.5 us (RT-1) | Workloads of many small kernels pay per launch: an MoE token on llama.cpp b12973 issues ~1,000-1,100 dispatches (Gemma 4, Qwen3.6 35B-A3B) and ~2,070 (Qwen4-35B-A3B), an fp16 SD 1.5 step ~1,430. Fusing kernels saves dispatches as well as bytes (RT-1). |

The rest of the family (RX 470/480/570/580: 32-36 CUs at lower clocks, same
256-bit bus) has the same balance, so the conclusions here should carry over,
scaled by clock. Polaris 11/12 (RX 460/550/560: 8-16 CUs, 64- or 128-bit
bus) is untested.

What follows from this: the card does dense fp32 multiply-add well, as long as
the data is reused from registers and LDS. Almost everything expensive in
these workloads is matrix multiplication: linear layers, convolutions (as
Winograd plus a batched GEMM), attention (two GEMMs around a softmax) and LLM
prompt processing. Making all of it run like the shim's best GEMM kernel does
is the main lever. The pipelined tiles now cover the NN, TN and NT layouts,
fp32 and fp16 (BLAS-1, BLAS-2, BLAS-4, BLAS-5); shapes whose leading
dimension is a multiple of 8 KiB still run on older kernels.

## Where the time goes

The SD and training breakdowns below were measured on the 6.4.4 stack. On
10.2 the totals they break down are level with it (SD 1.5 step 342.3 against
343.1 ms, LoRA training 2.50-2.60 s per step against 2.60), so the shares
still describe the work, but no per-module or per-kernel breakdown has been
taken on 10.2. The llama.cpp figures start with the shipped 10.2 image.

### SD 1.5 inference

One denoising step, fp16 UNet (ComfyUI's default on this card), 512 px,
classifier-free guidance (batch 2), with the gfx803 node and a MIOpen
find-db made by the current build: 342 ms (392 without the node; 10.2:
342.3 ms with the node, `tools/unet_breakdown.py`). Time per
module class, measured on 6.4.4 (`tools/unet_breakdown.py`: CUDA events
around every UNet module's forward, each module's time exclusive of its
children):

| What | Time | How it runs | Efficiency |
| --- | --- | --- | --- |
| Convolutions | 127 ms (37%) | MIOpen `ConvHipWinogradF2x3`: input/output transforms in HIP kernels around a strided-batched GEMM in the shim (NN, 438 GFLOP per step) | transforms 26 ms by kernel time, the GEMM the rest |
| Linear layers (attention projections, feed-forward, proj in/out) | 108 ms (32%) | shim fast tiles with fp16 storage, TN layout (all 184 linears per step) | ~4.2 TFLOPS |
| Attention, excluding its projections | 79 ms (23%) | node's multi-wave fused kernel reading the fp16 projections in place, 32 calls per step; 64x64 self-attention 12.5 ms per call | ~3.2 TFLOPS (252 GFLOP) |
| GroupNorm, LayerNorm, SiLU | 10 ms (3%) | | |
| Residuals, reshapes, launch gaps | ~14 ms (4%) | estimate: step time minus the hooked modules | |

At fp16 only the node's attention runs: its GroupNorm and GEGLU kernels take
fp32 inputs, so the norms and GEGLU's elementwise passes stay on PyTorch
(SD-10).

By kernel (PyTorch profiler, 353 ms of kernel time, measured before the
two-wavefront TN tile and before SD-9 took the attention from 91 to 79 ms per
step): the shim's GEMMs 202 ms (57%: linears, the Winograd solver's batched
GEMMs and 1x1 convolutions, ~917 GFLOP at ~4.5 TFLOPS on average), fused
attention 87 ms,
elementwise kernels, norms and casts ~38 ms, the Winograd filter transform
17 ms and its input and output transforms 9 ms. The filter transform runs on
every call (48 per step) although the weights do not change between steps;
see "Ruled out".

A find-db written before a build added `ConvHipWinogradF2x3` for fp16 keeps
its fp16 3x3 records on `GemmFwdRest`, and convolutions then take about twice
as long.

End to end, a warm 20-step 512 px image through the comfyui image's service
(`--lowvram --use-split-cross-attention`, fp16 UNet) takes 8.5 s with the node
and 10.5 s without it. The 20 UNet steps are 6.8 and 7.8 s of that; the other
1.7 and 2.7 s (text encoder, VAE decode, `--lowvram` model moves, ComfyUI
itself) have no breakdown (SD-11).

GEMM FLOPs per step by layout (shim call log, after a warm-up pass), without
the node:

| Call | Layout | GFLOP | Share | Mostly |
| --- | --- | --- | --- | --- |
| `sgemm` | TN | 467 | 40% | `torch.nn.Linear` |
| strided-batched `gemm_ex` | NN | 438 | 37% | the Winograd solver's GEMM |
| strided-batched `sgemm` | TN, NN | 126 + 126 | 22% | split attention's two bmms (the node replaces these) |
| `gemm_ex` | NN | 12 | 1% | GEMM-based convolutions |

Layouts are rocBLAS's column-major view: TN means op(A) = transposed,
op(B) = not transposed.

### SDXL inference

An SDXL checkpoint, 1024 px, CFG batch 2, fp16 UNet, the gfx803 node: one UNet
step 2.67 s on 6.4.4. The gate's SDXL run (Pony Diffusion V6 XL, 20 euler
steps, `--lowvram --use-split-cross-attention --fp16-vae`, `tools/sdxl-check/`)
samples in 56 s at 2.8 s per step on 6.4.4 and in 57 s at 2.86-2.94 s per
step on 10.2, the latter timed while builds loaded the host (peak VRAM 7,325
against 7,185 MiB); its latent is bit-identical from run to run on 10.2 and
sits 0.97-0.98x as far from a float32 CPU UNet as 6.4.4's. By kernel, on
6.4.4 and before the two-wavefront TN tile (BLAS-7; step
2.98 s then): the shim's GEMMs 2.23 s (75%), fused attention 0.50 s (17%),
elementwise and norms 0.18 s, Winograd transforms 0.04 s; the fused
attention is now 0.42 s (SD-9). At sustained clocks the large linears run
at 5.0-5.3 TFLOPS (10240x2048x1280 10.2 ms), the 1280-wide ones with few
tiles at about 5.5 (short timings) on the 64x64 two-wavefront tile and a
padded copy of their operands (see BLAS-7), and the cross-attention K/V projections of the
77-token context (n = 154, 1.1-2.5 TFLOPS) lose about 30 ms per step.

The VAE decode at 1024 px is the other cost. With `--bf16-vae` its
convolutions run on im2col GEMMs (there is no bf16 Winograd), and ComfyUI
falls back to tiled decoding when the regular decode runs out of memory,
which it does on some images and not others: 20-step images took 83 and
99 s end to end with the same 67 s of sampling, at 3.36 s per UNet step (now
2.67 s, about 53 s of sampling; the end-to-end times are not re-measured).
With `--fp32-vae` the decode uses the F(2x2,3x3) solver and the shim and took
86 s with tiling (decode alone, tiled: bf16 24.6 s, fp32 12.2 s; outputs
within 0.03 of each other on a 0-1 scale). MIOpen's first Find over the bf16
VAE shapes costs several minutes once, because its naive direct solver takes
up to 1.5 s per call on the large decoder shapes. The decode is SD-12.

### SD 1.5 LoRA training

A run with `gfx803-train`'s defaults (fp16 mixed precision, 512 px buckets,
gradient checkpointing, batch 1, gradient accumulation 4) takes about 2.5 s
per step at steady state, 1.7 s without gradient checkpointing; in fp32,
2.9 and 2.1 s (TRAIN-1). On 10.2 the gate's 20-step run (`tools/train_ab.sh`,
steps 10-20, MIOpen database from a first run) reads 2.50-2.60 s per step
against 2.60 on 6.4.4; without fp32 and no-checkpointing runs on 10.2. Attention runs on the fused forward and backward
kernels (SD-8). No breakdown of the step by phase is recorded (TRAIN-3). Over
a full-length run fp16 and fp32 give the same loss and images (TRAIN-2).
GEMM FLOPs by layout for one UNet forward and backward with frozen weights,
which is what LoRA training's base model does, at 384 px (fp32; the shares
do not depend on the precision):

| Layout | Share |
| --- | --- |
| NN | 50% |
| TN | 24% (forward linears, attention) |
| NT | 26% (backward of convolutions, linears and attention) |

### LLMs on the shipped image

`rocm-gfx803-ollama:latest` (llama.cpp b12973 with patches 090-199, Ollama
0.40.21, on the R7 base: the ROCclr producers-only slot with its MTYPE_NC
proof), through Ollama with the shipped Modelfiles and `start-ollama.sh` (q8_0
KV cache, hot-expert lists through llama.cpp's MoE cache, three prefetch
slots), Qwen4 through `start-qwen4.sh` on llama-server; headless, mean of two
rounds, measured 2026-12-21 ([`m3.md`](migration/results/m3.md)). The prompt set is
`tools/llm-bench/` (six short greedy prompts, then a ~2k and a ~8k prompt);
tok/s, "gen after 2k" is generation after the 2k prompt.

| Model and configuration | Short set gen | 2k read | Gen after 2k | 8k read | Gen after 8k | Peak VRAM MiB |
| --- | --- | --- | --- | --- | --- | --- |
| Gemma 4 26B-A4B heretic-ara Q4_K_M, 64k context | 37.09 | 462.1 | 42.73 | 413.5 | 41.32 | 7,593 |
| Qwen3.6 35B-A3B heretic Q4_K_M, 32k | 41.53 | 601.1 | 47.18 | 571.6 | 45.86 | 7,598 |
| Qwen3.5-9B-Heretic-Q4_K_M (dense, all on the card; perf3 image) | 36.14 | 281.4 | 35.65 | 273.8 | 34.80 | 6,215 |
| same, MTP head with one drafted token (shipped off) | 50.20 | 259.6 | 45.19 | 253.0 | 50.61 | 6,755 |
| Qwen4-35B-A3B-Uncensored-Q4_K_M, MTP head with one drafted token (shipped on) | 33.64 | 348.1 | 34.19 | 362.7 | 34.33 | 7,759 |

Qwen4's 2k read includes one slow read (332.7; the other round 363.4). Gemma 4
with its drafter and at 32k context were last measured on the DV candidate
([`dv.md`](migration/results/dv.md)), Qwen4 without its MTP head before
patches 170-199 ([`m2.md`](migration/results/m2.md)), the plain 9B on perf3.

The 6.4.4 baseline on the same prompts (Gemma 4 and the 35B through Ollama
0.35.1, the 9B through llama-server; [`BASELINE.md`](migration/BASELINE.md)):
Gemma 4 31.32 / 450.6 / 398.5-414.0, Qwen3.6 35B 36.19 / 596.9 / 568.3, Qwen3.5
9B 31.41 / 263.7 / 254.7 (short set / 2k read / 8k read). With 950 MiB of VRAM
held for a desktop every model still fits, the tightest Qwen4 with 437 MiB free:
generation 0-7% lower, reads unchanged ([`m3.md`](migration/results/m3.md)).
KL divergence against the CPU backend: 9B 0.003779, Qwen3.6 35B 0.005219, Qwen4
0.0143 (in its shipped configuration), Gemma 4 0.028-0.030 on the chat-token
stream (LLM-14 explains which Gemma figures compare).

### llama.cpp decode (token generation)

Measured on the 6.4.4 stack (llama.cpp b11232). Qwen3 8B Q4_K_M with a 5.2k-token context generates 27.81 +- 0.09 tok/s, 35.96 ms
per token (31.16 +- 0.09 tok/s, 32.09 ms at zero context depth), measured
before the stale-L1 fix (2.3-2.7% of a 7B model's decode) and patch 111
(+1-2%). The K-quant decode kernels read the 4.87 GB of weights at ~198 GB/s
(24.54 ms), against the 222-229 GB/s that q8_0 and f16 single-token matmuls
reach (21.6 ms at 225 GB/s); the q8_0 KV cache takes 4.42 ms, 1.8 ms at that
rate. LLM-5 splits the ~12.5 ms above that bound: flash-attention decode at
~90 GB/s, 2.38 ms of unquantized F16 `attn_v` projections at ~127 GB/s, the
K-quant kernels' ~2.9 ms, 2.97 ms across 581 small-kernel launches and ~1.9 ms
idle between kernels. MoE generation with experts in system RAM: LLM-8.

### llama.cpp prompt processing (prefill)

Batches of 128 tokens or more run as fp32 GEMMs on the shim (LLM-4); a MoE
prompt's expert matmuls run as one grouped fp32 GEMM per call (patches 118 and
148, LLM-6); smaller batches run through mmq, which emulates int8 dot products
at about 2.4 effective TOPS. Measured on the 6.4.4 stack: Qwen3 8B reads a 5.2k-token prompt in
Ollama at ~215 tok/s and Qwen2.5-Coder 7B at ~136. A 12,288-token prompt, the
size of a large coding context request, takes 71 s (173 tok/s; unmodified
llama.cpp took 18 minutes, at 11.4 tok/s). MoE prompts: LLM-6; images:
LLM-10.

## Status

Open targets in recommended order, then the gaps the move to 10.2 opened and
closed, then the done ones. "On 10.2" is the target's figure on the 10.2
stack where one exists; the sections give the 6.4.4 figures and the
configurations.

| Target | Area | On 10.2 | Status |
| --- | --- | --- | --- |
| LLM-16 | Qwen4-35B-A3B on HIP | shipped configuration: 33.64 tok/s generation with its MTP head (27.09 without, before patches 170-199), 2k read 363 tok/s (400.6 without the head); `PRESET=long` 26.6 at 127k tokens deep (patches 190, 199); stock mainline HIP read at 32.8 and generated 18.31, the Vulkan build 171.7 and 20.35 | Open: CPU expert wait and gaps between kernels (~16 and ~7.5 ms of a 49 ms token, profiled before patches 160-162) |
| LLM-17 | Decode batches of 2-4 tokens without an integer dot (MTP verify) | a verify pass cost 1.36-1.50x a token; patches 156-158 took the 9B's MTP from 34.1 to 45.9 tok/s; 176-177 (adds and 122's group at 2-4 columns, paired dots in the small-batch MoE kernel, shipped) another +2.5% through Ollama, same bits ([`mtok.md`](migration/results/mtok.md)) | Open: the DeltaNet replay graph (196 took 116, 163 and 164 to 2-4 tokens, shipped) |
| LLM-18 | Patch 116 on llama.cpp b12973 | fires on 39 of 40 Qwen3.6 35B layers in the shipped list configuration; with experts in system RAM 31.7 of 40, 38.7 with patch 165 | Done; the last layer stays open |
| LLM-19 | Gemma 4's dispatch count | patches 163-166: 1,308 -> 958 dispatches per token, generation +7-9% at every depth, same bits ([`gfuse.md`](migration/results/gfuse.md)) | Shipped; open: Hadamard and cache-write fusion |
| LLM-20 | Gemma 4's MTP drafter | drafter VRAM 939 -> 434 MiB (patch 167, one-token draft batch); with 163-166 shipped, 64k: +5.4% short, -4.9% after 2k headless, -8.1% after 2k with 950 MiB held; with 176-177 (two rounds, headless): +6.4% short, -4.5% after 2k, -0.7% after 8k; with 196 (the fused norms at 2-4 tokens): wins 11 of 12 rule cells (+1.0 to +10.9%), -2.0% at 64k after 2k with 950 MiB held | Shipped off; open: the fit pad's cost to the 64k expert list beside a desktop |
| LLM-21 | Qwen3.5 9B's MTP head through Ollama | +37% short, +25-44% after long prompts, prompt reads -7%; with patch 186 it fits beside a desktop (563 MiB free with 950 MiB held) | Measured; shipped off, a user setting |
| LLM-22 | Chat-length prompts (2-100 tokens) on MoE models | 41-token Qwen3.6 35B prompt: 366 of ~816 ms are expert uploads; offload threshold 32 kept by measurement; patches 193-194 (shipped): 16-31 token prompts 0.74-0.89x the time ([`m3.md`](migration/results/m3.md)) | Open: card experts plus CPU misses from 32 tokens up (`LLAMA_MOE_FIXED_MAX_OFFLOAD`: gains at 40-128 tokens, loses beyond) |
| LLM-23 | Residual queue evictions | 9 of 132 benchmark requests with >= 0.5 s on 10.2; 6.4.4 stalls too | Open in ROCR/KFD; host sysctls mitigate (not shipped) |
| LLVM-1 | Decode attention, head 256, short context | 23% slower than 6.4.4 at 6 query heads per K/V head and 1k keys; 15-22% faster at 8k-32k | Open |
| LLVM-2 | Attention tile kernels, head 256/512, under LLVM 24 | doubled scratch under the stock 10.2 compiler; the shipped llama.cpp build compiles with LLVM 0008's rule, which brings the code back to 6.4.4's | Fixed at compile level; the tile kernels' fallback shapes not timed alone |
| LLVM-3 | Q2_K matrix kernel and the SLP vectorizer | 446 ms per call against 165 on 6.4.4 with the stock compiler; the shipped build compiles llama.cpp without SLP | Fixed at compile level; not timed on the card |
| LLVM-4 | bf16 AbsMax/AbsMin reductions under LLVM 0009 | 48 -> 52 VGPRs, 5 -> 4 waves per SIMD | Not timed |
| LLVM-5 | Smaller compiler leftovers | mmid_f32_gemm +5% instructions, Q8_0 J96-128 +13%, Q6_K mmvq at 3-6 columns one wave less, patch 100's Q2_K/Q4_K caps | Not timed |
| RT-2 | Base image leftovers | two OpenMP runtimes per torch process, rocFFT compiles its kernels at first use, the shim timed on few shapes, the shim's 64x128 tile at k >= 12288 | Open |
| LLM-6 | MoE prompts | Gemma 4 2k / 8k reads 450.5-460.9 / 410.6-412.5 tok/s, Qwen3.6 35B 602.8-604.1 / 572.5-575.1 (6.4.4: 450.6 / 398.5-414.0 and 596.9 / 568.3) | At parity; left: patch 154 uploads 57% more bytes than llama.cpp's filtered copy |
| RT-1 | Cost of the vector-L1 invalidate slot | 4.80 against 3.36 us per back-to-back dispatch on 10.2; the slot now runs only behind kernels that can leave a stale line: Gemma 4 +5.8-6.0%, Qwen3.6 35B +8.2-8.7%, Qwen3.5 9B +3.6% ([`launch.md`](migration/results/launch.md)); patch 168 and the runtime's MTYPE_NC proof drop the slots behind patch 156's mat-vecs too, +0.7-2.6% ([`b27.md`](migration/results/b27.md), [`r7.md`](migration/results/r7.md)) | Shipped |
| LLM-5 | Dense decode above the bandwidth bound | not re-measured on 10.2 (Qwen3.5 9B, all on the card: 36.14 tok/s, no breakdown) | Open, 6.4.4 figures |
| LLM-8 | MoE generation with experts in system RAM | Qwen3.6 35B 41.53 tok/s short set through Ollama, 47.18 after 2k (6.4.4: 36.19, 37.97); no breakdown on 10.2 | Open, 6.4.4 breakdown |
| SD-10 | fp16 GroupNorm/SiLU and GEGLU in the node | not re-measured on 10.2 | Open, unmeasured |
| SD-11 | ComfyUI time outside the UNet | not re-measured on 10.2 | Measured on 6.4.4; a flag choice |
| SD-12 | SDXL VAE decode at 1024 px | not re-measured on 10.2; the image keeps `--fp16-vae` | Done |
| SD-2 | Winograd F(4x4, 3x3) | not re-measured on 10.2 | Open, estimate |
| TRAIN-3 | Where a training step goes | step 2.50-2.60 s (6.4.4: 2.60); no breakdown on 10.2 | Measured on 6.4.4 |
| BLAS-7 | Shim GEMM efficiency at SD shapes | largest `blas4.py` shape fp32 4.02 / fp16 5.04 TFLOPS (6.4.4: 4.08 / 4.88) | Open |
| SD-9 | SDXL attention | SD 1.5 step 342.3 ms; attention alone not re-measured | Open |
| LLM-10 | Image prompts | not re-measured on 10.2 (patches 128, 129, 132 ported) | Open |
| SD-7 | Fused Winograd F(2x2, 3x3) | not re-measured on 10.2 | Open, low |
| SD-1 | Winograd weight gradients | not re-measured on 10.2 | Open |
| LLM-11 | Prompt attention at head sizes 96-256 | not re-measured on 10.2 (130, 131, 136 ported; 131 not compared with b12973's GCN sparse-gather kernel) | Open |
| PT-3 | Triton for gfx803 | PyTorch 2.15; the images build no Triton | Open, not started |
| LLM-3 | mmvq against mmq for 9-16 tokens | 9-33 columns of q4_K back at 6.4.4's speed (LLVM 0010); the mmvq/mmq choice not measured | Open |
| LLM-1b | SDWA losses at 2 tokens | q4_K/q5_K/q6_K at 2 columns now on patch 156's paired dot; q2_K and q8_0 not re-measured | Folded into LLM-17 |
| LLM-14 | Gemma 4 26B-A4B | 64k: 37.09 tok/s short set, 2k / 8k reads 462.1 / 413.5 (6.4.4: 31.32, 450.6, 398.5-414.0) | Open: LLM-19, LLM-20 |
| LLM-13 | llama.cpp's expert cache | adopted as the carrier of the hot list: the image fills the cache from the calibrated list | Done on 10.2 |
| LLM-24 | One-token mat-vec rows shorter than two waves cover (patch 170) | MoE expert down kernels 12-35% faster, generation up to 1%, same bits ([`mv.md`](migration/results/mv.md)) | Shipped |
| LLM-25 | The repetition-penalty sampler over the whole vocabulary (patch 175) | 1.6 ms per token on the 2700X; Qwen generation through Ollama +5-8%, Gemma 4 (no penalty) level, same text ([`host.md`](migration/results/host.md)) | Shipped |
| LLM-26 | Chat-length prompts on mmq's emulated int8 dot products (patches 181, 182) | Qwen3.5 9B chat turns 1.15-1.5x faster, 2k and 8k reads 4% faster; MoE turns of 440-465 tokens 3-7% faster ([`pk.md`](migration/results/pk.md)) | Shipped |
| LLM-27 | VRAM the fit does not plan: patch 106's fp32 weight copies per context (patch 186) | one shared buffer per device: Qwen3.5 9B with MTP peaks 443-460 MiB lower, same bits and speed ([`mf.md`](migration/results/mf.md)) | Shipped |
| LLM-12 | Hottest experts in VRAM | patch 140 re-ported onto llama.cpp's cache; figures in LLM-14 and LLM-8 rows | Done |
| LLM-15 | Qwen3.8 27B | not re-measured: the model file is no longer kept; Qwen3.5 9B is the dense model the gates measure | Closed |
| MV-1 | MoE generation after the move (151) | Gemma 4 24.5 -> 31.7, Qwen3.6 35B 29.7 -> 35.5 tok/s | Closed |
| MV-2 | MoE prompt reads after the move (154, 155) | Gemma 4 2k 378.5 -> 454.6, 35B 475.0 -> 585.5 tok/s; chat-length prompts 5-20% faster | Closed |
| MV-3 | Host copies as blit kernels (ROCR SDMA patch) | H2D 10.45 -> 12.30 GiB/s, copy hidden behind a kernel 37% -> 100% | Closed |
| MV-4 | Prompt stalls from queue evictions (paged host memory patch) | requests with >= 0.5 s of eviction 18 -> 6 of 132, in prompt reads 8 -> 0 | Closed; the rest is LLM-23 |
| MV-5 | q4_K at 9-33 columns (LLVM 0010) | 9.6 -> 1.0 ms at 16 columns; 19-58 token prompts 1.22-1.86x faster | Closed |
| MV-6 | IQ4_XS matrix kernel spills (LLVM 0007) | 1,055 -> 28.4 ms per 512-token call | Closed |
| MV-7 | Decode attention under the SLP vectorizer (llama.cpp's HIP flags) | 3.0-3.9x faster at 8k-32k keys | Closed; the short-context case is LLVM-1 |
| MV-8 | `torch._int_mm` (LLVM 0006) | 8.58 -> 4.27 ms at 2048^3 (6.4.4: 4.44) | Closed |
| MV-9 | Shim fp32 kernel at small m, large k (interior loads) | m=64 k=23040 15.3-15.8 -> 2.15-2.17 ms | Closed |
| TRAIN-1 | fp16 LoRA training against fp32 | fp16 2.50-2.60 s per step; fp32 not re-measured on 10.2 | Done |
| TRAIN-2 | fp16 LoRA training over a full-length run | not re-measured on 10.2 | Done |
| SD-8 | Fused attention backward for training | in the 10.2 training run (2.50-2.60 s per step) | Done |
| SD-6 | Multi-wave fused attention | SD 1.5 step 342.3 ms with the node | Done |
| PT-2 | PyTorch kernels that mix the 64-lane hardware with 32-lane warp code | PyTorch 2.15 compiles gfx8 with a 64-lane `C10_WARP_SIZE`; OpInfo fp32 606 ok / 72 skipped / 22 expected failures, 0 errors | Done |
| PT-1 | PyTorch layer_norm | covered on 10.2 by the 64-lane warp size: 248 of 248 layer norm checks | Done |
| LLM-9 | One q8_1 conversion per shared input (patch 111) | re-ported; not re-measured alone | Done |
| LLM-4 | Prompts through dequantize + fp32 SGEMM (patch 106) | re-ported; Qwen3.5 9B 2k read 271.9 tok/s (6.4.4: 263.7), 281.4 with 182 (LLM-26) | Done |
| LLM-7 | DeltaNet conv-input concat (patch 107) | carried; not re-measured alone | Done |
| BLAS-4 | Shim: fp16 operands on the fast tiles | `blas4.py` fp16 5.04 TFLOPS on the largest shape | Done |
| BLAS-6 | Shim: GEMMs with 1-8 columns | kernel unchanged in the shim; its workload (Chatterbox) is not part of the 10.2 images | Done, not re-measured |
| BLAS-5 | Shim: TN, NT and TT layouts | not re-measured on 10.2 | Done |
| BLAS-1, BLAS-2 | Shim: pipelined 64x64 and 32x32 tiles | `blas4.py` fp32 4.02 TFLOPS on the largest shape | Done |
| SD-3, SD-4, SD-5 | ComfyUI node: fused attention, GroupNorm, GEGLU | SD 1.5 step 342.3 ms with the node (392.2 without it on 6.4.4) | Done, optional install |
| LLM-1 | SDWA dot product in the decode kernels (patch 104) | carried; not re-measured alone | Done |
| LLM-2 | q5_K decode (patch 105) | carried; not re-measured alone | Done |

## Gaps of the move to ROCm 10.2, closed

The move was measured against the 6.4.4 baseline at each step
([`migration/ROADMAP.md`](migration/ROADMAP.md), parity table). Each gap below
was traced to its cause and fixed there; the shipped image's figures are in
"LLMs on the shipped image" above.

**MV-1: MoE generation, llama.cpp patch 151.** With llama.cpp b12734 and the
first port of the patch set, Gemma 4 generated 24.5 and Qwen3.6 35B 29.7 tok/s
against the baseline's 31.3 and 36.2. Moving patch 140's fixed slot map onto
the device had removed the split boundary at the cache lookup, so the device
split that runs the cached experts and the dense MLP or shared expert also
writes the CPU split's inputs (the expert input norm and the selected ids),
and the scheduler copies a next split's host inputs early only when the
current split does not write them. The copies, and with them the CPU experts,
started after the whole device split: the wait between a layer's last device
kernel and the first kernel that reads the CPU experts averaged 406 us (31 per
Gemma token) against 190 us on 6.4.4. Patch 151
(`llama-cpp-sched/151-sched-early-host-inputs.patch`) computes such a split as
a head and a tail and issues the copies between them. On the 6.4.4 base:
Gemma 4 24.9 -> 31.8, Qwen3.6 35B 29.5 -> 36.6 tok/s; on the 10.2 base, 151
with the other changes of the same step 32.55 and 36.79 against 24.79 and
29.71. Bit-identical; off switch
`GGML_SCHED_EARLY_HOST_INPUTS=0` ([`b7.md`](migration/results/b7.md)).

**MV-2: MoE prompt reads, patches 154 and 155.** llama.cpp b12734 copies a
layer's host experts on the compute stream after a device synchronization,
so the ~10-13 GiB per 2048-token batch were all exposed; the 6.4.4 stack hid
them with three prefetch slots. Patch 154 (`154-moe-expert-prefetch.patch`,
the 6.4.4 patches 108, 126 and 143 in one) carries the prefetch:
`GGML_SCHED_PREFETCH_SLOTS`, 3 by default. On the 6.4.4 base, 2k / 8k reads
at 3 slots against off: Gemma 4 454.6 / 427.1 against 378.5 / 362.3, Qwen3.6
35B 585.5 / 571.8 against 475.0 / 462.6; generation 1-2% lower, because the
slots take VRAM from the MoE cache (Gemma 3,373 -> 2,556 MiB, 35B 4,721 ->
4,091 MiB) ([`b8p.md`](migration/results/b8p.md)). Below 4 x n_expert
selections per batch, 154 does not prefetch, and the router-filtered copy runs
on the compute stream; patch 155 (`155-moe-filtered-expert-slots.patch`)
uploads the selected experts into 154's slots on the copy stream, overlapped
with the previous MUL_MAT_ID, whole tensors above 8 x n_expert selections.
Prompt time, Qwen3.6 35B, 36 / 88 / 163 / 263 tokens: 746 -> 668, 1,105 ->
962, 1,438 -> 1,169, 1,532 -> 1,343 ms; Gemma 4 88 tokens 1,118 -> 898 ms.
Bit-identical, no added peak VRAM, off switch `GGML_SCHED_FILTERED_SLOTS=0`
([`ov.md`](migration/results/ov.md)).

**MV-3: host copies as blit kernels, ROCR SDMA patch.** On the stock 10.2
runtime the prefetch gained nothing (Gemma 4 2k read 364 with 3 slots, 359
without). ROCR 10.2's `GpuAgent::CreateBlitSdma` handles ISA majors 9-12 only,
so every gfx8 host copy ran as a blit kernel on the compute units and a copy
on a second stream did not overlap a kernel on the first; 10.2's SDMA blit
also assumes 64-bit ring pointers and doorbells the GFX7/8 engine does not
have. `patches/rocr/rocr-gfx8-sdma-blit-10.2.patch` restores an SDMA blit for
majors 7 and 8. Pinned-buffer probe (`tools/copy-overlap/bwprobe.hip`): H2D
10.45 -> 12.30 GiB/s, D2H 7.47 -> 13.34, a copy hidden behind a 400 ms
kernel 37% -> 100%; Gemma 4 2k read at 3 slots 363.8 -> 460.7 tok/s (6.4.4:
451.6-457.6); a traced Gemma 2k request 5.53 -> 4.38 s wall (6.4.4: 4.42)
([`sdma.md`](migration/results/sdma.md)). Short prompts follow: with
`HSA_ENABLE_SDMA=0` both stacks lose 10-17% at 36-58 tokens, and with the
patch 10.2 reads them at 6.4.4's speed (-6% to +2%).

**MV-4: prompt stalls from queue evictions, paged host memory patch.** With
the copy engine back, 18 of 132 benchmark requests took 0.9-3.7 s longer than
their twins, each with ~1 s of KFD queue eviction and thousands of pages moved
by compaction in the same window. 10.2's libhsakmt maps pinned host memory
`MAP_ANONYMOUS | MAP_SHARED`, which is shmem: with the host's default
`shmem_enabled=never` the 18.9 GB expert buffer is 4.6 million 4 KiB pages
that compaction may move, and every move evicts the process's queues through
the userptr MMU notifier. `patches/rocr/rocr-paged-host-mem-private-10.2.patch`
maps it private when shmem gets no huge pages, as 6.4.4 did (env
`HSA_PAGED_MEM_SHARED=1` restores sharing for a workload that forks): requests
with >= 0.5 s of eviction 18 -> 6 of 132, in prompt reads 8 -> 0, eviction
time inside requests 30.2 -> 7.5 s; Gemma 4 2k reads 449-459 tok/s per
request against 317-460 ([`hostmem.md`](migration/results/hostmem.md)). The
rest is LLM-23.

**MV-5: q4_K at 9-33 columns, LLVM patch 0010.** Batches of 9-127 tokens run
the Q4_K matrix kernel at tile width 16 (patch 100's gfx803 table). LLVM 24's
instruction selection stopped forming `v_mad_i32_i24` for byte products whose
extracts have more than one user on SDWA targets (upstream 797fc5dde02d), so
the kernel spilled in its hot loop. MUL_MAT q4_K 14336x4096 at 9 / 16 / 17 /
32 / 33 columns: 6.4.4 1,070 / 1,088 / 2,016 / 2,039 / 2,963 us, stock 10.2
9,595 / 9,618 / 20,309 / 20,321 / 29,945, with
`patches/llvm/0010-amdgpu-gfx8-mad24-shared-sdwa-extract-10.2.patch` 1,023 /
1,039 / 1,843 / 1,836 / 2,580; 19-58 token chat prompts read 1.22-1.86x
faster ([`r4.md`](migration/results/r4.md)).

**MV-6: IQ4_XS matrix kernel spills, LLVM patch 0007.** LLVM 24's
rematerialization stage never reverted a region whose new schedule spills
(upstream 5eaa4e7e0d68 fixes it; `0007-amdgpu-sched-remat-revert-spilling-region-10.2.patch`
is the backport): MUL_MAT IQ4_XS at 512 columns 1,055 -> 28.4 ms per call
(6.4.4: 22.8), scratch 1,856 -> 0 bytes per lane.

**MV-7: decode attention under the SLP vectorizer.** With SLP the gfx803
decode attention kernels (patches 102 and 144) went from 71 to 245 VGPRs at
head 256 and spilled at head 512. llama.cpp's HIP flags in the image add
`-Xarch_device -fno-slp-vectorize` and LLVM 0008's opt-in rule
(`-mllvm -amdgpu-sched-spill-area-revert=1`): the q8_0 decode kernels run
3.0-3.9x faster than with the default flags at 8k-32k keys and 15-22% faster
than on 6.4.4 (one case +5%); Gemma 4 generation after an 8k prompt +5.9%
([`a8.md`](migration/results/a8.md)). The short-context case is LLVM-1.

**MV-8: `torch._int_mm`, LLVM patch 0006.** Upstream 3df36a2b1872 let the SLP
vectorizer build 8-lane i8 vectors on gfx8, which doubled the VGPRs of int8
kernels; `0006-amdgpu-gfx8-no-i8-slp-vf-10.2.patch` keeps the 4-lane limit
below gfx9. `torch._int_mm` at 2048^3: 8.58 -> 4.27-4.34 ms (6.4.4: 4.44),
18 of 18 results exact.

**MV-9: the shim's fp32 kernel at small m and large k.** Built with LLVM 24,
`gfx803_sgemm_p2_fast_kernel` at m=64, n=1280 took 15.3-15.8 ms at k=23040
(1.62 ms at k=11520). Its interior tiles now load A and B unguarded, back to
back: 2.15-2.17 ms at k=23040, bit-identical
([`r1.md`](migration/results/r1.md)); 1.04 ms at k=11520, and fp32 forward
convolutions over the `conv_check16` shapes 31.7 -> 28.7 ms (6.4.4: 28.4;
raw log not published).

## Open targets

The targets measured on 10.2 come first (LLM-16 to LLM-23, the compiler
leftovers LLVM-1 to LLVM-5, RT-2); the older targets follow, each with what
the move changed.

### LLM-16: Qwen4-35B-A3B on HIP

**Why.** Qwen4-35B-A3B (256 experts, sparse attention with an indexer, head
size 256, BF16 hyper-connection mat-vecs around every block, and a 20B-entry
n-gram embedding table kept on disk) needs llama.cpp b12969 or newer. The file
measured is Qwen4-35B-A3B-Uncensored-Q4_K_M (OpenUncensored, 14.9 GiB of Q4_K
weights), run through `start-qwen4.sh` (llama-server, 32k context, q8_0 KV
cache, `-b`/`-ub` 2048, the MoE list cache with CPU misses, its MTP head with
one drafted token).

**Measured.** Generation / prompt read, tok/s, headless:

| Build | Generation | Prompt | KLD vs CPU |
| --- | --- | --- | --- |
| stock llama.cpp b12997, HIP (`-fitt 1536`, f16 cache, no MTP) | 18.31 | 32.8 (2.6k tokens) | 0.013217 |
| stock llama.cpp b12997, Vulkan | 20.35 | 171.7 | 0.013153 |
| this patch set on b12973, `-fit`, f16 cache, no MTP | 20.62 | 280.1 (2,595 tokens) | 0.012547 |
| `start-qwen4.sh`, MTP off, before patches 170-186 | 27.09 | 400.6 (2k) | |
| `start-qwen4.sh`, MTP on, before patches 170-186 | 31.54 | 364.1 (2k) | 0.014305 ± 0.001437 |
| shipped image, `start-qwen4.sh`, MTP on | 33.64 | 363.1 (2k) | |

Stock HIP reads slowly because b12997 picks the Q4_K tile width 64 on gfx803,
which spills (patch 100 keeps 16), and because it lacks the MoE prompt patches
(106, 118, 148): the Q4_K matrix kernels took 47.1 of 52.7 s of GPU time on a
1,024-token prompt (raw log not published); the file's 14.9 GiB of Q4_K make
that path most of its time.
Settings measured on the patch set at `-fit` (raw log not published): `-ub`
1024 / 2048 read a 2,976-token prompt at 366.5 / 392.4 tok/s against 280.6
(+31% / +40%); a q8_0 cache generates 19.60 tok/s at 8.0k tokens of context
against 16.41 with f16 (+19%; at 29.8k, where the sparse path takes over,
17.99 against 18.20), KLD 0.012499 against 0.012547; a hot list of 2,900 /
3,600 MiB +7% / +9.5%; `-t 6` no gain; `--no-host` reads at 119 tok/s and
changes the text. The shipped settings take the first three. Patches 160
(BF16 mat-vec for the hyper-connection shapes), 161 (the shared expert runs
while the CPU computes the routed experts) and 162 (hyper-connection fusion)
took generation from 22.09 to 27.10 tok/s at the shipped settings (+22.7%;
after an 8k prompt 20.07 -> 24.37), the hyper-connection mat-vecs from 7.38 to
3.93 ms per token and the dispatches from 2,047 to 1,675
([`p2.md`](migration/results/p2.md)).

**Where a token goes** (rocprof of the patch set before 160-162, 20.4 tok/s,
~49 ms per token; raw log not published): GPU kernels 24.7 ms (BF16
hyper-connection mat-vecs 7.4, dense mat-vecs 6.1, small ops 2.6, sparse
attention 2.0, output head 1.85, experts on the card 0.74), waiting for the
CPU experts ~16.2 ms, gaps between kernels ~7.5 ms (~3.7 us per dispatch).
HIP graphs gave nothing. Below 8.2k keys the model attends densely and the
tile kernel ran its head-256 attention at ~16 GB/s with an f16 cache (1,036 us
per layer at 8k); the q8_0 cache moves it to patch 102's decode kernel.

**Left.**
- The CPU experts' wait: 161 overlaps the shared expert in the shipped
  configuration; patch 112's overlap is not wired for Qwen4.
- Dispatches: ~1,675 per token. 22 of the 80 hyper-connection fusions per
  token decline because the graph allocator places the stream mean over the
  up mat-vec's input (~22 dispatches).
- Smaller: the n-gram table's im2col (~2%), rocBLAS's BF16 small GEMMs
  (~1.3%), the radix top-k at depth (~0.6 ms).
- MTP costs 9% of the prompt read (400.6 -> 364.1); it stays on for the
  generation gain.
- Correctness question: patch 159 moves the shipped configuration's KLD
  (0.013506 -> 0.014305, inside one standard error) in a one-token run, where
  its tables for 2-4 token batches should not apply. Which lookup sees more
  than one row per decoded token is not traced
  ([`m2.md`](migration/results/m2.md)).

**Verify.** test-backend-ops for the Qwen4 ops (`LIGHTNING_INDEXER`,
`MUL_MAT` BF16, `MUL_MAT_ID`), KLD against the CPU at `-ub 1` and the default
batch, greedy text against the previous image.

### LLM-17: decode batches of 2-4 tokens without an integer dot

**Why.** A speculative-decoding verify pass reads the weights once for two
tokens, so it should cost about one token where decode is bound by memory. On
gfx803 the quantized mat-vec has no integer dot product and turns ALU-bound
from two columns. Before patches 156-158, on the image with patches up to 155
(llama-server, headless; raw log not published):

| Model | Plain tok/s | MTP, one drafted token | Gain | Verify pass / plain token |
| --- | --- | --- | --- | --- |
| Qwen3.5 9B | 33.33 | 34.04 | +2.1% | 1.50x |
| Qwen4-35B-A3B | 20.29 | 24.56 | +21% | 1.36x |
| Gemma 4 with Google's drafter, no list | 22.84 | 26.26 | +15% | 1.41x |

MUL_MAT 4096x14336 time at 2 / 3 / 4 / 8 columns as a multiple of one column:
q4_K 1.42 / 1.96 / 2.45 / 4.60, q6_K 1.23 / 1.67 / 2.15 / 3.92, q8_0 1.06 /
1.15 / 1.29 / 2.08, f16 1.43 / 1.96 / 2.49 / 5.24. The q4_K hot loop grows from
249 to 383 and 665 instructions at 1, 2 and 4 columns. In the 9B's verify
pass the mat-vecs take 1.44x (10.8 ms more, 71% of the extra time), other ops
2.05 ms more, and gaps 2.4 ms more (1,036 kernels against 615).

**Done.** Patch 156 pairs the dot products of two columns in the q4_K, q5_K
and q6_K mat-vecs (q4_K at two columns 248 -> 166 us, bit-identical; off
switch `GGML_CUDA_GCN4_MMVQ_PAIRS=0`); 157 serves two-token batches in patch
102's q8_0 decode attention (off switch `GGML_CUDA_GCN4_FA_DECODE_2TOK=0`),
which a two-token head-512 batch otherwise sent through 145's GEMM path (8k
keys 219 -> 3,845 us); 158 computes the MTP draft head over the first 98,304
vocabulary rows (off switch `LLAMA_MTP_DRAFT_VOCAB=0`). Qwen3.5 9B with MTP
34.1 -> 45.9 tok/s (plain 33.3 -> 34.7), Qwen4 with MTP 24.5 -> 26.0 (f16
cache, where 157 does not run), Gemma 4 with its drafter 26.3 -> 27.5 (llama-server)
([`p3.md`](migration/results/p3.md)). Patch 159 serves 2-4 token batches from
patch 140's fixed list tables, which a Gemma verify pass otherwise ran with
every routed expert on the CPU. Patch 176 keeps the mat-vec's fused residual
or bias add and patch 122's shared-input group at 2-4 columns, and 177 gives
the small-batch MoE expert kernel 156's paired dots: the 9B's verify pass ran
912 kernels instead of 1,064, its MTP generation through Ollama rose 2.5% at
every depth (48.92 -> 50.12 tok/s short), Qwen4's and Gemma 4's speculative
paths up to 1.8%, all bit-identical ([`mtok.md`](migration/results/mtok.md)).

**Left** ([`p3.md`](migration/results/p3.md)):
- The two-token replay graph of the DeltaNet models adds ~420 kernels per
  verify pass (~1 ms of kernels and ~2.4 ms of gaps on the 9B); it is
  upstream graph code.
- The MoE tail fusions (116) and Gemma 4's norm fusions (163, 164) at two
  tokens; the Gemma drafter still loses after a prompt without them.
- Reading an expert once when both tokens of a verify batch chose it (at most
  ~1% of a Qwen4 verify pass).
- q2_K and q8_0 at two columns, where patch 104's SDWA form lost 1-11%
  (LLM-1b).

### LLM-18: patch 116 on llama.cpp b12973

Patch 116 (the MoE tail: weighted reduction, add, norm and q8_1 in one
kernel) fires on 39 of 40 Qwen3.6 35B layers per decode token in the shipped
configuration (hot list through llama.cpp's MoE cache, CPU misses); the last
layer ends in the output norm instead of the next layer's, which the match
does not take. With the experts in system RAM and no list (`-fitt 1536`),
layers whose routed experts all sit on the device build the shared expert
between the weighted reduction and the add of its output, and 116 fired on
31.7 of 40. Patch 165 moves the reduction next to its first reader: 38.7 of
40, 1,030 -> 1,009 dispatches per token, the same bits
([`gfuse.md`](migration/results/gfuse.md)). Patch 142, which fused the
hot-expert add into the same tail on 6.4.4, lives inside 116.

### LLM-19: Gemma 4's dispatch count

On the M2 image Gemma 4 26B-A4B issued 1,308 dispatches per decode token
in the 64k tag's configuration (43.6 per layer over 30 layers, counting about
70 runtime copy kernels); the trace shows 17.9 ms of kernels and 7.9 ms of
gaps per token. Most of the gaps sit between the small norm, add and multiply
kernels around each layer's attention output and at the end of each MoE
layer. Patches 163-166 ([`gfuse.md`](migration/results/gfuse.md)):

- 163: the end of a MoE layer (expert sum, both post-norms with their adds,
  layer scale, next layer's norm and q8_1) in one kernel, 7 -> 1;
- 164: the norms that read the attention output (post-norm plus residual,
  router norm and scale, both pre-FFN norms) in one kernel, 5 -> 1;
- 165: the weighted expert sum moved next to its first reader (no change for
  Gemma with the list; see LLM-18);
- 166: the dense MLP's input kept allocated until its GLU, so llama.cpp's
  fused gate/up/GLU mat-vec is no longer refused by its memory-overlap check.

958 dispatches per token, 16.7 ms of kernels and 5.7 ms of gaps. Through
Ollama, 64k tag, headless, two rounds: short set 32.23 -> 34.52 tok/s, after
2k 35.52 -> 38.67, after 8k 34.44 -> 37.26; prompt reads level; greedy text
and KL divergence against the CPU with the same digits as the M2 image. The
patches are in the shipped image.
Qwen3.6 35B is unchanged. Left: the four Hadamard rotations of each layer's
K/V and the two q8_0 cache writes folded into the kernels that feed them
(about 0.9 ms and 0.45 ms per token with their gaps), and the router's
mat-vec with its top-k (about 0.2 ms).

### LLM-20: Gemma 4's MTP drafter

Google's drafter (`gemma-4-26B-A4B-it-assistant`, Q8_0, one drafted token)
needs patches 157 and 159 to pay at all: through Ollama with the 64k list,
before them 25.27 / 20.43 / 18.64 tok/s (short / after 2k / after 8k) against
31.91 / 34.77 / 33.82 without the drafter.

Its VRAM ([`dft2.md`](migration/results/dft2.md)): the draft context got the
target's physical batch (1024 tokens at 64k) and, with it, a compute buffer
that held fp16 copies of the head-512 layer's whole K/V. With a one-token
draft batch (`draft-fit-pad.patch`) and patch 167 the drafter uses 434 MiB at
64k instead of 939, and the fit pad is about 457 MiB instead of 1,098. On the
image with those two changes alone, the drafter won or tied at every depth,
headless and beside a 950 MiB desktop (short answers +11-14%).

On the shipped image, which also carries patches 163-166 (LLM-19), it no
longer pays after a prompt. 64k tag, one round:

| | short | after 2k | after 8k |
| --- | --- | --- | --- |
| headless, drafter off / on | 34.62 / 36.50 (+5.4%) | 38.76 / 36.85 (-4.9%) | 37.63 / 37.55 (-0.2%) |
| 950 MiB held, off / on | 32.52 / 33.77 (+3.8%) | 36.84 / 33.85 (-8.1%) | 35.31 / 34.42 (-2.5%) |

163 and 164 fuse the norms around each layer for a one-token batch; the
drafter's verify batch has two tokens and runs the unfused kernels, so the
path without the drafter gained 6-14% and the path with it did not. The
drafter ships off (`draft_num_predict 0` in both Gemma Modelfiles). Open:
extend 163's and 164's fused kernels to 2-4-token batches (the verify ubatch),
then measure the drafter again at every depth, headless and with a desktop.

Patch 196 ([`dv.md`](migration/results/dv.md), shipped in M3) does that: 116, 163 and 164
take 1-4 rows, one block per row, same bits. A Gemma verify step launches
1,028 kernels instead of 1,318 (a plain token 967), and generation with the
drafter on is 2.7-3.5% faster. Rule cells, drafter off / on (short / after 2k
/ after 8k), 2-4 clean rounds each:

| | short | after 2k | after 8k |
| --- | --- | --- | --- |
| headless 64k | 36.58 / 40.45 (+10.6%) | 41.95 / 44.03 (+4.9%) | 40.69 / 43.64 (+7.3%) |
| headless 32k | 38.45 / 42.62 (+10.9%) | 43.61 / 44.50 (+2.0%) | 42.13 / 46.60 (+10.6%) |
| 950 MiB held, 64k | 34.46 / 37.05 (+7.5%) | 39.30 / 38.50 (-2.0%) | 38.11 / 39.67 (+4.1%) |
| 950 MiB held, 32k | 35.70 / 39.49 (+10.6%) | 41.73 / 42.15 (+1.0%) | 40.42 / 42.98 (+6.3%) |

One cell still loses, so the drafter stays off. What is left of a verify
step's extra time is the CPU's: the union of two tokens' experts in the layers
whose experts sit in RAM, and beside a desktop the drafter's fit pad (about
457 MiB) comes out of the 64k tag's expert list.

### LLM-21: Qwen3.5 9B's MTP head through Ollama

The 9B's file carries an MTP head. On the shipped image through Ollama,
headless: short set 32.72 -> 43.34 tok/s (+32%), after a 2k prompt 32.31 ->
39.16 (+21%), after 8k 31.89 -> 45.66 (+43%), prompt reads 271.9 -> 252.8 and
263.4 -> 246.0 (-7%), peak VRAM 6,260 -> 7,148 MiB. Before patches 156-158 the
same head gained 2% ([`BASELINE.md`](migration/BASELINE.md): 31.89 against
31.41 on 6.4.4). The 9B Modelfile ships `draft_num_predict 0`; turning it on
trades 7% of every prompt read for a third more generation, a choice per use
rather than a kernel target. Its Modelfile comment ("gains only 2-3%") dates
from before 156-158. With 176-177 (mean of two rounds, headless): 36.30 ->
50.12 short (+38%), 35.77 -> 44.59 after 2k (+25%), 34.73 -> 49.90 after 8k
(+44%), reads -7% ([`mtok.md`](migration/results/mtok.md)). The head's first
long prompt used to add a VRAM step of about 400 MiB that the fit does not
plan: patch 106's fp32 weight copies, held once more in the head's own
context. Patch 186 shares one buffer per device (LLM-27). On the shipped image,
headless: 36.14 -> 49.48 short (+37%), 35.65 -> 44.55 after 2k (+25%), 34.80 ->
50.03 after 8k (+44%), reads 281.4 -> 260.7 and 273.8 -> 254.0 (-7%), peak
6,215 -> 6,762 MiB; beside 950 MiB of desktop VRAM it peaks with 565 MiB free
([`perf3.md`](migration/results/perf3.md)). The Modelfile still ships
`draft_num_predict 0`; the head is a user setting.

### LLM-22: chat-length prompts on MoE models

**Why.** A chat turn with a cached prefix reads 30-300 new tokens. At those
sizes a MoE prompt is bound by copying the selected experts to the card: a
41-token Qwen3.6 35B prompt takes ~816 ms, of which 366 ms are expert uploads
over PCIe, 255 ms kernels and 32 ms device-to-device copies from the MoE
cache's banks ([`ov.md`](migration/results/ov.md), rocprofv3 of the image
before patch 155, scaled to the unprofiled time). Patch 155 took 5-20% off
these prompts (MV-2).

**Offload threshold.** llama.cpp sends a batch's host-resident expert
matmuls to the card from 32 tokens up. A sweep of 8-512 token prompts with
offload on and off (headless; raw log not published) puts the break-even for
Gemma 4 at ~44 tokens with a cold cache and 20-28 tokens after a cached 2k
prefix, and for Qwen3.6 35B at 50-60 cold and 100-120 cached. The default 32
stays: a threshold of 64 would cost Gemma 4 20-25% at 48-64 tokens, while 32
costs the 35B 5-7% cold and 15% cached at 48 tokens, about 0.05-0.15 s on a
36-100 token turn. A per-model threshold of 96 for the 35B would save ~0.1 s
per turn: low priority.

**Options.**
- Card experts plus CPU misses for 2-100 token batches: the experts cached on
  the card run there, the rest on the CPU, with no expert copies over PCIe
  (estimate -25-30% at 16-48 tokens). Blockers: the cache's slot and CPU maps
  are built for one-token batches only (159 extends the fixed tables to 4);
  MUL_MAT_ID with -1 ids at 5 or more tokens reaches MMQ, whose ids helper
  leaves rows unwritten; the CPU half would be offloaded from 32 tokens unless
  pinned. Not bit-identical to the current path.
- With `ROC_CPU_WAIT_FOR_SIGNAL=1` the HIP runtime waits on the host before
  each SDMA copy, also after a previous copy on the same engine, which the
  engine orders by itself; skipping that wait would let a layer's copies queue
  ahead (needs its own check against the SDMA timeout that made the setting
  necessary).
- Patch 154 uploads 57% more bytes per prompt than b12734's own filtered copy
  (Gemma 4 2k: 20.86 against 13.29 GiB) for the long reads (LLM-6).

### LLM-23: residual queue evictions

**Why.** After MV-4, 6 of 132 benchmark requests still carried 1.0-1.2 s of
KFD queue eviction ([`hostmem.md`](migration/results/hostmem.md)); on the
shipped base 9 of 132, 3 of them in prompt reads (Gemma 4 2k twice, 8k once),
the rest in generation. Each comes with a burst of host compaction
(60,000-540,000 pages moved within 3 s). The pinned expert buffer is 98% huge
pages; the remainder that fell back to 4 KiB pages, and the small pinned
buffers, can still move, and any move evicts every queue of the process
through the userptr MMU notifier.

**Measured** (Gemma 4 through llama-server, headless; raw log not published):
the 6.4.4 stack stalls the same way (3 stalls of ~1.1 s in 26 minutes on a
host that had been up for days, the 10.2 base 3 in 24 minutes), so this is
not a gap of the move. A fresh boot shows no stall and no compaction at all.
With memory fragmented on purpose (a process that frees every other 4 KiB
page and churns them), 0 stalls without and 2 with
`GPU_PINNED_MIN_XFER_SIZE=1`, which is no fix. Faulting the buffer in and
collapsing it with `MADV_COLLAPSE` before registration did not get more huge
pages: the host could not supply them. Generation and reads are unchanged
when no stall hits (Gemma 4 31.5 tok/s short set, 461 / 432 tok/s 2k / 8k).

**Options.**
- Host settings (not shipped; root): `vm.compaction_proactiveness=0` stops
  the proactive compaction that moves the pages; mlocked buffers with
  `vm.compact_unevictable_allowed=0` keep compaction off them altogether.
  Whether either removes the stalls is not yet measured.
- At the source: a pinned host buffer that compaction cannot move without
  evicting the queues (ROCR or KFD), or a kernel that does not evict queues on
  a userptr page migration.

### LLVM-1: decode attention at head 256 and short context

Built for 10.2 with the shipped flags, patch 102's q8_0 decode attention is
23% slower than on 6.4.4 at head 256 with 6 query heads per K/V head and
1,024 keys (59.8 against 48.6 us) and 5% slower at 8 per K/V head and 8,192
keys; in the other cases at 8k-32k keys it is 11-22% faster
([`a8.md`](migration/results/a8.md) sections 4 and 7). 6 query heads per K/V
head is the shape of Qwen3.8 27B, no longer measured here; Qwen3.6 35B uses 8
at head 256, Gemma 4 2 at head 256 (sliding layers) and 8 at head 512. Not traced; compare the two compilers' code for
`<256, 6>` first.

### LLVM-2: attention tile kernels at head 256 and 512 under LLVM 24

llama.cpp's `flash_attn_tile` at head sizes 256 and 512 took 1.9x as long per
call with the stock 10.2 compiler as with 6.4.4's (rocprofv3, a Qwen3.8 27B
prompt): 6.4.4's HIP headers split the attention loop body into small
scheduling regions with their shuffle mask checks, 10.2 folds those away, and
the GCN scheduler keeps a schedule with a lower peak but far more registers
above the register file over the region, so the allocator spills more. LLVM
patch 0008 adds an opt-in rule that compares the summed excess when both
orders spill; it is off by default because it picks the worse order in other
libraries (Tensile, rocSOLVER), and llama.cpp's HIP build in the image turns
it on. Instructions per kernel, 6.4.4 / 10.2 default / 10.2 with the rule:
`<256,256,16,2>` 9,454 / 10,495 / 8,289, `<512,512,1,2>` 10,391 / 12,671 /
9,108, the latter's scratch instructions 2,410 / 3,979 / 1,630
([`a8.md`](migration/results/a8.md) section 3). On the card the rule made no
measurable difference (one of 44 attention cases moved by more than 4%), and
the prompt-size attention cases at head 256 and 512 run 1-5% faster than on
6.4.4 with or without it; the models' prompt attention at these head sizes
runs on patches 131 and 145. Left: time the tile kernels alone at the shapes
where the gfx803 kernels decline (patch 153's bounds) and with f16 caches.

### LLVM-3: Q2_K matrix kernel and the SLP vectorizer

llama.cpp's Q2_K matrix kernel at a 512-token prompt (m=4096, k=14336) takes
446 ms per call built with the stock 10.2 compiler against 165 ms with
6.4.4's: one horizontal reduction that SLP builds keeps the partial results
of four k-steps live together (scratch 860 -> 3,104 bytes per lane). LLVM
patch 0009 prices 16-bit truncations and bitcasts as gfx8 runs them (scratch
3,160 -> 1,636, 6.4.4: 1,204); the image's llama.cpp build goes further and
compiles without SLP (860). Both figures are compile-level; Q2_K has not been
timed on the card with either.

### LLVM-4: bf16 AbsMax/AbsMin reductions under LLVM 0009

PyTorch's `reduce_kernel<128,4>` for bf16 abs-max and abs-min (4 kernels)
grows from 48 to 52 VGPRs under 0009, which crosses gfx8's occupancy step
from 5 to 4 waves per SIMD; Half products (48 -> 50) and the AMP
`non_finite_check_and_unscale` (24 -> 28, 10 -> 9 waves) step down too
([`r3.md`](migration/results/r3.md)). These reductions are memory-bound, so
the loss should be small; not timed. Time them if bf16 reductions start to
matter (bf16 training).

### LLVM-5: smaller compiler leftovers

Static comparisons of llama.cpp's 7,343 kernels between the 6.4.4 and 10.2
compilers with the shipped flags ([`a8.md`](migration/results/a8.md) section
3), none timed alone:
- `mmid_f32_gemm` (patches 118 and 148, MoE prompt experts): +5%
  instructions, no spills.
- mmq Q8_0 at tile widths 96-128: spills gone, +13% instructions.
- mmvq Q6_K at 3-6 columns: one wave per SIMD less (batched decode).
- Patch 100's tile table: the Q5_K and Q6_K widths were re-measured under
  LLVM 24 and narrowed (Q5_K 31-41% faster at 64 columns, Q6_K 1-19% at
  48-127; [`p100.md`](migration/results/p100.md)); the Q2_K and Q4_K caps and
  the types left at the GCN table were not.
- The gfx803 prompt attention kernels at head 128 (+2%) and 256 (+1.5%).

### RT-2: base image leftovers

- Every torch process loads two OpenMP runtimes (Ubuntu's `libomp.so.5` for
  torch, ROCm's `libomp.so` for hipBLASLt's host library). No check showed an
  effect; whether one can go is open.
- rocFFT 10.2 ships no gfx803 kernels and compiles them at first use; persist
  its kernel cache in a volume or build rocFFT for gfx803.
- The SGEMM shim was timed on five GEMM shapes under the 10.2 compiler; the
  shapes the workloads issue (the shim's call log) have not all been re-timed.
- Patch 137 pads prompt GEMMs to whole tiles; at 4096 x 14336 with 752
  columns the matmul is 22% slower with it (23.6 -> 29.0 ms), because the
  shim's 64x128 tile loses 25-30% at k >= 12288 with 4096 output rows
  ([`b4.md`](migration/results/b4.md)). A k-dependent rule in the shim's tile
  choice (`gfx803_w2_pick_bn` in `patches/sgemm-shim-batched/gfx803_sgemm.h`)
  is the fix.

### LLM-6: MoE prompt processing

**On 10.2.** Through Ollama on the shipped image, Gemma 4 reads 2k / 8k
prompts at 460.9 / 412.5 tok/s and Qwen3.6 35B at 604.1 / 575.1 (6.4.4:
450.6 / 398.5-414.0 and 596.9 / 568.3). The prefetch of patches 108, 126 and
143 is patch 154 there, and patch 155 covers the short prompts (MV-2). The
rest of this section was measured on the 6.4.4 stack. Left: 154 uploads 57%
more bytes than llama.cpp's own router-filtered copy (Gemma 4 2k: 20.86
against 13.29 GiB), and the dense and expert GEMM rates below.

**Why.** The MoE models used most here (Qwen3.6 35B-A3B: 256 experts, top 8,
18.7 GiB of expert weights; Qwen3-Coder-Next: 512 experts, top 10, 43.6 GiB)
keep most experts in system RAM. For a batch of 32 tokens or more, llama.cpp
copies each layer's experts to the GPU (op offload) and runs them there with
mmq's MUL_MAT_ID kernel. Patch 106 does not apply to the experts: each expert
sees about batch x top-k / experts tokens (64 at a 2048-token batch), below
the 128 where fp32 cuBLAS beats mmq.

**Where the time goes.** A batch copies every layer's experts (about 20 GB)
over PCIe, once per batch, so a larger batch amortizes the copy; with
2048-token batches the prefetch slots (patch 154; 108 and 126 on 6.4.4) hide
it, so what is left is compute.
rocprof of a 13,513-token prompt of Qwen3.6 35B-A3B (experts in system RAM,
2048-token batches, llama-server, patches up to 132; 29.0 s, 26.2 s of GPU
kernel time):

| Part | Time | Share | Rate |
| --- | --- | --- | --- |
| Expert matmuls (patch 118's grouped fp32 GEMM, Q4_K and Q6_K) | 8.30 s | 32% | ~3.9 (Q4_K) and ~3.2 TFLOPS (Q6_K) |
| Dense fp32 GEMMs on the shim (patch 106), 2,670 calls | 8.63 s | 33% | 4.37 TFLOPS on average (37.7 TFLOP) |
| Prompt attention, head size 256 (patch 131) | 4.35 s | 17% | ~3.4 TFLOPS |
| DeltaNet recurrence (patch 117) | 0.83 s | 3% | |
| Copies, dequantization, everything else | ~4.1 s | 16% | |

The dense GEMMs at a 2048-token batch: projections with 8192, 4096 and 2048
rows (about 6 s) run at 4.2-4.4 TFLOPS each including their dequantization
and padded copies, near the shim's best tile; the 32-, 256- and 512-row ones
(about 0.9 s) at 0.5-3.2 TFLOPS. Nothing left here is a lever of more than
a few percent on its own: a faster main GEMM tile (BLAS-7) would move the
dense third, and the expert GEMM is bound by its staging (options below).

**Tail batches.** The last batch of a prompt (752 tokens of a 2,800-token
prompt) missed the shim's fast fp32 tile, which needs whole 128-column tiles;
patch 137 pads it, which helps dense models (Qwen3 8B 752 tokens 256 -> 267
tok/s) and leaves Qwen3.6's tail batch unchanged within noise, its time being
the expert GEMM (118).

**Options.**
- Done: patch 117 runs GATED_DELTA_NET for prompt batches with head size
  128 on a kernel in which two lanes hold a state column in registers and
  finish each dot product with one DPP add, with the token vectors staged
  in LDS (FINDINGS section 9). pp2048 at 2048-token batches: 361 -> 455
  tok/s (+26%); single-token decode keeps the old kernel. Mean KLD against
  CPU logits 0.0107 against 0.0104 with the old kernel, within the spread
  both GPU kernels show against the CPU.
- Done: patch 118 runs a prompt batch's expert matmuls (Q4_K and Q6_K, 16 or
  more tokens per expert on average, GCN4 only) as one grouped fp32 GEMM per
  call: tile list built on the GPU from the routing, no host sync, weights
  dequantized into LDS, activations fp32, 4 waves per 128x64 tile, split-K
  inside the tile for experts with few tokens. Per call 1.56-2.65x faster
  than mmq at the model's shapes; pp2048 450 -> 547 tok/s (+21%), pp512 234
  -> 275 (+17%). Closer to CPU logits than mmq (mean KLD 0.0097 against
  0.0107), because the activations are not quantized to 8 bits. Patch 119
  makes the expert reduction load all eight rows first (4.04 -> 1.17 ms per
  call, +2.6%, bit-identical). The per-layer expert copies over PCIe that
  this exposed are hidden by three prefetch slots (patch 154).
- Done: the prefetch (patch 108 on 6.4.4, part of 154 on 10.2) copies the
  next MoE layer's experts into a second device slot on a second stream while
  the current layer computes, with `HSA_ENABLE_SDMA=1` so the copy runs on
  the DMA engine (FINDINGS section 9; on 10.2 that engine needs the ROCR
  SDMA patch, MV-3). pp2048 at 512 / 1024 / 2048-token batches: 193 / 250 / 295 -> 243 /
  321 / 367 tok/s, against a 376 tok/s bound with no copies at all. At
  512-token batches the copy is still longer than the compute it hides
  behind (12 GB/s over PCIe).
- Expert matmuls through dequantization + fp32 SGEMM (patch 106's route,
  forced for every expert slice through llama.cpp's per-expert MUL_MAT_ID
  path, dev-only switch): slower, pp2048 with experts in system RAM 292 ->
  223 tok/s at 2048-token batches and 167 -> 122 at 512 (SDMA off in both).
  That path synchronizes with the host to sort tokens by expert and then runs
  a dequantization and a GEMM per expert, 256 of each per layer; patch 118's
  grouped kernel avoids both.
- Other tilings of patch 118's expert GEMM: measured, not a lever. Replayed
  on the routing of a real 2048-token batch (about 400 tiles of 64 tokens per
  call, 63% filled; half the experts get 16 tokens or fewer, the busiest
  about 1,000), patch 118 runs gate/up at about 3.9 TFLOPS and down at 3.2
  (Q6_K) to 4.1 (Q4_K). Per call, an 8x8-per-lane two-wave tile, the gfx803
  SGEMM's two-wave pattern, activations as scalar (SGPR) operands, two LDS
  buffers with one barrier per stage, weights shared across a lane quad
  through DPP (half the LDS reads, bit-identical) and three workgroups per CU
  all ran at 0.5-1.04x of it. Without its multiply-adds, or with half its
  LDS reads, the kernel takes the same time; without the dequantization
  (-23% gate, -32% Q6_K down) or the next stage's global loads (-25%) it does
  not. A stage is bound by its staging chain (global load latency,
  dequantization, LDS write, barrier), which two workgroups per CU hide only
  in part; a third costs more in cache pressure than it hides.
- MUL_MAT_ID tile choice for gfx803: measured, not a lever. Forcing every
  tile width from 8 to 64 for the expert matmuls (dev-only override) left
  pp2048 within noise: 171-176 tok/s at 1024-token batches for every width,
  238-257 at 2048.
- The PCIe link speed matters as much as any kernel. amdgpu's PCIe DPM can
  stay at its low level (2.5 GT/s x8) under load: `pp_dpm_pcie` then shows
  level 0 throughout a copy, a 512 MiB host-to-device copy runs at 3.4
  instead of 12.3 GB/s, and the same build's pp2048 (2048-token batches)
  falls from 367 to 247 tok/s. Generation barely changes. With the BIOS link
  setting on Auto the driver raises the link to 8.0 GT/s x16 for copy-heavy work
  (pp2048 at 2048-token batches then measures 364 tok/s) and leaves it at 2.5
  GT/s during training, which moves little data over the bus. Check
  `current_link_speed` / `pp_dpm_pcie` under load before comparing prompt
  numbers; switching transparent huge pages off for the process changed
  nothing.
- Done for the Qwen3.6 35B text entries: `num_batch` 2048 with the prefetch
  (2k-token prompt 142 -> 198 tok/s, about 2% slower generation). A
  13,511-token prompt takes 27.0 s with the 256k entry and 78.7 s with the
  library's `qwen3.6:35b` tag, which keeps Ollama's 512-token batches and so
  copies every layer's experts four times as often. The vision
  entry stays at 1024 (short image prompts gained nothing; generation 13.4 ->
  12.2). Qwen3-Coder-Next is unmeasured: it pins 51.5 GiB of the host's
  64 GB of RAM, too much beside a desktop and the other services.

**Verify.** test-backend-ops `MUL_MAT_ID` (the dev tree adds perf cases at
these models' expert shapes); llama-perplexity KL divergence against the CPU
backend; Ollama greedy output on qwen3.6:35b.

### RT-1: the cost of the vector-L1 invalidate

**On 10.2 (shipped).** The slot is needed only behind a kernel that can leave
a stale line, and in decode almost none can. `clr-gfx8-tc-producers-only-10.2.patch`
scans each gfx8 kernel's code once at load and puts the slot only behind
kernels with buffer, image or scalar-buffer instructions or calls, on every
queue until that slot has retired, and after the runtime allocates or maps
memory (off switch `CLR_GFX8_TC_PRODUCERS_ONLY=0`). Back-to-back tiny kernels
on 10.2: 4.80 us apart with a slot ahead of every dispatch, 3.36 us with none,
3.20 us with the rule. Through Ollama's arguments, headless: Gemma 4 +5.8-6.0%,
Qwen3.6 35B +8.2-8.7%, Qwen3.5 9B +3.6%, prompt reads level, the same text; the
stale-cache probes pass with it and fail with the fix off
([`launch.md`](migration/results/launch.md), [`r6.md`](migration/results/r6.md)).
The gfx803 mat-vecs that load through buffer descriptors (patch 156's paired
dots and the kernels built on them, 21-27% of a MoE model's decode dispatches)
were the last decode kernels that got a slot. Patch 168 sets word3 bit 27
(MTYPE_NC, the memory type of flat loads) in their descriptors, and since R7
the scan proves for every plain buffer load that its descriptor's word3 is an
MTYPE_NC constant on all paths from the kernel entry, counting a kernel
without the slot only when every such load is proven. Generation +0.7-2.6%,
the same bits ([`b27.md`](migration/results/b27.md),
[`r7.md`](migration/results/r7.md), [`m3.md`](migration/results/m3.md)).
Unlike setting the bit everywhere (below), a kernel the scan cannot prove keeps
its slot.

The rest of this section was measured on the 6.4.4 stack, where the slot went
ahead of every dispatch.

**Why.** The rebuilt `libamdhip64` publishes a PM4 `ACQUIRE_MEM` packet in an
AQL ring slot of its own before every kernel dispatch, which fixes the stale
vector L1 behind several silent wrong answers (FINDINGS section 4).
Back-to-back empty kernels take 4.3 us each with it and 2.65 us without, in
streams and in replayed HIP graphs alike, and a 4096-block kernel pays the
same 1.5 us. That is ~2.4 ms of an MoE token (~1,450 dispatches, ~6%; LLM-8
shows the drop), 2.3-2.7% of dense decode and ~2.4 ms of an fp16 SD 1.5 step
(~1,430 dispatches, under 1%). FINDINGS measured the L1 alone, L1 plus scalar
cache, and the L2 write-back plus invalidate pair at about the same decode
cost, so the cost is the extra packet, not the cache work.

**Measured.** The slot itself is the cost. With the packet varied through
run-time switches in a test build of `libamdhip64`, an empty-kernel dispatch
costs 4.27-4.30 us whether the slot carries the shipped `ACQUIRE_MEM`
(vector L1 and scalar cache), the vector L1 bit alone, a poll interval of 1
instead of 0xA, or no `ACQUIRE_MEM` at all with the L1 action moved onto the
`RELEASE_MEM` that retires the slot; without the slot it costs 2.65 us. ROCr's
gfx8 protocol for PM4 in an AQL ring needs that `RELEASE_MEM` to advance the
read index, and the AQL dispatch and barrier packets' own acquire scopes are
what the firmware ignores, so no packet the dispatch already publishes can
carry the invalidate.

**Ruled out.** The packet can go only if no line can survive a dispatch
boundary some other way. Only lines that a buffer instruction fetched through a
descriptor with word3 bit 27 clear survive (FINDINGS section 4), and the two
ways to rule them out were measured:

- Bit 27 in every gfx8 buffer descriptor. Built for Tensile (one function sets
  every assembly kernel's descriptor): the rocBLAS probe passes 727 of 727 cases
  with the packet off, at no measurable cost inside a kernel. MIOpen needs the
  same change in about twenty kernel files and a new kernel-cache name. But
  correctness then rests on no kernel ever building a descriptor without the
  bit. A scan of every gfx803 code object in the images found two that do, one
  of them this repository's own attention backward kernel. Nothing would catch
  the next one, and a miss returns wrong numbers without an error.
- An invalidate at every kernel's entry (`s_dcache_inv` and `buffer_wbinvl1`).
  `s_dcache_inv` costs about nothing on small grids and streaming kernels and
  3.5 us on an empty kernel of 16k waves. But it needs a compiler change, the
  assembly kernels of Tensile and MIOpen edited, and every library rebuilt, and
  it covers no precompiled code.

Neither is worth ~6% of MoE decode against a silent wrong answer, so the packet
stays; the 10.2 rule above keeps it and skips it only where no line can be left.

**Options.** Fewer dispatches: every fusion in LLM-5 and LLM-8 saves 4.3 us,
not 2.65.

**Verify.** FINDINGS section 4's table (the rocBLAS probe's 511 cases, the
MIOpen reduce shapes, the small sgemm loops, `SOLVE_TRI`) with the change,
and the empty-kernel timing.

### LLM-5: dense decode above the bandwidth bound

Measured on the 6.4.4 stack (llama.cpp b11232); Qwen3 8B is not part of the
10.2 measurements. The dense model measured on 10.2, Qwen3.5 9B (all on the
card), generates 36.14 tok/s through Ollama on the shipped image against
31.41 on 6.4.4; no breakdown of its token exists.

**Why.** Qwen3 8B Q4_K_M (4.86 GiB of weights besides the embedding table)
generates 27.81 +- 0.09 tok/s at a 5120-token context depth (35.96 ms per
token) and 31.16 +- 0.09 tok/s (32.09 ms) at zero depth. The 5120-token
context adds 3.87 ms per token. Reading the weights and the q8_0 KV cache at
the ~225 GB/s that q8_0 and f16 single-token matmuls reach takes 23.4 ms
(21.6 ms for 4.87 GB of weights, 1.8 ms for 0.40 GB of cache), ~12.5 ms less
than the wall time. The figures in this section predate the stale-L1 fix
(about 1.65 us more per dispatch) and patch 111 (LLM-9).

**Bandwidth measurements.**
- **Weights:** 4.87 GB per token (the 5.218 GB model file minus the 0.35 GB
  Q4_K token embedding table, of which one row is read). `mul_mat_vec_q`
  takes 24.54 ms per token (17.76 ms Q4_K across 162 launches, 6.77 ms Q6_K
  across 19 launches), ~198 GB/s: 2.9 ms above 225 GB/s.
- **KV cache:** 36 layers x 8 KV heads x 128 channels x 2 tensors x 5120
  tokens x 1.0625 bytes = 0.40 GB, 1.8 ms at 225 GB/s. Flash-attention
  decode takes 4.42 ms per token (4.19 ms `flash_attn_gcn4_decode_q8_0`,
  patch 102's kernel, across 36 launches; 0.23 ms
  `flash_attn_combine_results` across 36), ~90 GB/s effective, 2.6 ms above.

**Where the time above the bound goes.** Without HIP graphs under profiling,
wall time is 37.16 ms per token (26.91 tok/s), kernel execution sums to
34.07 ms, and idle between kernels is 3.09 ms (8.3%) across 834 launches per
token:

| Component | Time/token | Launches/token | Mean | Role |
| --- | --- | --- | --- | --- |
| `flash_attn` decode above the KV read | 2.6 ms | 36 | 116.3 us | ~90 GB/s effective against ~225. |
| `mul_mat_vec_q` above the weight read | 2.9 ms | 181 | 135.6 us | ~198 GB/s against ~225; without integer dot instructions the K-quant dot products are ALU sequences. |
| `mul_mat_vec_f` (attn_v) | 2.38 ms | 36 | 66.0 us | Unquantized F16 `blk.*.attn_v.weight` [4096 x 1024] in all 36 layers (8.4 MB/layer, 302 MB/token) at ~127 GB/s; 1.34 ms at 225 GB/s. |
| Small kernels (<10 us mean) | 2.97 ms | 581 | 5.1 us | Fixed launch and tail latency across 6 small-kernel families. |
| Residual idle between kernels | ~1.9 ms | - | - | 3.09 ms idle without graphs, reduced by 1.2 ms when HIP graphs are enabled. |

The small-kernel total (2.97 ms across 581 launches) breaks down into:
- `rms_norm_f32`: 73 launches, 0.65 ms (mean 8.9 us)
- `quantize_q8_1`: 181 launches, 0.65 ms (mean 3.6 us); patch 111 now
  converts an input shared by several products once
- `rms_norm_mul_rope_f32`: 72 launches, 0.55 ms (mean 7.7 us)
- `k_set_rows_quant`: 72 launches, 0.52 ms (mean 7.2 us)
- `fwht_cuda`: 144 launches, 0.35 ms (mean 2.4 us)
- `flash_attn_combine_results`: 36 launches, 0.23 ms (mean 6.5 us)

KV Hadamard rotation (144 `fwht_cuda` launches rotating Q, K, V, and attention
output) costs ~0.2 ms per token: generation measures 27.58 tok/s with rotation
enabled versus 27.75 tok/s with `LLAMA_ATTN_ROT_DISABLE=1`.

**Levers and expected gain** (estimates, unmeasured; the GPU part of an MoE
token runs the same kernels, LLM-8).
- **K-quant decode kernels:** patches 103 and 104 took them from 127-165 to
  ~198 GB/s; the rest to ~225 GB/s is ~2.9 ms per token.
- **Flash-attention decode** (patch 102's kernel): 2.6 ms above its KV read at
  5k depth, more at longer contexts, the case of a coding agent's prompts.
- **`mul_mat_vec_f` on small matrices:** 127 GB/s on `attn_v` against 222-229
  GB/s on large f16 matmuls, ~1 ms per token; the same kernel runs an MoE
  model's fp32 router. Requantizing `attn_v` to q8_0 (~160 MB) would save
  ~1.5 ms instead, but it changes the model file and its numbers, which is
  the model's choice and not a kernel fix.
- **Kernel fusion:** each launch costs at least 4.3 us (the card table). The
  candidates are `rms_norm` with `set_rows` (217 launches, 1.72 ms), `fwht`
  with rope/set_rows (144 launches, 0.35 ms) and the split-K combine at this
  depth (36 launches, 0.23 ms); fusing about a third of the small-kernel time
  saves ~1 ms.

### LLM-8: MoE generation with experts in system RAM

**On 10.2.** Qwen3.6 35B-A3B through Ollama on the shipped image (32k
context, hot list through llama.cpp's MoE cache): 40.58 tok/s short set,
45.63 after a 2k prompt (6.4.4: 36.19, 37.97); 35.44 and 38.24 before the
runtime slot change (RT-1) and patches 170-186 (175 is LLM-25). The breakdowns below were
measured on the 6.4.4 stack. Of the patches they credit, 111-113, 115, 119,
122, 133 and 135 are ported to b12973; 114 was dropped because b12973 reads
recurrent states in place itself; 116 is ported and fires on 39 of 40 layers
(LLM-18); 120, 121, 123-125 and 134 were written for b11232 and are kept
unported in `patches/ollama/unapplied/`, each needing a port and a new
measurement.

**Where the time goes.** Qwen3.6 35B-A3B Q4_K_M, all experts in host memory
(`-ncmoe 99 -lm none`), llama-bench tg64: 25.58 +- 0.95 tok/s, 39.1 ms per token.
The figures in this section were measured before the stale-L1 fix and before
patches 111 and 112. The same benchmark (tg128) measured 24.0-24.2 tok/s with
the fix, a difference that matches 1.65 us on each of the ~1,450 dispatches of
a token (~2.4 ms, RT-1); 24.5-24.6 with 111 added; and 25.2-25.7 with 112
(SDMA off and on).

**Current budget.** With patches 111 and 112 a token takes 39 ms (25.6 tok/s,
llama-bench, page cache dropped first): CPU experts ~16.7 ms, GPU kernels ~12
ms, ~1,425 dispatches at ~4.3 us each (~6 ms, ~1,064 of them on the critical
path), hand-offs ~3 ms. Patches 113-116 remove up to 300 dispatches and a
2 MiB state copy per DeltaNet layer: 25.60 -> 27.51 tok/s. Patches 120-122
remove 230 more, bit-identical: the DeltaNet gate math inside the recurrence
kernel and the gated norm with its q8_1 quantize (+0.9% together), and one
launch for the projections that share a quantized input (+2.0%). Patches
123-125 remove 90 more: the two L2 norms as one launch, the q8_0 KV cache's
Hadamard transforms folded into rope, set_rows and the output gate, and the
gate read in place (+0.7%). Patches 133-135 take about 0.8 ms of GPU time
out of the token with the same bits out: reductions through DPP instead of
`ds_bpermute` (top-k 14.9 -> 12.2 us), four DeltaNet state columns per wave
(34.6 -> 23.4 us per layer) and the fp32 router's loop unrolled (20.5 ->
17.6 us); through Ollama, generation medians 28.4 -> 29.2 tok/s. Patch 116's
MoE tail kernel takes 13.3 us per layer on one CU: run with one expert
instead of eight it takes 8.9, so the experts' loads are 4.4 us and the rest
is a single block's norm and quantize (a plain 1024-thread rms_norm takes
6.6). Unrolling the expert loop and keeping h in registers both made it
slower; a multi-block version needs the row's sum of squares across blocks
(another dispatch or a grid barrier) and is worth at most ~0.3 ms per token.
Still open: RMS norm with the multi-section rope (a fusion built for it
found no matching node chain on the card).

Placement and threads, measured (llama-bench, all shipped patches): keeping
6 layers' experts in VRAM (`-ncmoe 34`) gives 28.3 tok/s against 25.9-26.0
with every expert in RAM (+9%), 8 layers no more; llama.cpp's fit, as Ollama
runs it, already keeps 8-9 layers resident when the VRAM is free, and none
when another GPU process holds ~3 GB. Strict pinning of the 8 CPU threads
(`-C 0xff --cpu-strict 1`) drops generation to 20.5 tok/s and the AVX2
repacked expert layout (`--no-host 1`) gains nothing; the unpinned default
stays. HIP graphs cost 1-3% here
(llama-bench 27.51 -> 27.93 tok/s with them off) and 7% with hot experts
(LLM-12); the Ollama image runs with them off. The tables below are from the
earlier profile.

| Part | Per token | How it was measured |
| --- | --- | --- |
| CPU expert matmuls | 17.2 ms | GGML_SCHEDTIME split timer (568.0 ms over 33 tokens); 0.56 GB of Q4_K expert weights per token is ~33 GB/s, reaching ~80% of the practical DDR4-2800 read ceiling (39-41 GB/s). At most ~3.5 ms/token is recoverable on the CPU side. |
| GPU splits (attention, DeltaNet, router, shared expert, output head) | 16.22 ms | Pure GPU kernel execution (1454 launches per token under rocprof, 38.2% of wall time). The split timer reports 27.0 ms for ROCm0 compute because it synchronizes before and after each split, including queue and barrier wait. |
| Hand-offs and idle gaps | 25.3 ms | GPU idle time (59.7% of wall time), dominated by 40.3 gaps of 0.1-1 ms totaling 17.60 ms (avg 0.44 ms per layer), where the GPU waits for the CPU expert split. Input H2D copies average 13.7 us across 41 calls (0.56 ms). |

What does not change it: CPU threads (4: 21.6, 8: 23.7, 12: 23.0, 16: 18.6
tok/s), the thread pool's polling (`--poll` 0/50/100), HIP graphs (on: 23.4,
off: 24.0; they are captured once per split and replayed, 2523 replays to 71
captures; see the current budget above), `ROC_ACTIVE_WAIT_TIMEOUT` (100 to 10000 us), and disabling transparent
huge pages. Transparent huge pages for the expert buffer (madvise) are
untested.

**Synchronizations.** Before patch 112, which makes the next split wait on an
event instead of the whole stream, the workload issued 183
`hipStreamSynchronize` calls per token (20,000 recorded synchronizations over
109 tokens; over 33 tokens under tracing, HIP API calls include 6046
`hipStreamSynchronize`, 1723 `hipEventSynchronize` and 6009
`hipMemcpyAsync`). Total synchronization wait time is 19.7 ms per token,
attributed as follows:

| Call site | Calls/token | Mean wait | Time/token | Role |
| --- | --- | --- | --- | --- |
| `ggml_backend_cuda_synchronize` after `tensor_get_async` | 39.9 | 407.1 us | 16.23 ms | CPU waiting for preceding GPU split output to consume in CPU experts (needed data). |
| `ggml_backend_sched_synchronize` at token end | 1.0 | 2296 us | 2.30 ms | Waiting for logits D2H transfer (needed data). |
| Buffer set tensor path (`tensor_copy` fallback) | 41.9 | 23.1 us | 0.97 ms | Synchronous H2D copy of CPU split results back to GPU. Candidate for async stream ordering. |
| User input tensors (tokens, positions, masks) | 7.0 | 16.4 us | 0.115 ms | Small host-to-device inputs. |
| Redundant stream synchronizations (4 call sites) | 93.8 | 0.3-1.1 us | 0.06 ms | Idle-stream syncs: 42.9 at 1.09 us, 42.9 at 0.30 us, 7.0 at 0.42 us, 1.0 at 0.9 us. |

Of the 19.7 ms synchronization wait, 18.5 ms is the CPU waiting for GPU compute
to complete. Removing every redundant synchronization recovers only 0.06 ms
per token (0.15% of token time).

**GPU kernels by shape.** Under tracing without graphs, kernel execution
per token is:
- `mul_mat_vec_q`: 8.53 ms across 271 launches
- `mul_mat_vec_f`: 1.07 ms
- `rms_norm`: 0.97 ms across 191 launches
- `gated_delta_net`: 0.86 ms
- `quantize_q8_1`: 0.83 ms across 271 launches
- `get_rows`: 0.65 ms
- `bin_bcast`: 0.60 ms across 140 launches
- `topk_moe`: 0.57 ms
- `flash_attn` decode: 0.41 ms
- `cpy`: 0.29 ms

Large weight matrices run near memory bandwidth: the output head (248320 x 2048
q6_K) takes 2.09 ms (~200 GB/s) and 8192 x 2048 takes 63 us (150-220 GB/s).
Small shared-expert matrices do not: 2048 x 512 (down) takes 22 us (~27 GB/s)
and 512 x 2048 (gate, up) takes 15 us (~40 GB/s). Small-matrix variants (more
rows per workgroup) or combining gate and up could recover an estimated
1.5-2 ms per token (3-5%); the fp32 router (256 x 2048 at 21 us) about 0.5 ms
more.

**Levers.** Removing redundant synchronizations is not a lever (~0.06 ms/token).
Converting the synchronous CPU-to-GPU return copy (0.97 ms) to asynchronous
stream ordering bounds recoverable time to 0.97 ms (estimate ~0.5 ms). The token
decomposes into ~17 ms GPU compute, ~17 ms CPU compute, and ~8 ms serial
hand-off. Within a layer only the shared expert is independent of the routed
experts: attention and the router feed them, and the next layer needs their
sum. Patch 112 (FINDINGS section 9) runs the shared expert while the CPU
computes the routed experts, which reaches the bound measured by leaving the
shared expert out (tg128 24.6 -> 25.6 tok/s with SDMA, Ollama 25.3 -> 26.2).
Overlap across tokens is not possible in single-sequence generation. The
shared expert's small matrix-vector products above now run behind the CPU
split (about 80 us against 440 us per layer), so their speed no longer
counts; the fp32 router (~0.5 ms per token) and attention still do. What is
left is that kernel time, the hand-offs, and the CPU experts' own speed (at
most ~3.5 ms). The GPU split's kernels are LLM-5's (mmvq, rms_norm,
quantize_q8_1, `mul_mat_vec_f` for the router), so its levers apply here too,
and each of the ~1,450 dispatches pays the invalidate of RT-1. The CPU experts
are llama.cpp's generic CPU kernels, not gfx803 code.

### SD-10: fp16 GroupNorm/SiLU and GEGLU in the node

**Why.** The node's GroupNorm (with SiLU) and GEGLU kernels take fp32 inputs
only (`tools/gfx803_norm.py` and `tools/gfx803_geglu.py` fall back to PyTorch
otherwise), and ComfyUI runs the UNet in fp16 on this card, so its default
path fuses only the attention. GroupNorm, LayerNorm and SiLU are 10 ms (3%)
of the fp16 step, and GEGLU's split, GELU and product are part of the ~38 ms
of elementwise kernels, norms and casts. At fp32 the same kernels measured
1.0-1.35x (GroupNorm) and 1.6-1.7x (GEGLU) against PyTorch.

**Approach.** fp16 loads and stores with fp32 arithmetic in both kernels (the
norm keeps its float64 accumulation). Expected: a few ms per step, plus
fewer dispatches; unmeasured.

**Verify.** Against CPU float64 with fp16 inputs over the SD 1.5 and SDXL
shapes, and a ComfyUI image against the previous build.

### SD-11: ComfyUI time outside the UNet

Measured on the 6.4.4 stack.

**Why.** A warm 20-step SD 1.5 image at 512 px took 8.5 s with the node, of
which the 20 UNet steps were 6.8 s. The rest was the text encoder, the VAE
decode, the model moves of `--lowvram` (the comfyui image's default) and
ComfyUI's own work, in unknown shares.

**Measured** (the service's server in a container, a txt2img workflow sent to
its API, node times from its WebSocket events; 20 and 2 steps, which
separates the per-step from the fixed cost; warm images, new seed and prompt
each):

| Flags | Image | Per step | Fixed | Text encoder | VAE decode |
| --- | --- | --- | --- | --- | --- |
| `--lowvram` (the service) | 8.45 s | 0.347 s | 1.51 s | 0.33 s (CPU) | 0.93 s |
| none (normal VRAM) | 8.28 s | 0.345 s | 1.38 s | 0.12 s | 1.00 s |
| `--highvram` | 7.77 s | 0.344 s | 0.89 s | 0.11 s | 0.69 s |
| `--gpu-only` | 7.63 s | 0.345 s | 0.73 s | 0.07 s | (async) |

The UNet steps cost the same in every mode. With `--lowvram` this ComfyUI
runs the text encoder on the CPU, and every mode but `--gpu-only` moves the
VAE and text encoder in and out of VRAM for each image; keeping them
resident saves 0.7-0.8 s of an SD 1.5 image. In `--gpu-only` mode a node
returns before its GPU work ends, so the VAE and preview times absorb the
sampler's tail; only the image totals compare. SD 1.5 fits fully resident
on 8 GB; SDXL's UNet (~5 GB) beside its two text encoders does not, so the
flags remain the user's choice per model. These decode times are fp32; with
the image's `--fp16-vae` (SD-12) the SD 1.5 decode takes 0.38 s.

### SD-12: SDXL VAE decode

Measured on the 6.4.4 stack; the 10.2 comfyui image keeps `--fp16-vae`.

**Why.** Decoding a 1024 px SDXL latent took 12.2 s at fp32 and 24.6 s at
bf16 when tiled, against ~55 s for the 20 UNet steps. With `--bf16-vae` the
convolutions run on im2col GEMMs (there is no bf16 Winograd and no bf16 shim
tile), and ComfyUI falls back to tiled decoding when the regular decode runs
out of memory. Without a flag this ComfyUI decodes in fp32 on gfx803.

**Measured** (the service's server, an SDXL checkpoint whose
built-in VAE is the fp16-fix SDXL VAE, 1024 px, `--lowvram
--use-split-cross-attention`, warm runs):

| VAE dtype | Decode | Peak card VRAM |
| --- | --- | --- |
| fp32 (ComfyUI's choice without a flag) | 14.3 s: the regular decode runs out of memory every time, then ComfyUI tiles | 7.1 GiB |
| fp32, `VAEDecodeTiled` at 512 px tiles | 10.1 s | 7.1 GiB |
| `--bf16-vae` | 27.4 s (tiled after the same failure) | 7.0 GiB |
| `--fp16-vae` | 3.3-3.5 s, untiled, no failure | 7.8 GiB |

The fp32 path loses about 4 s per image to the failed untiled attempt and the
smaller fallback tiles. The fp16 decode of the same weights differs from it
by PSNR 38.1 and 45.5 dB (same seeds, mean difference 0.8-2.0 of 255): fine
texture grain and sub-pixel edge positions, part of it the fp32 path's tile
seams; side by side the images cannot be told apart. It peaks within a few
hundred MiB of the card's 8 GiB, so with less VRAM free (a desktop playing
video) it tiles too.

**Shipped.** The comfyui image starts ComfyUI with `--fp16-vae`. The flag
applies to every VAE ComfyUI loads:

- SDXL checkpoints that carry the fp16-fix SDXL VAE (many community
  SDXL checkpoints do; compare the checkpoint's `first_stage_model.*`
  tensors with the VAE file) decode in fp16 with no workflow change.
- The original SDXL VAE overflows fp16 and decodes to an all-black image. A
  checkpoint that carries it needs an fp16-fix SDXL VAE (for example
  madebyollin/sdxl-vae-fp16-fix) loaded with a Load VAE node, or the
  container started with `--fp32-vae` in place of `--fp16-vae`.
- SD 1.5's VAE decodes a 512 px image in 0.38 s instead of 0.99 s, within 2
  of 255 of the fp32 result (PSNR 62-64 dB).
- VAEs of other model families (Flux, Qwen-Image, video VAEs) are untested
  in fp16 here.

### SD-2: Winograd F(4x4, 3x3)

F(4x4, 3x3) needs 2.25 multiplies per output against F(2x2, 3x3)'s 4, so the
GEMM part of an fp16 SD 1.5 step (~100 ms of the convolutions' 127) would
shrink by ~44%. Per output the transformed input and output shrink as well,
36 values per 16 outputs against 16 per 4; only the filters grow, to 6x6
tiles from 4x4 (2.25x), and the filter transform runs on every call (17 ms
per step now, ~38 ms at 6x6). Estimate for an fp16 SD 1.5 step: GEMM ~100 ->
~57 ms, input and output transforms 9 -> ~5 ms, filter transform 17 ->
~38 ms, about 25 ms (7%) saved; more at SDXL, where the GEMM's share is
larger. Two unknowns can shrink it. The GEMMs get a quarter as many rows
(512 at the 64x64 latent with CFG, 8 at 8x8), which runs less efficiently,
so the small latents may stay on F(2x2). And the transform coefficients
(up to 5 in the input transform, 8 in the output) amplify rounding, most of
all with fp16 storage of the transformed tiles.

MIOpen's own F(4x4) solvers (`ConvMPBidirectWinograd<4, 3>`) run gfx9
assembly transforms, so the route is extending this repo's
`ConvHipWinogradF2x3` (`winograd-f2x3-hip-gfx803-10.2.patch`) to 6x6 tiles. Before
touching MIOpen: time the shim's GEMMs at F(4x4)'s shapes, time the three
transforms in a standalone kernel, and measure the error against CPU float64
on every SD 1.5 conv shape at fp16 and fp32. Independent of SD-7.

### TRAIN-3: where a training step goes

Measured on the 6.4.4 stack. On 10.2 the step reads 2.50-2.60 s
(`tools/train_ab.sh`, warm MIOpen database); no breakdown was taken there.

**Why.** The fp16 step is about 2.5 s (512 px, 4 accumulated images,
gradient checkpointing). SD-8 took attention out of the picture, and the
split between the forward, the checkpointed recompute, the backward, AdamW
and data loading was not recorded. The fp16 NT GEMMs of the backward (26% of
the GEMM FLOPs at 384 px) run on the older 16x16-thread tiles: the one- and
two-wavefront tiles of BLAS-7 serve fp16 batched NN and TN only.

**Measured** (`gfx803-train` on the Sherlock set, CUDA events around sd-scripts'
UNet forward, accelerate's backward and AdamW's step, steady steps after
MIOpen's per-bucket Find; per optimizer step of four images): UNet forwards
0.79 s, backwards 1.70-1.73 s (each includes the checkpointed recompute of
its forward, so the backward proper is about 0.9 s), AdamW 5 ms, host time
from one step's end to the next forward 33 ms; the remaining ~0.15 s of a
~2.65 s step is the frozen text encoder and the loss. The step is GPU work
in the UNet's forward and backward; the optimizer and data loading are
negligible. A step that meets a new bucket size spends 6-8 s more in MIOpen's
Find (backward 8-10 s). Next: the shim's call log
(`GFX803_SGEMM_SHIM_VERBOSE`) for one step's GEMMs by layout and shape, to
size the NT share against the convolutions.

### BLAS-7: shim GEMM efficiency at SD shapes

Measured on the 6.4.4 stack. The shim is the same source on 10.2, built with
LLVM 24; `blas4.py`'s largest shape (10240x512x1280) runs at 4.02 TFLOPS in
fp32 and 5.04 in fp16 there, against 4.08 and 4.88 on 6.4.4. One fp32 kernel
lost up to 93% under LLVM 24 at small m and large k until its interior loads
were rewritten (MV-9).

**Why.** The shim's GEMMs were 202 ms (57%) of an fp16 SD 1.5 step before the
two-wavefront TN tile: about 917 GFLOP at ~4.5 TFLOPS on average, about two
thirds of the card's FMA peak and three quarters of the ~6.2 TFLOPS it
sustains under its power limit.
Each further 0.5 TFLOPS on average is about 25 ms per step, and training's
GEMMs gain as well.

**Where.** `patches/sgemm-shim-batched/gfx803_sgemm.h`. The step's
GEMMs, from the shim's call log (`GFX803_SGEMM_SHIM_VERBOSE` over the
profiled steps only, so MIOpen's Find calls are excluded): TN linears
(m = 320/640/1280, n = 154 to 8192, k = 320 to 5120), the Winograd solver's
strided-batched NN GEMMs (batch 16, m = 32 to 2048, n = k = 320 to 1280), and
1x1 convolutions as batch-2 NN GEMMs (m = 64 to 4096).

**Done.** Two dispatch rules had been tuned on fp32 operands only. Single-
float B staging for TN with K >= 2048 lost to float4 B at fp16 (SD 1.5's
feed-forward output projections, 1280x512x5120: 2.1 -> 3.5 TFLOPS;
640x2048x2560: 2.8 -> 4.3), and the 64x64 tile lost to the 32x32 tile at
fp16 for M = 32 (the Winograd GEMMs at the smallest latent:
16 x 32x1280x1280 0.86 -> 0.63 ms, k = 2560 2.33 -> 1.46 ms). Both now apply
to fp16 only; every tile and staging accumulates in the same order, so
outputs are bit-identical. fp16 SD 1.5 step 415 -> 399 ms.

The fp16 tiles widened each operand to fp32 right after its global load. The
compiler then waits for that load (`s_waitcnt vmcnt(0)`) inside the fetch,
one load at a time, before the slice's multiply-adds start, so every K slice
paid four or five memory round trips that nothing overlapped. The values now
stay fp16 in registers until the next slice's LDS store, and the loads stay
in flight during the multiply-adds as they do at fp32. A one-wavefront tile
(`gfx803_w_kernel`: 64x64, an 8x8 block per thread, no barriers) takes the
fp16 strided-batched NN calls with batch >= 8 and M >= 512, the Winograd
solver's GEMMs at the larger latents (SDXL 8192x320x640 b16: 13.6 -> 9.8 ms).
Outputs are bit-identical to the previous kernels on 478 cases (all layouts,
odd sizes, padded leading dimensions, offset pointers, batches, the SD
shapes). GEMM time over the shim call logs, fp16: SD 1.5 707 -> 620 ms,
SDXL 2426 -> 2120 ms; fp32 unchanged. fp16 UNet step: SD 1.5 392 -> 360 ms
(457 -> 395 ms without the node, whose split attention also runs batched
GEMMs), SDXL 3.34 -> 2.98 s.

A two-wavefront tile (`gfx803_w2_kernel`: 64x128, 128 threads, each
wavefront a 64x64 half with 8x8 per thread, sharing the A piece) takes fp16
TN calls with whole tiles and at least three rounds of tiles over the CUs
(M/64 * N/128 * batch >= 3 * 4 * CUs). In TN both operands are contiguous in
K, and the one-wavefront tile's 8-deep pieces read 16 bytes of each 64-byte
line, so L2 delivers each line up to four times; a wider fetch in one
wavefront does not fit (two pieces at a time already take 127 VGPRs). The
two wavefronts share a 16-deep slice's fetch, hold the next slice in 12
VGPRs while multiplying the current one out of one 12 KiB LDS buffer, and
synchronize twice per slice; each barrier's drain of outstanding loads
comes after a whole slice of multiply-adds. SDXL's large linears, timed at
sustained clocks: TN 10240x2048x1280 12.4 -> 10.2 ms (4.3 -> 5.3 TFLOPS);
in short timings at the boost clock 5120x8192x640 13.9 -> 10.1 ms and
2560x8192x320 2.84 -> 2.37 ms. Bit-identical on the 478 cases with
the tile forced on every call it supports, and on 25 more with K a multiple
of 16 but not 32, padded leading dimensions, offsets and batches. fp16 UNet
step: SDXL 2.98 -> 2.84 s, SD 1.5 359 -> 355 ms.

The same tile takes fp32 TN calls under the same rule. At fp32 a 16-deep
slice holds 24 VGPRs of next-slice values and spills 52 bytes per lane
(8192x2048x2048 at 2.1 TFLOPS), so fp32 slices are 8 deep: the same 32
bytes per row as fp16, float4 loads, 124 VGPRs, no scratch. Best of three
alternating runs against the 64x64 tile, random data: llama.cpp's prompt
GEMMs (rows padded by 16 floats) 4096x2048x2048 8.62 -> 7.61 ms,
2048x2048x4096 8.04 -> 7.42, 2048x2048x512 1.03 -> 0.93; SD's fp32 linears
10240x512x1280 3.21 -> 2.62, 5120x2048x640 3.01 -> 2.57, 2560x8192x320 3.21
-> 2.87, 10240x2048x1280 13.70 -> 11.86. Outputs whose columns lie a
multiple of 32 KiB apart stay on the 64x64 tile: a store instruction of the
two-wavefront tile covers 8 columns, all then in one DRAM channel, and
8192x2048x2048 took 19.0 ms against 17.6 (14.0 ms with the stores removed,
the same as at 8064 and 8320 rows; 14.7 ms with the columns 16 floats
further apart, which llama.cpp patch 127 arranges). Bit-identical to the
previous shim on the 478 cases and 16 more at llama.cpp's shapes, with the
rule and with the tile forced on every call it supports. Qwen3.6 35B-A3B
pp2048 (llama-bench, experts in RAM): 584 / 574 -> 603 / 592 tok/s with the
desktop busy, and with patch 127 on top 602 / 602 -> 616 / 615.

SDXL's 1280-wide linears have too few 64x128 tiles for that rule (320 for
1280x2048). They take the same kernel at 64x64 (`gfx803_w2_pick_bn`): twice
the tiles, 8x4 outputs per thread, 77 VGPRs and three wavefronts per SIMD,
from two full rounds of its six slots per CU (12 x CUs tiles) on. TN
1280x2048x1280 (372 calls per step) ran 1.34 -> 1.19 ms, SD 1.5's
320x8192x320 0.334 -> 0.317; 640x2048x640 (320 tiles) and 1280x512x1280
(160) ran 1.5% and 2.3% slower and keep the 64x64 tile.

Row strides that are a multiple of 1 KiB camp on DRAM channels (8 channels
of 256 bytes, the channel picked by address bits 8-10): rows a multiple of
2 KiB apart put every row a tile reads at one k, and the rows of every tile
beside it, in one channel, odd multiples of 1 KiB in two. nn.Linear passes
ld = K, so SDXL's feed-forward output projection 1280x2048x5120 (10240-byte
rows, 60 calls, 6.3 ms) camps. Rows at ld = K against K + 16, fp16 TN
1280x2048xK: the 64x64 tile is 5-13% slower at 2 KiB multiples, the 64x64
two-wavefront tile 2.0-2.6x; fp32 TN 512x2048xK 1.4-2.3x and 4-8x. The shim
therefore copies a TN operand whose rows lie a multiple of 1 KiB apart
into per-stream scratch with rows 16 elements longer (`gfx803_pad_wanted`:
batch 1, K >= 64, M x N >= 256 (M + N); odd multiples only where the
two-wavefront tile then takes the call) and runs the call on the copy.
With the copy: TN 1280x2048x5120 6.29 -> 4.89 ms, 1280x2048x3072 3.43 ->
2.92, 320x8192x5120 6.58 -> 5.80, fp32 TN 4096x2048x2048 14.5 -> 7.4 and
512x2048x4096 4.63 -> 3.16. SDXL's GEMM log 1985 -> 1858 ms, and the step
(same setup as above) 2.77 -> 2.67 s with the UNet output bit-identical,
three alternating runs each; SD 1.5's strides do not camp (its log is
unchanged). Bit-identical to the previous shim on the 956-case check
(camped strides on one or both operands, offsets, batch 2, the copy off,
on and forced), the 46-case shim_equal set and the fp16 GEMM sweep. The
copy buffer is allocated per stream outside PyTorch's allocator (34 MB for
SDXL's call, capped by `GFX803_SGEMM_PAD_MAX_MB`, default 512); when the
allocation fails the call runs on the original operands.

**Left, by time lost per step against 4.8 TFLOPS** (each shape timed alone):
TN with n = 128/154 (cross-attention K/V projections and the 16x16 level)
at 1.0-4.3 TFLOPS (~3 ms), the batch-2 NN 1x1 convolutions with m = 64-256
at 2.0-4.6 TFLOPS (~1.3 ms), and the 30 TN 1280x512x1280 linears per step at
4.3 TFLOPS (~1.2 ms). None alone is more than 1% of the step; a broader gain
needs a faster main tile rather than more dispatch rules. The two-wavefront
tile loses where a call has fewer than three rounds of its tiles (TN
1280x512x1280 0.41 -> 0.51 ms, 640x2048x640 0.38 -> 0.44, and
1280x2048x5120 6.5 -> 9.2 ms, where the channel camping above adds to it),
and the rule leaves those calls on the 64x64 tile or, from two rounds of
64x64 tiles on, on the 64x64 two-wavefront tile.

**Measured, not adopted** (short timings at the boost clock; the ratios
hold). Ablating a 64x64 4x4-per-thread NN tile (2048^3, fp32) attributes its
time to the global fetch more than to LDS: removing the
fetch 3.96 -> 5.06 TFLOPS, removing the LDS reads 3.96 -> 4.52, removing the
barrier 3.96 -> 4.25, a pure multiply-add loop 6.35. 8x4 and 8x8 blocks per
thread inside the 16x16-thread workgroup did not help at SD sizes (fewer
workgroups, one wave per SIMD); 32-deep K slices halved the speed (LDS limits
a CU to one workgroup). Fetching two slices ahead with LDS double-buffered
gains 5-20% on single fp16 GEMMs (2048x640x640 3.1 -> 3.6 TFLOPS) but loses
5-15% on the batched Winograd and 1x1-convolution GEMMs that make up the
step's NN time (116 -> 126 ms per step) and on fp32.

The one-wavefront tile, run on every call the 64x64 tile serves, loses on
single GEMMs: SDXL's fp16 GEMM time 2426 -> 3513 ms, TN 1280x2048x5120 6.6 ->
21.5 ms per call. On TN 1280x2048x1280 it reaches 3.3 TFLOPS against the old
tile's 4.5; removing its global fetch takes it to 5.6 and removing its LDS
stores to 5.7, while removing its LDS reads changes nothing. With no second
wavefront in the workgroup, only other tiles on the same SIMD can hide its
loads, which a batched call supplies and a single GEMM at SD sizes does not.
Fetching two K rows per load (`GFX803_SGEMM_WAVE_KC2=1`) recovers part of it
(TN 1280x2048x5120 12.3 ms) but not enough; 64x32 tiles and tile grouping did
not change the picture. At fp32 it runs batched NN at 0.5-2.8x the old time
with no shape pattern, so fp32 keeps the old tiles.

### SD-9: SDXL attention

Measured on the 6.4.4 stack; the node's kernels are unchanged on 10.2, where
the SD 1.5 step with the node takes 342.3 ms.

SDXL spends 0.42 s of its 2.75 s step in the fused attention, 0.39 s of it
in self-attention at 4096 tokens (10 calls) and 1024 tokens (60 calls),
head size 64. Sustained, per CFG-batch-2 call: 4096 tokens 21.2 ms, 1024
tokens 2.68 ms, about 4.0 TFLOPS; SD 1.5's head size 40 at 4096 tokens
12.5 ms (3.4 TFLOPS), head size 80 at 1024 tokens 1.43 ms (3.8).

The kernel runs one wave per SIMD (one block per CU: 51 KiB of LDS at head
size 64 and about 200 VGPRs), and with nothing to co-issue with, every
instruction a wave issues besides its multiply-adds takes a slot from them.
Its main loop is 91% `v_mac_f32`, so the multiply-adds alone would allow
~5.4 TFLOPS at the sustained clock. Timing builds with one cost removed at a
time, before the change below: Q*K^T's LDS reads 0%, the 128 `ds_bpermute`
per tile that fetched P for P*V 10%, the V reads with them 11%, the
exponentials 4%, the K/V tile loads, stores and barriers 8%.

**Done: P through DPP.** The lanes now hold the score tile so that a query
row's 32 scores lie in one 16-lane DPP row, and each step of P*V takes the
key group whose P values are a fixed rotation away, which `v_mac_f32_dpp`
applies to its operand for free (inline asm: the compiler emits a separate
`v_mov_b32_dpp` for `__builtin_amdgcn_mov_dpp`, and with those 112 moves
per tile the kernel was 12% slower than with the bpermutes). K and V rows
in LDS got a D+4 stride like Q: in this layout the eight key groups of a
16-lane row read eight K rows at once, which unpadded share one bank group
(9% slower). The softmax's xor-2 lane exchange is a DPP quad permutation.
SDXL step attention 504 -> 416 ms (step 2.84 -> 2.75 s), SD 1.5 91 -> 79 ms
(step 355 -> 342 ms). Q*K^T, the row maxima and the row sums combine the
same values in the same order as before, so the log-sum-exp the training
backward uses is bit-identical; P*V sums its keys in a different order per
lane, and the fp16 outputs differ from the previous kernel's by at most
one fp16 rounding step, at the same distance from a float64 reference.

**Left.** A second wave per SIMD would hide the remaining LDS reads,
waits and barriers, but needs 128 VGPRs and half the LDS (the fp32 Q tile
alone is 34 KiB). The training backward (SD-8) takes P and dS for dV/dK
the same way.

### LLM-10: image prompts

Measured on the 6.4.4 stack. Patches 128, 129 and 132 are ported to b12973;
no image prompt has been timed on 10.2.

**Why.** A 1920x1080 image becomes 2061 prompt tokens with Qwen3.5 9B. Before
patch 128 it took 50.4 s, against 8.8 s for 2028 text tokens. The vision
encoder (the mmproj model, run by llama.cpp's multimodal code) took about
44 s of it and the image tokens' own prompt processing about 6.6 s, the same
rate as text. rocprof put 38.7 s in the encoder's flash attention: 27 calls
of the tile kernel at head size 72, one query head per K/V head, 8160 x 8160
positions, 0.21 TFLOPS. Those tiles spilled hundreds of VGPRs at 64 columns
(llama.cpp patch 128 and FINDINGS section 9).

**Now.** 13.6 s with patches 128, 129 and 132. Patch 129 runs the encoder's
attention on a gfx803 kernel with the layout of the SD attention kernel in
`tools/` (128 query rows per block, a 4x4 block of scores per lane from
registers, fp32): 3.5 TFLOPS, 88 ms per call, ~2.4 s per image. Under
rocprof the rest is the image tokens' prefill in the language model (~6.6 s,
the same rate as text, LLM-4 and LLM-6), the encoder's 112 projections
(fp16 weights, 1152 and 4304 wide, over 8160 patches) and small kernels.
llama.cpp ran the projections in fp16 compute, which on rocBLAS's Tensile
kernels (`Cijk_Alik_Bljk_HB`) accumulates in fp16: ~2.0 s at ~3.3 TFLOPS,
and an error of 2-9e-5 NMSE against the CPU (about 1% RMS). Patch 132 asks
for fp32 compute on gfx803, which the shim's fp16 tiles take: 4.2 TFLOPS,
error 4e-8 (the fp16 rounding of the product), the image 14.19 -> 13.61 s.
Through Ollama the image takes 50.7 -> 13.4 s with Qwen3.5 9B and 51.7 ->
9.4 s with Qwen3.6 35B-A3B (experts in system RAM), whose projector is BF16:
llama.cpp already runs BF16 weights in fp32 compute here, so patch 132 leaves
it unchanged.

**Next.** The image tokens' prefill runs at the text rate (LLM-6). Encoders
with head size 96 or 128 (InternViT-6B's, for one) run on patch 130's
kernel, 256 on patch 131's (LLM-11).

### LLM-11: prompt attention at head sizes 96-256

Measured on the 6.4.4 stack. Patches 130, 131 and 136 are ported to b12973;
b12973 also brings a GCN sparse-gather attention kernel, which has not been
compared with 131.

**Why.** Prompt attention grows with the square of the prompt, and at head
size 128 the tile kernel ran it at 2.0-2.5 TFLOPS, or 0.9 where the GQA ratio
is odd (Qwen2.5-Coder 7B's 7) and it cannot serve query heads together: 42.6
of 97.3 s of GPU time for Coder 7B's 13,316-token prompt. At head size 256
(the full-attention layers of Qwen3.5, Qwen3.6 and Qwen3-Coder-Next, one
layer in four) it ran at 1.5-2.1 TFLOPS, and at 0.1-0.3 with one query head
per tile: 6.2 of 66.8 s for Qwen3.5 9B's 13,513-token prompt.

**Now.** Patch 130 runs head sizes 96 and 128 on a gfx803 kernel that keeps
Q in registers and reaches it through DPP inside the multiply-adds, with 64-
or 96-row blocks picked per batch: 3.4-3.8 TFLOPS in test-backend-ops,
about 3.0 in Qwen3 8B's prompt, where 512-token batches over 32 heads leave
part of the last wave of blocks idle. Coder 7B 97.4 -> 65.8 s, Qwen3 8B
78.3 -> 74.6 s (llama-server, 16k context, q8_0 KV cache).

Patch 131 runs head size 256. Patch 130's layout needs 64 VGPRs for Q and
64 for the output accumulators per lane there, and a 32-key K/V tile pair
takes 66.5 KB of LDS. Its kernel gives each set of query rows a whole 16-lane
row instead of eight lanes, so a lane holds 16 floats of Q and of output per
row, and uses 16-key tiles (33 KB for K and V); Q*K^T and P*V run in 16 DPP
steps. Blocks of 32 or 48 query rows (195 and 233 VGPRs): 3.0-3.5 TFLOPS at
model shapes, 1.7-1.8x the tile kernel per call and 6-15x where it served
one head per tile; against an fp32 reference its error is the fp16 rounding
of K and V (3-4.5e-8 NMSE, the tile kernel up to 4.8e-5). Qwen3.5 9B's
13,513-token prompt 65.7 -> 62.5 s (attention 6.16 -> 3.57 s), through
Ollama 65.2 -> 63.2 s; Qwen3.6 35B-A3B through Ollama 29.8 -> 27.0 s. Four
rows per lane spill, or run 3.5% slower with K and V read one float4 at a
time.

**Split K/V and the output stores.** Patch 130's kernel split a head's keys
over several blocks at a high price (a 2048-query batch over 512 keys, 4 K/V
heads at GQA 4: 3.06 ms unsplit, 8.55 ms split in two), and its unsplit
output stores were slow as well: with the stores skipped (behind a condition
the compiler cannot prove false) the kernel took 2.29 ms. The cause is DRAM
channel camping. Consecutive query rows of a head lie n_head x D floats apart
in the output (8 KiB here, 16 KiB for split partial results), a stride that
maps all of a head's rows to one channel, and blocks start in launch order
with the query tile fastest, so the blocks in flight were one head. Patch 136
starts the heads of one K/V head side by side instead: 2.47 ms unsplit, 3.96
ms split (combine included), same bits. Mask, tile order and store width
were not the cause. In real prompts the gain is small, because at long
contexts a block's compute outweighs its stores (Qwen3.6's head-256
attention 10.03 -> 9.76 ms per call at 8k depth; prompt speed unchanged).

**Next.**
- Splitting to fill the last wave of blocks, now that the split is cheap:
  4-5% faster at 16k-128k keys (head 256 at GQA 6, head 128 at GQA 4 and 7)
  but up to 74% slower at 512 keys, measured with the split forced for every
  batch. A rule keyed on the number of keys would keep the gain; at ~23% of a
  long prompt's GPU time in attention it is worth about 1%.
- `flash_attn_combine_results` takes 1.1-1.4 ms per call at these sizes for
  every kernel; whether its stores camp the same way is unmeasured.

### LLM-12: the hottest experts in VRAM

**Why.** With most experts in system RAM, a Qwen3.6 35B-A3B token reads 8 of
each layer's 256 experts on the CPU, about 0.4 ms per layer and 16.7 ms of a
34 ms token. llama.cpp places experts by whole layers (`-ncmoe`, and the fit
Ollama runs fills the free VRAM with 8-9 layers' experts), and those layers'
experts get no more use than the others. Routing is skewed within each
layer, so the same VRAM spent on each layer's most-used experts serves more
of a token's reads.

**Done** (patches 139-141, `tools/moe_hot_calibrate.py`; how it works in
docs/STACK.md, "Hot experts"). On 10.2 the list fills llama.cpp's own MoE
cache, which patch 140 extends with fixed placement (LLM-13), and the shipped
figures are those of "LLMs on the shipped image". Measured on the 6.4.4
stack with llama-server's fit, the desktop up, ten chat prompts not used to
choose the set, 400 greedy tokens each:

| Experts in VRAM | Generation tok/s |
| --- | --- |
| whole layers, before 139 | 31.5 |
| whole layers, 139 (async hand-off copies) | 33.2 |
| whole layers, 139, HIP graphs off | 33.8 |
| hot experts (3.8 GB), 139, HIP graphs off | 39.2 |

Through Ollama at the model's 32k context (less VRAM left for experts), the
same prompts: 28.9 tok/s with the image before these changes, 30.7 with 139
and graphs off, 35.7 with hot experts (3.4 GB, 1,857 experts).

The share of a chat's expert selections the VRAM serves (3.6 GB, about
2,048 experts):

| Chosen how | Share |
| --- | --- |
| 8 whole layers | 20% |
| hot experts chosen on plain document text (prose, manuals, C++) | 19-27% |
| hot experts chosen on 30 other chat generations | 50% |
| the best possible set, chosen on these generations themselves | 56% |

Chat routing is less skewed than document text (the best 2,048 experts
serve 73% of a document's own selections), and the two use different
experts, so the calibration text has to be chat. Counting with llama-imatrix
over chat transcripts (prompt processing) chooses nearly the same set as
counting during generation: 48.8% against 50.2%.

**What is left.**
- Every layer still hands work to the CPU and back: a CPU split with no cold
  experts at all costs about 190 us (8 layers whose experts are all hot run
  at 29.5-30.4 tok/s against 31.7 with the same layers resident, before 139).
  A token whose selected experts are all hot in a layer could skip that
  layer's CPU split, but the graph is built before the router runs.
- The CPU's remaining experts (about 9.6 ms per token with hot experts): a
  larger budget helps directly, at 0.75 GB free with the desktop up.
- Batches of 5-31 tokens (parallel requests, longer drafts) take the path
  without the list's fixed tables; patch 159 serves 2-4 token batches from
  them (LLM-17).
- Qwen3-Coder-Next (512 experts, 10 per token) routes less skewed: 2,048
  hot experts serve 31% of held-out coding answers' selections (3,072: 40%),
  and at a 32k context (2.4 GB of hot experts) generation goes 22.8 -> 24.5
  tok/s through llama-server. At the 256k context it is set up with, its
  dense weights and KV cache do not fit beside each other, so nothing is
  left for experts and the fit places layers as before.

### LLM-13: llama.cpp's expert cache with a CPU share

**Why.** llama.cpp gained a GPU cache for experts kept in host memory
(`--moe-cache-mib`, PR #29887) and later the option to compute a share of
the cache misses on the CPU instead of uploading them
(`--moe-cache-cpu-share`, PR #30966, b12191), with a tuning script
(`scripts/moe-cache-tune.py`). Both apply to batches of up to 32 tokens,
so to generation. A cache adapts to the text, where the hot list (LLM-12)
is chosen once on chat transcripts. Ollama 0.40.16 pins b12177, which has
the cache but not the CPU share; both read their settings from the
environment (`LLAMA_ARG_MOE_CACHE_MIB`, `LLAMA_ARG_MOE_CACHE_CPU_SHARE`).

**Measured.** Qwen3.6 35B-A3B heretic Q4_K_M, the arguments Ollama passes,
eight continuation prompts from fiction chapters (~2,000-token prompts),
400 greedy tokens each, generation tok/s (mean of prompts 2-8). This
stack's image against stock llama.cpp b12340 built for gfx803 with no
patches, the cache capped at the hot list's 3,573 MiB:

| Experts in VRAM | 32k context | 64k context |
| --- | --- | --- |
| this image, whole layers (fit) | 30.9 | 30.9 |
| this image, hot list (3,573 MiB) | 39.3 | 39.1 |
| stock, whole layers (fit) | (left out: ran beside a large download) | 22.5 |
| stock, `-cmoe`, no cache | 21.0 | 21.1 |
| stock, cache at share 1 (fills once, then fixed) | 23.3 | 21.8 |
| stock, cache + the tuner's share 0.8 | 25.2 | 25.0 |

The tuner measured 10.6 GiB/s of uploads over PCIe 3.0 against 120 GiB/s
for the CPU, so computing a miss on the CPU beats uploading it; at share 1
the cache is a list fixed by whatever filled it first, and adapting it
(share 0.8) gains 8% on that. Relative to each build's whole-layer
placement, the cache with the CPU share gains 11-12% and the hot list 27%.
Stock llama.cpp also reads prompts at ~27 tok/s on this card against ~590
with this image's prompt kernels (100, 106), and its decode kernels are
slower, so the comparison by absolute speed is lopsided either way.

The tuner runs a few servers at cache sizes it derives from the device's
free memory, which ROCm reports without the desktop's framebuffers (8,164
MiB free while the desktop held about 200 MiB): it tried a 5,248 MiB cache
above the requested cap. Cap it with `--max-mib`.

**Adopted in another form on 10.2.** The 10.2 image's llama.cpp (b12973) has
the cache, and patch 140 was re-ported onto it instead of keeping its own hot
path: the cache is filled from the calibrated list and its placement is
fixed, with misses computed on the CPU (`LLAMA_ARG_MOE_CACHE_LIST`,
`LLAMA_ARG_MOE_CACHE_CPU_SHARE=1`, set by `start-ollama.sh`). On llama.cpp
b12734 with the then-ported patches (prompt kernels not yet ported), Ollama's
arguments, generation tok/s: Gemma 4 64k 20.66 with whole layers, 20.81 with
the cache and no list, 25.13 with the list and fixed placement; Qwen3.6 35B
32k 24.60, 23.28 and 27.08 ([`b3.md`](migration/results/b3.md)). The list
stays the lever; the cache carries it.

### LLM-14: Gemma 4's head-512 attention

**On 10.2.** Gemma 4 26B-A4B heretic-ara Q4_K_M through Ollama on the shipped
image, 64k context, headless: 36.07 tok/s short set, 2k / 8k reads 450.5 /
410.6 tok/s (6.4.4: 31.32, 450.6, 398.5-414.0); 34.52, 456.3 and 412.1 before
the runtime slot change (RT-1) and patches 170-186. Before patches 163-166: 32.53
tok/s, 460.9 / 412.5; 32k context 33.55, 417.0, 380.0. Patches 144-146 and 148 are ported to b12973. Patch 149 was dropped:
b12973's loader keeps a matmul scale with its weight. Patch 150 was dropped
with the move to llama.cpp's MoE cache: b12973 applies the per-expert scales
inside MUL_MAT_ID, and patch 140's port fills the cache's scale banks for the
listed experts. What is left: the rest of the dispatch count (LLM-19; patches 163-166
shipped) and the drafter (LLM-20). The rest of this section was measured on the 6.4.4 stack.

**Why.** Gemma 4 26B-A4B (128 experts, 8 active, 30 layers) has five
full-attention layers with head size 512 and 16 query heads over 2 K/V heads;
the other 25 use head size 256 over a 1024-token sliding window. A generated
token at ~300 tokens of context took 50.5 ms (rocprof, experts beyond fit in
system RAM): 17.5 ms of GPU work, about 23 ms waiting on the CPU experts of
22 layers (~1.05 ms each, ~31 GB/s, close to what DDR4-2800 delivers), and
in each head-512 layer about 0.5 ms for the fp16 conversion of K/V, the
tile kernel (spilling) and a 180 us gap before it.

**Done.** Patch 144 (generation) and 145 (prompts); measurements in their
headers.

Patch 146 then moved Gemma 4's dense MLP (about 130 us of GPU work per
layer), which ran after the CPU's experts, into the window where the GPU
waits for them, as patch 112 does for Qwen's shared expert: 20.6 -> 22.0
tok/s.

Sampling on the GPU (`LLAMA_ARG_BACKEND_SAMPLING=1`, Ollama with the
model's own sampler: temperature 1, top-k 64, top-p 0.95; ten 400-token
chats, two interleaved rounds) gave 22.54 tok/s against 22.42, inside the
1% the shipped image varies between rounds, with the same text. Only the
top-k step moves to the GPU, the one that reads the whole 262k vocabulary;
top-p stays on the CPU because the ROCm backend does not offer the ARGSORT
it needs, and after top-k it sorts only 64 candidates. Not adopted.

**Where a generated token goes.** rocprof --hip-trace of llama-server as
Ollama runs the 64k Modelfile (64k context, `-b`/`-ub` 1024, fit-sized,
KDE running): 96 greedy tokens after a 297-token prompt, 21.2 tok/s under
the profiler, 48.0 ms per token. About 24 of the 30 layers run their
experts on the CPU (one GPU idle gap of 0.3-1.5 ms per such layer).

| Part | ms/token | What it is |
| --- | --- | --- |
| CPU experts, not hidden | 20.1 | the host thread computing while the GPU waits (~0.84 ms per layer; patch 146's dense MLP runs under the rest) |
| GPU kernels | 16.9 | 1,051 dispatches; median 6.6 us, 75% under 10 us |
| Gaps between back-to-back kernels | 6.0 | ~1,000 per token, median 5.4 us: the dispatch cost FINDINGS section 4 measures (4.1 us for an empty kernel, with the vector-L1 invalidate that correctness needs) |
| Hand-off after each CPU layer | 3.4 | ~145 us from the CPU's last expert to the next kernel: an event and a stream synchronize, a 512-byte copy and its own synchronize, the expert output copy, an event record, the launch. 1.9 ms (79 us) with patch 149 |
| Token boundary and the rest | 1.6 | logits copy, sampling, the next token's first launches |

The kernels by count: `mul_mat_vec_q` 131 per token (8.1 ms), the grouped
`mul_mat_vec_q_group` 30 (2.3 ms), flash-attention decode 30 (1.3 ms), then
small kernels: RMS norms 271 (1.9 ms), `quantize_q8_1` 132 (0.4 ms), the
K/V Hadamard rotation (`fwht_*`) 120 (0.6 ms), broadcasts 89 (0.4 ms).
HIP graphs stay off (Dockerfile-Ollama): a replayed graph starts later after
each CPU hand-off, and the dispatch cost inside a replayed graph is the same.

The 512-byte copy in each hand-off was the layer's per-expert output scale
(`ffn_down_exps.scale`, 128 floats), which the GPU applies right after the
CPU's experts. The patterns that move a layer's experts to system RAM
matched it too, so the scheduler uploaded it with a blocking copy and two
stream synchronizations on every such layer. Patch 149 keeps the scales on
the device: the hand-off 145 -> 79 us per layer, uploads of 512 bytes 25
-> 2 per token, generation 22.0 -> 22.6 tok/s (eight fiction prompts, 64k
context, `-b`/`-ub` 1024, two rounds), the same text and KL divergence.

**Hot experts.** Patch 140's hot path left out layers with a per-expert
output scale, which is every Gemma 4 layer: a list (tools/moe_hot_calibrate.py,
40 chat generations; its first 1,034 experts are 3.9 GB and 62% of
selections) loaded into VRAM, the fit sent all 30 layers' experts to RAM,
and nothing read the copies, 5-10% slower than no list. Patch 150 applies
the scale after the device's and the CPU's outputs are added, by the
selected ids. llama-server as above, eleven assistant chats and eight
fiction prompts, greedy, in tok/s:

| Desktop, fit margin | Hot experts | Chats | Fiction |
| --- | --- | --- | --- |
| KDE (1.0 GB held), `-fitt 2300` | 1,745 MiB | 22.23 -> 24.74 | 21.52 -> 27.77 |
| KDE, `-fitt 1900` | 2,145 MiB | 22.77 -> 26.23 | 22.32 -> 28.22 |
| labwc (30 MiB held), default margin | 3,027 MiB | 24.92 -> 29.49 | 24.19 -> 31.29 |

KL divergence against the CPU on the chat-format text's plain-token stream
(see below), one-token decodes: 0.0137 without a list, 0.0105 with 3,953 MiB
of hot experts. The hot budget is the VRAM free at load, so the greedy text
can differ between starts; with `--moe-hot-mib` fixed it repeats.

**Reading the KL divergence figures.** Gemma 4 figures come from three token
streams, and only figures from the same stream compare.

- Plain prose without the chat template (two 2048-token or eight 512-token
  chunks). Gemma 4, an instruction-tuned model, has a perplexity near 280
  there, and any change in rounding moves the result: a correct GPU build
  reads 0.34-0.46 against the CPU, and the CPU's own two code paths differ by
  0.36. These figures only compare two builds on the same text (the same
  digits, or a shift inside the error bars).
- The chat-format text (six 2048-token chunks of chat turns) as the 6.4.4
  stack's llama-perplexity tokenized it: its turn markers came out as plain
  text (`<|turn>` as `<`, `|`, `turn`, `>`), not as control tokens, and the CPU
  perplexity is 1.65-1.66. On this stream the GPU reads 0.012253 against the
  CPU at the default batch and 0.013736 one token at a time, 0.010364 with a
  hot list (6.4.4); llama.cpp b12734 on the 6.4.4 base 0.011192 (one token at
  a time 0.011815; with the list, one token at a time, 0.010896)
  ([`BASELINE.md`](migration/BASELINE.md),
  [`b1.md`](migration/results/b1.md), [`b3.md`](migration/results/b3.md)).
  The with/without-list pairs above (0.0137 / 0.0105) are valid comparisons
  on this stream.
- The same text with its turn markers as control tokens, which is what a
  chat request produces (CPU perplexity 2.16 over the scored halves of each chunk).
  Both stacks read 0.030-0.035
  here, with single tokens at 15-25 nats: the shipped image 0.029214 one
  token at a time and 0.027744 two at a time, the llama.cpp b12973 build
  before patches 156-162 0.035011 at the default batch, the 10.2 base with
  b12734 0.035550. The CPU disagrees with itself as much at another batch
  size (one token at a time against the default batch: 0.0373 mean, 14.1 nats
  at the worst token; [`b2.md`](migration/results/b2.md) section 1): the
  model is ill-conditioned at its turn markers, and no backend defect shows.

Figures from the second and third streams do not compare with each other:
the 0.012 of 6.4.4 and the 0.029-0.035 of 10.2 measure different token
sequences, and the 6.4.4 libraries score 0.035110 on the third stream.

**Left.** The CPU experts: close to what DDR4-2800 delivers for the bytes
they read; fewer bytes (a smaller down-projection type for the Q8_0
layers), a list counted for the VRAM the 64k context leaves. Then the
dispatch count (fusing the small kernels of each layer; LLM-19, 163-166).

**Speculative decoding with Google's MTP drafter** (`gemma-4-26B-A4B-it-assistant`,
Q4_K_M, 325 MB, `--spec-type draft-mtp --spec-draft-n-max 1`) did not pay
for general use on the 6.4.4 stack; on 10.2, with patches 156-159 and 167, it
paid at every depth until 163-166 made the one-token path faster than its
two-token verify (LLM-20). A 2-token verify costs about 1.8 times one token, because
the CPU experts read the experts of both tokens, so it breaks even at about
80% of drafts accepted. Eleven assistant chats (explanation, how-to,
summary, email edit, JSON extraction, tool call, two coding tasks,
comparison, trip plan, casual chat; 64k context, `-b`/`-ub` 1024, the
Modelfile's sampling at temperature 1, two rounds): 23.7 -> 24.2 tok/s
with thinking on (80% accepted), 23.9 -> 24.4 with it off (78%). Per chat
the gain follows how predictable the text is: JSON +16% and a tool call +13%
(100% accepted), code +8-10% (87-91%), a trip plan -7% (60%) and casual chat
-3% (69%). Greedy decoding, GPU draft sampling (`--spec-draft-backend-sampling`,
which Ollama passes) and a Q8_0 drafter change none of this, and
`--spec-draft-n-max 2` loses. Placing the drafter's token embeddings on the
GPU (`-otd token_embd\.weight=ROCm0`) makes no difference here. KLD against
the CPU at the verify batch sizes matches `-ub 1` (8 x 512: 0.429 at `-ub 2`,
0.444 at `-ub 3`, 0.458 at `-ub 1`). `--fit` does not count the drafter:
llama.cpp cannot create a Gemma4Assistant context without the target's
(`requires ctx_other`), and `common_params_fit_impl` then fits the main model
alone, which filled the card to 8051 of 8192 MiB. The drafter runs above
reserved its memory with `-fitt 1900`. Through Ollama on 10.2,
`patches/ollama/ollama/draft-fit-pad.patch` adds the drafter to what the fit
reserves (LLM-20).

**Prompts.** rocprof of a 258-, a 1,977- and an 8,005-token prompt through
llama-server (512-token batches, fit-sized offload, 32k context; 258 and
290 tok/s for the two long prompts under the profiler, against 303 and 297
without it): 37.9 s of wall time, 24.2 s of kernels and 19.9 s of
host-to-device expert copies beside them. The trace also records 10.8 s of
barrier packets (each `hipStreamWaitEvent` on the copy stream's expert
upload), but that time is not a wait: the same compute queue runs kernels
through 93% of it, and the next kernel starts a median 0.5 ms after a
barrier begins. A second trace placed every barrier's start 4 hours before
the run began. rocprof's barrier times on this stack are not usable. The expert matmuls split by weight type:

| Expert matmul | Kernel | Time | Per layer and batch |
| --- | --- | --- | --- |
| gate/up, Q4_K, 30 layers | patch 118's grouped fp32 GEMM | 5.33 s | 8.9 ms |
| down, Q8_0, 14 layers | mmq | 6.30 s | 21.4 ms |
| down, Q5_0, 16 layers | mmq | 5.24 s | 15.6 ms |

The down projection does half the work of gate/up, so on mmq it ran
3.5-5x slower per FLOP than the grouped GEMM: patch 118 took only Q4_K and
Q6_K. Patch 148 adds Q5_0 and Q8_0 to it (a block of either is one 32-value
stage): a down call at 512 tokens 15.7 -> 5.3 ms (Q5_0) and 26.5 -> 5.2 ms
(Q8_0); prompts of 1,977 tokens 299-307 -> 368-383 tok/s and of 8,005
tokens 282-293 -> 362-365 tok/s; generation unchanged. Mean KLD against
the CPU 0.379 -> 0.404 (8 x 512) and 0.339 -> 0.350 (2 x 2048), inside the
error bars and a tenth of the 0.36 between the CPU's own two code paths.

With the expert copies the longest stream, a larger physical batch
copies the experts once for more tokens. Ollama passes `num_batch` as both
`-b` and `-ub`. Shipped image, 64k context, KDE running, prompt tok/s:

| `-ub` | ~2k | ~8k | ~30k | generation |
| --- | --- | --- | --- | --- |
| 512 | 388 | 369 | 272 | 22.3 |
| 1024 | 435 | 408 | 287 | 21.9 |
| 2048 | 363 | 407 | 291 | 21.2 |

Through Ollama (two rounds at 1024, one at 512): 2k prompts 395 -> 435-442,
8k 369 -> 407-409, generation 22.9 -> 22.1. That generation cost of
about 3% fits the larger compute buffer leaving fewer experts on the card.
At 2048 a 2k prompt is a single batch and reads slower. At 30k the
head-512 attention dominates, and the gain shrinks to 5%. Mean KLD
against the CPU (2 x 2048): 0.350 at 512, 0.350 at 1024 and 0.349 at
2048; same top token 82.5, 82.5 and 82.9%. Greedy text follows a different
path at each batch size, since the sums run in a different order. The 64k
Gemma 4 Modelfile sets `num_batch 1024`; the 32k one, used for prose,
where generation dominates, keeps 512.

**Left for prompts.** The expert copies (19.9 s in the trace) are now
longer than the kernels that hide them. At long context, prompt attention
at head size 512 (patch 145, ~2.1 TFLOPS).

### LLM-15: Qwen3.8 27B, a dense model larger than the card

Measured on the 6.4.4 stack only. The model file is no longer kept, and the
10.2 measurements use Qwen3.5 9B, which fits the card, as the dense model;
this section is a record, not an open target. Its findings on batch cost
carry over to LLM-17.

**Why.** Qwen3.8 27B is a dense model (64 layers, three Gated DeltaNet
layers to one full-attention layer, head size 256, 24 query heads over 4
K/V heads), the architecture of Qwen3.5/3.6 without the experts. Its Q4_K_M
is 15.4 GiB, so on an 8 GB card about half its weights stay in system RAM,
and every generated token reads all of them.

**Measured** (unsloth UD-Q4_K_M, llama-server b11232 from the Ollama image,
fit-sized offload, 32k context, q8_0 cache, 8 threads on a Ryzen 7 2700X with
DDR4-2800; 200-token generations after 2k-token prompts):

| setting | generation tok/s | prompt tok/s | draft acceptance |
|---|---|---|---|
| plain, `-t 8` | 2.87 | 61 | |
| plain, `-t 16` | 0.94 | | |
| MTP head, `--spec-draft-n-max 1` | 3.29 | 58 | 69% |
| MTP head, n-max 2 | 2.82 | | 52% |
| MTP head, n-max 3 | 2.21 | | 45% |
| MTP head, n-max 3, draft on the GPU (`-ngld all -devd ROCm0`) | 2.28 | | 43% |
| DFlash draft, n-max 3 (`-fitt 2560`) | 2.49 | | 46% |
| plain, `--no-host` | 2.97 | 24 | |
| MTP n-max 1, `--no-host` | 3.17 | 22 | 70% |

- Generation is bound by the CPU half: a profiled token spends about 45 ms
  of its ~350 ms on the GPU, and the rest reading the weights in system
  RAM. Sixteen threads on the 8-core, 16-thread CPU run three times slower
  than eight.
- A batch of tokens costs more than one token here, which is what limits
  speculative decoding. Two parallel requests (`-np 2`) give 2 tokens per
  435 ms (1.25x the time of one token), four give 4 per 830 ms (2.4x): past
  two tokens the CPU half stops being bound by memory and becomes bound by
  compute. A verify pass of three drafted tokens therefore costs about three
  plain tokens, and longer drafts lose. One drafted token at 69% acceptance
  gains 15%.
- Where the draft runs makes no difference (CPU or GPU at n-max 3: 2.21 vs
  2.28). DFlash needs `-fitt 2560`: the default fit target leaves no room
  for its draft model, and the server fails to pin its buffers and exits.
- `--no-host` keeps the CPU weights out of the pinned host buffer, which
  lets llama.cpp use its other CPU buffer types (the repacked AVX2 layouts):
  generation gains 3.5%, but the prompt drops from 61 to 24 tok/s, most
  likely because the prompt's matrix products no longer stream those
  weights to the GPU from pinned memory. Not worth it.
- The prompt is bound by the GPU's fp32 SGEMM: `gfx803_w2_kernel` takes
  about 70% of a 2k-token prompt at about 65% of the card's fp32 peak, and
  streaming the system-RAM weights to the card for each ubatch takes most
  of the rest. The ceiling is near 80 tok/s; nothing cheap is left there.
- Correctness: KL divergence against the CPU backend over two 2048-token
  chunks is 0.0017 (same top token 97.8%, PPL 4.763 vs 4.758), and 0.0017
  again with `-ub 2` (97.8%), the batch-2 path an MTP verify pass with one
  drafted token uses. The MTP head's greedy text still drifts from plain
  generation after tens to hundreds of words, into coherent alternatives,
  which fits a batch of two rounding differently from a batch of one and
  flipping a greedy choice between near-tied tokens.

Recommended setting: `-t 8 --spec-type draft-mtp --spec-draft-n-max 1`
with the MTP head (`-md mtp-Qwen3.8-27B-Q4_0.gguf`), on llama-server.

**Open.**
- Speed at 16k tokens of context.
- MTP acceptance on code, measured separately from prose.
- Quantization: a smaller quant keeps more layers on the card; measure the
  speed it buys against its KL divergence.

### PT-3: Triton for gfx803

**Why.** The images run PyTorch in eager mode, which covers ComfyUI,
sd-scripts and the training tools. Triton is what generates
`torch.compile`'s kernels (its default inductor backend), and several
libraries are written in it: Unsloth and Liger Kernel (LLM fine-tuning),
SageAttention and FlashAttention's AMD Triton backend, some GPTQ/AWQ kernels,
and vLLM's ROCm attention and fused kernels. None of them run on these images.
vLLM is the largest of these: serving many requests at once, which Ollama is
not built for.

**What exists.** Schaka/rocm-gfx803's ROCm 10 line built Triton for gfx803
(`docker/triton.Dockerfile`, `scripts/build/triton.sh` and `patches/triton/` in
that repository), verified on an RX 470 and an RX 570:

- `gfx803-isa-family`: Triton's AMD backend rejects an unknown ISA family and
  defaults to 32-lane waves; the patch adds a GCN family for gfx8 with 64-lane
  waves.
- `gfx803-dpp-broadcast-warpreduce`: reductions take the DPP `row_bcast` path
  instead of a `v_permlanex16` that only GFX10+ has.
- `gfx803-vdot-gate`: an fp16 dot with fp32 accumulation must not lower to
  `llvm.amdgcn.fdot2` on a target without `v_dot`, where LLVM aborts the
  compile. The patch restores two `supportsVDot()` guards (in the FMA dot
  lowering and in `isLegalFMAForm`) that a Triton refactor,
  triton-lang/triton#10142, had dropped.
- `fold-true-cmpi-while-nested-in-for-hang`: a `while` loop inside a one-trip
  `for` loop had its exit test folded to a constant and hung the GPU.
- The build recipe: Triton's own pinned LLVM (`cmake/llvm-info.json`, not
  `llvm-build-info.json`) built from source with RTTI on, ABI-breaking checks
  forced off and the NVPTX target included, which Triton's core library links
  unconditionally.

Those patches target the Triton commit PyTorch 2.14 pins. This stack's
PyTorch 2.15 (ROCm's release/2.15 fork) pins its own Triton in
`.ci/docker/ci_commit_pins/triton.txt`, which has not been read against the
patches yet. The 6.4.4 stack's PyTorch 2.8 pinned Triton 3.4
(`0cace8d2336a9dc399effbb11522eea7f7b8c0b2`), where the patched code lives in
other files (`TritonAMDGPUToLLVM/TargetUtils.cpp` and `TargetInfo.cpp`, no
`TargetFeatures`); read at that commit:

- There is no gfx8 family, and `TargetInfo::getWarpSize()` returns
  `isCDNA() ? 64 : 32`, so gfx803 would get 32-lane waves: the family patch is
  needed.
- `AMDFMAVectorMultiplier::chooseIntrinsic` still asks `supportsVDot()`,
  which is false for an unknown family: 3.4 predates the refactor the
  vdot-gate patch undoes, so that patch is probably not needed there (to be
  confirmed with `triton_dot_probe.py`, and against the `isLegalFMAForm` guard
  in `AccelerateAMDMatmul.cpp`).
- `FoldTrueCmpIOp` is present in `RangeAnalysis.cpp`; whether it has the same
  fault is unknown until the patch's reproduction runs against it.

**Plan.**
1. Read the Triton commit PyTorch 2.15 pins against the four patches, port
   them, and build it with the recipe above, as its own Dockerfile stage
   producing a wheel (LLVM from source is the long part).
2. On the card: Schaka's tests from the patch headers and
   `tools/correctness-suite/triton_dot_probe.py` for fp16, bf16, fp32 and int8.
3. `torch.compile` against the CPU: `tools/imgvalidate.sh` and
   `torch_op_suite.py` run their triton and inductor arms once the image has
   Triton.
4. Kernel speed: tile sizes and wave64-aware configurations for gfx803, measured
   against the shim on the same shapes.
5. vLLM: a release that supports PyTorch 2.15, with the findings in Schaka's
   `vllm/NOTES.md` applied where they still hold.

**Verify.** Every Triton kernel and every inductor case against a float64 CPU
reference, a soak with no GPU fault, and the existing regression set unchanged,
since a Triton wheel must not change what eager mode computes.

### SD-7: fused Winograd F(2x2, 3x3)

Measured on the 6.4.4 stack; the solver is re-ported to MIOpen 3.6.2 on 10.2
(`patches/miopen/`).

**Why.** Convolutions are 127 ms (37%) of an fp16 SD 1.5 step. At fp16 the
input and output transforms take 9 ms per step and the filter transform
17 ms; the rest (~100 ms) is the GEMM, which a fused kernel would still have
to run. At fp32, before the shim's fp16 tiles, ~85 ms of 182 was outside the
GEMM. `ConvHipWinogradF2x3`
(`patches/miopen/winograd-f2x3-hip-gfx803-10.2.patch`) transforms the
input into 4x4 tiles (4x the data of the input) in one kernel, writes them to
DRAM, runs a strided-batched GEMM over them, writes the result, and
transforms it back in a third kernel. Those round trips through DRAM are most
of the time outside the GEMM.

**Approach.** One kernel per output tile block that transforms input tiles in
LDS, runs the 16 small GEMMs from LDS and registers, and transforms the
output before writing it. This is roughly what MIOpen's binary Winograd
kernels (`ConvBinWinogradRxS`) do as persistent kernels, and those are
disabled on gfx803 because they corrupt memory and hang the GPU (FINDINGS
section 11), so build it as ordinary HIP with ordinary launches. Forward and
backward-data both matter (training).

**Expected gain.** At fp16 at most the 9 ms of input and output transforms
per step (2%), plus the GEMM's own reads and writes of the transformed
tiles; at fp32 and in training more, unmeasured. Measure the split
first: time the SD 1.5 conv shapes with the solver forced
(`MIOPEN_DEBUG_FIND_ONLY_SOLVER=ConvHipWinogradF2x3`, empty
`MIOPEN_USER_DB_PATH`) against the time of its GEMM alone, which the shim's
call log gives in shape. `MIOPEN_DEBUG_CONV_HIP_WINOGRAD_F2X3=0` disables the
solver for comparison.

**Cost.** A MIOpen change: the base image rebuilds MIOpen and every stage
after it, and users must clear their MIOpen find-db once, or old records keep
choosing other solvers.

**Verify.** All 17 SD 1.5 conv shapes forward and backward-data against
CPU float64, the 3-image VAE latent check, the UNet check, a training run.

### SD-1: Winograd weight gradients

`ConvHipWinogradF2x3` covers forward and backward-data. LoRA training freezes
the convolution weights and never needs backward-weights; full fine-tuning
or LoCon would, and falls back to MIOpen's GEMM path (im2col, then GEMM). The
weight-gradient form is an input transform, an output-gradient transform, a
batched GEMM accumulated over tiles, then the filter transform.

### LLM-3: decode kernels for 9-16 tokens

llama.cpp uses the decode kernels (mmvq) up to 8 tokens and the prompt
kernels (mmq) above. Whether mmvq is faster on gfx803 for 9-16 tokens, which
speculative decoding and parallel requests produce, is unmeasured. On 10.2
the mmq side of that comparison changed: LLVM 24 made the Q4_K mmq kernel at
9-33 columns 9-13x slower until LLVM patch 0010 brought it back to 6.4.4's
speed (MV-5), so measure against a build with 0010.

### LLM-1b: SDWA losses

Folded into LLM-17 on 10.2: patch 156 runs the q4_K, q5_K and q6_K mat-vecs at
two columns on a paired dot product (q4_K 248 -> 166 us), so the loss below
remains for q2_K and q8_0, not re-measured on 10.2. Measured on 6.4.4:
patch 104's SDWA dot product makes 2-token decode 1-11% slower than the
compiler's code (q2_K, q6_K, q8_0), and lost 12-21% in the prompt kernels and
up to 2.6x for table-lookup operands before those were excluded. Why is not
known; the disassembly of the affected kernels against the generic build is
the place to start. Minor.

## Ruled out

Measured, and not worth pursuing unless something changes:

- **DPP for reductions.** Reductions are a small share of every workload
  measured here; DPP pays where it moves operands into multiply-adds (SD-8,
  SD-9).
- **Transforming the Winograd filters once instead of per call.** The 48
  Winograd convolutions of an fp16 SD 1.5 step read 1.1 GB of 3x3 weights and
  write 1.9 GB of 4x4 tiles: ~13.4 ms at the streaming rate against 17.1 ms
  measured, so the kernel is near its bound. Keeping the transformed filters
  would cost 1.9 GB of VRAM beside 1.7 GB of fp16 UNet weights on an 8 GB
  card.
- **HIP graphs for decode.** They save ~1.2 ms of idle per dense token
  (LLM-5, 6.4.4), but with experts on the CPU a replayed graph starts later
  after each hand-off: MoE generation lost 1-3%, and 7% with hot experts
  (LLM-8, LLM-12). The Ollama image runs with them off
  (`GGML_CUDA_DISABLE_GRAPHS=1`); on 10.2 they gave Qwen4 nothing either
  (LLM-16).
- **Routing generic fp16 GEMMs in every layout to the unpipelined shim.**
  Slower than rocBLAS (633.5 -> 675.4 ms per fp16 SD 1.5 step); the pipelined
  fast tiles with fp16 operands (BLAS-4) are what made the fp16 route pay.
- **Per-site warp-size patches in PyTorch 2.15.** The 6.4.4 stack fixed four
  kernels one by one because PyTorch 2.8's group_norm needed the 32-lane
  value. In 2.15 group norm's 32-lane tile states its own width, and the
  global 64-lane value is the fix (PT-2); a per-site variant was not needed.
- **LoRA `addmm` with beta=1 fusion.** Accounts for ~360 launches of ~10 us each
  (~4 ms of a 2.5-3.4 s training step, under 0.2%), which does not justify a
  patch.

## Figures to re-measure

Figures this file or FINDINGS still quotes that the move to 10.2 or later
changes may have moved, and claims that wait for a run. Most need the card;
several can share one session.

| Figure | Where | Status on 10.2 | How |
| --- | --- | --- | --- |
| Dense decode breakdown (Qwen3 8B 27.81 tok/s, LLM-5's table) | llama.cpp decode, LLM-5 | not re-measured; Qwen3 8B is not in the 10.2 set. The 10.2 dense figure is Qwen3.5 9B's 32.72 tok/s, without a breakdown | rocprof `--hip-trace` of the 9B at 0 and 5k depth |
| MoE generation breakdown (25.58 tok/s, LLM-8's tables) | LLM-8 | not re-measured; the 35B generates 35.44 tok/s through Ollama on the shipped image, and patches 120-125 and 134 are not built | `GGML_SCHEDTIME` split timer and rocprof, the shipped image's arguments |
| Gemma 4 token breakdown (48 ms at 64k, LLM-14) | LLM-14 | dispatches re-measured (1,308 per token on the M2 image, 958 with 163-166 on the shipped image, LLM-19); the CPU/GPU split not re-measured | rocprof `--hip-trace` of the shipped image |
| SD 1.5 and SDXL kernel breakdowns (GEMMs 202 ms and 2.23 s per step) | Where the time goes, BLAS-7 | step totals level (SD 1.5 342.3 ms); per-kernel split not re-measured under LLVM 24 | `torch.profiler` |
| SDXL step time | SDXL inference | 2.86-2.94 s per step on 10.2, timed while builds loaded the host; 2.8 on 6.4.4 | the gate's SDXL run (`tools/sdxl-check/sdxl.py`) on a quiet host |
| SDXL end to end and VAE (83 and 99 s, 67 s of sampling) | SDXL inference, SD-12 | not re-measured (UNet step 3.36 -> 2.75 s on 6.4.4 since) | ComfyUI, 20 steps, both VAE precisions |
| fp32 SD 1.5 image (35 -> 10.5 s; 644 and 526 ms per step) | front page, FINDINGS "Speed, start to finish" | not re-measured | ComfyUI `--force-fp32`, warm images |
| fp32 LoRA training (2.87 s per step, TRAIN-1) | TRAIN-1 | not re-measured; fp16 2.50-2.60 s per step | `tools/train_ab.sh` with `--precision fp32` |
| The memory bandwidth bound | card table, LLM-5 | unchanged question: no read-only streaming kernel has measured it at sustained clocks | a read-only streaming kernel at sustained clocks |
| `test-backend-ops`, full suite | Verifying a change | done: 22431/22431 on llama.cpp b12973 with the image's patches, every op on ROCm0 against the CPU | rerun on every image change |
| The intermittent training fault | FINDINGS section 10 | not run on 10.2: the gates train 20 steps | 300-step runs in the setup it occurred in (fp32, PyTorch's attention) |
| Kernel TFLOPS in BLAS-1 to BLAS-6 and BLAS-7's ablations | Done, BLAS-7 | short timings at the boost clock (10-20% high), from the 6.4.4 compiler; `blas4.py` on 10.2 is within 2% (fp32) and 3% faster (fp16) on its largest shape | re-time only where a decision depends on the absolute value |
| Image prompts (LLM-10) and long prompt attention (LLM-11) | LLM-10, LLM-11 | not re-measured; patches 128-132 and 136 ported | an mmproj image prompt; a 13k-token prompt through llama-server |
| Patch 153's bounds, 133's attention-tile spills, 112's overlap on b12973 | LLM-6, LLM-8, LLM-11 | ported, not re-measured on b12973 ([`b9.md`](migration/results/b9.md)) | per-patch off switches, test-backend-ops perf at the models' shapes |

## Done

Measured on the 6.4.4 stack unless a section gives a 10.2 figure; the status
table lists each target's 10.2 figure.

### LLM-24: one-token mat-vec rows shorter than two waves cover

At one token every model's generation is a chain of mat-vecs whose time should
be the weights' bytes over the card's ~240 GB/s; the large products of every
weight format reach 90-100% of it. MoE expert down projections (K = 512 and
704) reached 31-67%, because a block of patch 156's kernel left up to two
thirds of its lanes idle on so short a row. Patch 170 runs those rows one wave
per block with four rows: their kernels 12-35% faster, the same bits,
generation up to 1% (0.1-0.3 ms of a 26-33 ms token, part of it inside the
card's wait on the CPU experts). Shipped; [`mv.md`](migration/results/mv.md)
has the per-format bandwidth table and the shortfalls left (each below 1% of a
token, or the missing integer dot at two or more columns).

### LLM-25: the repetition-penalty sampler

Ollama sends the Qwen Modelfiles' presence penalty (1.5, as the model cards
recommend) with every request. llama-server's penalties sampler runs first in
the chain, while the candidate list is still the whole vocabulary, and looked
each of Qwen's 248,320 entries up in a hash map of recent tokens: 1.6 ms per
generated token on the Ryzen 7 2700X, during which the card and the CPU
experts both wait. Patch 175 visits only the penalized tokens when the list is
the whole vocabulary in token order. Through Ollama: Qwen3.6 35B +6-8%,
Qwen3.5 9B +5-7%, Gemma 4 (no penalty) level, the same text. Ollama's own request
handling costs nothing measurable, and the CPU expert path runs at 90-94% of
the RAM's read rate ([`host.md`](migration/results/host.md)). Shipped.

### LLM-26: chat-length prompts on the fp32 tiles

Turns of 30-500 new tokens, the common case once a conversation sits in the
prompt cache, ran most products on mmq, whose int8 dot products gfx803
emulates at about three instructions each. Patch 181 starts the grouped fp32
MoE GEMM of 118/148 at a tokens-per-expert count per weight type (Q8_0 from 1,
Q4_K and Q5_0 from 8, Q6_K 16); patch 182 runs dense products with a Q4_K,
Q5_0, Q8_0 or Q6_K weight at 16-512 columns on the same tiles. Qwen3.5 9B chat
turns 1.15-1.5x faster and its 2k and 8k reads 4% faster; MoE turns of 440-465
tokens 3-7% faster; generation level. The products run with fp32 activations
instead of q8_1, so the bits change; KL divergence stays level except Gemma 4
at 128-token batches (0.034 -> 0.043), the numerics its longer prompts already
have on the same tiles ([`pk.md`](migration/results/pk.md)). Shipped.

### LLM-27: patch 106's fp32 weight copies outside the fit

Patch 106's prompt GEMM dequantizes a weight into an fp32 copy, taken from the
backend context's memory pool, which never shrinks and which the fit does not
count. An MTP head runs in a second llama context with its own pool, so a
second set of copies appeared on the first long prompt: about 400 MiB nobody
planned, enough to leave Qwen3.5 9B with MTP 90 MiB of free VRAM beside a
desktop. Patch 186 keeps one fp32 weight buffer per device, shared by every
context and ordered across streams by an event: the same bits and speed, the
9B with MTP peaks 443 MiB lower headless and keeps 565 MiB free beside a
950 MiB desktop ([`mf.md`](migration/results/mf.md),
[`perf3.md`](migration/results/perf3.md)). Shipped.

### TRAIN-2: fp16 training over a full-length run

One default `gfx803-train` run per precision, 1200 steps at 512 px on the
same dataset and seed, in the same image (fp16 53 min, peak 4.4 GB; fp32
62 min, 5.9 GB; neither faulted). The two precisions track each other step
for step: the paired losses correlate at
1.0000, fp16's is lower by 0.0007 on average (0.0001 over the first 100 steps,
0.0013 over the last), against a step-to-step spread of 0.10, and neither run
has a non-finite loss. The LoRA weights end as far apart (median per-tensor
cosine 0.968, relative difference 0.26) as one run's step-800 and step-1200
checkpoints are from each other, and images rendered with the two at 1200
steps show the same subject and style, for most prompt and seed pairs the same
composition. fp16 costs no measurable training quality.
`gfx803-train` keeps fp16 as its default.

### TRAIN-1: fp16 LoRA training

SD 1.5 LoRA at 512 px with `--mixed_precision=fp16` against fp32, steps 5-20
of a 20-step run with a warm find-db: 2.87 -> 2.47 s/step with gradient
checkpointing (card peak 5.8 -> 3.6 GB), 2.07 -> 1.73 s/step without (7.1 ->
4.9 GB). The gain is memory traffic: the fp16 GEMM tiles (BLAS-4, BLAS-7)
read half the bytes, and the arithmetic runs at the fp32 rate either way.
Without gradient checkpointing, fp16 fits beside a desktop. `gfx803-train`
trains in fp16 by default; `--precision fp32` remains. TRAIN-2 compares the two
over a full-length run.

### SD-8: fused attention backward

`tools/gfx803_fused_attention.hip` (`attn_bwd::attn_bwd_main`, `attn_bwd::attn_bwd_dq_reduce`, and an
LSE output from the forward), used by `gfx803-train` through `--sdpa`. A fp32
SD1.5 UNet forward and backward at 384 px spends ~97 of 387 ms in PyTorch's
attention at the 48x48 level and 1.4 GB on its matrices; at 512 px it runs
out of 8 GB without gradient checkpointing, and fits in 4.6 GB when the
attention keeps no N x M state.

Design: a block of 2x2 waves owns 64 keys (32 for head size 80), keeps K and V
in LDS and dK/dV in registers, and streams 64-row query tiles; S and dP are
computed once per tile pair from float4 LDS reads, P and dS reach the dV/dK
accumulators of other lanes through DPP row rotations inside the
multiply-adds (the lane tiling below) and the dQ ones through
`ds_bpermute`, LDS rows are
XOR-swizzled instead of padded (padding would push head size 64 past 64 KiB),
operands go through raw buffer loads (one 32-bit offset per access, rows past
N read 0), and dQ is written per key block to scratch slabs that a second
kernel adds in a fixed order. Per call at 4096 tokens, head size 40: 17.6 ms
at sustained clocks (4.3 TFLOPS-equivalent), against 43.2 ms for the previous two-kernel version
that computed S and dP twice, and 59 ms plus 2.6 GB for PyTorch; 2304 tokens
5.9 ms; head size 80 at 1024 tokens 2.9 ms (PyTorch 5.9). A two-kernel
version without scratch built the same way measured 23.0 ms. Training (fp32,
512 px, 4 accumulated, 40 steps, seed 42): 3.37 -> 2.87 s/step, 7.6 -> 5.6 GB;
2.03 s/step at 6.9 GB with `--no-checkpointing`; identical loss.

The lane tiling: lane l has row group (l/2)%8 and key group l%2 + 2*(l/16),
so the P and dS values one lane's dK/dV keys need from the 8 row groups lie
in its own 16-lane DPP row, at rotations of 2, 4, ... 14 lanes, which
`v_mac_f32_dpp` applies to its operand. That took 224 of the 336
`ds_bpermute` per tile pair out of the kernel. Sustained, per call:
head size 40 at 4096 tokens 18.8 -> 17.6 ms, head size 64 at 4096 34.4 ->
33.8 ms, head size 80 at 1024 3.02 -> 2.90 ms; gradients as close to a
float64 reference as before. Unrolling the eight rotation steps (the DPP
control is an immediate) let the compiler hoist each step's lane-dependent
addresses out of the query loop, which pushed head sizes 64 and 80 into
spilling inside it (80: 15% slower); an empty asm on the step's row index
keeps them in place, and the kernel stays at 231-245 VGPRs without spills.
The `dgroup` tables were searched again for the rotation order, and dQ got
one for head size 64.

Left: the slab scratch is 336 MB at 4096 tokens (537 MB at head size 64).
dQ's 112 remaining `ds_bpermute` per tile pair cost 2-6% (timing build
with them removed); a 16-lane DPP row holds 8 row groups but only 2 key
groups, so dQ's exchange across key groups cannot move to DPP alongside
dV/dK's.

### SD-6: multi-wave fused attention

Done in the node (`tools/gfx803_fused_attention.hip`): a block
of four waves handles 128 query rows and shares each 32-key K/V tile, P
values move between lanes instead of through an LDS tile (since SD-9 inside
the multiply-adds, by DPP), and the next K/V tile is prefetched into
registers. Per call, before SD-9: SD 1.5 64x64
self-attention (CFG batch 2, head size 40) 26.3 -> 14.3 ms, 32x32 (head
size 80) 1.95 -> 0.84 ms, SDXL 4096-token self-attention (head size 64,
batch 1) 34.8 -> 12.2 ms; SD 1.5 step attention 129 ms (ComfyUI's own) -> 91 ms.
The kernel reads Q, K and V in ComfyUI's [b, tokens, heads*D] fp16 layout
and writes the output there, which saves the transposes, fp32 casts and
output copy around every call (160 launches per step, 99 -> 92 ms); the K/V
prefetch keeps the fp16 values raw until they go to LDS, or the conversion
waits on every tile's loads (head size 40: 75.8 against 84.3 ms per step).

What made the difference was the multiply-add encoding, not the tiling: the
same multi-wave kernel written with `fmaf()` measured 15.3 ms at head size
40 and 29.8 ms at 64, because gfx803 issues the fused `v_fma_f32` at a
quarter rate (see the card table).

**Left.** Head size 160 stays on ComfyUI's split attention (0.34 ms per
call against the node's 0.79). Head sizes 40-80: SD-9.

**Shared with llama.cpp.** Patch 101's fp32 flash-attention tile kernel
(`fattn-tile-kernel.cuh`) already compiles its inner products to
`v_mad_f32`; the gfx803 build's `v_fma_f32` instructions are division
sequences. The quarter-rate FMA is not a lever there.

### PT-2: PyTorch's warp-size mixing

**On 10.2.** PyTorch 2.15 for gfx8 compiles device code with a 64-lane
`C10_WARP_SIZE`, as for gfx9
([`gfx803-c10-warp-size-64-2.15.patch`](../patches/pytorch/gfx803-c10-warp-size-64-2.15.patch)).
gfx803 runs 64-lane wavefronts only, and host code's `at::cuda::warp_size()`
reports 64; with the device-side value at 32, kernels sized on the host and
numbered, reduced or given shared memory per 32-lane warp on the device
disagreed with themselves. Against the CPU, a build of the same tree without
the patch fails reductions (161 of 206 right), layer norm (170 of 248),
index_put with accumulate (12 of 20), sparse COO coalesce (23 of 45 wrong),
softmax shared-memory sizes (13 of 64 wrong), kthvalue (0 of 108) and median
(40 of 78), faults in embedding backward, and asserts in top-k; with the
patch every one of them passes. Group norm, which needed the 32-lane value
in PyTorch 2.8, reduces its fixed 32x16 tile with a 32-lane sum in 2.15 and
passes 88 of 88 either way. PyTorch's OpInfo comparison on the 10.2 base:
fp32 606 ok, 72 skipped, 22 expected failures, no error; fp16 512 ok, 128
skipped, 54 failures and 9 errors (6.4.4: 584 ok, 94 skipped, 11 expected
failures, 2 errors in fp32; 501 ok, 130 skipped, 54 failures, 8 errors, one
process died in fp16; [`BASELINE.md`](migration/BASELINE.md)).

**On the 6.4.4 stack** (PyTorch 2.8, branch
[`rocm-6.4.4`](https://github.com/spy1134/rocm-gfx803/tree/rocm-6.4.4)), the
global value broke group_norm's weight and bias gradients, so four kernels
were fixed one by one: layer_norm (PT-1); the binary prefix scan behind
`torch.topk`, which wrote top-k results to wrong slots and, through its
assert, hung the GPU until the driver reset it; index_put with accumulate,
which dropped half of the repeated indices' sums; and embedding backward,
which returned wrong weight gradients and faulted on some shapes. A read of
the 14 `aten/` files that use both `C10_WARP_SIZE` and
`at::cuda::warp_size()` named nine suspect kernels, and a second pass over 18
more files five more; a GPU-against-CPU sweep (float64 reference, fp32 and
fp16, shapes chosen to reach each kernel's path) found only the embedding
one wrong among them. FINDINGS section 11 describes them.

Mixing the two values is not a bug by itself: a kernel whose shuffles use
offsets below 32 and whose shared memory is sized from `blockDim` treats each
half of a 64-lane wavefront as its own warp and stays correct. The bug is a
disagreement inside one kernel: a 64-lane ballot or lane-0 store counted with
32-lane warp numbers (the top-k scan), a launch or shared-memory size from one
value and the kernel's indexing from the other (layer_norm), or a fixed block
shape that assumes 32 lanes per warp. Each suspect got a GPU-against-CPU test
of its op, run headless with `AMD_SERIALIZE_KERNEL=3` so that a trapping
assert names its kernel and costs one reset.

**PyTorch's OpInfo comparison.** PyTorch's own test of every operator on the
GPU against the CPU (`test_ops.py`, `test_compare_cpu`: each op's reference
inputs, one dtype per op, tolerance 1e-3; 691 tests on 2.8) catches what the
audit missed. On the 6.4.4 base image 584 pass, 94 are skipped by the tests themselves
(non-deterministic outputs, MAGMA, slow cases), 11 are expected failures, and
the 2 errors are Cholesky, which needs MAGMA (FINDINGS section 4); those two
tests lack the MAGMA skip the other linear algebra tests have. No process
died. `tools/correctness-suite/pytorch/opinfo_compare_cpu.sh` runs it.

That test checks one dtype per op, float32 for most, so the script's
`--fp16` mode runs every op that has float16 on the GPU against float32 on
the CPU. Besides the expected differences (random output, integer casts of
out-of-range values, tie order, float16 rounding), it found `torch.mode`
wrong in fp16, from two compiler bugs (FINDINGS section 4,
`patches/llvm/0003-*` and `0004-*`), and `nonzero_static` with an empty input and
`size` > 0 dying of a division by zero in its launch arithmetic (every
PyTorch 2.8 build). `linalg_check.py`'s
batched eigh case failed intermittently because the HIP runtime's cache
invalidate before each dispatch could run ahead of the previous kernel's end;
`patches/clr/` now waits for it (FINDINGS section 4).

### LLM-9: one q8_1 conversion per shared input

[`111-mmvq-reuse-quantized-src1.patch`](../patches/ollama/llama-cpp/111-mmvq-reuse-quantized-src1.patch):
each quantized matrix-vector product converted its fp32 input to q8_1 in a
kernel of its own, also when the product before it had just converted the
same input (attention's q, k and v; a DeltaNet layer's four input
projections), and every repeat cost a dispatch. The converted input is now
kept until a node writes over it. Generation: Qwen3 8B 30.1 -> 30.3-30.8
tok/s, Qwen3.6 35B-A3B with experts in system RAM 24.0-24.2 -> 24.5-24.6;
the same perplexity to the last digit. Not specific to gfx803.

### LLM-4: prompts through dequantize + fp32 SGEMM

[`106-gfx803-cublas-prompt.patch`](../patches/ollama/llama-cpp/106-gfx803-cublas-prompt.patch)
sends quantized matmuls with 128 or more columns (prompt batches) to cuBLAS in
fp32 on gfx803, where the base image's shim runs them, instead of mmq's
emulated int8. Three things had to change. llama.cpp chose fp16 compute with
fp16 accumulation for quantized weights on every AMD GPU, which bypasses the
shim. Weight rows of 4096 or 14336 floats are multiples of 8 KiB, so the
weights are dequantized straight into rows padded by 16 floats (14336 x 512 x
4096: 2.8 -> 4.1 TFLOPS). And mmq was chosen before cuBLAS was considered.
Weights whose fp32 copy would exceed 512 MiB (output heads, which reach this
path only when every token's logits are computed) keep mmq: a 2.5 GB copy
next to the model ended in a GPU memory fault.

- Crossover, Qwen3 8B prompt tok/s by batch, cuBLAS vs mmq: 64: 132 vs 146,
  96: 130 vs 149, 128: 178 vs 154, 512: 222 vs 162.
- llama-bench pp512: Qwen3 8B 163.5 -> 222.8, Qwen2.5-Coder 7B 166.9 ->
  230.5; 8192 deep 127.6 -> 158.8 and 57.2 -> 64.1; Qwen3 8B pp12288 135.0 ->
  172.7.
- Ollama, ~5.2k-token prompt: Qwen3 8B 149 -> 215 tok/s, Qwen2.5-Coder 7B
  107 -> 136; generation unchanged.
- Precision: KL divergence against the CPU backend, Qwen2.5-Coder 7B 0.00152
  -> 0.00094, Qwen3 8B 0.0103 -> 0.0086. test-backend-ops MUL_MAT 1301/1301,
  MUL_MAT_ID 931/931, FLASH_ATTN_EXT 3982/3982.
- MoE models gain only through their dense layers (+4-5% on Qwen3.6
  35B-A3B); their experts keep mmq (LLM-6).
- At Ollama's 512-token batches, half of a dense model's prompt GEMMs
  (4096-row outputs: attention projections, the FFN down projection) had too
  few 64x128 tiles for the shim's two-wavefront tile and ran on its 64x64
  form, whose fp32 slices are 8 deep: 2.9-4.0 TFLOPS against 4.3-5.0 for the
  64x128 tile at the same shapes. The shim takes 64x128 for those fp32 calls
  now (bit-identical): a 13,513-token prompt with llama-server, Qwen3.5 9B
  63.1 -> 54.8 s, Qwen2.5-Coder 7B 65.7 -> 59.1 s. With 1024-token batches,
  where every call already had enough tiles, the same prompts take 53.0 and
  57.3 s (compute buffer +72 MiB); Ollama's default batch stays 512.

### LLM-7: DeltaNet conv-input concat

[`107-concat-transposed-src1.patch`](../patches/ollama/llama-cpp/107-concat-transposed-src1.patch)
gives CONCAT along dim 0 with a transposed second operand (Gated DeltaNet's
convolution input, in Qwen3.5/3.6 and Qwen3-Next) a tiled kernel. The generic
kernel read the transposed operand with lanes 32 KiB apart: 27 ms per call,
0.83 s of a 2048-token batch of Qwen3.6 35B-A3B. Now 1.14 ms; Qwen3.6 pp2048
244 -> 270 tok/s at a 2048-token batch. Not specific to gfx803.

### BLAS-6: GEMMs with 1-8 columns

Measured on the 6.4.4 stack with Chatterbox's TTS, which the 10.2 images do
not include; the kernel is unchanged in the shim and serves any PyTorch model
that decodes one token at a time.

A PyTorch model that generates one token at a time multiplies each weight
matrix by 1 or 2 columns (2 with classifier-free guidance). rocBLAS ran the
fp16 calls (op(A) = T) on a Tensile kernel with a 128x32 macro tile, and the
shim ran the fp32 calls on its own tiles; with 2 columns almost all of each
tile was idle. `gfx803_sgemm_small_n_kernel` handles n <= 8 with op(A) = T
like a GEMV: each wavefront owns two rows of C, its lanes read K in 16-byte
loads, all columns' sums stay in registers, and a butterfly reduction ends
each row. When K is long enough, up to four wavefronts share a row and add
their sums through LDS, because a 1024-row weight otherwise leaves 3-4
wavefronts per SIMD. The shim now takes fp16 calls of this shape from
rocBLAS.

`F.linear` at batch 2 on the RX 590, before and after:

| Weight | fp16 | fp32 |
| --- | --- | --- |
| 1024 -> 1024 | 249 -> 14 us | 120 -> 24 us |
| 1024 -> 4096 | 263 -> 64 us | 261 -> 77 us |
| 4096 -> 1024 | 987 -> 44 us | 412 -> 82 us |
| 1024 -> 8194 | 355 -> 92-221 us | 507 -> 148 us |

In Chatterbox's 0.5B token model (30 Llama layers at batch 2), the linear
layers per token fall from 75.6 to 7.0 ms in fp16 and from 43 to 10.1 ms in
fp32. A whole token falls from 88 to 25.7 ms, and a 4.4 s sentence from 11.8
to 4.9 s; the rest is now CPU time, the Python decode loop.

The kernel sums in a different order than the tiles, so its results differ
from theirs in the last bits. Errors against a float64 CPU reference equal
the old path's in every layout tested (`linear`, misaligned rows, `addmm`
with beta, transposed activations, `bmm`; n from 1 to 10, fp16 and fp32).
Of the shim's 46 reference GEMMs, 44 stay bit-identical; the two with one
column that now take this kernel differ by 3e-7 relative. Chatterbox's
token model matches the CPU as before: fp32 logits 8.7e-7, fp16 5.6e-4.
`GFX803_SGEMM_SMALL_N=0` switches the kernel off.

### BLAS-5: TN, NT and TT layouts

`gfx803_sgemm_tile_g` in
[`gfx803_sgemm.h`](../patches/sgemm-shim-batched/gfx803_sgemm.h)
serves the transposed layouts that `torch.nn.Linear` (TN) and its weight
gradient (NT) produce. NN keeps `gfx803_sgemm_tile_p_fast`. Three changes,
each measured on its own:

- **Transposed B staged like A in NN.** Four N-contiguous values per float4
  load and one LDS write, instead of lanes strided by ldb. SD 1.5's weight
  gradients go from 2.5-3.2 to 3.8-5.3 TFLOPS.
- **A 32-deep K slice for a transposed A.** Each row of A is then read in
  128-byte pieces instead of 64. The two other ways of staging a transposed A
  measured slower: single floats with 16 lanes along K, and the old float4
  mapping with a 16-deep slice.
- **Grouped tile order when A is larger than the 2 MiB L2.** Walking row tiles
  re-reads all of A from DRAM for every column tile. Groups of 8 column tiles
  that walk the row tiles together read it once per group. Applied to NN, the
  same grouping made large GEMMs slower, so NN is not grouped.

Which B staging and tile order win depends on how B's rows are aligned. With
rows at multiples of 256 bytes (nn.Linear's widths), single floats for K >=
2048 and grouped order measured best. Rows padded off that alignment
(llama.cpp's prompt GEMMs after LLM-4) measured best with float4 B in
row-tile order (8192 x 2048 x 2048: 2.1 -> 3.9 TFLOPS). TN GEMMs with A
within L2, and K <= 64, stay on `gfx803_sgemm_tile_p_fast`, which measured
the same or faster there.

**Leading dimensions that are multiples of 8 KiB** (2048 or 4096 floats) put
every row of a K-contiguous operand in one DRAM channel. 2048^3 TN runs at
3.4 TFLOPS against 4.95 for NN, and llama.cpp's 14336 x 512 x 4096 at 2.85.
Padding the leading dimension by 16 floats takes the same GEMMs to 3.6 and
4.1. Grouping made these shapes worse (TN 2048^3 2.9, NT 1.4), so they keep
the older kernels. The fix for them is a padded layout where the matrix is
allocated, which is part of LLM-4.

Results:

- **Correctness.** Bit-identical to the previous shim on 3000 random GEMMs
  (every layout, odd sizes and leading dimensions, offsets, batched,
  alpha/beta), the 46-case reference set and the 300-case PyTorch sweep
  (worst error against CPU float64 2.2e-6). A debug build ran the old and new
  kernels side by side on all 12,000+ GEMM calls of two SD 1.5 runs: 0 differ.
- **Kernel speed, TFLOPS** (old -> new, best of both measurement orders):

  | shape (M x N x K, layout) | old | new |
  | --- | --- | --- |
  | 2560 x 8192 x 320 TN (GEGLU proj) | 3.19 | 4.45 |
  | 5120 x 2048 x 640 TN | 2.80 | 4.40 |
  | 640 x 2048 x 2560 TN (feed-forward out) | 2.23 | 3.58 |
  | 1280 x 512 x 5120 TN | 1.97 | 3.20 |
  | 10240 x 512 x 1280 TN | 2.72 | 3.56 |
  | 320 x 2560 x 8192 NT (weight gradient) | 2.73 | 5.04 |
  | 640 x 5120 x 2048 NT | 2.94 | 5.29 |
  | 320 x 320 x 8192 NT (32x32 tile) | 1.58 | 2.50 |
  | 40 x 4096 x 4096 x3 NT (attention backward) | 1.69 | 2.55 |
  | 1000 x 3000 x 700 TT | 2.90 | 4.38 |
  | 4096 x 512 x 14336 TN, padded ld | 3.20 | 3.76 |

- **SD 1.5 inference** (ComfyUI, 20 steps, fp32, 512 px): 557 -> 526 ms per
  step with the node, 675 -> 644 without it. Without the node the latent is
  bit-identical to the old shim's. With the node it differs by at most 1.1e-4
  (relative L2 2e-6); see "Measuring" for why that is not a GEMM difference.
- **Training** (Sherlock, 40 steps, seed 42, shared find-db): 3.63 -> 3.37 s
  per steady step, avr_loss 0.204 -> 0.203, no GPU faults.

### BLAS-1, BLAS-2: pipelined 64x64 and 32x32 tiles

[`gfx803_sgemm.h`](../patches/sgemm-shim-batched/gfx803_sgemm.h)
adds `gfx803_sgemm_tile_p_fast` (64x64) and `gfx803_sgemm_tile_p2_fast`
(32x32) for fp32 calls with B not transposed. Each thread issues the LDS reads
for the next K step before the multiply-adds of the current one, and with A
not transposed it fetches A with one float4 (64x64) or float2 (32x32) load.
Transposed-B calls and fp16 keep the previous kernels, which gained the same
LDS prefetch.

- Bit-identical to the previous shim: 46 of 46 reference cases and 300 of 300
  random GEMMs; worst error against a CPU float64 product 2.2e-6.
- torch fp32 matmul, ms (previous shim -> this one):

  | shape (M x N x K) | before | after |
  | --- | --- | --- |
  | 2048 x 2048 x 2048 | 5.22 (3.3 TFLOPS) | 3.56 (4.8) |
  | 4096 x 4096 x 4096 | 45.7 (3.0) | 34.1 (4.0) |
  | 4096 x 1280 x 320 | 1.19 | 0.86 |
  | 4096 x 320 x 1280 | 1.18 | 0.78 |
  | 512 x 1280 x 11520 (conv at 16x16) | 5.98 | 4.16 |
  | 128 x 1280 x 11520 (conv at 8x8, 32x32 tile) | 2.37 | 1.73 |
  | 4096 x 8 x 320 (LoRA down) | 0.064 | 0.052 |
  | 4096 x 320 x 8 (LoRA up) | 0.038 | 0.041 |
  | 4096 x 320 x 320, A transposed | 0.310 | 0.322 |
  | 2048 x 2048 x 2048, B transposed | 6.45 | 5.46 |

  These are plain `A @ B` on contiguous tensors, which reach the shim as NN;
  `torch.nn.Linear` reaches it as TN (BLAS-5).
- SD 1.5 LoRA training: 4.0 s per step against about 4.1 before.

### BLAS-4: fp16 operands on the fast tiles

rocBLAS's fp16 GEMMs in the TN, NN and TT layouts widen each fp16 operand to
fp32 inside the inner loop and ran 1.3-1.9x slower than the shim's fp32 tiles
at equal shapes (the NT layout was worse still and already on the shim). The
fast tiles now read fp16 operands with wide loads, widen once, accumulate in
fp32 and round once at the store, in all four layouts and the batched calls:
31 GEMM cases 1.0-2.4x faster (median 1.5x) at the same error against
float64, and the fp16 SD 1.5 step 602 -> 483 ms (convolutions 228 -> 147 ms,
linears 176 -> 137 ms). Details in FINDINGS section 8.

### SD-3, SD-4, SD-5: ComfyUI node

[`tools/ComfyUI-gfx803-attention/`](../tools/ComfyUI-gfx803-attention/)
replaces three operations in ComfyUI's SD 1.5 and SDXL UNets with HIP kernels from
[`tools/`](../tools/):

- **Attention** (`gfx803_fused_attention.hip`): one pass with an online
  softmax, so the N x M score matrix is never stored. Hooks
  `F.scaled_dot_product_attention` and ComfyUI's split and optimized
  attention for head sizes 40, 64 and 80 (fp16 inputs are computed in fp32);
  160 stays on ComfyUI's path, where the fused kernel was slower. Calls that
  need gradients go to PyTorch.
- **GroupNorm** (`gfx803_group_norm_silu.hip`): one block per group, float64
  accumulation, float4 loads and stores; fp32, up to 128 channels per group.
- **GEGLU** (`gfx803_geglu.hip`): the split, exact-erf GELU and product in
  one pass; fp32 only, like the GroupNorm, so at ComfyUI's default fp16 only
  the attention runs (SD-10).

Correct against CPU float64 (attention within 3.5e-6 relative, GroupNorm and
GEGLU within 1e-5, over odd shapes, 2-D/3-D and non-contiguous inputs); a
full ComfyUI txt2img differs from a CPU run's by at most 0.3/255. An SD 1.5
fp32 step at 512 px: 644 -> 526 ms. Per call (batch 2, 8 heads), ms:

| | PyTorch SDPA | ComfyUI split | node |
| --- | --- | --- | --- |
| self-attention 64x64 (D 40) | 58.1 (2.3 GB extra) | 49.7 | 26.3 (10 MB) |
| cross-attention 64x64 | 2.20 | 1.09 | 0.69 |
| self-attention 32x32 (D 80) | 4.68 | 3.95 | 3.61 |
| self-attention 16x16 (D 160) | 0.49 | 0.34 | 0.79, not used |

GroupNorm 0.194 -> 0.166 ms at (2, 320, 64, 64); GEGLU 1.075 -> 0.638 ms at
8192 x 2560. The node is not part of the images (the comfyui image carries
only the fused attention, for training):
`tools/ComfyUI-gfx803-attention/install.sh` compiles the kernels (with the
base image's `hipcc` if the host has none) and copies the node into
`ComfyUI/custom_nodes/`.

### PT-1: layer_norm

PyTorch's HIP layer_norm was wrong on gfx803: its device code reduced over
32-lane warps (`C10_WARP_SIZE` was 32 for every AMD target except gfx9) while
the host launched it with 64-wide blocks (`at::cuda::warp_size()`). On the
6.4.4 stack (PyTorch 2.8) a patch sized layer_norm's launches by the compiled
warp size, because the global 64-lane value broke group_norm's weight and
bias gradients for more than 128 rows there; native layer_norm then matched a
CPU float64 reference in 80 of 80 runs, all three gradients included. On 10.2
(PyTorch 2.15) the global 64-lane value covers it (PT-2): 248 of 248 layer
norm checks, forward and gradients, against 170 of 248 without it. Details:
FINDINGS section 5 (and section 11 for the PyTorch 2.8 patches).

### LLM-1: SDWA dot product in the decode kernels

[`104-gfx803-sdwa-dp4a.patch`](../patches/ollama/llama-cpp/104-gfx803-sdwa-dp4a.patch)
computes `ggml_cuda_dp4a` with SDWA byte-select multiplies in the decode
kernels (mmvq, flash attention). It frees registers: decode kernels above 128
VGPRs 56 -> 1, spills 2 -> 0, and 4-8 token decode matmuls up to 1.6x faster
(q2_K 8 tokens 2137 -> 1324 us, q3_K 4 tokens 809 -> 569, q8_0 4 tokens 426 ->
347). Single-token matmuls are unchanged and 2 tokens lose 1-11% (LLM-1b).
Applied everywhere, SDWA was slower in the prompt kernels (q8_0 tiles 21.6 ->
26.2 ms at 512 tokens, which the IQ types use too) and for table-lookup
operands (IQ4_XS decode up to 2.6x), so those call `ggml_cuda_dp4a_plain`, the
compiler's byte-wise product, and match the unpatched build. Ollama at a
5.2k-token context: Qwen3 8B and Qwen2.5-Coder 7B (Q4_K_M) generate 6-7%
faster (24.9 -> 26.6, 28.4 -> 30.5 tok/s), prompts and Qwen3.5 9B IQ4_XS
unchanged; output bit-identical. test-backend-ops: MUL_MAT 1301/1301,
MUL_MAT_ID 931/931, FLASH_ATTN_EXT 3982/3982.

### LLM-2: q5_K decode

[`105-gfx803-q5k-decode.patch`](../patches/ollama/llama-cpp/105-gfx803-q5k-decode.patch)
reads q5_K's d/dmin and scales with one 16-byte load. With 104, the q5_K
matmul (4096x14336) goes from 233 to 224 us for one column and from 287 to
278 us for two.

## How to work on this

### Measuring

- **Profilers.** `rocprof --hip-trace --stats`, `rocprofv3 --kernel-trace
  --stats` and `torch.profiler` record kernels in the images, with the SGEMM
  shim preloaded or not.
- **Per-module timing without a profiler.** Register forward pre- and
  post-hooks on every leaf module (and on attention modules) that record a
  `torch.cuda.Event`; run one warm-up forward, then one timed forward, and sum
  `start.elapsed_time(end)` per module class. This is how the SD breakdown
  above was measured. Events do not synchronize, so the overhead is small.
- **Which GEMMs a workload issues.** `GFX803_SGEMM_SHIM_VERBOSE=N` makes the
  shim print its first N calls (`sgemm`, `gemm_ex`, strided-batched forms)
  with layout, m, n, k, batch and its decision. Sum 2mnk x batch per layout
  for the FLOP shares.
- **Warm up first.** The first pass through MIOpen with a fresh find-db runs
  MIOpen's Find, which times every candidate solver: one SD UNet pass then
  logs about 4x the GEMM FLOPs of a real step. In training, each new bucket
  size triggers Find again (~50 s on that step), so judge training speed by
  steady steps, not tqdm's average.
- **ComfyUI end-to-end timing.** The first image after a start with a fresh
  find-db runs MIOpen's Find (~2 minutes for SD 1.5 at 512 px); time the
  images after it, in the same container, and use several seeds.
- **Older kernel figures.** The TFLOPS figures in BLAS-1 to BLAS-6 and in
  BLAS-7's ablations are short timings that ran at the boost clock: compare
  them with each other, not with sustained figures, which read 10-20% lower.
- **SD harness.** For end-to-end timing use the server: run the comfyui
  image's `main.py` with the flags under test, post an API-format workflow to
  `/prompt` and read the node times from the `executing` events on `/ws`.
  In-process runs (below) skip `main.py`'s allocator setup and run out of
  memory in the VAE decode of a 512 px SD 1.5 image after sampling, which the
  server does not. ComfyUI can also run in-process: put `/opt/ComfyUI` on
  `sys.path`, set `sys.argv` to ComfyUI's flags, call
  `comfy.options.enable_args_parsing()`, load with
  `nodes.CheckpointLoaderSimple().load_checkpoint(...)`, and use
  `model.model.diffusion_model` directly or `nodes.KSampler().sample(...)`.
  Use `--use-split-cross-attention` for anything with gradients (ComfyUI's
  default sub-quadratic attention writes `exp(..., out=...)` in place and
  cannot be differentiated). The service runs ComfyUI's default fp16 UNet with
`--lowvram --use-split-cross-attention`; add `--force-fp32` for fp32
comparisons. A 512 px
  forward and backward with PyTorch's attention does not fit in 8 GB without
  gradient checkpointing; with the fused training attention (SD-8) it does.
- **GEMM speed.** Time `A @ B` with CUDA events; build transposed operands
  as `.t()` views to reach each rocBLAS layout. Keep the card under load for
  about 2 s before the first timing and time each case for tens of
  milliseconds, so every number is taken at the power-limited ~1.34 GHz
  rather than the boost clock (see the card table); a variant timed first,
  or with a few calls, otherwise reads up to 20% fast. Buffers at different
  physical addresses also run at different speeds (DRAM channel mapping),
  and on some kernels the difference between two processes reaches 25%:
  alternate the variants over several processes and compare medians.
- **Which GEMM call differs.** A debug shim that includes the old and new
  headers in two namespaces runs both kernels on every intercepted fp32
  call, compares them byte for byte, and prints the parameters of any call
  that differs. It answers whether an end-to-end difference comes from the
  shim at all.
- **ComfyUI end-to-end comparisons.** Compare runs in separate processes. In
  one process, a second identical sampling differs from the first (latent
  max 2.4e-3 without the node, 6.4e-3 with it), with either shim. Separate
  processes with the same binaries are bit-identical. With the node
  installed, the result also depends on GPU timing. The latent differs by
  1e-4 when only the GEMMs get faster, even though every GEMM call is
  bit-identical (debug shim) and each node kernel is deterministic on its
  own (same inputs, eight different dirty-memory states). The source of this
  dependence is not found yet.
- **llama.cpp kernels.** `test-backend-ops perf -o MUL_MAT -b ROCm0 -p
  'type_a=q4_K,.*n=512,'` (the `-p` filter is a regex over the case string).
  To compare two builds fairly, run the same `test-backend-ops` binary against
  each build's `libggml-hip.so`.
- **Ollama end to end.** A fixed ~5k-token prompt, `temperature 0`,
  `top_k 1`, `seed 0`, 128 tokens with log-probabilities, through
  `/api/generate`; compare tokens and log-probabilities between images, and
  read `prompt_eval_duration` and `eval_duration` for the speeds.
- **Register use.** Extract the gfx803 code object (`.hip_fatbin` section,
  `clang-offload-bundler --unbundle`, one bundle per translation unit) and read
  `.vgpr_count` and `.vgpr_spill_count` with `llvm-readelf --notes`.

### Building and iterating

- **Shim.** Compile in the base image without rebuilding it:
  `hipcc -O2 -fPIC -shared --offload-arch=gfx803 sgemm_shim.cpp -o
  libtest.so -lrocblas -ldl`, then mount the result over the library the
  image preloads (`/opt/rocm/core-10.2/lib/libgfx803_sgemm_shim_batched.so`,
  the image's `LD_PRELOAD`) in a test container. `GFX803_SGEMM_MIN_TILES64` / `GFX803_SGEMM_MIN_TILES32` override
  tile choice (0 = always, -1 = never), `GFX803_SGEMM_SHIM_DISABLE=1` passes
  everything to rocBLAS. In the image the shim builds in its own stage, so a
  shim change rebuilds only that stage.
- **Node kernels.** `tools/ComfyUI-gfx803-attention/install.sh` recompiles a
  kernel library whenever its `.hip` source is newer than it, then copies the
  node into ComfyUI; restart ComfyUI afterwards. The comfyui image builds the
  training attention from `tools/` (`docker build --build-context
  tools=tools ...`).
- **llama.cpp.** Patches in `patches/ollama/llama-cpp/` apply with
  `git apply` in `Dockerfile-Ollama` (Ollama applies everything under
  `llama/compat` in file-name order), each checked by
  `patches/ollama/check-markers.sh` against `markers.tsv`. The scheduler
  patches in `llama-cpp-sched/` (112, 139, 140, 146, 151, 154, 155, 158, 159,
  161) apply before the CPU build as well, because the scheduler is compiled
  into the `libggml-base` that build installs, and the build greps the
  installed library for their switches. The HIP kernels compile with
  `HIP_DEVICE_FLAGS` (`-mllvm -amdgpu-sched-spill-area-revert=1 -Xarch_device
  -fno-slp-vectorize`, MV-7). To build
  `test-backend-ops` from the patched tree, the Ollama builder's llama.cpp
  needs Ollama's compat sources (`llama/compat/*.cpp`, `*.h`) added to its
  `src/CMakeLists.txt`, or it fails on missing `llama-ollama-compat.h` and
  then on undefined compat symbols. Run the test binaries in the base image
  (it has the gfx803 rocBLAS) with `LD_LIBRARY_PATH` pointing at the build's
  `bin/`. Editing a patch file's header text reruns the image's llama.cpp
  build (~12 min).
- **PyTorch.** Patches in `patches/pytorch/` (the 64-lane warp size and the
  int8 GEMM route for 2.15), each with a `.sh` driver that applies it with
  `git apply` and checks a marker; `build-pytorch-2.15.sh` builds it. Any
  change in that folder, header text included, reruns the PyTorch build:
  hours without a warm ccache.
- **MIOpen.** A change in `patches/miopen/` rebuilds MIOpen and the base
  image's later stages. Old find-db records keep their solver choices until
  the user find-db is cleared.
- **Compiler.** A change in `patches/llvm/` rebuilds the toolchain image and
  every library compiled with it (hours); `patches/llvm/check-codegen-10.2.sh`
  tells the fixed compiler from the stock one for each patch.

### Verifying a change

Run what the change can affect, on the image's own binaries:

- **Shim:** bit-identity against the previous shim over a fixed set of GEMMs
  (all transposes, plain and batched, beta 0 and non-zero, odd sizes) and a
  few hundred random ones (odd leading dimensions, pointer offsets, batch
  strides, alpha/beta), plus their error against a CPU float64 product.
- **SD:** `training/gfx803_unet_check.py` (ops forward and backward,
  then the full UNet, against the CPU); a ComfyUI txt2img compared with a CPU
  run of the same seed (latent relative L2 ~1e-5, image within 1/255); for
  convolution changes, every SD 1.5 conv shape forward and backward-data
  against CPU float64 and the VAE latent check (FINDINGS section 11).
- **Training:** 20 `gfx803-train` steps (fp16, the default; also with
  `--precision fp32` when a change touches fp32 paths); avr_loss 0.15-0.2 is
  healthy, 3-4 means broken GPU math.
- **Node kernels:** `tools/correctness-suite/pytorch/attention_check.py` and
  `attention_train_check.py` (forward and backward against float64), then a
  ComfyUI image against the previous build.
- **llama.cpp:** `test-backend-ops test -o MUL_MAT`, `MUL_MAT_ID`,
  `FLASH_ATTN_EXT` (or the full suite, whose `SOLVE_TRI` cases above 64x64
  need the stale-L1 fix) against the CPU backend, and Ollama
  greedy output against the previous image on a Q4_K_M and an IQ4_XS model.
- **Stability:** no `VM fault` / `ring timeout` lines in `journalctl -k` over
  the run; for kernels that run for long periods, the 45-minute block replay
  under full load (FINDINGS section 3).

### Lessons that cost time

- **Measure every path a change touches.** Patch 104 was a win in the decode
  kernels and a loss in the prompt kernels and for one operand type; the
  first version applied it everywhere and slowed the IQ4_XS model's prompts by
  8%.
- **Check what a global macro reaches before changing it.** In PyTorch 2.8
  redefining `C10_WARP_SIZE` for gfx8 fixed layer_norm and broke group_norm's
  backward, so the 6.4.4 stack fixed four kernels one by one. In 2.15 the
  same change is the fix (PT-2), because group norm states its 32-lane tile
  itself; it was accepted only after the checks ran with and without it.
- **Speed claims from microbenchmarks did not survive end-to-end checks.**
  Several kernel-level gains reported for this work shrank or vanished in a
  real step (the shim's +50% on large GEMMs is ~2% of a training step).
  Quote end-to-end numbers next to kernel numbers.
- **Plain `A @ B` benchmarks miss the hot layout.** Linear layers are TN;
  benchmark with the layouts the workload's call log shows.
- **Power-of-two leading dimensions are their own case.** A 2048^3 or
  4096-wide benchmark measures DRAM channel conflicts, not the kernel. A tile
  order that won on SD's shapes lost 15-55% on those. Always include padded
  and real-model leading dimensions next to the square case.
- **Check that the new code runs before timing it.** A scheduler patch was
  measured as giving nothing while its condition never matched; a counter or
  a log line on the new path shows that at once.
- **Name the configuration in every saved result.** A log taken with a tile
  forced on every call (`GFX803_SGEMM_W2=1`) was later read as production
  timing and produced a target that did not exist.

