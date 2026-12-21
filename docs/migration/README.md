# Migration archive: ROCm 6.4.4 to ROCm 10.2

This directory records how the stack moved from ROCm 6.4.4 to ROCm 10.2. AMD dropped gfx803 in ROCm 6.0, so a newer
release fixes nothing for this card by itself: every layer that carries a gfx803 patch had to be checked against the
new source, and every patch re-proven on the card. The move ended with one stack: the base, ComfyUI and Ollama images
all run on ROCm 10.2, and the LLM image is at or above the 6.4.4 stack's speed with the same correctness.

The 6.4.4 stack is kept in branch `rocm-6.4.4`.

## Method

1. **Survey** ([survey/](survey/README.md)): every patch of the 6.4.4 stack read against the source of the target
   releases, with a verdict (carry, re-port, not needed) and the file and line it rests on. Nothing built.
2. **Baseline** ([BASELINE.md](BASELINE.md)): reference outputs and speeds of the 6.4.4 images, so every later gate
   compares against data.
3. **Spike** (A1): does the card run on the 10.2 runtime at all. Everything else depended on it.
4. **One variable per phase**, bottom-up: runtime, compiler, math libraries, MIOpen, PyTorch, the images; the
   llama.cpp rebase as its own track. When a later change forced a rebuild of the chain (R1-R5), the whole gate set
   ran again on the result.
5. **Gate on the card**: each phase ends with the original reproducers and checks run on the RX 590 against the
   baseline. A patch that only applies is not counted as verified.

[ROADMAP.md](ROADMAP.md) is the plan as it ended: targets, rules, the phase record, the decisions and the parity
tables.

## Phases

| Phase | What it changed | Results | Gate result |
| --- | --- | --- | --- |
| S | Source survey of every patch | [survey/](survey/README.md) | Verdicts by source reading; later phases supersede them |
| 0 | Baseline of the 6.4.4 stack | [BASELINE.md](BASELINE.md), [phase0.md](results/phase0.md) | Every later gate item has a reference number |
| A1 | ROCR: legacy doorbell, double-mapped AQL ring, no image support on gfx7/8 | [a1.md](results/a1.md) | gfx803 enumerates; 10,000 HIP launches right |
| A2 | CLR cache-invalidate fix, device printf, image assembly rules | [a2.md](results/a2.md) | Stale-cache probes pass with the fix, fail without; graph replay on the per-command path (D5) |
| A3 | Four AMDGPU compiler fixes on LLVM 24, comgr | [a3.md](results/a3.md) | Four reproducers pass patched and fail stock |
| A4 | rocBLAS/Tensile, SGEMM shim, rocSOLVER, rocSPARSE | [a4.md](results/a4.md) | `probe_rocblas` 511/511; small-GEMM patch retired (D6) |
| A5 | MIOpen 3.6.2 | [a5.md](results/a5.md) | Correctness suite and solver checks pass; weight-gradient speed level |
| A6 | PyTorch 2.15, torchvision, torchaudio | [a6.md](results/a6.md) | OpInfo and all checks pass with `C10_WARP_SIZE` 64 (D7) |
| A7 | Base image, ComfyUI image, LoRA training | [a7.md](results/a7.md) | SDXL deterministic, as close to fp32 as 6.4.4; training 2.50 s/step |
| A8 | LLM image on the 10.2 base | [a8.md](results/a8.md) | Correct; parity reached on R5 with B7 and B8p |
| R1 | LLVM 0005 (M0 across calls), 0006 (no i8 SLP), shim loads, Tensile WGM fix | [r1.md](results/r1.md) | Compiler gate and part of the card gate pass |
| R2 | LLVM 0007-0009 | [r2.md](results/r2.md) | Superseded: 0008 on by default spilled more |
| R3 | 0008 off by default | [r3.md](results/r3.md) | Full card gate passes |
| R4 | LLVM 0010 (mad24 for Q4_K matmul) | [r4.md](results/r4.md) | Full card gate passes; q4_K at 9-33 columns back to 6.4.4's time |
| R5 | ROCR SDMA blit and private paged host memory in the base | [sdma.md](results/sdma.md), [hostmem.md](results/hostmem.md) | Full card gate passes; LLM parity with the baseline |
| R6 | ROCclr producers-only slot in the base; 170 and 175 in the Ollama image (branch perf2) | [r6.md](results/r6.md) | Passed: LLM side bit-identical and 4-20% faster generation; the SDXL divergence did not reproduce (21 of 21), the fp32 conv backward case is an older bug (CV); the base ships as `rocm-gfx803:rocm10.2` |
| R7 | ROCclr producers-only slot with the MTYPE_NC proof (B27) in the base; 168 in a test Ollama image | [r7.md](results/r7.md) | Passed: probes as in b27.md, PyTorch/MIOpen/math gate = R6's counts, SDXL latent = R3-R6; LLM side same texts, KLD digits equal, generation +0.7-1.5%; the base ships as `rocm-gfx803:rocm10.2` |
| perf3 | Shipped image: R6 base with 170, 175, 176, 177, 181, 182, 186 | [perf3.md](results/perf3.md) | Gate passes (KLD digits equal to the reference); generation +4.5-15% short, +7-20% after 2k against perf1; Qwen3.5 9B MTP fits beside a desktop (565 MiB free) |
| perf4 | Shipped image: perf3 with 187 and 189 (opt-in) | [perf4.md](results/perf4.md) | Gate passes (KLD digits and texts equal to perf3); generation +0.2-1.2%, reads level |
| M3 | Shipped image: patch 192's image with 168, 193, 194, 196 and 199 on the R7 base | [m3.md](results/m3.md) | Gate passes, KLD digits equal except 194's intended change (35B `-ub 16` 0.0056 -> 0.0050); generation +1-2.6%, Qwen4 at 128k +20-30% from 64k deep, 16-31 token prompts 0.74-0.89x the time |
| SDMA | ROCR SDMA blit for GFX7/8 | [sdma.md](results/sdma.md) | Copies overlap kernels again; Gemma 4 2k read 460.7 tok/s |
| HOSTMEM | libhsakmt paged host memory `MAP_PRIVATE` | [hostmem.md](results/hostmem.md) | Second-long queue evictions in prompt reads 8 to 0 of 132 requests |
| B1 | Unpatched llama.cpp b12734 | [b1.md](results/b1.md) | 21004/21004 operator tests; prompts at 5-22% of baseline speed |
| B2 | Correctness patches and clean carries | [b2.md](results/b2.md) | Re-verified; Gemma 4 outliers are the model, not the backend |
| B3 | Upstream MoE cache with a calibrated list, scheduler patches | [b3.md](results/b3.md) | Correct; generation up from B2 |
| B4 | Largest speed patches (MMQ tiles, fp32 GEMM routing, grouped MoE GEMM) | [b4.md](results/b4.md) | Header measurements repeated |
| B5 | Attention kernels | [b5.md](results/b5.md) | 6421/6421 attention cases |
| M1 | B3-B5 merged | [m1.md](results/m1.md) | Correct; 75-101% of baseline speed |
| B6 | Decode path | [b6.md](results/b6.md) | Correct; MoE generation 78-83% of baseline |
| B7 | Gemma 4 host gaps (151, 152), attention spill rework | [b7.md](results/b7.md) | Generation parity with the baseline |
| B8p | Expert prefetch slots for prompt reads (154) | [b8p.md](results/b8p.md) | Prompt-read parity on the 6.4.4 base; needs SDMA on 10.2 |
| OV | Short-prompt expert uploads overlapped (155) | [ov.md](results/ov.md) | 32-263 token prompts 6-24% faster than either stack |
| P100 | Patch 100's Q5_K/Q6_K table, like for like | [p100.md](results/p100.md) | Narrower table faster or level |
| B9 | Patch set rebased to b12973 / Ollama 0.40.21 | [b9.md](results/b9.md), surveys [fa](results/b9-survey-fa.md), [mm](results/b9-survey-mm.md), [sched](results/b9-survey-sched.md) | 22431/22431 operator tests; R5 speed; Qwen4 on HIP |
| B8 | Ollama image packaging and swap | [m2.md](results/m2.md), [ROADMAP.md](ROADMAP.md) | The 10.2 image replaced the 6.4.4 one |
| P2 | Qwen4 generation (160-162) | [p2.md](results/p2.md) | Qwen4 generation 18-23% faster |
| P3 | Multi-token decode (156-158) | [p3.md](results/p3.md) | Qwen3.5 9B with MTP 34.1 to 45.9 tok/s |
| M2 | P2, P3 and 159 in the shipped image | [m2.md](results/m2.md) | Correct; the shipped image |
| GF | Gemma 4 decode dispatches (163-166) | [gfuse.md](results/gfuse.md) | Same bits; Gemma 4 generation 7-9% faster |
| DFT2 | Gemma 4 drafter memory (167, draft-fit-pad) | [dft2.md](results/dft2.md) | Drafter uses 434 MiB, not 939; still off, because with 163-166 its two-token verify loses after long prompts |
| MV | One-token mat-vec bandwidth per weight format; short rows (170) | [mv.md](results/mv.md) | Same bits; expert down kernels 12-35% faster, generation up to 1%; shipped in perf3 |
| HS | Host side: Ollama overhead, sampler, CPU experts; penalties sampler by id (175) | [host.md](results/host.md) | Same text; Qwen generation through Ollama 5-8% faster; shipped in perf3 |
| LN | Idle time between decode kernels (ROCclr change) | [launch.md](results/launch.md) | Cache-maintenance slot only where a stale line can exist (`patches/clr`): probes pass, same text, generation +3.6-8.7%; in the R6 base, shipped in perf3 |
| MT | Speculative decoding's 2-4 token verify batch: mat-vec fusions at 2-4 columns (176), paired dots in the small-batch MoE kernel (177) | [mtok.md](results/mtok.md) | Same bits; Qwen3.5 9B with MTP +2.5%; the Gemma 4 drafter still loses after a prompt; shipped in perf3 |
| MF | Patch 106's fp32 weight copy shared by all contexts (186) | [mf.md](results/mf.md) | Same bits and speed; Qwen3.5 9B with MTP peaks 443 MiB lower, and beside a desktop it keeps 565 MiB free; shipped in perf3, the head stays a user setting |
| PK | Chat-length prompts: per-type threshold for the fp32 MoE tiles (181), dense products on the same tiles (182) | [pk.md](results/pk.md) | Qwen3.5 9B chat turns 1.15-1.5x faster, 440-465-token MoE turns 3-7%; reads and generation level; not bit-identical (fp32 activations), KL divergence level except Gemma 4 at 128 tokens (= its shipped long-prompt path); shipped in perf3 |
| EX2 | Upstream ports: CPU MoE dynamic chunks (187), staged HIP uploads (dropped), reduced top-k routing calibration (189) | [ex2.md](results/ex2.md) | Same bits; Gemma 4 +1.6% generation; 189 opt-in, Qwen3.6 35B at 5 experts KLD 0.114 -> 0.062; staged uploads gave nothing here; shipped in perf4 |
| KV4 | Qwen4 with a q4_0 KV cache; gfx803 decode attention reads q4_0 and the query as float4 (190) | [kv4.md](results/kv4.md) | Correct, q8_0 bits unchanged; Qwen4 128k q4_0 with MTP 20.4 tok/s at 127k deep (12.0 without 190); Gemma 4 level at every depth; shipped |
| PROJ | OpenUncensored's Qwen4 edit as a projection of layer outputs instead of a LoRA (191) | [proj.md](results/proj.md) | KLD 0.0499 = LoRA's 0.0500; generation -1.7 to -2.7% (LoRA -26 to -35%); expert list stays on; per-request scale; scale 0 = stock bits |
| SP | Short prompts: MUL_MAT_ID on MMQ and the fp32 tiles skips id -1 (193), the list cache's fixed tables for every batch below the offload threshold (194) | [sp.md](results/sp.md) | Skipped-id tests 1612/1612; 16-31 token prompts 10-27% faster on the three MoE models, the rest and generation level, KLD at -ub 16 not worse; shipped in M3 |
| DV | The fused decode norms (116, 163, 164) for the 2-4 token verify batch (196) | [dv.md](results/dv.md) | Same bits; Gemma 4 with its drafter +2.7-3.5%, verify step 1,318 -> 1,028 kernels; the drafter wins 11 of 12 rule cells and still ships off (64k beside a desktop, after 2k: -2.0%); shipped in M3 |
| SD | Qwen4 sparse attention: gfx803 decode reads only the rows the indexer keeps (199) | [sd.md](results/sd.md) | Correct, full read unchanged bit for bit; Qwen4 128k q4_0 with MTP 20.5 -> 26.0 tok/s at 127k deep, +21% at 98k, +10% at 64k; other models untouched; shipped in M3 |
| CV | Intermittent wrong input gradient, conv_check16 r2 fp32 2560 -> 1280 | [convbug.md](results/convbug.md) | Open: first call after MIOpen Find; the shim GEMM's first FMA group after an LDS wait; no fix yet |
| B27 | No slot behind the mat-vec kernels: MTYPE_NC descriptors (168), proved by the runtime's code scan (`patches/clr`) | [b27.md](results/b27.md) | Same bits; generation +0-2.7% (Qwen3.6 35B +2.6% after a prompt, Gemma 4 +1.4-1.8%, Qwen4 and 9B ~1%); shipped in the R7 base and the M3 image ([r7.md](results/r7.md)) |
| A9 | MIGraphX and ONNX Runtime | | Not done (optional) |

## Decisions

D1-D13 are in [ROADMAP.md](ROADMAP.md) section 5. In one line each:

- **D1** Python 3.12 through `uv` for the move.
- **D2** PyTorch from AMD's fork, `ROCm/pytorch` `release/2.15`.
- **D3** rocRAND and rocFFT not rebuilt up front; none needed it.
- **D4** No OpenCL; HIP only.
- **D5** HIP graph replays on gfx7/8 use the per-command executor, which carries the cache-invalidate fix.
- **D6** The rocBLAS small-GEMM assembly patch is retired.
- **D7** One global wave size of 64 for gfx8 in PyTorch.
- **D8** The Docker data root moved to a larger volume.
- **D9** No HIP image or texture objects on gfx803.
- **D10** Compiler patch 0005 keeps M0 across calls on gfx6-gfx8.
- **D11** One stack: 10.2 for everything, with LLM parity as A8's gate.
- **D12** Three expert prefetch slots by default.
- **D13** llama.cpp b12973 / Ollama 0.40.21 for the shipped stack.

## Parity: the shipped image against the 6.4.4 baseline

Headless, tok/s. Baseline from [BASELINE.md](BASELINE.md); shipped image (M3) from [m3.md](results/m3.md), through
Ollama 0.40.21, mean of two rounds (the plain 9B row from [perf3.md](results/perf3.md), one round). The baseline's
Gemma 4 and 35B rows went through Ollama 0.35.1, its 9B rows through llama-server.

| Model | Generation, short set | 2k prompt read | 8k prompt read |
| --- | --- | --- | --- |
| Gemma 4 26B-A4B (64k tag) | 31.32 -> 37.09 | 450.6 -> 462.1 | 398.5-414.0 -> 413.5 |
| Qwen3.6 35B-A3B (32k tag) | 36.19 -> 41.53 | 596.9 -> 601.1 | 568.3 -> 571.6 |
| Qwen3.5 9B | 31.41 -> 36.14 | 263.7 -> 281.4 | 254.7 -> 273.8 |
| Qwen3.5 9B, MTP n1 | 31.89 -> 50.20 | 254.6 -> 259.6 | 244.7 -> 253.0 |
| Qwen4-35B-A3B, MTP | (no 6.4.4 build) 33.64 | 348.1 | 362.7 |

KL divergence against CPU logits (baseline at the default batch, the shipped image at `-ub 1` unless noted): Qwen3.5
9B 0.003833 -> 0.003779 (default batch), Qwen3.6 35B 0.005327 -> 0.005219, Gemma 4 0.028398 on the chat stream with
control tokens (the 6.4.4 libraries: 0.035110 on that stream), Qwen4 0.014305. The tables of the first parity run,
with configs and the R5 llama-server run, are in [ROADMAP.md](ROADMAP.md) section 4; [m2.md](results/m2.md) has the
M2 image's figures. On M3 the same digits hold; at `-ub 16`, where patch 194 serves every prompt ubatch, the 35B
gives 0.005011.

## What is not in the archive

- The phase driver scripts and the raw logs. The results files give the commands, image ids and numbers; the checks
  the gates ran are in `tools/` (`tools/gate/{bringup,runtime,compiler,blas,miopen,pytorch}`, `tools/sdxl-check`,
  `tools/correctness-suite` and others).
- Working reports whose conclusions went into the patch headers and the results files.

The image tags in these files (`rocm-gfx803:rocm10.2-a6`, `b9-ollama:b12973-r5` and the like) are internal build
names, deleted once a later stage replaced them. The published images are `rocm-gfx803:rocm10.2`,
`rocm-gfx803:rocm10.2-toolchain`, `rocm-gfx803-comfyui:latest` and `rocm-gfx803-ollama:latest`.
