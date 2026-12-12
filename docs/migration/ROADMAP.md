# Roadmap: gfx803 stack from ROCm 6.4.4 to ROCm 10.2

This file was the plan and the status record for moving the stack to current releases, one phase at a time, each
phase gated on the card. The move is finished. The directory `docs/migration/` is the archive of that work: this
plan as it ended, the baseline ([BASELINE.md](BASELINE.md)), one results file per phase in [results/](results/), and
the source survey that came before any build ([survey/](survey/README.md)). [README.md](README.md) is the index. The
lasting content is also in `docs/` and in the patch headers.

## 1. Target

| Component | From (6.4.4 stack) | To (shipped) | Source ref |
| --- | --- | --- | --- |
| ROCm | 6.4.4, `rocm/dev-ubuntu-24.04:6.4.4-complete` | 10.2.0, `rocm/dev-ubuntu-26.04:10.2.0-full@sha256:818e7a795c091e5b5334bd309566b0b70d6ef274d8133d081a75a7fbc1100fab` | tag `therock-10.2`: rocm-systems `43fa692e`, rocm-libraries `8faffed0`, llvm-project `bdc35841` (LLVM 24) |
| PyTorch / vision / audio | 2.8 (`d618db8`) / 0.23 / 2.8 | 2.15 / 0.29.2 / 2.11.1 | `ROCm/pytorch` `release/2.15` (`59c089f`), `ROCm/vision` `release/0.29.2`, `ROCm/audio` `release/2.11.1` |
| Ollama / llama.cpp | 0.35.1 (`b0c1ca4`) / b11232 | 0.40.21 (`e0e730131950`) / b12973 | planned as 0.40.19 / b12734; moved on in B9 (D13) |
| MIGraphX / ONNX Runtime | rocm-6.4.4 / 1.22.2 | not moved | optional phase A9, not done |
| ComfyUI, node packs, sd-scripts | pinned commits | the same pins | Dockerfile-ComfyUI |

The sources at these refs were read from local checkouts, which are not part of this repository.

## 2. Where the work happened

- **Track A, the ROCm 10.2 stack** (phases A1-A10 and the toolchain rebuilds R1-R5): branch `rocm10.2`. The
  Dockerfiles, patches and docs of the new stack changed there.
- **Track B, the llama.cpp and Ollama rebase** (B1-B9, M1, M2 and the phases between them): branch `llama-b12734`,
  later `llama-b12973`, with side branches for B4, B5, P2 and P3 that merged back. Track B started on the 6.4.4 base,
  because the rebase does not depend on the ROCm version, and moved to the 10.2 base at A8.
- The 6.4.4 images stayed untouched and in use until the swap. Every new image took a new tag
  (`rocm-gfx803:rocm10.2-<phase>`, `<phase>-ollama:<pin>`); these tags are internal build names, deleted once a
  later stage replaced them. The 6.4.4 stack lives on in branch `rocm-6.4.4`.

## 3. Rules every phase followed

1. **One variable at a time.** A phase changes one layer. When two things had to change together, the phase result
   says so and tests each alone where that was possible.
2. **Read the pinned source before believing anything.** The survey was made by reading source; a "fixed upstream"
   verdict counted as a claim until the original reproducer passed on the new binaries. Schaka's patches and notes
   were a warning of where problems are, never a proof.
3. **Fix at the source.** A retry loop, a narrower shape rule, a fallback to a slower path or a swallowed error is
   not a fix. Where no source fix exists, the result says so.
4. **A patch that applies proves nothing.** Every ported patch kept the line `NOT YET RE-VERIFIED ON REAL HARDWARE`
   in its header until its original reproducer had passed against the new binaries, and the result names the image
   it ran in.
5. **Correctness first.** Speed was compared with the phase 0 baseline and reported; a loss did not block a
   correctness gate.
6. **GPU safety.** The card drives the host's monitors. VRAM is capped in tests, a run stops at the first GPU fault,
   a faulting test is never repeated with a desktop session up, and the kernel log is checked after every GPU run.
   Long unbroken compute (minutes in one dispatch or one tight loop) starves a live desktop's ring and reset the
   card twice during this move; heavy steps ran headless.
7. **No speed measurement while a build runs.** Builds use every core, and the CPU half of each LLM token with them.
8. **Evidence.** Each phase wrote a results file: image ids, numbers, what failed and why.

## 4. Phase record

| Phase | What changed | Result | Results file |
| --- | --- | --- | --- |
| S | Source survey of every patch against the new refs | Verdict per patch (carry, re-port, not needed), with file and line; later phases supersede it where they measured otherwise | [survey/](survey/README.md) |
| 0 | Baseline of the 6.4.4 stack: reference outputs and speeds | Every check a later gate names has a number or a pass count | [BASELINE.md](BASELINE.md), [phase0.md](results/phase0.md) |
| A1 | Spike: card enumerates and one kernel is right on the 10.2 runtime | Three ROCR patches (legacy doorbell, double-mapped AQL ring for GFX7/8, no image support on gfx7/8); HIP adds two arrays right for 10,000 launches on 16,384-packet queues; no HIP image objects on gfx803 (D9) | [a1.md](results/a1.md) |
| A2 | Runtime: cache-invalidate fix, device printf, image assembly rules | All gate items pass in `rocm10.2-a2` (1f5a0c11221d); graph replay routed to the per-command path on gfx7/8 (D5) | [a2.md](results/a2.md) |
| A3 | Compiler: four AMDGPU fixes on LLVM 24, comgr | All gate items pass in `rocm10.2-a3` (516ac68a22bb); libLLVM and comgr are built in TheRock's manylinux image; `TensorTopK` compiles for gfx803 with the 10.2 compiler; a defect in M0 handling across calls found (D10, fixed in R1) | [a3.md](results/a3.md) |
| A4 | rocBLAS/Tensile, SGEMM shim, rocSOLVER, rocSPARSE | All gate items pass in `rocm10.2-a4` (cfe615bbad16); small-GEMM patch retired (D6); rocSOLVER wave-size fix for GFX8 (gecon); with the cache fix off `probe_rocblas` stops at case 61 on 10.2, not 225 | [a4.md](results/a4.md) |
| A5 | MIOpen 3.6.2 | All gate items pass in `rocm10.2-a5` (5820c54dfc92); five patches (Winograd F2x3 re-ported, grouped fused direct conv gated, product reduction, batch-norm variant 1 with a new backward defect, MIOpenDriver batch-norm reference); the two patches that disabled Winograd solvers are not needed; weight-gradient speed level with the baseline; one shim fp32 kernel slower under LLVM 24 (fixed in R1) | [a5.md](results/a5.md) |
| A6 | PyTorch 2.15, torchvision, torchaudio | All gate items pass in `rocm10.2-a6` (3ce0e8f6b7b5) and the A1-A5 regression holds; `C10_WARP_SIZE` 64 for gfx8 (D7, global variant, no per-site patches); int8 GEMMs on rocBLAS; no library rebuilt for D3; fp32 conv +12% (the A5 shim kernel) and int8 GEMM at half the 2.8 rate, both fixed in R1 | [a6.md](results/a6.md) |
| A7 | Base image complete, ComfyUI image, LoRA training | `rocm10.2-a7` (dba7d1a4f32c), `rocm-gfx803-comfyui:rocm10.2-a7` (609cc890a217); attention, UNet and training items pass (warm 2.50 s/step against 2.60); the SDXL latent is deterministic but not bit-identical to the baseline (mean abs 0.025, max 3.25); one fp16 SDXL UNet evaluation is as close to a float32 reference as on 6.4.4 (rel L2 4.4e-4 / 6.0e-4 against 4.5e-4 / 6.1e-4, every block), so the difference is two fp16 roundings | [a7.md](results/a7.md) |
| B1 | Unpatched llama.cpp b12734 on the card (6.4.4 base) | 21004/21004 operator tests; divergence level with the baseline; prompts at 5-22% of baseline speed until the patches return | [b1.md](results/b1.md) |
| B2 | Correctness patches and clean carries | All gate items pass in `b2-ollama:b12734` (32e23e2b7e94); 138, 132 and eight carries re-verified on the card; Gemma 4 control-token outliers located: the model is ill-conditioned at the turn markers (the CPU disagrees with itself at another batch size as much as with the card), no backend defect, no patch; mat-vec at 2-4 columns slower with the carries (B6) | [b2.md](results/b2.md) |
| B3 | MoE: upstream expert cache against ours; scheduler patches | Upstream's expert cache with a calibrated list and fixed placement replaces 140's hot path (150 dropped: upstream applies the scales by id); operator tests 21004/21004, skipped ids 1178/1178; generation Gemma 25.1 and 35B 27.1 tok/s (B2 20.7, 24.6); 108, 126, 143 waited for a prompt profile (B8p) | [b3.md](results/b3.md) |
| B4 | Largest measured speedups | 100, 106, 127, 137, 118, 148, 117, 101, 128 ported (101's fp32 path dropped); 2k prompts Gemma 129, 35B 313, 27B 53 tok/s; 137's loss at 4096 x 14336 is the SGEMM shim's tile choice at k >= 12288 (`gfx803_w2_pick_bn`) | [b4.md](results/b4.md) |
| B5 | Attention kernels | Attention cases 6421/6421 (4370 stock), divergence with a q8_0 cache level with B1; 35B at 8k: prompt 27.2 to 30.8, generation 22.9 to 23.5 tok/s; a query row with every key masked gives 0 in every kernel, as on the CPU | [b5.md](results/b5.md) |
| M1 | B3, B4 and B5 merged; one image | `m1-ollama:b12734` (1a93724a006e); operator tests 21004/21004, skipped ids 1178/1178, masked rows 6421/6421, divergence level with the baseline. Generation / 2k prompt in tok/s, no desktop session: Gemma 26.0 / 378.7 (83% / 84% of the baseline), 35B 27.0 / 470.1 (75% / 79%), 27B 2.92 / 62.9 (88% / 101%). The MTP drafter runs out of memory at a fit target of 1024 MiB | [m1.md](results/m1.md) |
| R1 | Rebuild of A3-A7 with LLVM 0005 (D10) and 0006 (no i8 SLP on gfx8), the SGEMM shim's interior loads and the Tensile WGM kernel-writer fix (the WGM 1 rewrite retired) | `rocm10.2-r1` (c84c9ef0659a), `rocm-gfx803-comfyui:rocm10.2-r1` (e628f40dd8d7); compiler gate passes; A6 batch a, UNet, A2-A5 regression and A7 up to the SD 1.5 step equal to A6/A7. The rest of the gate set ran on R3 | [r1.md](results/r1.md) |
| R2 | Toolchain with LLVM 0007 (backport of upstream 5eaa4e7e0d68: the GCN scheduler's rematerialization stage reverts a region whose new schedule spills), 0008 (when both orders of a region exceed the register file, keep the one with less VGPR excess summed over the region), 0009 (gfx6-gfx8 cost of 16-bit casts) | Superseded before its card gate: with 0008 on by default the Tensile fp16/bf16 MT64x1x64 kernels, rocSOLVER `getf2_npvt_small<31/32, double>` and ATen's integer argmax reductions spill more (no wrong code), and five LLVM tests fail; 0007 and 0009 cause none of it | [r2.md](results/r2.md) |
| R3 | R2 with 0008 off by default (`-amdgpu-sched-spill-area-revert=1` turns it on per compile), then the full A1-A7 card gate | `rocm10.2-r3` (1d8f4fb98e62), comfyui (51c1e42848f9), toolchain 75a78d442268; compiler gate passes on nine probes; lit: no new failure against R1; device code against R1: 290 of 59,101 functions differ, every kernel R2 made worse equals R1's; 0009 costs four bf16 reductions a wave of occupancy (48 to 52 VGPRs). Card gate passed headless with no kernel GPU message: every A1-A6 group returns the reference exit codes (merge sort reproducer 15 of 15 right), 824 of 824 forced fp32 work-group solutions clean, small GEMM 159,928 calls 0 wrong with and without the shim, OpInfo fp32 606 ok and fp16 the same counts as A6, SDXL latent identical over three runs and equal to A7's (md5 76ae3265), training 2.80 s/step cold and 2.50 warm, int8 matmul 2048^3 4.30 ms (A6: 8.58), conv fp32 forward 30.1 ms on a loaded host | [r3.md](results/r3.md) |
| B6 | Decode path | 103, 111, 113-116, 122 and 133 on b12734, 142 folded into 116, an off switch for 112's overlap; `b6-ollama:b12734` (c3ffe7e2a73e): operator tests 21004/21004, skipped ids 1178/1178, masked rows 6421/6421, the decode fusions bit-identical, divergence within about one standard error of M1. Generation, short set: 35B 29.8-30.0 tok/s (82-83% of the baseline), Gemma 4 24.6-25.0 (78-80%): its GPU time per token is at the baseline's level (20.0 ms against 19.8), the host time between dispatches is not (24.7 ms against 14.8; B7). 133 made the head-256 attention tile kernel with grouped queries 1.7-1.9x slower than M1 and head 64 3-5x faster (reworked in B7); 112/146's overlap gives the 35B 3-4%, 139's host-read event 1-1.7% after long prompts | [b6.md](results/b6.md) |
| B7 | Gemma 4's host gaps and the attention spill rework | 151: the scheduler splits a device split that writes the next CPU split's inputs into a head and a tail and issues the copies and the CPU experts between them (off switch `GGML_SCHED_EARLY_HOST_INPUTS=0`); 152: Gemma 4's per-expert down scales applied once, after the cached and CPU halves are added; 133 reworked (spill instructions over the attention tile kernels 36,432 against M1's 45,993); 153: 129-131's bounds lowered. 151 and 152 are bit-identical. Generation, short set, 6.4.4 base: B6 to B7 Gemma 24.5 to 31.7, 35B 29.7 to 35.5 tok/s (baseline 31.3, 36.2); 151 alone Gemma 24.9 to 31.8, 35B 29.5 to 36.6; 152 Gemma +0.9. On R4: Gemma 32.55, 35B 36.79. Prompt reads unchanged (B8p) | [b7.md](results/b7.md) |
| A8 | LLM image on the 10.2 base | B6's patch set built with flag variant c (0008 on and the SLP vectorizer off for device code): without SLP the decode attention runs 3.0-3.9x faster at 8k-32k keys and Gemma 4 generates 6% faster after an 8k prompt; 0008 alone changes nothing measurable. On R4 (`a8-ollama:b12734-r4`, 1e3825098546): operator tests 21004/21004, attention 6421/6421, skipped expert ids and fully masked rows pass, KL divergence on every stream as on R3 (9B 0.003778, 6.4.4 0.003833). Same llama.cpp on R4 against 6.4.4: generation level, 2k and 8k reads 4-7% slower (level on R5). The D11 gate is met on R5 with B7 and B8p (below) | [a8.md](results/a8.md) |
| R4 | Toolchain 0001-0010: LLVM 0010 selects `v_mad_i32_i24` again on gfx8 for a 24-bit multiply whose only SDWA-foldable operands are extracts shared with other multiplies (upstream 797fc5dde02d made llama.cpp's `mul_mat_q<Q4_K, J=16>` spill: 9-10x slower at 9-127 columns, chat-length prompts 1.2-1.9x slower) | Toolchain 8784fe44dfbc, `rocm10.2-r4` (dcd32a57944a), comfyui (09d7963b66b5); compiler gate fixed on ten probes; lit 110 failures, none new against R3; device code: 0010 changes the int8 Tensile fallback kernels (125 kernels, 19,000 fewer instructions, mad24 back, no scratch) and about one instruction per kernel in 309 rocSOLVER and 726 libtorch_hip kernels. Card gate passed headless with R3's counts, training 2.50 s/step cold and 2.60 warm, int8 matmul 4.27 ms. On the card: MUL_MAT q4_K 14336x4096 at 9 / 16 / 17 / 32 / 33 columns 1,023 / 1,039 / 1,843 / 1,836 / 2,580 us against 9,595 / 9,618 / 20,309 / 20,321 / 29,945 on R3 (6.4.4: 1,070 / 1,088 / 2,016 / 2,039 / 2,963); 19-58 token prompts read 1.25-1.86x faster | [r4.md](results/r4.md) |
| B8p | Prompt reads of the MoE models: expert prefetch | Patch 154 carries 108, 126 and 143 onto 151 (only the expert tensors of a split's MUL_MAT_ID go to a slot; with the fixed list cache the cached experts are copied device to device on the copy stream and the rest uploaded); `GGML_SCHED_PREFETCH_SLOTS`, default 3 (D12). Bit-identical with 3 slots, 2 and off; the slots take VRAM from the MoE cache (Gemma 3,373 to 2,556 MiB, 35B 4,721 to 4,091 MiB at 3 slots). 6.4.4 base (`b8p-ollama:b12734`, fa660cba6c90), 2k / 8k reads at 3 slots: Gemma 454.6 / 427.1 tok/s (off 378.5 / 362.3), 35B 585.5 / 571.8 (off 475.0 / 462.6). On R4 the gain was 0% (Gemma) and 9% (35B): the copies ran as blit kernels on the compute units (SDMA) | [b8p.md](results/b8p.md) |
| SDMA | ROCR patch `rocr-gfx8-sdma-blit-10.2`: ROCR 10.2 creates SDMA blits for ISA majors 9-12 only, so on gfx8 every host copy ran as a blit kernel; the patch restores a GFX7/8 SDMA blit (32-bit wrapped ring offsets and doorbell, byte counts) | Copies byte-checked, ring wrapped, A1/A2 probes unchanged. Pinned copies, stock 10.2 against patched: H2D 10.45 against 12.30 GiB/s, D2H 7.47 against 13.34 (6.4.4: 12.42, 13.33); a copy hidden behind a 400 ms kernel 37% / 2% against 100% / 99%. Gemma 4 2k read at 3 slots 460.7 tok/s (stock 10.2 363.8, 6.4.4 452-458). Built into R5 | [sdma.md](results/sdma.md) |
| HOSTMEM | ROCR patch `rocr-paged-host-mem-private-10.2`: 10.2's libhsakmt maps paged host memory `MAP_SHARED`; with no shmem huge pages, host compaction moves its 4 KiB pages and every move evicts all queues of the process through the userptr BO's MMU notifier (about 1 s each, at random); the patch maps it `MAP_PRIVATE` again when shmem has no huge pages (`HSA_PAGED_MEM_SHARED=0/1` overrides) | Requests with 0.5 s or more of eviction 18 to 6 of 132, in prompt reads 8 to 0; 2k reads at 3 slots Gemma 454 / 452, 35B 592 / 588 (6.4.4: 452 / 458, 583 / 588). The residue appears on 6.4.4 as well. Built into R5 | [hostmem.md](results/hostmem.md) |
| R5 | R4 with the SDMA and HOSTMEM patches in the base image | Toolchain 9d776195ef78, `rocm10.2-r5` (900baeafbc19), comfyui (6454887ba84a); card gate passed headless with R4's counts (training 3.20 s/step cold and 2.60 warm). LLM image `b8pr5-ollama:b12734-r5` (aeff29c2be0c, = B7 and B8p): MUL_MAT_ID 1077/1077, MUL_MAT 2724/2724, KL divergence at 3 slots, 2 and off identical and, at the default batch, the same digits as on the 6.4.4 base (Gemma 0.035550, 35B 0.005155). Parity: first table below | [sdma.md](results/sdma.md), [hostmem.md](results/hostmem.md) |
| OV | Patch 155: the selected experts of a short prompt upload into 154's slots on the copy stream, overlapped with the previous MUL_MAT_ID | 32-263 token prompts read 6-24% faster on Qwen3.6 35B and Gemma 4, past both stacks; long reads and generation unchanged; bit-identical | [ov.md](results/ov.md) |
| P100 | Patch 100's Q5_K and Q6_K tile widths, measured like for like on R5 | The narrower table (no Q5_K/Q6_K tiles wider than 32 columns) takes 0.59-0.99x the time at 48-127 columns and is level within noise elsewhere; divergence unchanged | [p100.md](results/p100.md) |
| B9 | Rebase of the patch set to llama.cpp b12973 / Ollama 0.40.21 (D13) | 39 patches on b12973 (8 server and scheduler, 31 HIP); 114, 138, 149 and 152 dropped because upstream now does their job; 140 re-ported to fill the cache's scale banks. `b9-ollama:b12973-r5` (1a60de949290): test-backend-ops 22431/22431, skipped ids 1248/1248, masked rows 6517/6517, prefetch on / two / off identical; KL divergence at R5's digits (Gemma 0.035011, 35B 0.005067, 9B 0.003779). Speed at 3 slots equals R5's image (Gemma 31.9 gen, 446-453 / 418-420 2k / 8k reads; 35B 36.1-37.1, 592-596 / 574-576). Qwen4-35B-A3B on HIP, same session as Vulkan: generation 20.6 (Vulkan 20.2), MTP 24.5 (23.4), 2.6k prompt 280 (171), KL divergence 0.0125 (0.0132). 116 no longer matches (the shared expert now sits between the weighted reduction and the add) | [b9.md](results/b9.md); per-group surveys [fa](results/b9-survey-fa.md), [mm](results/b9-survey-mm.md), [sched](results/b9-survey-sched.md) |
| B8 | Packaging and swap: Dockerfile-Ollama for 0.40.21 / b12973 on the R5 base, start scripts, verification | The B9 patch set at 3 prefetch slots (D12) with 768 MiB of fit headroom for the MoE tags (M1), an Ollama patch that adds the drafter's memory to the fit (`draft-fit-pad.patch`), Qwen4 on ROCm by default in `start-qwen4.sh`. The image became `rocm-gfx803-ollama:latest` (6d31c7c04399) and the 6.4.4 images were retired. The Gemma 4 drafter ships off (M2) | [m2.md](results/m2.md) |
| P2 | Qwen4-35B-A3B generation: 160 (BF16 hc mat-vec), 161 (shared expert overlapped with the CPU split), 162 (hc fusion) | Qwen4 generation 18-23% faster at every depth, prompt reads unchanged; 161 alone gives Qwen3.6 35B and Gemma 4 7-9% under `-fit` without a cache, nothing with the list cache | [p2.md](results/p2.md) |
| P3 | Multi-token decode: 156 (paired-dot mat-vec for q4_K/q5_K/q6_K), 157 (two-token q8_0 decode attention), 158 (MTP draft head reads the first 98,304 vocabulary rows) | Qwen3.5 9B with MTP 34.1 to 45.9 tok/s (+34%), plain 33.3 to 34.7; Qwen4 MTP 24.5 to 26.0; Gemma 4 with its drafter 26.3 to 27.5; 156 bit-identical | [p3.md](results/p3.md) |
| M2 | P2 + P3 + 159 (the MoE list cache serves 2-4 token ubatches through its fixed tables) in the shipped image | `rocm-gfx803-ollama:latest` = c1323a06852e; every operator count equals P2/P3; KL divergence equals B9/P3 on the 9B, the 35B and Gemma 4, Qwen4 within one standard error of P2. Against the B8 image, same session: Gemma 4 +1.7-3%, Qwen3.6 35B +2-4%, Qwen3.5 9B +3%, Qwen4 +22-24% plain and +34-56% with MTP; prompt reads unchanged. Every tag fits beside 950 MiB of desktop VRAM; all 12 tags of the Ollama store answer. Parity: second table below | [m2.md](results/m2.md) |
| A9 | Optional: MIGraphX and ONNX Runtime | Not done; no shipped workload uses them | |
| A10 | Speed pass, docs, swap | The speed items A5 and A6 reported were fixed in R1 (shim interior loads, LLVM 0006); the swap is B8 and M2; the docs of the 10.2 stack are this publication. What is left is under "Open" below | |

### Parity of the stack move (R5)

`b8pr5-ollama:b12734-r5` on `rocm10.2-r5`: the llama.cpp patch set of B7 and B8p, which also ran on the 6.4.4 base.
llama-server with the gate's arguments, no desktop session, two rounds (two values = one per round); after the
semicolon the baseline ([BASELINE.md](BASELINE.md)). The baseline's Gemma 4 and 35B rows went through Ollama 0.35.1,
its 9B rows and all of these through llama-server: the comparison holds to a few percent. Short set = mean
generation of the six greedy prompts, in tok/s like the reads.

| Model | Generation, short set | 2k prompt read | 8k prompt read | KL divergence vs CPU |
| --- | --- | --- | --- | --- |
| Gemma 4 26B-A4B, 3 slots | 29.2 (one request with 2.6 s of queue eviction) / 31.5; 31.3 | 459.3 / 454.9; 450.6 | 418.4 / 418.9; 398.5 and 414.0 | default batch 0.035550, the same digits as on the 6.4.4 base |
| Qwen3.6 35B-A3B, 3 slots | 36.6 / 36.5; 36.2 | 589.1 / 586.4; 596.9 and 589.5 | 573.6 / 575.8; 568.3 (B8p on 6.4.4: 570.3 / 573.3) | 0.005155, the same digits as on the 6.4.4 base |
| Qwen3.5 9B | 33.0 / 33.2; 31.4 | 276.2 / 276.7; 264.0 | 265.5 / 266.4; 254.9 | 0.003778; 0.003833 |
| Qwen3.5 9B, MTP n1 | 33.85 (80% accepted); 31.89 | 256.9; 254.6 | 245.7; 244.7 | |

Every figure is at or above the baseline except the 35B's 2k read (98-99% of the first baseline load, level with the
second) and Gemma 4's first-round generation, which one evicted request pulled down. The 9B's greedy texts match the
6.4.4 shipped image in 1 of 6, as B6 on the 6.4.4 base does: the difference comes with b12734, not with the stack.
Queue evictions of 0.5 s or more: 9 of 132 requests (3 of them in a prompt read: Gemma 2k twice, 8k once; the other
6 in generation); with the SDMA patch alone, 18 of 132.

Chat-length prompts (19-263 tokens, the same image pair as B8p, one session, images alternating, median of five
reads each) read at 6.4.4's speed: Qwen3.6 35B 41 tokens 812 / 833 ms against 828 / 816, 57 tokens 886 / 903 against
884 / 886, Gemma 4 42 tokens 827 / 829 against 825 / 824; every prompt within -6% to +2%. With `HSA_ENABLE_SDMA=0`
both stacks lose the same 10-17% at 36-58 tokens and 23-39% at 88-263 tokens: R4's shortfall on these prompts was
the copies running as blit kernels, which the SDMA patch ended. Model load is the same on both stacks: 83-84 s for
the 35B with the file read from disk (250 MB/s), 8-10 s with it in the page cache.

### The shipped image against the 6.4.4 baseline (M2)

`rocm-gfx803-ollama:latest` (M2) through Ollama 0.40.21 and the shipped `start-ollama.sh`, Gemma 4 and the 35B
through their list caches; Qwen4 through `start-qwen4.sh`. Headless, mean of two rounds ([m2.md](results/m2.md));
after the semicolon the baseline. The baseline's 9B rows went through llama-server, the M2 rows through Ollama.

| Model | Generation, short set | 2k prompt read | 8k prompt read | KL divergence vs CPU |
| --- | --- | --- | --- | --- |
| Gemma 4 26B-A4B, 64k tag | 32.53; 31.32 | 460.9; 450.6 | 412.5; 398.5 and 414.0 | chat stream with control tokens, `-ub 1`: 0.029214 (the baseline's 0.012253 is on a stream with the turn markers as plain text; the 6.4.4 libraries score 0.035110 on the control-token stream, [b1.md](results/b1.md)) |
| Qwen3.6 35B-A3B, 32k tag | 35.44; 36.19 | 604.1; 596.9 | 575.1; 568.3 | `-ub 1`: 0.005219; default batch 0.005327 |
| Qwen3.5 9B | 32.72; 31.41 | 271.9; 263.7 | 263.4; 254.7 | `-ub 1`: 0.003818; default batch 0.003833 |
| Qwen3.5 9B, MTP n1 | 43.34; 31.89 | 252.8; 254.6 | 246.0; 244.7 | `-ub 2`: 0.003817; 0.003786 |
| Qwen4-35B-A3B (OpenUncensored Q4_K_M), MTP | 31.54 (no MTP 27.09) | 364.1 (400.6) | 365.3 (402.8) | shipped config: 0.014305 |

Qwen4 has no 6.4.4 baseline: it needs llama.cpp b12969 or newer. The 35B's short-set generation is 2% under the
baseline in this run and 1-2% above it in R5's llama-server run; every other figure is at or above the baseline.

### Open

- Residual queue evictions, from the ~2% of the pinned expert buffer that the host leaves in 4 KiB pages and from the
  small pinned buffers; seen on 6.4.4 as well ([hostmem.md](results/hostmem.md) section 5).
- Decode attention at head size 256 with six query heads per KV head and 1k keys is 23% slower on 10.2 than on 6.4.4
  ([a8.md](results/a8.md)).
- Patch 154 uploads 57% more bytes per prompt than b12734's own filtered copy (Gemma 2k: 20.86 against 13.29 GiB, [b8p.md](results/b8p.md)).
- Patch 116 fires on 39 of 40 Qwen3.6 35B layers with the hot-expert list; patch 165 raises it from 31.7 to 38.7 of 40 without the list ([gfuse.md](results/gfuse.md)).
- The Gemma 4 drafter: with patch 167 and the reworked pad it uses 434 MiB instead of 939. With patches 163-166 in the
  same image it still loses 5-8% after a 2k prompt, because its two-token verify batch runs the unfused kernels; the
  tags ship with `draft_num_predict 0` until 163 and 164 cover 2-4-token batches ([dft2.md](results/dft2.md)).
  Patches 176-177 (adds and patch 122's group at 2-4 columns, paired dots in the small-batch MoE kernel) narrow
  it to -4.5% after 2k and -0.7% after 8k ([mtok.md](results/mtok.md)).
- Qwen3.5 9B with MTP through Ollama: +32-43% generation, prompt reads -7%, 7,148 MiB peak; its Modelfile ships with
  the drafter off ([m2.md](results/m2.md)). The MTP head adds a ~400 MiB step at the first long prompt that the fit
  does not plan: beside a desktop above ~1,040 MiB it would run out of memory ([dft2.md](results/dft2.md)).
- Why patch 159 moves Qwen4's `-ub 1` divergence within one standard error ([m2.md](results/m2.md)).
- The SGEMM shim's tile choice at k >= 12288 (`gfx803_w2_pick_bn`, [b4.md](results/b4.md)); the shim timed on five
  GEMM shapes only ([a4.md](results/a4.md)).
- Two LLVM OpenMP runtimes in every torch process; rocFFT compiles its gfx803 kernels at first use
  ([a6.md](results/a6.md)).

## 5. Decisions

| # | Question | Decision |
| --- | --- | --- |
| D1 | Python 3.12 (through `uv`, as Ubuntu 26.04 has no 3.12 package) or Ubuntu's 3.14 | 3.12 for the move, so Python does not change together with everything else |
| D2 | PyTorch from `ROCm/pytorch` `release/2.15` or upstream `v2.15.0` | The ROCm fork, with `ROCm/vision` `release/0.29.2` and `ROCm/audio` `release/2.11.1`; A6 diffed the fork against upstream for the files the patches touch |
| D3 | Rebuild rocRAND and rocFFT for gfx803 up front, or after the card shows a dropped launch | After; A6's sweep found no library that needed it |
| D4 | OpenCL (`clinfo`) support | Skipped; HIP only |
| D5 | The cache-invalidate fix and replayed HIP graphs | Closed in A2: replays read stale data in 999 of 1,000 steps on gfx803, so `ihipGraphInstantiate` builds the classic (per-command) executor on gfx7/gfx8, whose kernel dispatches carry the cache slot |
| D6 | Keep or retire the `patches/rocblas` small-GEMM assembly patch | Retired in A4: with the cache-invalidate fix on, every rocBLAS solution forced by index is exact on the small shapes the patch steered away from the assembly kernels (159,928 calls, 0 wrong; 151,573 wrong with the fix off) |
| D7 | Wave size in PyTorch: one global 64 for gfx8, or per-site patches | The global variant. A build without it gets kthvalue, median, sparse coalesce, log-softmax and index-put wrong and asserts or faults in top-k and embedding; every gate item passes with it ([a6.md](results/a6.md)) |
| D8 | Room for a second stack on the Docker volume | The Docker data root moved to a larger volume before A1 |
| D9 | HIP image and texture objects on gfx803. ROCR 10.2 dropped the address library for GFX8 and older, so the image manager cannot start for this card | Not ported back. The runtime stops advertising images for gfx7/8 and HIP reports no image support. No shipped workload uses textures: the 10.2 sources of PyTorch, torchvision, torchaudio, llama.cpp, Ollama, MIOpen, MIGraphX and the math libraries were searched for texture and image-array calls |
| D10 | M0 across calls on gfx6-gfx8: a non-inlined function that writes M0 returned without restoring it, so an LDS access in the caller after such a call could be dropped without a fault (stock LLVM 24 and the 6.4.4 compiler alike) | Fixed in R1: compiler patch 0005 saves M0 on entry and restores it before every return in callable functions that write M0 (gfx6-gfx8 only). `tools/gate/compiler/m0call.hip`: stock 64 of 64 lanes wrong, R1 0 of 64. 239 functions of `libtorch_hip.so`, 4 of rocSOLVER and 2 of torchaudio gain the two moves; no kernel changes ([r1.md](results/r1.md) section 3) |
| D11 | One stack or two (10.2 for ComfyUI and training beside 6.4.4 for LLMs) | One stack. A8's gate became parity or better with the 6.4.4 LLM baseline; the compiler and runtime slowdowns found on the way became work items (R4, SDMA, HOSTMEM, B7, B8p) |
| D12 | Number of expert prefetch slots (patch 154) by default | Three. Two read 2k prompts 1-7% slower; each slot takes VRAM from the MoE cache. The slots act only in ROCm llama.cpp runs of MoE models with experts in host memory |
| D13 | llama.cpp pin for the shipped stack: b12734 (Ollama 0.40.19) or newer | b12973 / Ollama 0.40.21, before B8, so the stack runs newer models (Qwen4-35B-A3B needs b12969 or later) and later updates start from a closer pin |

## 6. What each phase had to prove

The gates as planned before each phase ran. The phase record above says how each ended.

| Phase | Goal | Gate |
| --- | --- | --- |
| 0 | Reference outputs and speeds of the 6.4.4 images, saved as files | A number or pass count for every check a later gate names: correctness suite, OpInfo sweeps fp32/fp16, stale-cache probes, `shim_equal` (46), `conv_check16`, `gfx803_unet_check` stages 1 and 2, top-k and rocPRIM checks, `probe_rocblas.py` (511), `linalg_check.py` (204), 20 LoRA steps, one fixed SDXL run (latent, image, s/step, peak VRAM), and for each LLM: KL divergence against CPU logits, greedy texts, generation and 2k/8k prompt speed, the `test-backend-ops` pass list |
| A1 | The card runs on the ROCm 10.2 runtime under the host kernel (ROCR 10.2 drops Polaris at discovery, lost the legacy doorbell protocol and no longer double-maps GFX7/8 AQL rings) | `rocminfo` lists gfx803 as a `KERNEL_DISPATCH` agent; a HIP program adds two arrays right; queues at the size CLR asks for; 10,000 checked launches; clean kernel log; all twice from a fresh container |
| A2 | The runtime fixes of 6.4.4 on 10.2 (CLR cache invalidate, device printf) and the rules by which rebuilt libraries replace stock ones | Stale-cache probes pass with the fix and fail without it; device printf from 1 and 64 lanes; no stock twin of a rebuilt library in the image; the A1 gate on the new image; results for pageable host memory and queue eviction under launches |
| A3 | The four AMDGPU backend fixes on LLVM 24, in the compiler and in comgr | Four reproducers pass with the patched compiler and fail with the stock one; a hipRTC compile goes through the patched comgr |
| A4 | rocBLAS with the Tensile correction, the SGEMM shim, rocSOLVER, rocSPARSE | `probe_rocblas.py` 511 of 511 with the A2 fix on and stopping at its first wrong case with it off; the rocSPARSE sort check; the shim and rocSOLVER against CPU references at library level |
| A5 | MIOpen | The correctness suite; every sweep that passed in the baseline; batch-norm checks; `MIOpenDriver -V 1` for each patched solver and the `conv_check16` shapes; weight-gradient timing |
| A6 | PyTorch 2.15 | OpInfo sweeps in fp32 and fp16 (every operator that passed in the baseline passes); top-k and rocPRIM checks; `gfx803_unet_check`; `linalg_check.py` 204 of 204; `shim_equal` 46 of 46; `conv_check16.py`; the PyTorch-level reproducers of the compiler patches; the checks A4 and A5 could only run at library level |
| A7 | Base image, ComfyUI image, training | The SDXL run matches the baseline latent within the baseline's own repeat tolerance; 20 training steps with the loss in the baseline's band; no fault; s/step for both |
| A8 | The same llama.cpp source on the 10.2 base | KL divergence within the baseline's error bars, greedy text compared, `test-backend-ops` list equal, no fault; after D11 also speed parity with the baseline |
| R1-R5 | One toolchain or base change each | The compiler probes and the full A1-A7 gate set on the rebuilt images, with the reference exit codes and counts |
| B1 | Unpatched b12734 through Ollama on the 6.4.4 builder | Every `test-backend-ops` failure classed (also on the CPU, also in b11232, or new); the baseline models load and their divergence is measured |
| B2 | Correctness patches and clean carries; Gemma 4's control-token outliers | The outliers have a located cause; `test-backend-ops`; divergence no worse than B1 |
| B3 | Upstream's expert cache against the baseline's hot path; the scheduler group | Divergence, greedy text and speed of Gemma 4 and the 35B against the baseline |
| B4-B7 | The speed patches, in order of measured gain | Each patch's header measurement repeated |
| B8p | Expert prefetch slots for prompt reads | Prompt reads against the baseline; bit-identical with the slots on and off |
| B8 | The Ollama image and the swap | The full phase 0 LLM set |

## 7. Risks

| Risk | Outcome |
| --- | --- |
| The card cannot run on the 10.2 runtime under the host kernel | Three ROCR patches (A1) |
| LLVM 24 does not finish compiling PyTorch's top-k for gfx803 | It compiles (A3) |
| A rebuilt library is silently replaced by its stock twin in the image | Build-time checks (A2) |
| Libraries without gfx803 device code drop launches silently | The stock 10.2 math libraries carry no gfx803 code; the ones the workloads reach on the card were rebuilt for gfx803 or compile their kernels at run time (A4, A6) |
| LoRA training slows down from the removed weight-gradient solvers | Level with the baseline (A5, A7) |
| The cache-invalidate fix does not cover replayed HIP graphs | It did not; closed in A2 (D5) |
| New wave-size bugs in PyTorch 2.15 | Real; covered by the global wave size (D7) |
| The llama.cpp speed work is large (40 patches to re-port) | Ported in steps, correct after B2; parity on R5, past it with OV, P2, P3 |

## 8. Survey summary

Source reading only, 2026-11-29, before anything was built. Details and evidence with file and line in
[survey/](survey/README.md); later results supersede its verdicts.

| Area | Patches | Carry | Re-port | Not needed | Notes |
| --- | --- | --- | --- | --- | --- |
| Runtime (CLR, device-libs) | 2 | 1 | 1 | 0 | plus two new ROCR patches for A1 (three were needed) |
| Compiler | 4 | 0 | 4 | 0 | all four bugs still in LLVM 24 |
| rocBLAS, shim, solvers | 7 | 4 | 3 | 0 | the small-GEMM patch was retired (D6) |
| MIOpen | 6 | 1 | 3 | 2 | |
| PyTorch | 8 | 1 | 5 | 2 | of the two, one is superseded and one was "fixed upstream" without proof; three suspected new bugs |
| llama.cpp core | 39 | 7 | 31 | 1 | 3 correctness, 36 speed |
| Scheduler, server, Ollama | 13 | 3 | 9 | 1 | |
| MIGraphX, ONNX Runtime | 6 | 1 | 1 | 4 | optional phase, not done |
