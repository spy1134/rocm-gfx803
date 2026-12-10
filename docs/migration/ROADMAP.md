# Roadmap: gfx803 stack from ROCm 6.4.4 to ROCm 10.2

This file is the plan and the status record for moving the stack to current
releases. It is written to be executed one phase at a time. Each phase is
self-contained: it says what to read, what to do, what must pass on the
card before the next phase starts, and when to stop and ask.

The directory `migration/` exists only for the duration of the move. When
the last phase is done its lasting content goes into `docs/` and the patch
headers, and the directory is deleted.

## 1. Target

| Component | Now (main) | Target | Source ref |
| --- | --- | --- | --- |
| ROCm | 6.4.4, `rocm/dev-ubuntu-24.04:6.4.4-complete` | 10.2.0, `rocm/dev-ubuntu-26.04:10.2.0-full@sha256:818e7a795c091e5b5334bd309566b0b70d6ef274d8133d081a75a7fbc1100fab` | tag `therock-10.2`: rocm-systems `43fa692e`, rocm-libraries `8faffed0`, llvm-project `bdc35841` (LLVM 24) |
| PyTorch / vision / audio | 2.8 (`d618db8`) / 0.23 / 2.8 | 2.15.0 / 0.29.2 / 2.11.1 | `ROCm/pytorch` `release/2.15`, `ROCm/vision` `release/0.29.2`, `ROCm/audio` `release/2.11.1`; pin each by commit |
| Ollama / llama.cpp | 0.35.1 (`b0c1ca4`) / b11232 | 0.40.19 (`8ae8acb`) / b12734 | `LLAMA_CPP_VERSION` in the Ollama tree |
| MIGraphX / ONNX Runtime | rocm-6.4.4 / 1.22.2 | optional, last (phase A9) | MIGraphX tag `rocm-10.2`; ORT from `ROCm/onnxruntime` |
| ComfyUI, node packs, sd-scripts | pinned commits | keep the pins for the first build | Dockerfile-ComfyUI |

Local copies of every source at these refs: `workspace/scratch/rocm10/src/`
in the main working tree (not in git; `migration/fetch-sources.sh` fetches
them again). `workspace/scratch/rocm10/src-old/` holds the 6.4.4 files the
survey compared against, and `workspace/scratch/rocm10/schaka/` an export of
Schaka/rocm-gfx803 at `8a28235` (their ROCm 10.1 line).

## 2. Where the work happens

- **Track A, the ROCm 10.2 stack**: branch `rocm10.2`, checked out in its
  own working tree next to the main one (`../rocm-gfx803-rocm10`). The
  Dockerfiles, patches and docs of the new stack change here. Docker builds
  for the new stack use this tree as their context.
- **Track B, the llama.cpp and Ollama rebase**: branch `llama-b12734`
  (from `main`), in its own working tree (`../rocm-gfx803-llama`), on the
  6.4.4 base. It does not depend on the ROCm version. `main` keeps building
  the shipped images while the patches are re-ported one at a time; the
  branch merges into `main` when B8 passes and the owner agrees, and
  `rocm10.2` merges it at the start of phase A8. Track B writes its phase
  results into `migration/results/` on its own branch; the status table
  below is updated at each gate.
- The 6.4.4 images (`rocm-gfx803:rocm6.4.4`, `rocm-gfx803-comfyui:latest`,
  `rocm-gfx803-ollama:latest`) stay untouched and usable until the final
  swap. New-stack images are tagged `rocm-gfx803:rocm10.2-<phase>` and never
  take an existing tag.
- Data and scratch (`workspace/`, `ollama/`) live only in the main tree.

## 3. Rules for every phase

1. **One variable at a time.** A phase changes one layer. When two things
   must change together, say so in the phase result and test each alone
   first where that is possible.
2. **Read the pinned source before believing anything.** The survey in
   `migration/survey/` was made by reading source; nothing in it has run on
   the card. A "fixed upstream" verdict is a claim until the original
   reproducer passes on the new binaries. Schaka's patches and notes are a
   warning of where problems are, never a proof.
3. **Fix at the source.** A retry loop, a narrower shape rule, a fallback
   to a slower path or a swallowed error is not a fix. If no source fix
   exists, stop and say so.
4. **A patch that applies proves nothing.** Every ported patch keeps the
   line `NOT YET RE-VERIFIED ON REAL HARDWARE` in its header until its
   original reproducer has passed against the new binaries, and the result
   names the image id it ran in.
5. **Correctness first.** Speed is compared with the phase 0 baseline and
   reported. A loss of more than 10% on a primary workload is reported and
   decided by the owner before more time goes into it; it does not block
   the correctness gates.
6. **GPU safety.** The card drives the monitors. No heavy
   GPU work while a desktop session is up. Cap VRAM in tests, stop at the
   first GPU fault, never repeat a faulting test with the desktop up, and
   check the kernel log after every GPU run. Stop Ollama and other GPU
   services before a test and leave them stopped.
7. **Do not measure speed while a build runs.** Builds use all cores and
   the CPU half of every LLM token.
8. **Evidence.** Each phase writes `migration/results/<phase>.md`:
   commands, image ids, numbers, log locations, what failed and why. Then
   it updates the status table below and stops for review.
9. **Stop and ask** when: a gate fails twice for an unexplained reason; a
   new wrong-result bug in compiler-generated code appears; a GPU fault or
   hang is not explained by the change under test; the only way forward is
   a workaround; anything needs root, a kernel parameter or a host package;
   free space on the Docker volume falls under 40 GB; or a step would
   delete an image, a model or data.
10. **Commits** are local, one logical change each, no AI attribution.
    Pushing is the owner's decision each time.

## 4. Status

| Phase | What | State | Result file |
| --- | --- | --- | --- |
| S | Source survey of every patch against the new refs | done 2026-11-29 | `migration/survey/*.md` |
| 0 | Baseline of the 6.4.4 stack: reference outputs and speeds | done 2026-11-30 | `migration/BASELINE.md`, `migration/results/phase0.md` |
| A1 | Spike: card enumerates and one kernel is right on the 10.2 runtime | done 2026-11-30 (three ROCR patches; no HIP image objects on gfx803, decision D9) | `migration/results/a1.md` |
| A2 | Runtime: cache-invalidate fix, device printf, image assembly rules | done 2026-11-30: all gate items pass in `rocm10.2-a2` (1f5a0c11221d); graph replay routed to the per-command path on gfx8 (D5) | `migration/results/a2.md` |
| A3 | Compiler: four AMDGPU fixes on LLVM 24, comgr | done 2026-11-30: all gate items pass in `rocm10.2-a3` (516ac68a22bb); libLLVM and comgr are built in TheRock's manylinux image; `TensorTopK` compiles for gfx803 with the 10.2 compiler; a defect in M0 handling across calls is open (D10) | `migration/results/a3.md` |
| A4 | rocBLAS/Tensile, SGEMM shim, rocSOLVER, rocSPARSE | done 2026-11-30: all gate items pass in `rocm10.2-a4` (cfe615bbad16); D6 retired (no small-GEMM patch); rocSOLVER wave-size fix for GFX8 (gecon); with the cache fix off probe_rocblas stops at case 61 on 10.2, not 225 | `migration/results/a4.md` |
| A5 | MIOpen | done 2026-11-30: all gate items pass in `rocm10.2-a5` (5820c54dfc92); five patches (Winograd F2x3 re-ported, grouped fused direct conv gated, product reduction, batch-norm variant 1 with a new backward defect, MIOpenDriver batch-norm reference); the two patches that disabled Winograd solvers are not needed; weight-gradient speed level with the baseline; one shim fp32 kernel is slower with LLVM 24 (A10) | `migration/results/a5.md` |
| A6 | PyTorch 2.15, torchvision, torchaudio | done 2026-12-01: all gate items pass in `rocm10.2-a6` (3ce0e8f6b7b5) and the A1-A5 regression holds; C10_WARP_SIZE 64 for gfx8 (D7 global variant, no per-site patches) and int8 GEMMs on rocBLAS; no library rebuilt for D3; fp32 conv +12% (A5 shim kernel), int8 GEMM half the 2.8 rate | `migration/results/a6.md` |
| A7 | Base image complete, ComfyUI image, LoRA training | done 2026-12-01: `rocm10.2-a7` (dba7d1a4f32c) and `rocm-gfx803-comfyui:rocm10.2-a7` (609cc890a217); attention, UNet and training items pass (warm 2.50 s/step against 2.60); the SDXL latent is deterministic but not bit-identical to the baseline (mean abs 0.025, max 3.25); one fp16 SDXL UNet evaluation is as close to a float32 reference as on 6.4.4 (rel L2 4.4e-4 / 6.0e-4 vs 4.5e-4 / 6.1e-4, every block), so the difference is two fp16 roundings | `migration/results/a7.md` |
| R1 | Batched rebuild of A3-A7 with LLVM 0005 (D10) and 0006 (no i8 SLP on gfx8), the SGEMM shim's interior loads and the Tensile WGM kernel-writer fix (the WGM 1 rewrite retired) | stopped 2026-12-01 at a card hold (20:01) and the reboot after it; superseded by R2, whose gate runs the whole set: `rocm10.2-r1` (c84c9ef0659a), `rocm-gfx803-comfyui:rocm10.2-r1` (e628f40dd8d7); compiler gate passes; A6 batch a, UNet, A2-A5 regression and A7 up to the SD 1.5 step equal to a6/a7; not run on r1: A1, the WGM sweep, OpInfo, the speed batch, SDXL and training | `migration/results/r1.md` |
| R2 | Toolchain rebuild with three more compiler patches, then the image chain and the full A1-A7 card gate once (`migration/r2/gate.sh`): LLVM 0007 (backport of upstream 5eaa4e7e0d68: the GCN scheduler's rematerialization stage reverts a region whose new schedule spills), 0008 (when both orders of a region exceed the register file, the scheduler keeps the one with less VGPR excess summed over the region), 0009 (gfx6-gfx8 cost of 16-bit casts) | superseded 2026-12-02 before its card gate: built (`rocm10.2-r2`, images since deleted) and reviewed at compile level; with 0008 on by default the Tensile fp16/bf16 MT64x1x64 kernels, rocSOLVER `getf2_npvt_small<31/32, double>` and ATen's integer argmax reductions spill more (no wrong code), and five LLVM tests fail; 0007 and 0009 cause none of it | `migration/results/r2.md` |
| R3 | R2 with 0008 off by default (`-amdgpu-sched-spill-area-revert=1` turns it on per compile), then the full A1-A7 card gate once (`migration/r2/gate.sh`) | built 2026-12-02: `rocm10.2-r3` (1d8f4fb98e62), `rocm-gfx803-comfyui:rocm10.2-r3` (51c1e42848f9), toolchain 75a78d442268; compiler gate passes on nine probes; lit: no new failure against R1; device code against R1: 290 of 59,101 functions differ, every kernel R2 made worse equals R1's; 0009 costs four bf16 reductions a wave of occupancy (48 to 52 VGPRs). **Done 2026-12-03**, card gate passed headless with no kernel GPU message: every A1-A6 group returns the reference exit codes (merge sort reproducer 15 of 15 right), 824 of 824 forced fp32 work-group solutions clean, small GEMM 159,928 calls 0 wrong with and without the shim, OpInfo fp32 606 ok and fp16 the same counts as A6, SDXL latent identical over three runs and equal to A7's (md5 76ae3265), training 2.80 s/step cold and 2.50 warm, int8 matmul 2048^3 4.30 ms (A6: 8.58), conv fp32 forward 30.1 ms on a loaded host | `migration/results/r3.md` |
| R4 | Toolchain 0001-0010 (Q4_K MMQ mad24): LLVM 0010 = on gfx8 a 24-bit multiply whose only SDWA-foldable operands are extracts shared with other multiplies is selected as `v_mad_i32_i24` again (LLVM 24's upstream 797fc5dde02d made llama.cpp's mul_mat_q<Q4_K, J=16> spill, 9-10x slower at 9-127 src1 columns, chat-length prompts 1.2-1.9x slower); then the image chain, lit against R3, device code against r3, and the A1-A7 card gate once (`migration/r2/gate.sh`) | **Done 2026-12-05.** Built 06:27: toolchain 8784fe44dfbc, `rocm10.2-r4` (dcd32a57944a), `rocm-gfx803-comfyui:rocm10.2-r4` (09d7963b66b5); compiler gate fixed on ten probes; lit 110 failures, none new against R3 and none of R3's now passing; device code against R3: 0010 changes the int8 Tensile fallback kernels (125 kernels, 19,000 fewer instructions, mad24 back, no scratch) and about one instruction per kernel in 309 rocSOLVER and 726 libtorch_hip kernels; librocblas, the shim and rocSPARSE are unchanged. Card gate passed 08:26 headless with no kernel GPU message and R3's counts: every A1-A6 group returns the reference exit codes, 824 of 824 forced fp32 work-group solutions clean, small GEMM 159,928 calls 0 wrong with and without the shim, OpInfo fp32 606 ok / 72 skip / 22 xfail and fp16 as A6, SDXL latent md5 76ae3265 over three runs (A7's), training 2.50 s/step cold and 2.60 warm, int8 matmul 2048^3 4.27 ms. The Q4_K effect on the card is in the A8 row | `migration/results/r4.md`; gate log `workspace/scratch/rocm10/r4/gate/summary.txt` in the main tree |
| R5 | R4 with two more ROCR patches in the base image. `rocr-gfx8-sdma-blit-10.2`: ROCR 10.2 creates SDMA blits for ISA majors 9-12 only, so on gfx8 every host copy ran as a blit kernel on the compute units, slower (H2D 10.5 against 12.4 GiB/s) and never overlapping a kernel on another stream; the patch restores a GFX7/8 SDMA blit (32-bit wrapped ring offsets and doorbell, byte counts). `rocr-paged-host-mem-private-10.2`: 10.2's libhsakmt maps paged host memory `MAP_SHARED`; with no shmem huge pages host compaction moves its 4 KiB pages, and every move evicts all queues of the process through the userptr BO's MMU notifier (about 1 s each, at random, in prompt reads and in generation); the patch maps it `MAP_PRIVATE` again when shmem has no huge pages (`HSA_PAGED_MEM_SHARED=0/1` overrides) | **Done 2026-12-06.** Built 2026-12-05 21:41: toolchain 9d776195ef78, `rocm10.2-r5` (900baeafbc19), `rocm-gfx803-comfyui:rocm10.2-r5` (6454887ba84a), both patch markers in libhsa of all three, compiler probes fixed on ten. Card gate passed 2026-12-05 23:43 headless with no kernel GPU message and R4's counts (A1-A6 reference exit codes, 824 clean, small GEMM 0 wrong, OpInfo as A6, SDXL md5 76ae3265 over three runs, training 3.20 s/step cold and 2.60 warm). LLM image `b8pr5-ollama:b12734-r5` (aeff29c2be0c, llama-b12734 `69b2a14` = B7 and B8p): MUL_MAT_ID 1077/1077, MUL_MAT 2724/2724, KL divergence with prefetch at 3 slots, 2 and off identical and, at the default batch, the same digits as the 6.4.4-base image (Gemma 0.035550, 35B 0.005155; Gemma at `-ub 1` 0.026065 against 0.030979, about one standard error). Speed against the baseline: "Parity with the 6.4.4 baseline" below | `migration/results/sdma.md`, `migration/results/hostmem.md`; logs `workspace/scratch/rocm10/r5/{gate,check,speed}/` and `q9/b8pr5/` in the main tree |
| A8 | LLM image on the 10.2 base | **Done 2026-12-05.** B6's patch set built with flag variant c (0008 on and the SLP vectorizer off for device code), chosen on the R3 base (`a8-ollama:b12734-r3`, since deleted): without SLP the decode attention runs 3.0-3.9x faster at 8k-32k keys and Gemma 4 generates 6% faster after an 8k prompt; 0008 alone changes nothing measurable. On R4 (`a8-ollama:b12734-r4`, 1e3825098546): operator tests 21004/21004, attention 6421/6421, skipped expert ids and fully masked rows pass, KL divergence on every stream as on R3 (9B 0.003778, 6.4.4 0.003833). LLVM 0010 proven on the card: MUL_MAT q4_K 14336x4096 at 9 / 16 / 17 / 32 / 33 columns 1,023 / 1,039 / 1,843 / 1,836 / 2,580 us against 9,595 / 9,618 / 20,309 / 20,321 / 29,945 on R3 (6.4.4: 1,070 / 1,088 / 2,016 / 2,039 / 2,963), 8 and 512 columns unchanged; 19-58 token prompts read 1.25-1.86x faster than on R3. Same llama.cpp on R4 against 6.4.4: generation level, 2k and 8k reads 4-7% slower (level on R5, whose SDMA patch closes it: prefetch off reads Gemma 375 / 377 against 376 / 381, 35B 474 against 475). The gate driver's static Q4_K check (`r4-card.sh`) reports a failure that is not one: R4's hot loop has 1,125 instructions and 5 scratch accesses against 1,147 and 1 on 6.4.4. The D11 gate against `migration/BASELINE.md` is met on R5 with B7 and B8p ("Parity" below) | `migration/results/a8.md` on `llama-b12734` |
| A9 | Optional: MIGraphX and ONNX Runtime | not started | |
| A10 | Speed pass, docs, cleanup, swap | not started | |
| B1 | Unpatched llama.cpp b12734 on the card (6.4.4 base) | done 2026-11-30 (21004/21004 operator tests; divergence level with the baseline; prompts at 5-22% of baseline speed until the patches return) | `migration/results/b1.md` on `llama-b12734` |
| B2 | Correctness patches and clean carries | done 2026-12-01: all gate items pass in `b2-ollama:b12734` (32e23e2b7e94); 138, 132 and eight carries re-verified on the card; Gemma 4 control-token outliers located: the model is ill-conditioned at the turn markers (the CPU disagrees with itself at another batch size as much as with the card), no backend defect, no patch; mat-vec at 2-4 columns slower with the carries (B6) | `migration/results/b2.md` on `llama-b12734` |
| B3 | MoE: upstream expert cache against ours; scheduler patches | done 2026-12-02 for the merge: upstream's expert cache with a calibrated list and fixed placement replaces 140's hot path (150 dropped: upstream applies the scales by id); operator tests 21004/21004, skipped ids 1178/1178; generation Gemma 25.1 and 35B 27.1 tok/s (B2 20.7, 24.6); 112 and 146 stay NOT YET RE-VERIFIED until `moe_overlap` has an off switch; 108, 126, 143 wait for a prompt profile of the merged image | `migration/results/b3.md` on `llama-b12734` |
| B4 | Largest measured speedups | done 2026-12-02 for the merge: 100, 106, 127, 137, 118, 148, 117, 101, 128 ported (101's fp32 path dropped); 2k prompts Gemma 129, 35B 313, 27B 53 tok/s; 100 keeps every Q5_K and Q6_K width (trimming them doubled the time at 8192 x 2048 x 2048); 137's loss at 4096 x 14336 is the SGEMM shim's tile choice at k >= 12288, a base-image item for A10 (`gfx803_w2_pick_bn`) | `migration/results/b4.md` on `llama-b12734-b4` |
| B5 | Attention kernels | done 2026-12-02: attention cases 6421/6421 (4370 stock), divergence with a q8_0 cache level with B1; 35B at 8k: prompt 27.2 to 30.8, generation 22.9 to 23.5 tok/s; a query row with every key masked gives 0 in every kernel, as on the CPU | `migration/results/b5.md` on `llama-b12734-b5` |
| M1 | B3, B4 and B5 merged into `llama-b12734`; one image | done 2026-12-02: `m1-ollama:b12734` (1a93724a006e); operator tests 21004/21004, skipped ids 1178/1178, masked rows 6421/6421, divergence level with the baseline. Generation / 2k prompt in tok/s, with no desktop session: Gemma 26.0 / 378.7 (83% / 84% of the baseline), 35B 27.0 / 470.1 (75% / 79%), 27B 2.92 / 62.9 (88% / 101%). The MTP drafter runs out of memory at a fit target of 1024 MiB (B8) | `migration/results/m1.md` on `llama-b12734` |
| B6 | Decode path | done 2026-12-05: 103, 111, 113-116, 122 and 133 on b12734, 142 folded into 116, an off switch for 112's overlap; `b6-ollama:b12734` (c3ffe7e2a73e): operator tests 21004/21004, skipped ids 1178/1178, masked rows 6421/6421, the decode fusions bit-identical, divergence within about one standard error of M1. Generation, short set: 35B 29.8-30.0 tok/s (82-83% of the baseline), Gemma 4 24.6-25.0 (78-80%): its GPU time per token is at the baseline's level (20.0 ms against 19.8), the host time between dispatches is not (24.7 ms against 14.8; B7). 133 made the head-256 attention tile kernel with grouped queries 1.7-1.9x slower than M1 and head 64 3-5x faster (reworked in B7); 112/146's overlap gives the 35B 3-4%, 139's host-read event 1-1.7% after long prompts. 100's Q5_K and Q6_K widths stay NOT YET RE-VERIFIED (B6's pair did not measure the same cases; B7's ran two libraries with the same table) | `migration/results/b6.md` on `llama-b12734` |
| B7 | Gemma 4's host gaps and the attention spill rework (the small fusions 120, 121, 123-125 not ported) | done 2026-12-05: 151 = the scheduler splits a device split that writes the next CPU split's inputs into a head and a tail and issues the copies and the CPU experts between them (off switch `GGML_SCHED_EARLY_HOST_INPUTS=0`); 152 = Gemma 4's per-expert down scales applied once, after the cached and CPU halves are added; 133 reworked (shuffle reduction only where DPP doubled the spills: spill instructions over the attention tile kernels 36,432 against M1's 45,993); 153 = 129-131's bounds lowered. 151 and 152 are bit-identical. Generation, short set, 6.4.4 base, two rounds: B6 to B7 Gemma 24.5 to 31.7, 35B 29.7 to 35.5 tok/s (baseline 31.3, 36.2); 151 alone Gemma 24.9 to 31.8, 35B 29.5 to 36.6; 152 Gemma +0.9. On R4 (`b7-ollama:b12734-r4`, cf5b5557161a): Gemma 32.55, 35B 36.79. Prompt reads unchanged (2k: Gemma 376, 35B 472, 83% and 79% of the baseline; B8p). Attention (crossover run): the reworked 133 puts the grouped head-256 tile kernel back at M1's times (1.7-1.9x faster than B6) and keeps head 64's 3-5x gain; 153's bounds hold except head 128 with 4 or 8 heads per K/V head, where the prompt kernel already wins at 6 rows (bound 8) | `migration/results/b7.md` on `llama-b12734`; logs `workspace/scratch/rocm10/b7/out/` in the main tree |
| B8p | Prompt reads of the MoE models: expert prefetch on b12734 | done 2026-12-05: patch 154 carries 108, 126 and 143 onto 151 (only the expert tensors of a split's MUL_MAT_ID go to a slot; with the fixed list cache the cached experts are copied device to device on the copy stream and the rest uploaded); `GGML_SCHED_PREFETCH_SLOTS`, default 3 (D12). Results bit-identical with 3 slots, 2 and off; the slots take VRAM from the MoE cache (Gemma 3,373 to 2,556 MiB, 35B 4,721 to 4,091 MiB at 3 slots). 6.4.4 base (`b8p-ollama:b12734`, fa660cba6c90), 2k / 8k reads at 3 slots: Gemma 454.6 / 427.1 tok/s (off 378.5 / 362.3), 35B 585.5 / 571.8 (off 475.0 / 462.6); generation within the round-to-round spread. On R4 the gain was 0% (Gemma) and 9% (35B) because the copies ran as blit kernels on the compute units; R5 fixes that | `migration/results/b8p.md` on `llama-b12734` |
| B9 | Rebase of the llama.cpp patch set to b12973 / Ollama 0.40.21 (D13) | done 2026-12-08: 39 patches on b12973 (8 server and scheduler, 31 HIP); 114, 138, 149 and 152 dropped because upstream now does their job (7b74cb92d, 2a335259c, a38695013, scales inside MUL_MAT_ID); 140 re-ported to fill the cache's scale banks. Image `b9-ollama:b12973-r5` (1a60de949290) on the R5 base. Gate headless, 0 failed steps, no kernel GPU message: test-backend-ops 22431/22431, skipped ids 1248/1248, masked rows 6517/6517, prefetch on / two / off identical; KL divergence at R5's digits (Gemma 0.035011, 35B 0.005067, 9B 0.003779). Speed at 3 slots equals `b8pr5` (Gemma 31.9 gen, 446-453 / 418-420 2k / 8k reads; 35B 36.1-37.1, 592-596 / 574-576), short prompts equal the 155 image. Qwen4-35B-A3B on HIP, same session as Vulkan: generation 20.6 (Vulkan 20.2), MTP 24.5 (23.4), 2.6k prompt 280 (171), KL divergence 0.0125 (0.0132). Open: 116 does not match on b12973 (the shared expert now sits between the weighted reduction and the add) | `migration/results/b9.md` on `llama-b12973` |
| B8 | Ollama 0.40.21 candidate image (B9 patch set), full verification | not started; next. On the R5 base (D11), prefetch at 3 slots (D12); the MoE tags need about 768 MiB of fit headroom (M1) | |

### Parity with the 6.4.4 baseline (R5)

`b8pr5-ollama:b12734-r5` on `rocm10.2-r5`, llama-server with the gate's arguments, no desktop session, two rounds
(two values = one per round); after the semicolon the baseline (`migration/BASELINE.md`). The baseline's Gemma 4 and
35B rows went through Ollama 0.35.1, its 9B rows and all of these through llama-server: the comparison holds to a
few percent. Short set = mean generation of the six greedy prompts, in tok/s like the reads.

| Model | Generation, short set | 2k prompt read | 8k prompt read | KL divergence vs CPU |
| --- | --- | --- | --- | --- |
| Gemma 4 26B-A4B, 3 slots | 29.2 (one request with 2.6 s of queue eviction) / 31.5; 31.3 | 459.3 / 454.9; 450.6 | 418.4 / 418.9; 398.5 and 414.0 | default batch 0.035550, the same digits as on the 6.4.4 base |
| Qwen3.6 35B-A3B, 3 slots | 36.6 / 36.5; 36.2 | 589.1 / 586.4; 596.9 and 589.5 | 573.6 / 575.8; 568.3 (B8p on 6.4.4: 570.3 / 573.3) | 0.005155, the same digits as on the 6.4.4 base |
| Qwen3.5 9B | 33.0 / 33.2; 31.4 | 276.2 / 276.7; 264.0 | 265.5 / 266.4; 254.9 | 0.003778; 0.003833 |
| Qwen3.5 9B, MTP n1 | 33.85 (80% accepted); 31.89 | 256.9; 254.6 | 245.7; 244.7 | |

Every figure is at or above the baseline except the 35B's 2k read (98-99% of the first baseline load, level with the
second) and Gemma 4's first-round generation, which one evicted request pulled down. The 9B's greedy texts match the 6.4.4 shipped image in 1 of 6, as B6 on the 6.4.4 base does: the
difference comes with b12734, not with the stack. Queue evictions of 0.5 s or more: 9 of 132 requests (3 of them in a
prompt read: Gemma 2k twice, 8k once; the other 6 in generation); with the SDMA patch alone, 18 of 132.

Chat-length prompts (19-263 tokens, the same image pair as B8p, one session, images alternating, median of five
reads each) read at 6.4.4's speed: Qwen3.6 35B 41 tokens 812 / 833 ms against 828 / 816, 57 tokens 886 / 903 against
884 / 886, Gemma 4 42 tokens 827 / 829 against 825 / 824; every prompt within -6% to +2%. With `HSA_ENABLE_SDMA=0`
both stacks lose the same 10-17% at 36-58 tokens and 23-39% at 88-263 tokens: R4's shortfall on these prompts was
the copies running as blit kernels, which the SDMA patch ended. Model load is the same on both stacks: 83-84 s for
the 35B with the file read from the array (250 MB/s), 8-10 s with it in the page cache (`workspace/scratch/rocm10/sp2/`
in the main tree).

### Open after R5

- Residual queue evictions (above), from the ~2% of the pinned expert buffer that the host leaves in 4 KiB pages and
  from the small pinned buffers. `migration/results/hostmem.md` section 5.
- Decode attention at head size 256 with six query heads per KV head and 1k keys is 23% slower on 10.2 than on 6.4.4
  (A8).
- Patch 154 uploads 57% more bytes per prompt than b12734's own filtered copy (Gemma 2k: 20.86 against 13.29 GiB).
- `migration/a8/r4-card.sh` on `llama-b12734`: the static Q4_K J16 check is stricter than 6.4.4's own code and
  reports a failure on R4; loosen it before the next run.
- Op offload threshold: a sweep of 8-512 token prompts on Gemma 4 and the 35B with offload on and off is running, to
  set the minimum batch (default 32) from measurement; chat turns that read 30-300 new tokens are the common case.
- B8 (Ollama packaging on the R5 base, 3 slots) is next.
- Qwen4 35B-A3B needs llama.cpp b12969 or newer: running it on ROCm takes a rebase of the patch set past b12734. It
  runs on Vulkan meanwhile.

Order: phase 0 first. Then A1, because it decides whether the whole move is
possible. After A1, Track A runs A2 to A10 in order, and Track B runs
whenever Track A is waiting on a build. One GPU job at a time.

## 5. Decisions

Made by the owner (2026-11-29):

- Latest stable release of every component; ROCm 10.2.
- Own fixes throughout. Schaka's ROCm 10.1 work is read for ideas and as an
  early warning.
- Primary workloads: LLMs and ComfyUI (SDXL, LoRA training). Chatterbox may
  break; text to speech is redone later.
- llama.cpp is rebased first on the 6.4.4 base as its own track. Ollama
  stays as the wrapper, at its own llama.cpp pin.
- The build keeps its layout: one Dockerfile per image, plain
  `docker build`, AMD's image as the base, only patched components rebuilt.
- Correctness first, speed after, in steps.
- The host kernel stays as it is (routine updates only).
- MIGraphX and ONNX Runtime come last and are optional.
- Python stays at 3.12 for the move (installed through `uv`, since Ubuntu
  26.04 has no 3.12 package); 3.14 is a later step.
- PyTorch comes from AMD's fork, `ROCm/pytorch` `release/2.15`, with
  `ROCm/vision` `release/0.29.2` and `ROCm/audio` `release/2.11.1`. The
  survey read upstream `v2.15.0`, so A6 starts by diffing the fork against
  it for the files our patches touch.
- The old Docker build cache was deleted on 2026-11-29 to make room; the
  first rebuild of the 6.4.4 images starts cold.

Open, with a recommendation each (ASSUMED until the owner answers):

| # | Question | Recommendation |
| --- | --- | --- |
| D3 | Rebuild rocRAND and rocFFT for gfx803 now, or after the card shows a dropped launch | After: A6 sweeps for it |
| D4 | OpenCL (`clinfo`) support | Skip; HIP only |
| D5 | Close the gap in the cache-invalidate fix for replayed HIP graphs | Decided 2026-11-30, closed in A2: replays read stale data in 999 of 1,000 steps on gfx803, so `ihipGraphInstantiate` builds the classic (per-command) executor on gfx7/gfx8, whose kernel dispatches carry the cache slot |
| D6 | Keep or retire `patches/rocblas` small-GEMM assembly patch | Decided 2026-11-30, retired in A4: with the cache-invalidate fix on, every rocBLAS solution forced by index is exact on the small shapes the patch steered away from the assembly kernels (159,928 calls, 0 wrong; 151,573 wrong with the fix off), so the patch has nothing to fix on 10.2. The ORT test count that was its first evidence is re-checked in A9 |
| D7 | Wave size in PyTorch: one global 64 for gfx8, or per-site patches | A6 builds the global variant first and runs every gate item on it, and shows on a build without it which checks fail. The per-site variant is built only if the global one fails a gate item; with equal results the variant with fewer patches stays |
| D9 | HIP image and texture objects on gfx803. ROCR 10.2 dropped the address library for GFX8 and older (`image/addrlib/src/r800`), so the image manager cannot start for this card. A1 makes the runtime stop advertising the image extension for an agent it cannot serve; HIP then reports no image support. Porting the old address library back (about 350 KB of source) would restore it | Do not port. No shipped workload uses textures: the 10.2 sources of PyTorch, torchvision, torchaudio, llama.cpp, Ollama, MIOpen, MIGraphX and the math libraries were searched for texture and image-array calls. Revisit only if a workload needs them |
| D10 | M0 across calls on gfx6-gfx8. The calling convention and the pass that merges M0 initialisations treat M0 as preserved by a call, but a non-inlined function that writes M0 (`s_sendmsg`, register-vector indexing, its own LDS accesses) returned without restoring it, so an LDS access in the caller after such a call could be dropped without a fault. The stock LLVM 24 and the 6.4.4 compiler behave alike | Decided 2026-12-01, fixed in R1: compiler patch 0005 saves M0 on entry and restores it before every return in callable functions that write M0 (gfx6-gfx8 only). `tools/gate/compiler/m0call.hip`: stock 64 of 64 lanes wrong, `rocm10.2-r1` 0 of 64. 239 functions of `libtorch_hip.so`, 4 of rocSOLVER and 2 of torchaudio gain the two moves; no kernel changes. LLVM's own CHECK lines for 33 AMDGPU tests are not regenerated (`migration/results/r1.md` section 3) |
| D11 | One stack or two: the 10.2 stack for ComfyUI and training beside the 6.4.4 stack for LLMs, or 10.2 for everything | Decided by the owner 2026-12-01: one stack. A8 is mandatory and its gate is parity or better with the 6.4.4 LLM baseline (generation Gemma 31.3, 35B 36.2, 27B 3.31 tok/s; prompts 450.6, 596.9, 62.5; divergence). The compiler slowdowns found on the way are A8 work items, not reasons to keep the old stack |
| D12 | Number of expert prefetch slots (patch 154) by default | Decided by the owner 2026-12-05: three. Two read 2k prompts 1-7% slower; each slot takes VRAM from the MoE cache. The slots act only in ROCm llama.cpp runs of MoE models with experts in host memory |
| D13 | llama.cpp pin for the shipped stack: b12734 (Ollama 0.40.19) or a newer pin | Decided by the owner 2026-12-08: move to b12973 / Ollama 0.40.21 before B8, so the stack runs newer models (Qwen4-35B-A3B needs b12969 or later) and later updates start from a closer pin |

## 6. Phase 0: baseline of the 6.4.4 stack

**Goal.** Reference outputs and speeds of today's images, saved as files,
so every later gate compares against data.

**Needs.** The card (several hours in total; can be split).

**Steps.**
1. List every check the project uses, with its exact command and where its
   script lives. Known: `tools/correctness-suite/run_all.sh` and
   `tools/correctness-suite/pytorch/opinfo_compare_cpu.sh` (fp32 and
   `--fp16`), `tools/imgvalidate.sh`, `tools/tc-staleness/`,
   `verify.py`, and, named in `docs/FINDINGS.md` and the patch headers:
   `shim_equal` (46 cases), `conv_check16`, `gfx803_unet_check` stages 1
   and 2, the top-k and rocPRIM operator checks (118 and 798 cases),
   `probe_rocblas.py` (511 cases), `linalg_check.py` (204),
   `train_ab.sh` (20 LoRA steps). Some live in `workspace/scratch/`; copy
   those that the gates need into `tools/` on `rocm10.2` so they are
   versioned.
2. Run each on the current images. Save raw logs under
   `workspace/baseline-6.4.4/` and a table of pass counts in
   `migration/BASELINE.md`.
3. ComfyUI: one fixed SDXL workflow with a fixed seed. Save the final
   latent tensor and the image, seconds per step, peak VRAM.
4. Training: `train_ab.sh`, seconds per step and the loss of each step.
5. LLMs through the shipped Ollama image: Gemma 4 26B (64k tag, with its
   hot list), Qwen3.6 35B, Qwen3.8 27B. For each: CPU reference logits for
   the KL-divergence check (chat-format text for Gemma 4), the divergence
   of the GPU build, greedy text of a fixed prompt set, tokens per second
   for generation and for 2k and 8k prompts. Save the `test-backend-ops`
   pass list of the shipped llama.cpp build.
6. Record the host state with the numbers: kernel, desktop in use, VRAM
   held by the desktop, memory settings.

**Gate.** `migration/BASELINE.md` has a number or a pass count for every
check that a later gate names. Anything that fails on 6.4.4 today is
listed as such.

## 7. Track A

### A1. Spike: one correct kernel on the 10.2 runtime

**Goal.** Prove the card can run on the ROCm 10.2 runtime under the host
kernel. Everything else depends on this.

**Read first.** `migration/survey/runtime.md` sections C(1) and C(3);
`migration/survey/build.md` sections 0 to 1.2.

**What the survey found.** ROCR 10.2 drops the card when it is discovered
(`amd_gpu_agent.cpp`, the switch on `DoorbellType`: only type 2 passes;
Polaris reports type 1). Accepting the type is not enough: the queue code
lost the legacy doorbell protocol (software watermark and a 32-bit doorbell
write), and a 64-bit store would hit a 4-byte doorbell. Separately, the
kernel still expects GFX7/8 AQL rings to be mapped twice (`kfd_queue.c`),
and ROCR 10.2 no longer does that, so only 64-packet queues can be created.
The 6.4.4 runtime has both pieces; the 6.4.4 files are in `src-old/rocr-644`.

**Steps.**
1. Pull the base image by digest. Record its real layout (the survey could
   not pull it): `/opt/rocm` symlinks, library file names, the files under
   `share/therock/`.
2. Before any patch, in a container with the card passed through: confirm
   `rocminfo` does not list the card. This proves the test setup sees the
   stock behaviour.
3. Port two changes to ROCR 10.2 from the 6.4.4 source, as two patches with
   headers that state why: (a) legacy doorbell types 0 and 1: the agent
   switch, the signal field, the queue's write pointer, `StoreRelaxed`, and
   `GetInfo` for the doorbell id; (b) the double-mapped ring for GFX7/8.
   Each driver checks a marker and exits 1 without it.
4. Build `libhsa-runtime64` in a new `rocr-builder` stage and put it over
   the stock one in a test image. CLR, compiler and libraries stay stock.
5. On the card: `rocminfo` lists gfx803 as a `KERNEL_DISPATCH` agent; a HIP
   test program compiled with the image's `hipcc --offload-arch=gfx803`
   adds two arrays and checks every element on the host; the queue is
   created at the size CLR asks for, not 64 packets; 10,000 launches in a
   loop with a check each; the kernel log is clean.

**Gate.** All of step 5, twice from a fresh container.

**Stop and ask if** the card does not enumerate after (a), a queue larger
than 64 packets cannot be created after (b), or any launch hangs or faults.
Capture the state first (`tools/gpu-hang-capture`).

### A2. Runtime correctness and image assembly

**Goal.** The fixes the 6.4.4 runtime layer carries, on 10.2, and the rules
by which rebuilt libraries replace stock ones in the image.

**Read first.** `migration/survey/runtime.md` sections A, B and E;
`migration/survey/build.md` sections 1.2, 1.3, 2.2.

**Steps.**
1. Re-port the CLR cache-invalidate fix (`patches/clr`) to CLR 10.2: three
   sites, on the new ring interface (`ReserveAqlSlots`,
   `CompleteAqlSubmission`). The survey lists what moved. Keep the
   `CS_PARTIAL_FLUSH`.
2. Build CLR with the kpack option on, as AMD's build does, and confirm on
   the card that stock libraries left in the image still load.
3. Final-stage rules, each with a check that fails the build: copy into
   `/opt/rocm/core-10.2/...`, never through the `/opt/rocm/lib` symlink with
   a wildcard; delete the stock files that share a SONAME with a rebuilt
   HIP library before `ldconfig`; verify the resolved file contains the
   patch marker.
4. Device printf and assert: carry the `ockl` patch (it applies), confirm
   which `ockl.bc` the driver and comgr read.
5. Tests on a plain build, before any related patch is considered: a loop
   of pinned host-to-device and device-to-host copies under allocation
   churn; the HIP graph replay probe (decision D5); the stale-cache probes
   in `tools/tc-staleness` with the fix on and with
   `CLR_GFX8_TC_INVALIDATE=0`.
6. Note for later phases: ROCR 10.2 has no SDMA copy path for gfx8, so
   `HSA_ENABLE_SDMA=1` does nothing (R5's `rocr-gfx8-sdma-blit-10.2` restores it); `AMD_DIRECT_DISPATCH` and
   `ROC_CPU_WAIT_FOR_SIGNAL` changed their defaults. Record what each does
   here.

7. Pageable host memory. A process whose only GPU is gfx803 is told that
   the GPU can retry page faults (KFD reports the mode from gfx9 and newer
   GPUs only), and CLR then reports `pageableMemoryAccess = 1` and accepts
   unregistered host pointers on some paths (`migration/results/a1.md`
   section 9.2). Test a kernel that is given a `malloc` pointer and a
   `hipMemPrefetchAsync` on one, compare with the 6.4.4 image, and fix it in
   ROCR per agent if the 10.2 runtime turns an error return into a fault.
8. Queue behaviour A1 did not reach: several host threads launching on one
   stream, and a queue evicted and restored by KFD while kernels are being
   launched (the legacy doorbell reloads its write pointer there).

**Gate.** Stale-cache probes pass with the fix and fail without it (which
proves the fix is in the binary under test); device printf from 1 and 64
lanes returns; the image check finds no stock twin of a rebuilt library;
the A1 gate still passes on the new image; steps 7 and 8 have a result.
The rocBLAS case 225 reproducer runs in A4, when a gfx803 rocBLAS exists.

### A3. Compiler

**Goal.** The four AMDGPU backend fixes on LLVM 24, in the compiler and in
comgr (which compiles MIOpen's and PyTorch's runtime kernels).

**Read first.** `migration/survey/llvm.md`; `migration/survey/build.md`
sections 1.1 and 2.2.

**What the survey found.** All four bugs are still in the 10.2 source; all
four patches need re-porting (three small, the dynamic-LDS one medium). The
compiler is now a thin driver over `libLLVM.so`, so the patched code
generator is a library swap, and comgr links LLVM statically and must be
rebuilt against the patched build.

**Steps.**
1. Without the card, first: compile PyTorch's `TensorTopK` device code for
   gfx803 with the stock 10.2 compiler at `-O2`, with a time and memory
   limit. Schaka's notes say it never finishes. If that holds here, it is a
   new compiler bug to find before A6; report it now.
2. Re-port the four patches. For each, run the `llc`-level check the survey
   describes on a small input, before and after.
3. Build LLVM with the options AMD's build uses, then comgr against it.
   Compare `clang --version`, the target list and comgr's exported symbols
   with the stock files.
4. Compare the assembly of a few of our kernels between the 6.4.4 compiler
   and this one: the gfx803 feature list changed.
5. On the card: each patch's original reproducer.

**Gate.** Four reproducers pass with the patched compiler and fail with the
stock one; a hipRTC compile goes through the patched comgr (marker check).

### A4. rocBLAS, shim, rocSOLVER, rocSPARSE

**Read first.** `migration/survey/blas.md`.

**What the survey found.** Tensile still has the gfx803 logic, identical to
6.4.4; the parameter that `wgm-miscompute.sh` corrects is computed the same
way; the shim's four entry points are unchanged. The standalone
repositories have no 10.x tags, so clones become sparse checkouts of
`rocm-libraries`. Library version numbers in the Dockerfile changed.
rocSOLVER assumes 32-lane waves in one helper.

**Steps.**
1. Build rocBLAS for gfx803 with the patched compiler and the Tensile
   correction; build the shim; check the device code is in the files.
2. Measure before deciding: stock-built 10.2 rocBLAS without the shim
   against the CPU, then with it. Decision D6 on the same run.
3. rocSOLVER and rocSPARSE with the patched compiler; the wave-size fix.

**Gate.** `probe_rocblas.py` 511 of 511 with the A2 fix on, and stopping at
its first wrong case with it off (case 61 on 10.2, case 225 on 6.4.4); the
rocSPARSE sort check; the shim against a CPU
reference on the 46 `shim_equal` shapes, and rocSOLVER (the `linalg_check`
factorizations and the batched `eigh` loop) against LAPACK, both called at
library level, because PyTorch does not exist on 10.2 before A6. The
PyTorch-level originals (`shim_equal` 46 of 46, `linalg_check.py` 204 of
204, `eigh_batched_check.py`) are gate items of A6.

### A5. MIOpen

**Read first.** `migration/survey/miopen.md`.

**What the survey found.** One patch carries, three need re-porting, two
are no longer needed (the Winograd solvers they disabled are not offered to
gfx803 any more). The OpenCL backend is gone; kernels are HIP code compiled
at run time through comgr. Two weight-gradient solvers were removed, so
fp16 3x3 weight gradients fall to a generic path. No tuning database for
gfx803; the user database of 6.4.4 is ignored.

**Steps.**
1. Standalone build with the flags the survey lists.
2. Re-port the three patches; check the suspected new batch-norm backward
   bug with `bn_bwd_sweep`.
3. Confirm the run-time kernel compile uses the patched comgr.
4. Trace which solver runs for the SDXL and training convolutions
   (`MIOPEN_ENABLE_LOGGING_CMD=1 MIOPEN_LOG_LEVEL=6`), and time the fp16
   weight-gradient convolutions against the baseline.

**Gate.** The correctness suite (`run_all.sh`), every sweep that passed in
the baseline; `bn_bwd_driver.sh`; `MIOpenDriver` with `-V 1` for each
patched solver and for the `conv_check16` shapes in fp32 and fp16 (forward,
input gradient, weight gradient), called at library level, because PyTorch
does not exist on 10.2 before A6. `conv_check16.py` itself is a gate item
of A6. Report the weight-gradient timing.

### A6. PyTorch

**Read first.** `migration/survey/pytorch.md`; decisions D3 and D7.

**What the survey found.** 2.15 needs the LLVM 24 compiler. One patch
carries, five need re-porting, one may be fixed upstream, one is
superseded. Three suspected new bugs in top-k, radix select and sparse
coalesce, all from mixing 32-lane and 64-lane assumptions. Build entry
point and several defaults changed.

**Steps.**
1. Diff the ROCm fork against upstream `v2.15.0` for the patched files,
   and repeat the apply checks against the fork.
2. Build, with the survey's flag list. Triton is not needed.
3. Wave size (D7): build with `C10_WARP_SIZE` 64 for gfx8, run the gate,
   and show on a build without the change which checks fail. Build the
   per-site variant only if the first fails a gate item.
4. Sweep for launches that silently do nothing in libraries without
   gfx803 code (rocRAND, rocFFT; D3). A4 found the stock 10.2 math
   libraries carry no gfx803 code at all, so a library PyTorch calls on
   the card and that fails here is rebuilt for gfx803 with the patched
   compiler, as rocSPARSE was.

**Gate.** Operator sweeps in fp32 and fp16: every operator that passed in
the baseline passes; the top-k and rocPRIM checks; `gfx803_unet_check`
stages 1 and 2; `linalg_check.py` 204 of 204; `shim_equal` 46 of 46;
`eigh_batched_check.py`; `conv_check16.py` in fp32 and fp16; the PyTorch-level reproducers of the compiler
patches (mixed fp16/fp32 elementwise operators, `torch.mode` and
`torch.sort` in fp16); the checks A4 and A5 could only run at library
level (`shim_alpha0_check.py`, `fp16_gemm_sweep.py`, `blas4.py`,
`sparse_coalesce_check.py`, `softmax_smem_check.py`,
`torchvision_ops_check.py`, `libtest.py`, batch norm in training mode
through PyTorch).

### A7. Base image, ComfyUI, training

**Steps.** Assemble the base image with a verification step in the build;
`tools/imgvalidate.sh`; build the ComfyUI image with today's pins; compile
the fused attention, GEGLU and norm kernels with the new compiler.

**Gate.** The fixed SDXL run matches the baseline latent within the
tolerance the baseline's own repeat run shows; 20 training steps with the
loss in the baseline's band; no fault. Seconds per step for both reported
against the baseline.

### A8. LLM image on the 10.2 base

**Needs.** Track B finished (B8), merged into `rocm10.2`.

**Steps.** Build the same llama.cpp source on the 10.2 base. The only
change is the runtime and compiler under it.

**Gate.** For each baseline model: KL divergence against the CPU within
the baseline's error bars, greedy text compared, `test-backend-ops` pass
list equal, no fault. Speeds reported against B8's.

### A9. Optional: MIGraphX and ONNX Runtime

Decide with the owner whether anything needs them. If yes:
`migration/survey/build.md` section 5 (one patch to re-port, one obsolete,
the ROCm execution provider is gone, the `mlir.cpp` edit must be removed).

### A10. Speed, docs, swap

Speed pass on what the gates reported:

- A5: the shim's fp32 kernel `gfx803_sgemm_p2_fast_kernel` at small m and
  large k (m=64, k=11520 and 23040) is 44% and 93% slower built with LLVM
  24 than with the 6.4.4 compiler; its fp16 instance is level. Effect: fp32
  forward convolutions at 8x8, 9% over the 17 `conv_check16` shapes
  (`migration/results/a5.md` section 6). Compare the kernel's code between
  the two compilers first.
- A4: the shim was timed on five GEMM shapes only; time the shapes the
  workloads use before the swap.
- A6: `torch._int_mm` at 2048x2048x2048 runs at 2.0 TOPS against 4.05 on
  the 6.4.4 stack (`migration/results/a6.md`). Not a primary workload;
  trace the cause before the swap.
- A6: every torch process loads two LLVM OpenMP runtimes (Ubuntu's
  `libomp.so.5` for torch, ROCm's `libomp.so` for hipBLASLt's host
  library). No gate item showed an effect; decide whether one can go.
- A6: rocFFT 10.2 ships no gfx803 kernels and compiles them at first use;
  persist its kernel cache in the images' volumes or rebuild it (D3).

`docs/STACK.md`, `docs/FINDINGS.md`,
`README.md` and the agent instructions rewritten for the new stack. Delete
`migration/`. Rollback tags, image swap, merge and push: the owner's
decisions.

## 8. Track B: llama.cpp b12734 and Ollama 0.40.19, on the 6.4.4 base

**Read first.** `migration/survey/llama-core.md` and
`migration/survey/ollama-wrapper.md`.

**What the survey found.** Of 52 patches, 3 in the core set are
correctness fixes and the rest are speed. 10 carry, 40 need re-porting, 1
is upstream, 1 stays unapplied. Every attention kernel has a new
signature. The MoE code builds its tile list on the device. Upstream has
its own expert cache. Ollama's build and launch changed little; installed
library names moved from `.so.0` to `.so.1`.

| Phase | Work | Gate |
| --- | --- | --- |
| B1 | Build unpatched b12734 through Ollama 0.40.19 on the 6.4.4 builder. Compile probe for the wave-sync macro. Full `test-backend-ops` on the card. Each failure classed: also on the CPU, also in b11232, or new | A list of failures with a class each; the three baseline models load and their divergence against the CPU is measured |
| B2 | First, diagnosis only: on Gemma 4's chat text with the turn markers as control tokens, GPU and CPU disagree by 15 to 25 nats on single tokens (mean 0.030 to 0.035), in the shipped stack and in b12734 alike. Find the positions, and which side is wrong. Then 138, 132, the clean carries 104, 105, 107, 119, 135, 090, 149, and the GPU discovery timeout patch | The Gemma 4 outliers have a located cause; `test-backend-ops`; divergence no worse than B1 on both Gemma 4 token streams |
| B3 | Measure upstream's expert cache with a hot list against the baseline's hot path, then decide which the stack uses (B1's first pass: with every expert in RAM and the fit target unchanged it is level with the plain fit; raising the fit target for it moves whole layers to the CPU and costs 30 to 55%). Trace the 550 to 740 MiB of VRAM that appear after the fit's plan on the MoE models. Port the scheduler group (108, 112, 126, 139, 140, 141, 143, 146, 150) to fit that choice | Gemma 4 and Qwen3.6 35B: divergence, greedy text, tokens per second against the baseline |
| B4 | 100; 106, 127, 137; 101, 128; 118, 148; 117 | Each patch: its header's measurement repeated |
| B5 | One change for the new attention signature, then 102, 129, 130, 131, 136, 144, 145 | Attention cases of `test-backend-ops`; long-context speed |
| B6 | 103, 133; 111, 113, 114, 115, 116; 122, 142 | As B4 |
| B7 | 120, 121, 123, 124, 125, only if B6's profile shows they still pay | As B4 |
| B8p | 154: 108, 126 and 143 carried onto 151 (expert prefetch slots for prompt reads) | Prompt reads of Gemma 4 and the 35B against the baseline; bit-identical with the slots on and off |
| B8 | Dockerfile-Ollama for 0.40.21 / b12973 (refs, Go version, markers, library names). Candidate image | The full phase 0 LLM set. The swap is the owner's decision |

Things to check early in B1 because they are new defaults that never ran
on this card: stream-K scheduling in the quantized matmul; the Qwen MoE
models at two parallel requests; the copy of used experts in
`llama_context::sched_copy_experts`.

## 9. Risks

| Risk | Where it is settled |
| --- | --- |
| The card cannot run on the 10.2 runtime under the host kernel | A1 |
| LLVM 24 does not finish compiling PyTorch's top-k for gfx803 | A3 step 1 |
| A rebuilt library is silently replaced by its stock twin in the image | A2 step 3 |
| Libraries without gfx803 device code drop launches silently | A6 step 4 |
| LoRA training slows down from the removed weight-gradient solvers | A5 step 4 |
| The cache-invalidate fix does not cover replayed HIP graphs | A2 step 5, D5 |
| New wave-size bugs in PyTorch 2.15 | A6 |
| Disk: a second stack and its build cache | Check before A1: 150 GB free on the Docker volume |
| The llama.cpp speed work is large (40 patches to re-port) | Track B is ordered so the stack is correct after B2 and fast in steps |

## 10. Survey summary

Source reading only, 2026-11-29. Details and evidence with file and line:
`migration/survey/`.

| Area | Patches | Carry | Re-port | Not needed | Notes |
| --- | --- | --- | --- | --- | --- |
| Runtime (CLR, device-libs) | 2 | 1 | 1 | 0 | plus two new ROCR patches for A1 |
| Compiler | 4 | 0 | 4 | 0 | all four bugs still in LLVM 24 |
| rocBLAS, shim, solvers | 7 | 4 | 3 | 0 | one of the three may be retired (D6) |
| MIOpen | 6 | 1 | 3 | 2 | |
| PyTorch | 8 | 1 | 5 | 2 | of the two, one is superseded and one is "fixed upstream" without proof yet; three suspected new bugs |
| llama.cpp core | 39 | 7 | 31 | 1 | 3 correctness, 36 speed |
| Scheduler, server, Ollama | 13 | 3 | 9 | 1 | |
| MIGraphX, ONNX Runtime | 6 | 1 | 1 | 4 | optional phase |
