# patches/ollama/llama-cpp/ (39 patches): rebase survey b11232 -> b12734

Source read: workspace/scratch/rocm10/src/llama.cpp (tag b12734, commit 52f6e02, read-only).
Old side: single files fetched from GitHub tag b11232 into workspace/scratch/rocm10/src-old/llama.cpp-b11232/ggml/src/ggml-cuda/ (used only for diffs).
All line numbers below are b12734 unless marked "old".
Nothing was run on a GPU; nothing was built. Everything about compile/runtime behaviour is reasoned from source and marked UNVERIFIED where it is a guess.

## 0. How the apply checks were made

* Individual: every patch alone against a pristine copy of b12734 (`git apply --check`, and `git apply --reject` to count rejected hunks).
* Sequential: all 39 in filename order on a scratch copy (a failed patch is skipped, the rest continue).
* Ollama's own compat patch for b12734 (src/ollama/llama/compat/001-llama-cpp-hooks.patch) touches only src/llama-model-loader.cpp and tools/mtmd/mtmd-model.cpp; it does not collide with anything in ggml-cuda. (`git apply --check` of it on the clone: OK.)
* Result: only 10 of 39 apply as they are: 104 105 107 113 118 119 127 135 138 148. Compared with the earlier b12823 check (survey.txt: 104 105 107 118 119 127 135 148) b12734 additionally takes 113 and 138.
* "Applies" is not "builds": 118 and 148 apply but call a helper whose signature changed (see 118); 127 applies but uses a variable that only patch 106 defines. Treat those three as RE-PORT.

Class totals: CORRECTNESS 3 (132, 138, 141), PERF 36, BUILD 0, FEATURE 0.
Verdict totals: CARRY 7 (104 105 107 113 119 135 138), RE-PORT 31, UPSTREAMED 1 (134), OBSOLETE 0, UNKNOWN 0.

## 1. Per-patch table

Legend. Apply = hunks rejected / total hunks when applied alone to pristine b12734 ("missing" = target file is created by an earlier patch of the set). Tests quote what the patch header measured, so the port can be compared.

### Group M: MMQ / dp4a / MMVQ

**100-gfx803-mmq-tile-table** | PERF (pp512 15.2 -> 156.7 tok/s, Qwen2.5-Coder 7B Q4_K_M) | RE-PORT, M
* Adds ggml/src/ggml-cuda/mmq-config-gcn4.cuh (the GCN table minus Q2_K J>8, Q4_K J>16, Q5_K/Q6_K J>32) and selects it in mmq.cuh.
* b12734 targets: mmq.cuh:233-245 (host `ggml_cuda_mmq_get_config`, GCN branch at 235) and :271-274 (device). Apply: 2/4 rejected (both are these two functions: the function signatures lost their default `prec_src1 = GGML_PREC_Q8` argument and gained RDNA4_M branches).
* The J selection that the header relies on ("skips widths a table does not define") is still there: mmq.cu:140-143 `if (config.type == GGML_TYPE_COUNT) continue;` in `ggml_cuda_mmq_get_J_best` (old `ggml_cuda_mmq_get_J_max` was removed, mmq.cuh:372-381 old).
* The table file must be regenerated from the new mmq-config-gcn.cuh (CASE macro now takes a `stream_k` flag, mmq.cuh:209; upstream flipped most GCN rows from stream_k=false to true). The rows the patch removes are still present upstream with the same tile shape: Q4_K I=128 J=16..64 (mmq-config-gcn.cuh:133-145), so the register spill described in the header is expected to persist. UNVERIFIED (needs `-Rpass-analysis=kernel-resource-usage` on gfx803).
* New risk: stream-K is now on by default for GCN rows and `launch_mul_mat_q` has GCN-only code (mmq.cuh:1539-1541 `multi_block_cu = IS_GCN || IS_CDNA`, :1584-1585 `nwarps_fixup`). It was written for gfx906/CDNA; gfx803 correctness of the stream-K fixup is untested. Run MUL_MAT / MUL_MAT_ID sweeps with and without the patch.
* Verify: `test-backend-ops test -b ROCm0 -o MUL_MAT` and `-o MUL_MAT_ID` vs CPU; `test-backend-ops perf -o MUL_MAT -p "type_a=q4_K,type_b=f32,m=4096,n=512"` (was 2.41 TFLOPS at J=16); llama-bench pp512 on a Q4_K_M model (header: 156.7).
* Deps: none.

**103-gfx803-mmvq-two-rows** | PERF (decode +11 % Q4_K, +9-31 % other K-quants; Qwen3 8B tg 27.9 -> 31.2) | RE-PORT, M
* Target: mmvq.cu enum `mmvq_parameter_table_id` (:93-101), `get_device_table_id` (device :106-120, host :131-150), `calc_nwarps` (GCN branch :499-510 old numbering), `calc_rows_per_block` (:629-666). Apply: 5/6 rejected.
* Drift: `calc_rows_per_block` now takes `ggml_type` as first argument (:629) and has its own `mmvq_two_rows_ncols1(type)` rule (:619-627: Q1_0 Q2_K Q3_K IQ1_S IQ1_M) but applies it only to MMVQ_PARAMETERS_GENERIC and RDNA1 (:640), not GCN. The GCN `calc_nwarps` rows for 2-4 columns changed (Q3_K and Q6_K now 1 warp, :497-504). So upstream did not take over our change; our GCN4 table has to be re-expressed over the new signature.
* Verify: MUL_MAT 1301-style sweep + MUL_MAT_ID (header: 1301/1301, 931/931); `test-backend-ops perf` MUL_MAT 4096x14336 n=1 per type; llama-bench tg64 depth 0/4k/8k (31.2/28.6/26.5).
* Deps: none. Required by 122.

**104-gfx803-sdwa-dp4a** | PERF (removes 55 of 56 >128-VGPR mmvq kernels, all spills; up to 1.6x at 4-8 columns) | CARRY, S
* Targets: common.cuh `ggml_cuda_dp4a` (:772-, the HIP ladder; the patch's `#elif defined(GCN4) || defined(__gfx803__)` lands after the RDNA1/gfx900 asm branch), vecdotq.cuh, mmq-vec-dot.cuh. Apply: 0/23 rejected (checked the landing context by applying to a scratch copy).
* Upstream added 2 more `ggml_cuda_dp4a` call sites in vecdotq.cuh (66 -> 68; Q1_0 / Q2_0 helpers). They are not renamed to `_plain`, so on gfx803 they use the SDWA version, which the header says is slower inside mmq kernels. Only matters for those two new types.
* Verify: MUL_MAT / MUL_MAT_ID / FLASH_ATTN_EXT (header 1301 / 931 / 3982 cases), perf table in the header (q2_K 4 columns 731 -> 669 us).
* Deps: none (105 is measured together with it).

**105-gfx803-q5k-decode** | PERF (q5_K 4096x14336 1 column 234.9 -> 224.6 us) | CARRY, S
* vecdotq.cuh `vec_dot_q5_K_q8_1` and `_impl_vmmq`. Apply 0/5.
* Verify: MUL_MAT q5_K cases; perf n=1..8.

**111-mmvq-reuse-quantized-src1** | PERF (+0.7 .. +1.7 %; 8B 30.11 -> 30.33) | RE-PORT, M
* Target: `ggml_cuda_mul_mat_vec_q` (mmvq.cu ~:1540-1640) and context fields in common.cuh. Apply: 1/5 rejected. The rejected hunk is the quantize call: `quantize_row_q8_1_cuda(src1_d, nullptr, src1_q8_1.get(), src0->type, ...)` is now `quantize_row_q8_1_cuda(src1_d, src1_q8_1.get(), ne10, ...)` (mmvq.cu:1640). The context struct moved: `ggml_backend_cuda_context` fields stay in common.cuh (:1394-), but `ggml_cuda_graph` / `ggml_cuda_stream_context` moved to graph.cuh and the context now holds `std::unique_ptr<ggml_cuda_stream_context>` (common.cuh:1394-1396, 1418-1434).
* New upstream code in the same function: shared-expert block `fusion.shared_up` (mmvq.cu:1574-1590), so keep the kept-buffer invalidation rules compatible with it (the shared expert reads the same q8_1 input).
* Verify: llama-perplexity `-ub 1` perplexity identical to the last digit with/without (header: 8B 14.3290, 35B-A3B 8.5860); test-backend-ops full (header 16476).
* Deps: required by 116, 121, 122.

**113-mmv-fuse-add-through-reshape** | PERF (+0.9 %) | CARRY, S (verify the build)
* Adds `ggml_cuda_try_fuse_mm_reshape_add` and a call inside `ggml_cuda_try_fuse` (b12734 :4527; patch lands at ~5382, inside the MUL_MAT part). Apply 0/2. `ggml_cuda_mm_fusion_args_host` gained fields (shared_up, x_scale ...) but `x_bias` is unchanged. UNVERIFIED: that the surrounding "mul_mat + scale + optional bias" loop (:5123-) does not pre-empt the pattern.
* Verify: greedy 128-token output byte-identical; perplexity -ub 1 KLD 0 (header).
* Deps: required by 122.

**122-mmvq-shared-input-group** | PERF (+2.0 %, 110 launches fewer) | RE-PORT, M-L
* Target: ggml-cuda.cu `graph_optimize` (:5707-) and `ggml_cuda_try_fuse`, mmvq.cu/.cuh. Apply 3/5 rejected.
* Overlaps with upstream's own graph_optimize reordering for the shared-expert fusion (`ggml_cuda_match_shared_expert`, :2370; used at :4535 and in graph_optimize), which also moves nodes. Our reorder must not move the routed/shared MUL_MAT pair that upstream now matches (it only fires for MUL_MAT_ID followed 3 nodes later by the shared MUL_MAT, one token, `concurrent_events.empty()`).
* Needs 103, 111, 113.

**141-mmvq-skip-unselected-expert** | CORRECTNESS (HIP half of 140: id -1 would index before the weights) | RE-PORT, S
* mmvq.cu `mul_mat_vec_q` (:746 `channel_x = shared_expert ? 0 : ncols_dst == 1 && ids ? ids[channel_dst] : ...`) and `mul_mat_vec_q_moe` (:1026). Apply 1/2 (the second hunk's context moved because of the shared-expert lines).
* Upstream documents the -1 contract (ggml.h:1331 "an id of -1 skips the slot and zeroes the matching row of the result") but the CUDA/HIP MMVQ kernels do not implement it (no `< 0` test in mmvq.cu or mmid.cu). Upstream's MoE cache avoids -1 on the GPU side by pointing misses at all-zero "n_zero" slots (src/llama-moe-cache.cpp:453). Keep 141; it is still required by 140's design.
* Deps: 140 (sched dir). The shared-expert row (blockIdx.y == gridDim.y-1) must stay exempt from the -1 test.

### Group C: cuBLAS prompt path

**106-gfx803-cublas-prompt** | PERF (+36 %: Qwen3 8B pp512 163.5 -> 222.8; KLD vs CPU 0.0103 -> 0.0086) | RE-PORT, M
* Target: ggml-cuda.cu. The old single function is now a template `ggml_cuda_mul_mat_cublas_impl<compute_type>` (:1912-2123) plus dispatcher `ggml_cuda_mul_mat_cublas` (:2125-). Apply 3/7 rejected (dispatcher compute type choice, `ggml_cuda_mul_mat` hook, GCN4_CUBLAS_* defines). convert.cu/.cuh also drifted (+0.7 KB / +1.6 KB; check `ggml_get_to_fp32_ld_cuda` addition against the new dequantizer table).
* The patch's hook goes into `ggml_cuda_mul_mat` (:2535-2594) before the `ggml_cuda_should_use_mmq` call at :2589; keep it after `ggml_cuda_should_use_mmq_few` (always false on HIP, mmq-few.cu:938-941) and the mmvq test.
* IMPORTANT check made: upstream's new fused gate/up MMQ path cannot bypass this hook on gfx803: `ggml_cuda_mul_mat_q_fusion_matches` ends with `return turing_mma_available(...)` (ggml-cuda.cu:2493, "NVIDIA only"). So no extra guard is needed; adding one is harmless.
* Upstream now has its own 512 MiB chunking for F16/BF16 weights converted to F32 (:2160-2175, `max_src0_convert_size`); our 512 MiB cap on the dequantized copy is a separate rule and stays.
* Verify: llama-bench pp512 / depth 8192 / pp12288 (header: 222.8 / 158.8 / 172.7), KLD vs CPU llama-perplexity 8 x 512 (0.00094 Qwen2.5-Coder), MUL_MAT 1301 cases with the cuBLAS route forced for n>8.
* Deps: none. Required by 127, 137.

**127-gcn4-cublas-dst-pad** | PERF (+2.2 %; pp2048 602 -> 616) | RE-PORT, S (applies, would not compile alone)
* Applies 0/1 but its hunk uses `gcn4_to_fp32_ld`, which exists only after 106. After 106 is ported the hunk is fine. b12734's `ldc = nb1/sizeof(float)` and the "F32 chunks can have padding between rows" assertion (:1920-1922) already accept padded dst strides in the impl.
* Deps: 106.

**132-gcn4-cublas-fp16-f32-compute** | CORRECTNESS (fp16 accumulation, NMSE 2-9e-5 -> 4e-8 on vision-encoder shapes) | RE-PORT, S
* Target: `ggml_cuda_mul_mat_cublas_impl`, the `prefer_f32_output` block (:2013-2018). Apply 1/1 rejected (line drift only). Upstream still chooses fp16 compute for F16 weights on every AMD cc except CDNA/RDNA4 (:2015-2017), so the bug is still present upstream.
* Verify: `test-backend-ops test -b ROCm0 -o MUL_MAT -p type_a=f16` NMSE geometric mean (header 0.008x -> 4.3e-8 range).

**137-gcn4-prompt-gemm-pad-tokens** | PERF (752 tokens 256 -> 267 tok/s, 1000 tokens 245 -> 262) | RE-PORT, S
* Same function as 106/127; 2/2 hunks reject because 106 is missing. Deps: 106, 127.

### Group F: flash attention

All gfx803 flash-attention kernels (102, 129, 130, 131, 144) have a function signature that does not match b12734's `fattn_kernel_t` (fattn-common.cuh:21-43): b12734 inserts `const int * __restrict__ KV_rows` after `KV_max` and widens `nb32` to `int64_t`. Passing our kernels to `launch_fattn<>` is a template error, not a silent wrong result. Our kernels also read the mask without a per-head offset. Upstream's mask can now have a head dimension (`maskh = mask + nb33*(sequence % ne33) + nb32*(head0 % ne32)`, fattn-tile.cuh:862 and fattn-vec.cuh:115). Only models with per-head masks produce one (DSv4 sparse attention, src/llama-graph.cpp:4471), none of ours, but the gcn4 `applies()` functions should require `mask->ne[2] == 1` and `dst->src[5] == nullptr` (kv_rows). On non-NVIDIA, kv_rows makes `ggml_cuda_get_best_fattn_kernel` return NONE (fattn.cu:690-693), so `fused_kv_rows` resolves off for gfx803.
Dispatch in b12734: `ggml_cuda_get_best_fattn_kernel` fattn.cu:579-787, `ggml_cuda_flash_attn_ext_get_alloc_size` :789, `ggml_cuda_flash_attn_ext` :825. The hooks in 102/129/144/145 are three-line edits at the `case BEST_FATTN_KERNEL_TILE/VEC` labels; the rejected hunks of those patches are only include-block and line drift.

**101-gfx803-fattn-tile** | PERF (pp512 at 4k depth 55 -> 143 tok/s Qwen3 8B) | RE-PORT, M
* The patch moves the whole tile kernel (~770 lines) out of fattn-tile.cuh into fattn-tile-kernel.cuh and includes it twice with FATTN_TILE_FAST_FP16 toggled. Apply 1/10 rejected: the 773-line move hunk (:373-1150). The kernel body drifted only a little: new `KV_rows_ptr` parameter (fattn-tile.cuh:799-825), `nb32` int64, mask head offset (:862), loop bound `k_VKQ_0 <= k_VKQ_max - nbatch_fa` (:960), `mask->ne[2] == 1` in `use_gqa_opt` (:1255). So the port is mostly mechanical: regenerate the move from the new file with a script, do not hand-merge the hunk.
* Verify: FLASH_ATTN_EXT f16/q8_0/q4_0 (header 1586/363/348), llama-bench pp512 depth 0/4096/8192 (163/143/127 for Qwen3 8B).

**128-gfx803-fattn-tile-ncols2-1** | PERF (vision 1080p image 50.4 s -> faster; pp at 8k depth GQA 7) | RE-PORT, S-M
* Changes code that 101 adds. Apply 2/8 + missing file. Deps: 101.

**102-gfx803-fattn-decode** | PERF (+9 % at 8k depth, 20.9 -> 24.4 tok/s) | RE-PORT, M
* New file fattn-gcn4-decode.cuh: kernel signature must be updated as described above (add KV_rows, int64 nb32). `launch_fattn` template parameters changed (extra `async_kv_preload` default, fattn-common.cuh:1035-1051): check the call. Apply 1/3 rejected (include block only).
* Verify: FLASH_ATTN_EXT q8_0 plus the 120 added GQA decode cases (header), `llama-bench -fa 1 -ctk q8_0 -ctv q8_0 -p 0 -n 64 -d 0,4096,8192` (28.1/26.0/24.4).

**129-gfx803-fattn-prompt** (head sizes 40/64/72/80) | PERF (vision encoder attention 1.2 TFLOPS -> ~3.5) | RE-PORT, M. Apply 2/3 (+ new file). Same signature fix. Deps: 102, 128.
**130-gfx803-fattn-prompt-d128** (96, 128) | PERF (Qwen2.5-Coder 13k prompt: 42.6 s of 97.3 s in tile<128,..,1>) | RE-PORT, M. Apply 1/6 + missing file; it also edits `launch_fattn` (fattn-common.cuh:1035 new default parameter list `const int warp_size = WARP_SIZE, const bool async_kv_preload = false`: add ours after it). Deps: 129.
**131-gfx803-fattn-prompt-d256** (256) | PERF | RE-PORT, S. Missing file only. Deps: 130.
**136-gcn4-fattn-prompt-head-order** | PERF (512 keys / 2048 queries 3056 -> 2473 us) | RE-PORT, S. Missing file only. Deps: 130, 131.
**144-gfx803-fattn-decode-d512** | PERF (Gemma 4 head 512 decode; 5 layers x 82 ms at 32k) | RE-PORT, S. In b12734 head size 512 reaches the tile branch only when `gqa_opt_applies` (fattn.cu:652-657) else the kernel is NONE; keep the hook at `case BEST_FATTN_KERNEL_TILE` (:~830). Deps: 102, 129.
**145-gfx803-fattn-prompt-d512-gemm** | PERF (Gemma 4 19.5k prompt 74 -> ~220 tok/s) | RE-PORT, M. Needs `ggml_cuda_flash_attn_ext_get_alloc_size` (fattn.cu:789-823) extended with a case for the scratch layout: the function now derives the extra size from `ggml_cuda_get_best_fattn_kernel` and `ggml_cuda_flash_attn_ext_get_f16_extra_data` (fattn-common.cuh:54-86, extra starts at `PAD(nbytes(dst),128)` which matches the patch's `dst->data + GGML_PAD(ggml_nbytes(dst), 128)`). Apply 2/4. Deps: 144; needs the base image's SGEMM shim.

**138-fattn-combine-masked-row** | CORRECTNESS (0/0 NaN for fully masked rows when the K range is split) | CARRY, S
* `flash_attn_combine_results` still has `dst[tid] = VKQ_numerator / VKQ_denominator;` (fattn-common.cuh:1028). Bug not fixed upstream. Apply 0/1.
* Verify: FLASH_ATTN_EXT full sweep incl. the d96/128/256 prompt cases (header 6555/6555).

### Group G: Gated DeltaNet / SSM (Qwen3.5/3.6, Qwen3-Next)

**134-gdn-decode-cols-per-wave** | PERF (34.6 -> 23.4 us per call) | UPSTREAMED
* b12734 gated_delta_net.cu:5 `constexpr int gdn_cols_per_warp = 4;`, kernel template `cols_per_warp = gdn_cols_per_warp` (:27), `lanes_per_col = warp_size / cols_per_warp` (:63-66; warp_size = min(physical 64, S_v)), launcher shrinks the CTA so the device stays filled (:289-298). Same idea as our patch; reduction is over `lanes_per_col` = 16 lanes (reduction order differs from ours). Drop 134. Measure decode `gated_delta_net_cuda` per-call time once (header target 23.4 us) to confirm parity; UNVERIFIED on hardware.

**114-gdn-state-from-cache-row** | PERF (+2.4 %) | RE-PORT, M
* Needs: the kernel (`state_ids_t` variant) in gated_delta_net.cu, `deferred_state_rows` in the backend context (common.cuh), `ggml_cuda_try_defer_state_rows` in the eval loop (ggml-cuda.cu:5527 loop), `graph_optimize` keep-alive. Apply 13/15 rejected. The kernel signature gained `const gdn_replay_args rep` and template `replay` (gated_delta_net.cu:27-54, 286-330); the op launcher now tries `ggml_cuda_gdn_mma_launch` first (:502-511; returns false on gfx803, gated-delta-net-mma.cu:437-463 gates on RDNA3.5/CDNA/NVIDIA only, so gfx803 stays on the scalar kernel).
* Graph drift (src/models/delta-net-base.cpp): when `cparams.rs_replay` is on (speculative decoding with n_rs_seq > 0: llama-context.cpp:194, delta-net-base.cpp:157-258) the graph differs: `build_conv_state_replay` uses GET_ROWS with `win_cols`, a dim-1 CONCAT and CONT(TRANSPOSE) (:63-152), `build_recurrent_attn_replay` passes pk/pv/pgb/n_rep to the op. The matchers of 114/115/120/121 will not match that graph; they only work with `rs_replay` off. With MTP + Qwen3.5/3.6 on (needed for the 27B MTP speedup) this must be checked. UNVERIFIED which of our servers enable n_rs_seq.
* Verify: greedy 128 tokens identical, perplexity -ub 1 identical, GATED_DELTA_NET test cases (header 47; b12734 has more incl. replay cases).
* Deps: required by 117 (shares the template args) and 120.

**115-ssm-conv-decode-step** | PERF (+2.7 %) | RE-PORT, M
* ssm-conv.cu changed +154 B only; the work is in ggml-cuda.cu (`conv_step_plans`, matcher) and common.cuh. Apply 6/8 rejected. Same `rs_replay` caveat as 114: the non-replay graph still builds `ggml_concat(conv_states, transpose(qkv), 0)` (delta-net-base.cpp:69-77) so the matcher is still meaningful there. Deps: 114.

**117-gdn-prefill-column-kernel** | PERF (+26 % pp2048 on Qwen3.6 35B-A3B: 341-361 -> 455 tok/s) | RE-PORT, M
* Prompt batches on gfx803 still take upstream's scalar kernel (MMA path declines, see 114), now 4 columns per warp (new), which is not the same as our two-lanes-per-column layout; our kernel is still the better one on paper but must be re-measured against upstream's new 4-column kernel on prompt batches (the old baseline in the header is the 1-column kernel). Port must add the `rep` argument or keep our kernel for `!src_pend` only (replay needs the upstream kernel). Apply 2/2 rejected. Deps: 114 (`state_ids_t`).
* Verify: GATED_DELTA_NET cases at S_v=128 (header 47/47), KLD vs CPU (header 0.0107 vs 0.0104 reference), pp2048 tok/s.

**120-gdn-decode-gates** | PERF (+0.9 % with 121) | RE-PORT, L
* Introduces `ggml_cuda_try_deferred_fusion` (the shared infrastructure for 121, 123, 124, 125) and a `gates_t` kernel variant. Apply 10/14 rejected. Deps: 114, 117.

**121-gdn-gated-norm-q8_1** | PERF (+0.9 % with 120) | RE-PORT, L
* Reimplements `rms_norm_f32` expressions and thread order inside a fused kernel and promises bit identity. `rms_norm_f32` was rewritten upstream (norm.cu:127, now templated on `VPT` / `VEC`, :447), so bit identity against the unfused path has to be re-established. Apply 6/6 rejected. Deps: 111, 116, 120.

**123-gdn-qk-norm-pair** | PERF (+0.7 % with 124, 125) | RE-PORT, L-M. 5/5 rejected. Same `rms_norm_f32` drift. Upstream already fuses RMS_NORM+SCALE (ggml-cuda.cu:5331) as the old tree did. Deps: 120 (deferred fusion).
**124-kv-hadamard-fold** | PERF (50 dispatches/token) | RE-PORT, L. 5/13 rejected (ggml-cuda.cu, rope.cu, unary.cu). fwht.cu gained wide-block kernels (fwht.cu:65-145) and `ggml_cuda_shfl_xor` calls but no fusion with rope/set_rows, so the fold is not upstreamed. rope.cu has `rope_multi` (:233) and a fused rope+set_rows (rope.cuh:9). Deps: 120. Needs a q8_0 KV cache (Hadamard).
**125-attn-gate-strided** | PERF | RE-PORT, M. 6/6 rejected. The graph still does `ggml_cont_2d(gate)` -> sigmoid -> mul (src/models/qwen35moe.cpp:311, 332-335). Deps: 124.

### Group E: MoE (expert GEMM, tail, hot experts)

**116-moe-tail-norm-q8_1** | PERF (+1.5 %) | RE-PORT, M
* Extends `ggml_cuda_match_moe_weighted_reduction` (now :4078-; struct `ggml_cuda_moe_weighted_reduction_match` has `dst`/`node_count`; `ggml_cuda_check_fusion_memory_ranges` :4002 is new and must be called for the longer group; `ggml_cuda_try_fuse` :4553-). Apply 3/7 rejected. norm.cu `rms_norm_f32` drift as above. Deps: 111.

**119-moe-weighted-reduction-x4** | PERF (+2.6 % prompt; 4.04 -> 1.17 ms per call) | CARRY, S
* moe-weighted-reduction.cu is byte-identical to b11232 (not in the changed list). Apply 0/2. Verify: perplexity per-chunk values identical (header).

**118-moe-expert-f32-gemm** | PERF (MoE prompt GEMMs 62 % of kernel time in a 2048-token batch of Qwen3.6 35B-A3B) | RE-PORT, M (applies, does not compile)
* Apply 0/3 but `ggml_cuda_mmid_f32` calls `ggml_cuda_launch_mm_ids_helper(ids, ids_src1, ids_dst, expert_bounds, ne02, ne12, n_expert_used, ne11, si1, sis1, false, stream)` (old signature). b12734 mmid.cuh:13-16: the helper now takes `ggml_cuda_mm_id_tile_spec * tile_spec` (struct {expert, col_low, col_high, padding}, mmid.cuh:3-9) and a `tile_width` argument, i.e. it emits the per-(expert, token-run) tile list on the device itself. That replaces our `mmid_f32_tile_list` kernel and the `expert_bounds` array; the GEMM must read `tile_spec[t]` (expert, col_low..col_high). See mmq.cu:330-340 for the new calling pattern (`ntj = (ne_get_rows + J_best - 1)/J_best + ne02` tiles).
* Also: `ids_dst` is padded by `J_best-1` entries in upstream's MMQ path (mmq.cu:323) for unconditional reads; ours does not need that. The extra "dedup_bcast" mode (:330) quantizes gate/up inputs once per token for MMQ; our GEMM reads fp32 activations and ignores it.
* The hook must stay at the top of the `ids` branch of `ggml_cuda_mul_mat_q` (mmq.cu:~312-314, before `GGML_ASSERT(ne13 == 1)`), and the `fusion` argument is always null on gfx803 (see 106), but add `if (fusion) return false` anyway.
* Verify: MUL_MAT_ID sweep (header 931/931 on the old suite; new suite is larger), llama-perplexity KLD vs CPU on Qwen3.6 35B-A3B, pp2048 -ncmoe 99 (header ~450-463 tok/s; kernel 16.3 ms -> faster per call).
* Deps: none in the set. Required by 148.

**148-moe-expert-f32-gemm-q5_0-q8_0** | PERF (Gemma 4 pp2k 300 -> 383, pp8k 287 -> 365 tok/s) | RE-PORT, S after 118
* Only touches mmid-f32.cuh (created by 118). Applies once 118 is applied, and then shares 118's helper breakage. Deps: 118.

**142-moe-hot-fuse-add-lookup** | PERF (+1.6 %, 1007 -> 928 dispatches) | RE-PORT, M-L
* Extends 116's fused tail with a second experts input and adds an id remap (`remap_table`) to the fused top-k kernel. topk-moe.cu changed (+3.3 KB): warp size is now the physical 64 (`constexpr int warp_size = ggml_cuda_get_physical_warp_size()`, topk-moe.cu:23, :70, :165), new group-masking path (`n_groups`, `n_group_used`, :84-140), `experts_per_thread = calc_experts_per_thread(n_experts, warp_size)` (:143-160). `ggml_cuda_try_fuse` computes the fusion at :4553-. Apply 12/21 rejected. Deps: 116, 140 (sched dir), 141.

### Group X: warp reductions, small kernels, concat

**133-gcn4-dpp-butterfly** | PERF (+2.5 %: tg256 26.43-26.82 -> 27.09-28.08; ds_bpermute 50,474 -> 5,798) | RE-PORT, M
* Every warp reduction in common.cuh now goes through `ggml_cuda_shfl_xor` / `ggml_cuda_shfl_up` / `ggml_cuda_ballot` (common.cuh:436-471) instead of `__shfl_xor_sync(0xffffffff...)` (11 uses in common.cuh, 7 in topk-moe.cu, 3 in quantize.cu, argmax.cu 4, fattn-common.cuh 2, fwht.cu 2). All 14 hunks reject. The DPP step can be implemented once inside the new butterfly helpers; sites that need the "widest to narrowest" invariant (the patch's `ggml_cuda_butterfly_xor`) still have to be named per site.
* Verify: perplexity -ub 1 logits byte-identical (header), test-backend-ops full (16,460), count `ds_bpermute_b32` in libggml-hip.so.

**135-gcn4-mmvf-f32-unroll** | PERF (router 20.5 -> 17.6 us; -163 us/token) | CARRY, S. The pragma lands on the fp32 `col2` loop (mmvf.cu:161). Apply 0/1.

**107-concat-transposed-src1** | PERF (27 ms -> 1.14 ms per concat; pp2048 -ncmoe 99 224 -> 233 / 244 -> 270 tok/s) | CARRY, S
* concat.cu identical to b11232 except two removed `break;`. The graph still builds the transposed concat on the non-replay path (delta-net-base.cpp:69-77); on the `rs_replay` path upstream deliberately avoids it ("a transposed concat is much slower than a concat and a transpose", :99-101). Apply 0/2. Verify: CONCAT 193 cases + added transposed cases.

## 2. Dependency chains (port order decides)

```
100                      (stand-alone)
104 -> 105               (same file vecdotq.cuh; stand-alone otherwise)
103 -> 122 <- 111, 113   (122 needs 103, 111, 113)
111 -> 116 -> 121        (121 needs 111, 116, 120)
116 -> 142 <- 140,141    (140 in llama-cpp-sched)
113                      (stand-alone, feeds 122)
106 -> 127 -> 137        (padded dequant, padded dst, token padding)
132                      (stand-alone, same function as 106)
101 -> 128
102 -> 129 -> 130 -> 131 -> 136      (128 before 129)
102 + 129 -> 144 -> 145
138                      (stand-alone, tested with 130)
114 -> 115               (115 after 114: same context fields)
114 -> 117 -> 120 -> {121, 123, 124 -> 125}   (120 creates ggml_cuda_try_deferred_fusion)
118 -> 148
119, 107, 135, 133       (stand-alone; 134 dropped)
141                      (stand-alone, needs 140 to be useful)
```

## 3. Proposed port order (and drops)

0. Pre-flight, before any patch: build unpatched b12734 for gfx803 with the Ollama builder flags and run `test-backend-ops test -b ROCm0` against CPU. This isolates upstream-induced gfx803 wrong results or build breaks (stream-K GCN MMQ, 64-bit warp masks, new quantize/norm kernels) from our patches. Check the builder's HIP headers define HIP_ENABLE_WARP_SYNC_BUILTINS (see risk 1).
1. Correctness and zero-effort carries: 138, 132, 141(with 140), 104, 105, 107, 119, 135. (8 patches; 6 apply as they are.)
2. Largest measured wins, in this order: 100 (10x pp), 106 -> 127 -> 137 (+36 % pp dense), 101 -> 128 (2.6x pp at depth), 118 -> 148 (MoE and Gemma 4 prompts, +28 % on Gemma), 117 (+26 % pp on GDN MoE; re-measure vs the new upstream kernel first).
3. Attention kernels: signature fix once, then 102, 129 -> 130 -> 131 -> 136, 144, 145. These are bulky but share one mechanical change (KV_rows, int64 nb32, mask guard).
4. Decode wins: 103 (+11 %), 133 (+2.5 %), 111 + 113 + 114 + 115 + 116 (+7.5 % together on 35B-A3B decode: 25.60 -> 27.51), then 122 (+2 %), 142 (+1.6 %).
5. Low value per effort, port last or skip after measuring the new baseline: 120, 121 (+0.9 % together), 123, 124, 125 (+0.7 % together). They need the deferred-fusion infrastructure from 120 and the rewritten `rms_norm_f32`; decide after step 4 and after checking `rs_replay` graphs (see 114).
Drop: 134 (UPSTREAMED, gated_delta_net.cu:5, :27, :63-66). No patch is OBSOLETE.

Patch-count note for the roadmap: 31 RE-PORT patches but they cluster into five mechanical changes: (a) fattn kernel signature, (b) ggml_backend_cuda_context fields moved to graph.cuh/common.cuh, (c) cuBLAS impl template, (d) mmid helper/tile_spec, (e) shfl wrappers. Doing those five once makes most of the rejected hunks trivial.

## 4. Where b12734 changed most in ggml-cuda / HIP (file sizes b11232 -> b12734, bytes from the GitHub tree and the clone)

Highest gfx803 risk first (new wrong-result or build risk):
1. ggml-cuda.cu 241,324 -> 303,506 (+26 %): graph capture in chunks (graph.cuh new, 8.3 KB; chunk logic :3476, :5481), `ggml_cuda_try_fuse` rewritten around `ggml_cuda_check_fusion_memory_ranges` (:4002), shared-expert fusion (:4535-4555), mul+scale+bias fusions (:5123-), cuBLAS template and chunking (:1912-2175), FWHT/hint handling. GGML_CUDA_DISABLE_GRAPHS=1 stays in our image, so chunked capture is out of play; verify the env var is still read (graph.cuh:`is_enabled`, "GGML_CUDA_DISABLE_GRAPHS").
2. vendors/hip.h 12,960 -> 13,834 and common.cuh (-3.5 KB net, content rewritten): `#define HIP_ENABLE_WARP_SYNC_BUILTINS 1` (hip.h:3) replaces the `__shfl_xor_sync -> __shfl_xor` macros; masks are 64-bit (`typedef uint64_t ggml_cuda_thread_mask_t`, hip.h:15; `GGML_CUDA_FULL_THREAD_MASK`, common.cuh:130); all reductions use `ggml_cuda_shfl_*` wrappers with width default `ggml_cuda_get_physical_warp_size()` (64 on gfx8, common.cuh:415-421). ggml-hip/CMakeLists.txt:54 now requires HIP >= 6.3 (ours 6.4.4 builder). C2/W2 class: new code is wave64-aware, but any of our kernels that still assume `__shfl_xor_sync(0xffffffff, ...)` semantics, 32-bit masks or `WARP_SIZE`=32 must be checked when re-ported (133 especially). `WARP_SIZE` is still `#define WARP_SIZE 32` (common.cuh:46) and many reductions default to width 32, which on wave64 means half-waves.
3. gated_delta_net.cu 14,031 -> 22,645 (+61 %): new template parameters, replay args, 4 columns per warp, MMA dispatch. gated-delta-net-mma.cu new (21,001): compiled for gfx803 but guarded by `AMPERE_MMA_AVAILABLE`/`AMD_MFMA_AVAILABLE` and ends in `NO_DEVICE_CODE` (:64, :144-407), and `select_gdn_mma_path` returns `ar` for every GCN (:437-463). Build risk is low; UNVERIFIED that bf16 helper types compile for gfx803.
4. mmq.cuh 74,180 -> 84,655, mmq.cu 18,307 -> 23,518, mmq-load-tiles.cuh +4 KB, mmq-config-gcn.cuh +4.4 KB: stream-K defaults, `fusion` plumbing (dp4a write-back ignores it: mmq.cuh:464-509), `dedup_bcast`, `tile_spec`, `J_best` search. mmq-few.cu (41,022) new, NVIDIA-only (`#if !defined(GGML_USE_HIP)`; HIP stubs abort/return false, mmq-few.cu:930-941).
5. mmid.cu 9,101 -> 15,803 (+74 %), mmid.cuh: `tile_spec`, new launch variants (mmid.cu:300).
6. fattn-common.cuh +3.1 KB, fattn.cu +2.9 KB, fattn-vec.cuh +1.5 KB, fattn-tile.cuh +0.2 KB, fattn-mma-f16.cuh +10 KB (unused on gfx803): new kernel signature (KV_rows), per-head mask, `__builtin_amdgcn_sched_group_barrier(0x20,1,0)` in the q4_0 V dequant (fattn-common.cuh:464; generic AMDGPU builtin, not arch-gated, expected to compile for gfx803 but UNVERIFIED), F8_E4M3 K/V types, sparse attention gating via `ggml_cuda_ballot`.
7. norm.cu +8.9 KB, quantize.cu +9.1 KB, rope.cu +7.6 KB, unary.cu +3.5 KB, topk-moe.cu +3.4 KB, top-k.cu +4.6 KB (new top-k-mask.cu): `rms_norm_f32` templated on VPT/VEC; quantize kernels for new MMQ layouts and `quantize_row_q8_1_cuda` signature change; topk-moe uses the 64-lane physical warp. Our fused kernels (116, 121, 123, 142) copy upstream expression order and must be re-based on these.
8. mmvq.cu +5.7 KB, mmvf.cu +6.1 KB, vecdotq.cuh +3.2 KB: shared-expert MMVQ fusion, table changes, Q1_0/Q2_0 types, `ggml_hip_perm` wrapper (hip.h:319-334; falls back to `__builtin_amdgcn_perm` exactly as b11232 did when `__builtin_amdgcn_is_invocable` is missing, so no new C5 hazard).
9. Not relevant to HIP/gfx803: batch-copy.cu (new, `!defined(GGML_USE_HIP)` guard), sleep.cu, allreduce.cu (NCCL/NVLink), lightning-indexer.cu, dsv4-hc.cu, fp8.cu (CDNA3 only), argsort/top-k changes (unverified for gfx803 performance).
Outside ggml-cuda but affecting the same results: src/llama-graph.cpp (build_moe_ffn, per-expert scales `down_exps_s`, rs_replay), src/models/delta-net-base.cpp (replay graphs), ggml-backend.cpp scheduler (see ollama-wrapper.md).

## 5. New in b12734 that overlaps our MoE work

1. **MoE expert cache in llama.cpp itself**: src/llama-moe-cache.{h,cpp} (984 + 70 lines), options `--moe-cache-mib` and `--moe-cache-cpu-share` (common/arg.cpp:2752, :2762; default 0 = off), `cparams.moe_cache_size` (llama-context.cpp:378-379, :590, :618). Design: an LRU/CRF slot cache of experts for host-resident layers in a device buffer; a per-layer slot map in host memory whose scheduler copy callback uploads missing experts (`llama_moe_cache::copy`, hooked at llama-context.cpp:3141); `build_lookup`/`build_experts` produce the GPU MUL_MAT_ID with `slots` and, with `cpu_share > 0`, a CPU MUL_MAT_ID with `cpu_ids` (misses, -1 elsewhere) and an add of the two ("each reads the others as zero", llama-moe-cache.cpp:954-958). The GPU side sends CPU-computed misses to `n_zero` all-zero slots (:453), so no -1 test is needed in the CUDA kernels. It needs a host `ggml_backend_tensor_get_async` + synchronize of the ids per layer per ubatch (:803-805), which on gfx803 is a pipeline stall per layer. This is the dynamic counterpart of patch 140 (static hot list) and the same hot/cold split as 140/142. It may replace the CPU/GPU split part of 140 and the prefetch patches (126/143, sched dir); it will not replace 141/142's kernel parts. Status on gfx803: unmeasured on HIP; our Vulkan experiment with the same fork code lost to the plain fit (Gemma 4 chats 14.6 vs 21.4 tok/s; measured here, not published). Worth one A/B before deciding what to carry from the sched dir: llama-server --moe-cache-mib N --moe-cache-cpu-share 0.5 vs 140 with a hot list, Gemma 4 and Qwen3.6 35B.
2. **Shared-expert fusion in MMVQ** (ggml-cuda.cu:2370-2420 `ggml_cuda_match_shared_expert`, applied at :4535-4555; mmvq.cu:733-746, :984-1026, :1574-1590): at one token the shared expert's gate/up runs in the same launch as the routed experts' gate/up (extra block row `gridDim.y-1`). Saves launches on Qwen3.5/3.6 MoE (dispatch-bound on gfx803, ~4.3 us each) when the routed experts are on the device. It does not match when the graph is split (140's hot/cold nodes) or when `concurrent_events` is non-empty. Check it does not collide with 122's reordering and with 141's -1 test (the shared row must not be skipped).
3. **Fused gate/up MMQ for MoE and dense** (mmq.cuh:438-460 fusion types Q4_K Q5_K Q6_K Q8_0 IQ4_XS NVFP4; ggml-cuda.cu:2455-2495, :2496-2533): NVIDIA Turing+ only (`return turing_mma_available(cc)`, :2493). Does not engage on gfx803, so it neither replaces 118 nor competes with 106. An f32 gate+up+GLU fused variant of our 118 GEMM would be the gfx803 analogue (idea only).
4. **Device-side tile list for MUL_MAT_ID** (mmid.cuh `ggml_cuda_mm_id_tile_spec`, mmid.cu): replaces our `mmid_f32_tile_list` (see 118).
5. **Unchanged semantics we rely on**: `ggml_mul_mat_id` "-1 skips the slot" is now documented (ggml.h:1331) but only the CPU backend implements it; 141 stays.
6. **top-k MoE** (topk-moe.cu) gained group-limited routing (DeepSeek-style) and physical-warp width; the fused router path is still used for Qwen/Gemma; our 142 hooks into it.
7. **No upstream equivalent** found for: MoE tail fusion (116), weighted-reduction x4 (119), hot-expert add fusion (142), expert GEMM on fp32 for GCN (118).

## 6. Open questions / UNVERIFIED

* Whether ROCm 6.4.4's HIP headers honour `HIP_ENABLE_WARP_SYNC_BUILTINS` (upstream's minimum is HIP 6.3, ggml-hip/CMakeLists.txt:54, so expected yes). Cheapest check: compile a 10-line probe with `__shfl_xor_sync(0xffffffffffffffffULL, x, 1, 32)` for gfx803 inside the builder image.
* Whether Q4_K J=64/I=128 MMQ tiles still spill on gfx803 now that stream-K is on (patch 100 premise).
* Whether the new GCN stream-K fixup (mmq.cuh:1539-1600, written with CDNA/gfx906 in mind) is correct on gfx803. Only a full MUL_MAT sweep answers it.
* Which of our servers run with `n_rs_seq > 0` (MTP with Qwen3.5/3.6/3-Next): the GDN/ssm-conv fusions (114, 115, 120, 121) only match the non-replay graph.
* Upstream 4-column GDN kernel vs our 117 on prompt batches: no measurement; port 117 only if it still wins.
* Gemma 4 flash attention at head size 512: `gqa_opt_applies` requires `n_kv % 256 == 0` and `mask->ne[2] == 1` (fattn.cu:608, :652-657); otherwise the kernel selector returns NONE and FA falls back to CPU for that node.
* `GGML_CUDA_DISABLE_GRAPHS=1` is still honoured (graph.cuh `is_enabled`); with graphs on, chunked capture could split a deferred-fusion group (not tested; moot while the env stays set).
* Time not spent: no measurement of any kind, no compile.
