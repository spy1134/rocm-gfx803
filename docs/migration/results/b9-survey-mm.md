# Group M survey: MMQ / dp4a / MMVQ / cuBLAS / MoE fusions, b12734 -> b12973 (Ollama v0.40.21)

Base: 0305ad66d (= b12973 + Ollama's 001 compat patch). Branch b9-mm, one commit per patch.
Old patches: the b12734 versions.
Line numbers are b12973 with every group-M patch applied (file:line in ggml/src/ggml-cuda/) unless marked.
Nothing ran on a GPU. "Compiled" = built for gfx803 with the r5 toolchain in b9-dev:r5; everything about runtime
behaviour is reasoned from source.

## 0. Apply checks

Each old patch alone on pristine 0305ad66d (`git apply --reject`, rejected / total hunks):
100 0/4, 103 3/6, 104 0/23, 105 0/5, 106 4/7, 107 0/2, 111 2/5, 113 2/2 (target moved to fusion.cu),
114 5/12, 115 7/9, 116 6/7, 117 1/2, 118 0/3, 119 0/2, 122 3/5, 127 0/1, 132 0/1, 135 0/1,
137 2/2 (needs 106/127), 141 0/2, 148 needs 118's new file.
Ported set: the 20 patch files apply with `git apply` in numeric order on 0305ad66d; the result is
byte-identical to b9-mm HEAD (diff md5 cd23e77e... both ways).

Verdicts: CARRY 12 (100 104 105 107 118 119 127 132 135 137 141 148), RE-PORT 8 (103 106 111 113 115 116
117 122), UPSTREAMED 1 (114), OBSOLETE 0.

## 1. New upstream inputs and how every gfx803 path treats them

* Quantization scales (a38695013, 800ae7e23). MUL_MAT: src[2] weight scale, src[3] input scale; MUL_MAT_ID:
  src[3] weight scale, src[4] input scale (ggml_get_src_scale, ggml-impl.h). ggml_cuda_mul_mat / _mul_mat_id return
  "scale applied"; the dispatcher (ggml-cuda.cu:2868, 2874) then runs ggml_cuda_op_mul_mat_scale when not.
  Only NVFP4 folds the scale in a kernel. The weight scale per expert is applied by mul_mat_scale_id
  (ggml-cuda.cu:2621), which skips ids < 0.
  - The input scale is applied by NO backend in b12973: the CPU (ggml-cpu.c:1309/1646 apply only src[2]/src[3]
    of a) and the CUDA dispatcher ignore it; per ggml.h it only tells a quantizing backend how to scale b, the
    product is invariant. So our paths need not decline it, and none does (except the fusions, see below).
  - 106/127/137/132 (cuBLAS path): GCN4 branch returns false -> weight scale applied afterwards. Scaled types
    (F8_E4M3, NVFP4) have no padded dequantizer -> never take the branch.
  - 118/148 (MMID grouped GEMM): runs inside ggml_cuda_mul_mat_q with fusion == nullptr (scale_fold is NVFP4
    only, which 118 declines) -> ggml_cuda_mul_mat_id returns false -> scale applied by the dispatcher.
    Gemma 4 down experts (Q8_0/Q5_0, scales in src[3]) reach 148 this way.
  - 141 (-1 ids): rows of -1 are zero; mul_mat_scale_id leaves them alone.
  - 103/104/105/111 (mmvq): unchanged kernels; the NVFP4 fold is upstream's.
  - Fusions 113, 122: decline any MUL_MAT with a scale (a bias added inside the kernel would be scaled too).
    116 starts at upstream's weighted-reduction match; 115/117/119 do not touch matmuls.
* BF16 src1 (09c141064): MMVQ/MMQ/MMVF accept it. 111's q8_1 cache now keys on src1 type and passes the type to
  quantize_row_q8_1_cuda (mmvq.cu:1703/1917); 122 members and 118 require f32 src1 (decline BF16); 106's padded
  copy converts BF16 to f32 first (existing convert path); 135's f32 loop only sees f32 (mmvf static_assert).
* Internal ops (8c447d583, c1d374661): GGML_OP_CUSTOM with a string id; only ggml_internal_saxpy exists, no model
  graph uses one. None of our matchers matches CUSTOM; 115/122 byte checks treat it as any other node. No effect.
* Fusion code moved to fusion.cu (b671865c7): 113, 115, 116, 122 now live there; 115's eval hook and 111's
  invalidation stay in the ggml-cuda.cu evaluation loop (3529-3540).
* Recurrent states read in place (7b74cb92d): makes 114 obsolete-by-upstream and changes 115's chain (no
  GET_ROWS, no row ids) and 117 (no state_ids_t).

## 2. Per patch

**100-gfx803-mmq-tile-table** | PERF | CARRY
* GCN4 MMQ table (mmq-config-gcn4.cuh), selected in mmq.cuh:237 (host) and :278 (device).
* Apply 0/4. upstream mmq-config-gcn.cuh unchanged b12734..b12973; mmq.cuh +9/-2 lines elsewhere; J search still
  skips undefined widths.
* Qwen4: stock b12973 picks Q4_K J=64 on gfx803 (418-915 spilled VGPRs per q4/HIP-PROMPT.md); with 100 it is J=16
  (and the J16 spill is the LLVM 0010 item, fixed in the r4+ toolchain).
* Card gate: MUL_MAT / MUL_MAT_ID vs CPU; perf MUL_MAT q4_K 4096x14336 n=512 (header: 22.9 ms).

**103-gfx803-mmvq-two-rows** | PERF | RE-PORT (context only)
* GCN4 MMVQ table id + two-row launch (mmvq.cu:97, 116, 146, 539-541, 689-692).
* Apply 3/6: 509468d5a (Pascal DP4A nwarps table) rewrote the neighbouring table code; our GCN4 rows unchanged.
* Card gate: MUL_MAT/MUL_MAT_ID 1-col sweeps; perf MUL_MAT 4096x14336 n=1 per K-quant.

**104-gfx803-sdwa-dp4a** | PERF | CARRY
* SDWA dp4a forms + plain variants at the call sites (common.cuh, vecdotq.cuh:129-254, mmq-vec-dot.cuh).
* Apply 0/23. New upstream dp4a users go through ggml_cuda_dp4a and get the SDWA forms automatically.
* Card gate: MUL_MAT/MUL_MAT_ID all quant types vs CPU.

**105-gfx803-q5k-decode** | PERF | CARRY. vecdotq.cuh:1032-1045, apply 0/5, vec_dot_q5_K_q8_1 unchanged upstream.

**106-gfx803-cublas-prompt** | PERF | RE-PORT
* Padded dequant (convert.cu ggml_get_to_fp32_ld_cuda), GCN4 fp32 compute in ggml_cuda_mul_mat_cublas, padded
  src0/src1 in _impl (ggml-cuda.cu:1960-2043), GCN4 branch in ggml_cuda_mul_mat (2291, 2365).
* Apply 4/7: ggml_cuda_mul_mat now returns bool (scale folded); the compute-type rule now also covers
  ggml_needs_scale types. Port: branch returns false; rule keeps "F32 on GCN4" for both.
* Behaviour change: none for existing types; scaled types decline (nullptr dequantizer).
* Qwen4: dense Q4_K projections >= 128 tokens take it.
* Card gate: MUL_MAT 127-2048 cols x ten quant types vs CPU (header 2804/2804); pp512 35B.

**107-concat-transposed-src1** | PERF | CARRY. concat.cu:243/314, apply 0/2.

**111-mmvq-reuse-quantized-src1** | PERF | RE-PORT
* Keeps the q8_1 copy of the last mmvq src1 (common.cuh context fields, mmvq.cu:1703, ggml-cuda.cu:3529-3540).
* Apply 2/5. Behaviour change: cache key includes src1 type (BF16 src1 can now reach mmvq; same pointer/shape
  with another type must not reuse), quantize_row_q8_1_cuda called with the type.
* Card gate: 35B decode greedy text identical with/without; tbo MUL_MAT.

**113-mmv-fuse-add-through-reshape** | PERF | RE-PORT
* fusion.cu:1972 (match), hooked in ggml_cuda_try_fuse for MUL_MAT. Apply 2/2 (code moved by b671865c7).
* Behaviour change: declines MUL_MAT with a weight or input scale.
* Card gate: llama-perplexity -ub 1 KLD 0 vs without; dispatch count drop 60/token on 35B (rocprof).

**114-gdn-state-from-rows** | UPSTREAMED (no commit, no out file)
* 7b74cb92d: build_rs with from_cache views the cache at rs_head (state read in place; the gather/move are 0
  rows); get_rs_snapshots() only when n_rs_seq != 0 && !rs_replay, and every GDN arch (QWEN35, QWEN35MOE,
  QWEN4EXP, CLOVER_MOE, KDA) sets rs_replay when n_rs_seq > 0, so the snapshot GET_ROWS path 114 fused never
  occurs. GDN dispatch passes the cache as state (gated_delta_net.cu state_d = cache->data, slot_stride).
* Card gate: none of its own; covered by GATED_DELTA_NET tbo and decode KLD.

**115-ssm-conv-decode-step** | PERF | RE-PORT
* fusion.cu:2952 (ggml_cuda_match_conv_step), ggml_cuda_try_conv_step called from the evaluation loop
  (ggml-cuda.cu:3531) before ggml_cuda_try_fuse; kernel ssm-conv.cu ssm_conv_step_silu_f32; alloc dep in
  ggml_cuda_fusion_add_alloc_deps (fusion.cu:3075).
* Apply 7/9. New chain on b12973 (n_rs_seq == 0): build_rs view (in place) -> reshape -> CONCAT(state,
  transpose(qkv)) -> build_conv_state_store (VIEW tail, VIEW cell at head, CPY) -> SSM_CONV -> SILU. Match starts
  at the CONCAT; no GET_ROWS, no row ids; state == cell bytes allowed (read-before-write per thread).
* Behaviour changes: saves 2 dispatches/layer instead of 3 (GET_ROWS no longer exists); graph_optimize matches
  structure only (check_data=false: tensors are not allocated yet), data checks at evaluation.
* Not covered: rs_replay graphs (speculative decoding: build_conv_state_replay), KDA (RESHAPE between conv and
  silu), Mamba (bias ADD). Upstream's Inkling short-conv fusion needs RESHAPE/ADD/SCALE after SSM_CONV, disjoint.
* Card gate: -ub 1 KLD 0 / greedy identical on 35B with and without (GGML_CUDA_DISABLE_FUSION=1); rocprof count.

**116-moe-tail-norm-q8_1** | PERF | RE-PORT
* fusion.cu ggml_cuda_match_moe_tail (2245) + kernel norm.cu:1045; ADD branch (split) before the MUL branch in
  ggml_cuda_try_fuse (2395/2407); alloc deps (3120).
* Apply 6/7. Builds on upstream's moe_weighted_reduction match (MAX_EXPERTS 15, expert_scale). l2_clip (Inkling)
  kept beside ours in norm.cuh.
* Risk: upstream's shared-expert MMVQ fusion reorders the graph (std::rotate in alloc deps); the tail match needs
  the shexp output then ADD/ADD/RMS_NORM/MUL in order. Reasoned to still hold (shexp rotate moves the shexp
  product next to the routed one, before the reduction); the card trace refutes it: 0 fused calls per 35B token
  (B6: 38.4), the shared-expert nodes sit between the reduction and the tail ([b9.md](b9.md)).
* Card gate: -ub 1 KLD 0; rocprof count of moe_tail_rms_norm_mul_q8_1_f32.

**117-gdn-prefill-column-kernel** | PERF | RE-PORT
* gated_delta_net.cu:310 (kernel), launch at 528. Apply 1/2.
* Behaviour change: 114's state_ids_t parameter dropped (upstream reads in place). b12973 tries the matrix-core
  chunked kernel first (ggml_cuda_gdn_mma_launch, gated_delta_net.cu:741); select_gdn_mma_path returns `ar` on HIP
  unless RDNA3.5 or CDNA with MFMA (gated-delta-net-mma.cu:444-463), so on gfx803 the column kernel is reached.
  Fused cache store: state = cache->data, stride = cache->slot_stride; the column kernel writes
  state + slot*state_slot_stride (already its contract; alignment check %4 kept).
* Card gate: GATED_DELTA_NET tbo vs CPU; pp2048 35B.

**118-moe-expert-f32-gemm** | PERF | CARRY
* mmid-f32.cuh (new), hook mmq.cu:320 (`!fusion && ggml_cuda_mmid_f32`). Apply 0/3; ggml_cuda_launch_mm_ids_helper
  signature unchanged (write_inverse=false; upstream's new dedup_bcast inverse map is only used after our hook).
* Scales: see section 1 (weight scale by dispatcher; input scale unused everywhere). BF16 src1 declined.
* Qwen4: Q4_K/Q6_K experts at >= 512-token batches (16 tokens/expert average, 256 experts x 8 used).
* Card gate: MUL_MAT_ID vs CPU (header 1160/1160 incl. added expert shapes); pp2048 35B / Gemma.

**119-moe-weighted-reduction-x4** | PERF | CARRY
* moe-weighted-reduction.cu:31, n_expert_used == 8 and 16-byte alignment only; same expression as the scalar
  kernel ((x*scale)*w, expert order); upstream match unchanged (2..15 experts).
* Card gate: perplexity identical per chunk with/without.

**122-mmvq-shared-input-group** | PERF | RE-PORT
* fusion.cu: member match, ggml_cuda_group_shared_input_products (2121, called at the start of
  ggml_cuda_fusion_add_alloc_deps, 3072, before upstream's shared-expert rotate), ggml_cuda_try_fuse_mmvq_group
  (2025, hooked in ggml_cuda_try_fuse after the Inkling 2 fusions); kernel mmvq.cu mul_mat_vec_q_group.
* Apply 3/5. Behaviour changes: scaled products are not members; q8_1 cache keyed by type and quantizer called
  with the type (as 111); reduction of row 0 uses warp_reduce_sum<.., true> like b12973's mul_mat_vec_q (DPP sum
  is the same, only the broadcast differs); member predicates use the new signatures (should_use_mmvf with
  src1 type, should_use_mmq_few with dst). Tensor overlap uses upstream's ggml_cuda_tensors_overlap (alloc size,
  stricter).
* Pre-existing (b12734 too): the grouping depends on ne[1] == 1, i.e. it is batch-size dependent in graph_optimize,
  against upstream's "same topology for every ubatch" note (#29986): decode graphs get a different order than the
  reserve graph. B6/B7 measured no cost; keep an eye on re-reserve logs.
* Card gate: greedy decode identical with/without, rocprof launch count.

**127-gcn4-cublas-dst-pad** | PERF | CARRY. ggml-cuda.cu:2110-2120 (gcn4_dst_pad), on top of 106; uses ldc =
  nb1/4 for the 2D copy, so b12973's non-contiguous F32 dst chunks stay correct.

**132-gcn4-cublas-fp16-f32-compute** | CORRECTNESS | CARRY. ggml-cuda.cu:2073; prefer_f32_output and the fp16
  path unchanged.

**135-gcn4-mmvf-f32-unroll** | PERF | CARRY. mmvf.cu:168; T=float forces T_y=float (static_assert), so the
  unrolled loop still reads f32 only.

**137-gcn4-prompt-gemm-pad-tokens** | PERF | CARRY. ggml-cuda.cu:2032-2043, 2111-2116 on top of 106/127.

**141-mmvq-skip-unselected-expert** | CORRECTNESS | CARRY
* mmvq.cu:799 (mul_mat_vec_q, before any weight read, after pdl_sync), 1088 (mul_mat_vec_q_moe, no barrier in that
  kernel so a per-token early return is safe). Upstream still indexes expert -1; ggml.h still documents "-1 skips
  the slot and zeroes the row". Shared-expert row exempt (upstream's fused shexp is the last grid row).
* Dependency: -1 ids on the device come from 140 (other group); B3 showed they occur only in 1-token batches.
* Card: MUL_MAT_ID with -1 ids (risky set) 1178/1178.

**148-moe-expert-f32-gemm-q5_0-q8_0** | PERF | CARRY. mmid-f32.cuh:149+; block_q5_0/q8_0 unchanged; Gemma 4 down
  experts' per-expert scales are applied after the GEMM by the dispatcher.

## 3. Qwen4 35B-A3B on HIP (what this group touches)

* MUL_MAT Q4_K: decode -> mmvq (103/104/111/122); prompt < 128 tok -> MMQ J=16 (100); >= 128 -> 106/127/137.
* MUL_MAT_ID Q4_K/Q6_K experts: decode mmvq(_moe) (141 if -1 ids), prompt >= 512 tok -> 118, else MMQ (100).
* GDN prefill -> 117 (MMA path declines on gfx803); decode conv step -> 115 only without speculative decoding.
* MoE tail -> 116/119 if the graph order matches (on the card 116 does not fire on the 35B: [b9.md](b9.md)).
* LIGHTNING_INDEXER: untouched by this group (Qwen4's QSA scores with plain ops; the CUDA indexer takes 32/64
  heads).

## 4. Compile

Built in the B9 development container on the r5 toolchain, flags gfx803, spill-area-revert, -fno-slp-vectorize.
Full ggml-hip + test-backend-ops at HEAD 9a39b4481: ninja exit 0; only warnings = 13 "loop not unrolled" from softmax.cu and ssm-scan.cu (files no group-M patch touches). Key objects (ggml-cuda fusion mmvq norm ssm-conv gated_delta_net mmq moe-weighted-reduction convert concat mmvf):
built, 0 warnings.
