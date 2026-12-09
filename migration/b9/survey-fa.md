# B9 survey, group F (flash attention + DPP butterfly): b12734 -> b12973

Base: b12973 (59b716523) + 001 (0305ad66d). Branch b9-fa in work/wt-fa is built from 0305ad66d with only this
group's patches, in numeric order. (`new` = c59de6da5 already carries the dry run's clean picks of every group,
including 101/102/129-131/136/144/145/153, so it cannot serve as the base for these files.)
Line numbers below are b12973 pristine (work/pristine) unless marked wt-fa.

## Verdicts

| patch | apply on b12973 | verdict | port change |
|---|---|---|---|
| 101 gcn4 tile table | clean | CARRY | none (upstream AMD tile table unchanged since b12734; 101 still differs only in occupancy of (128,128,32/64)) |
| 102 gcn4 decode | clean, wrong ABI | RE-PORT | new fattn_kernel_t, launch_fattn<...,char,char>, bias declined |
| 128 tile ncols2 == 1 | conflict | RE-PORT | getters templated on ncols2 again on the new tile kernel (kv_rows/bias/sparse template params) |
| 129 gcn4 prompt 40-80 | clean, wrong ABI | RE-PORT | new ABI, bias declined |
| 130 gcn4 prompt 96/128 | clean, wrong ABI | RE-PORT | new ABI (split_kv_for_tail parameter re-applies on the new launch_fattn) |
| 131 gcn4 prompt 256 | clean, wrong ABI | RE-PORT | new ABI |
| 133 DPP butterfly | conflict | RE-PORT (partly UPSTREAMED) | warp_reduce_sum int/float/float2 = upstream ec3dac264's DPP path; 133 keeps max/all/any/half2 sum, quantize, topk-moe, tile reduce choice |
| 136 head order | clean | CARRY | none (kernel-internal; rides on 130/131's port) |
| 138 masked rows | conflict | UPSTREAMED, DROPPED | upstream 2a335259c fattn_normalize() |
| 144 decode d512 | clean | CARRY (on 102's port) | none |
| 145 d512 GEMM | clean | RE-PORT (small) | bias declined |
| 153 prompt bounds | clean | CARRY | none |

## The correctness question: new FLASH_ATTN_EXT inputs

b12973's FLASH_ATTN_EXT has new inputs: src[5] kv_rows, src[6]/src[7] bias / bias_idxs (dense or indexed), op
param 4 n_kv_max (sparse hint), plus sinks (src[4], as before). The kernel ABI changed with them
(fattn-common.cuh:45-68): Q is `const float2 *` with strides in float2 units, mask `const half *` with strides in
halves, sinks `const float *`, K/V strides in units of the launch's T_K_stride/T_V_stride, and a trailing
`fattn_bias_indexed` struct.

How each gfx803 path treats them after the port:

| input | decode (102/144) | prompt (129-131/136/153) | d512 GEMM (145) | upstream on gfx803 |
|---|---|---|---|---|
| kv_rows src[5] | declined | declined | declined | get_best_fattn_kernel returns NONE for kv_rows on non-NVIDIA (fattn.cu:768-786), so supports_op is false and llama's probe (llama-context.cpp:701-702) turns fused_kv_rows off: never reaches any gfx803 FA kernel |
| dense bias | declined | declined | declined | NONE (fattn.cu:657) -> CPU |
| indexed bias | declined (new) | declined (new) | declined (new) | VEC/TILE for head 128, or 64 without softcap (fattn.cu:741-753) |
| sinks | implemented (unchanged) | declined (unchanged) | declined (unchanged) | |
| n_kv_max | ignored = correct: every path reads the full mask, and the hint only says how many columns are visible | same | same | TILE sparse gather on GCN under ggml_cuda_flash_attn_ext_tile_shall_use_sparse (fattn.cu, bb5aacd61) |
| mask head dim | decode needs ne[2] == 1 | handled (s32*(head % ne32)) | needs ne[2] == 1 | |

Before the port the decode/prompt kernels would have taken an indexed-bias call (head 128 or 64 reaches VEC/TILE)
and ignored the bias: that is the one silent-wrong-answer path the old code had on b12973. Both now decline it and
upstream's tile/vec kernel (which implements the bias) runs. kv_rows support is NOT added: no kv_rows call can
reach these kernels on gfx803 (upstream declines it for every non-NVIDIA device and the graph is then built
without kv_rows), so the work would be dead code until upstream lets kv_rows reach TILE/VEC on AMD. Follow-up only
if that changes: the decode kernel's sequential K/V row reads would become a gather through kv_rows (the vec
kernel's 5b1ba66b5 shows the pattern).

### What Qwen4 sends

qwen4exp.cpp build_attn_qsa (src/models/qwen4exp.cpp:957-1015): QSA layers call
`build_attn_mha(q, k, v, sel, nullptr /*kv_rows*/, nullptr /*bias*/, nullptr, nullptr /*sinks*/, nullptr, n_sel,
kq_scale, il)`. `sel` (build_qsa_sel, :870-953) is an f16 mask over the whole cache, n_kv x n_tokens, ne[2] == 1,
ne[3] = streams, 0 on the selected cells and -inf elsewhere; n_kv_max = n_sel = kpool*min(n_pool, top_k/kpool) +
kpool - 1 (:804; ~2k with the model's top_k 2048). Head size 256, 16 query / 2 K/V heads (GQA 8). So: no kv_rows,
no bias, no sinks. The brief's premise that Qwen4 uses kv_rows is not what b12973's graph does; its sparsity is a
mask plus the n_kv_max hint. (Its dense attention layers go through build_attn, where kv_rows exists only if the
backend accepts FLASH_ATTN_KV_ROWS, which gfx803 does not.) With a quantized cache the q/k/v are rotated by
llama_mul_mat_hadamard before FA (:968-975), which FA does not see.

### Which kernel runs Qwen4's QSA attention on gfx803

Stock b12973 (mask ne[2] == 1, n_kv % 256 == 0 -> gqa_opt_applies):
- prompt batches: TILE (fattn.cu, final `return tile_kernel`). launch_fattn_tile_switch_ncols2<256,256> takes
  ncols2 = 8; switch_ncols1 first tries the GCN sparse gather (fattn-tile.cuh:1105-1113): for head 256, GQA 8 it
  needs n_kv >= 4096 and n_kv_max < n_kv/8 (fattn.cu shall_use_sparse). Otherwise the dense
  flash_attn_tile<256,256,4,8> (32 columns), the tile that spills worst under LLVM 24.
- decode, f16 cache: TILE (gqa_opt applies, unquantized) -> sparse gather when n_kv >= 4096, else dense tile.
- decode, quantized cache: VEC (can_use_vector_kernel, Q->ne[1] <= 2).

With this group's patches:
- prompt batches of >= 3 rows (153's bound for head 256 with grouped heads): 131's flash_attn_gcn4_prompt_qreg16
  <256> (fattn.cu TILE case, after the decode and GEMM checks), dense over all n_kv keys with the sel mask.
  Correct (it reads every mask column), but it does not use n_kv_max, so it competes with the sparse gather.
- decode, q8_0 cache: 102's flash_attn_gcn4_decode_q8_0<256, 8> (or 4/2 by block count), again dense with the mask.
- decode, f16 cache: 102 declines (not q8_0), the GEMM does not apply (head 256), 129-131 decline (1 row <
  min_rows 3) -> upstream tile, sparse gather when n_kv >= 4096.
- 1-2 row batches: tile (sparse when its rule says so).

### Why stock HIP took 137.7 ms against Vulkan's 10.5 ms

The measured case (q4/HIP-PROMPT.md: FA head 256, 16 q / 2 kv heads, 2,560 keys, 512 rows, f16) has n_kv 2560 <
4096, so stock b12997 runs the dense flash_attn_tile<256,256,4,8>. That tile spills under LLVM 24 (the B4/B5
static counts: 607 -> 1,182 spill instructions once DPP reductions are in it; 1.9x slower than under the 6.4.4
compiler even without them) and holds 32 columns x 256 dims per block, so the 137.7 ms is the tile kernel's
spill-bound rate, not a sparse-path problem. 131's qreg16 kernel was measured 15-20x faster than that tile at
head 256 with 512-row batches on b12734 (131 header), which puts it at the Vulkan figure's order. Expected on the
card, not measured on b12973.

### Our prompt kernel vs upstream's GCN sparse gather (bb5aacd61)

bb5aacd61 adds, for HIP: ggml_cuda_flash_attn_ext_tile_may_use_sparse (fattn-tile.cuh:378-383), the sparse launch in
switch_ncols1 (ncols1 = 1, ncols2 = all query heads of a K/V head, index lists from
ggml_cuda_flash_attn_ext_compact_mask), and the GCN rule ggml_cuda_flash_attn_ext_tile_shall_use_sparse (fattn.cu):
mask ne[0] == n_kv, ne[2] == 1, no kv_rows, n_kv_max > 0, no ALiBi, n_kv_max <= n_kv/4; head-size thresholds
(72: n_kv >= 8192; 80/96/112: 16384; 128: 8192; 256: GQA 2 special, else n_kv >= 4096 and (decode or
n_kv_max < n_kv/8); 512: n_kv >= 16384 and GQA >= 16; 576: 32768 and GQA >= 32). It applies to gfx803
(GGML_CUDA_CC_IS_GCN covers GCN4).

Our hooks run before the tile kernel, so where 102 (q8_0 decode), 129-131 (prompt) or 145 (d512) apply, they win
over the sparse gather. All three are correct with a sparse mask. Speed: the sparse tile does n_kv_max/n_kv of the
work but at the tile kernel's spill-bound rate; 131 does all of it at 15-20x the rate. Rough crossover for head 256
GQA 8: n_kv/n_kv_max ~ 15-20, i.e. ~30-40k keys at Qwen4's ~2k selection. Below that ours should be faster; above it
the sparse gather should win. This is not decided here (no card): flagged for the card gate as a speed item. If the
card shows the crossover, the fix is a rule in ggml_cuda_flash_attn_ext_gcn4_prompt that declines when
ggml_cuda_flash_attn_ext_tile_shall_use_sparse() holds and n_kv/n_kv_max exceeds the measured ratio.
Gemma 4 (head 512, GQA 8) never meets the d512 sparse rule (GQA >= 16), so 144/145 do not compete with it.
Decode at head 128/256 with a q8_0 cache: 102 vs the sparse tile has the same question (102 reads all keys).

## Per patch

### 101 gfx803-fattn-tile (CARRY)
- Does: device-side gcn4 tile table (occupancy 1 for (128,128,32) and (128,128,64)), used under `#elif
  defined(GCN4)` in the device config getter.
- b12973 target: fattn-tile.cuh:159 (ggml_cuda_fattn_tile_get_config_amd), :328 (device getter). The AMD table
  is byte-identical to b12734's (diffed), so 101's gcn4 copy is still "AMD table + 2 occupancy changes".
- Upstream overlap: bb5aacd61's may_use_sparse asks get_config_amd(DKQ, DV, ncols2) on the host; the sparse launch
  instantiates flash_attn_tile<DKQ, DV, 1, ncols2> whose device config is the gcn4 table: same thread counts and
  batch sizes, so host and device agree.
- Risk: none beyond b12734's. Card: test-backend-ops -o FLASH_ATTN_EXT (head 128 tile cases), perf for the
  (128,128,32/64) tiles.

### 102 gfx803-fattn-decode (RE-PORT)
- Does: q8_0 decode kernel for GQA >= 2, head 64/128/256 (512 via 144), hooked in fattn.cu's TILE and VEC cases.
- b12973 target: fattn.cu:927-933 (dispatch), fattn-common.cuh:45-68 (fattn_kernel_t), :1308 (launch_fattn).
- Port: kernel parameters now `const float2 *Q, const char *K, const char *V, const half *mask, const float
  *sinks`, strides s01..s33, trailing `fattn_bias_indexed`. Q address = Q + s03*seq + s02*head (float2 units),
  mask = mask + s33*(seq % ne33) (halves), K/V keep byte strides through launch_fattn<D, 1, ncols2, char, char>.
  Host check now also declines ggml_flash_attn_ext_has_bias(dst). Kernel body unchanged otherwise; its own
  fully-masked-row guard stays (same result as upstream's fattn_normalize).
- Overlap: VEC on b12973 also reads K/V through kv_rows (5b1ba66b5) and adds the indexed bias (2a335259c); 102
  declines both. Sparse gather: see above.
- Card: FLASH_ATTN_EXT tests incl. TBO_MASKED_ROWS; q8_0 decode KLD; indexed-bias tbo cases at head 64/128 must
  now show the vec/tile kernel (no gcn4_decode in a trace).

### 128 gfx803-fattn-tile-ncols2-1 (RE-PORT)
- Does: for tiles with one query head per K/V head (ncols2 == 1), a gcn4 table with occupancy 1 at 16/32 columns
  and a cap on the tile width (no 64-column tile, 32 only for head 40/64/80/96).
- b12973 target: fattn-tile.cuh:315-373 (getters), :706-708 (kernel template, now with bias_indexed, type_K,
  type_V, use_kv_rows, use_sparse), :777-783, :1092-1150 (switch_ncols1, now with the sparse branch and
  max_cols for indexed bias).
- Port: the device getters take `template <int ncols2>` again and the kernel's __launch_bounds__, static_assert
  and constexpr nwarps/nbatch use `<ncols2>`. The width caps go into the 64-column condition (`&& !(ncols2 == 1 &&
  cc == GGML_CUDA_CC_GCN4)`) and the 32-column condition. The indexed-bias path (ncols2 == 1, max_cols 8-32) now
  also passes through these caps; they only narrow tiles, and the gcn4 ncols2_1 table differs from the AMD table
  only in occupancy, so host and device still agree. The sparse launch has ncols2 > 1 and is unaffected.
- Card: FLASH_ATTN_EXT with GQA 1 (vision encoders) and odd GQA, incl. indexed-bias head 64/128 cases.

### 129 / 130 / 131 gfx803 prompt kernels (RE-PORT)
- Do: prompt-batch FA kernels for head 40-80 (129), 96/128 (130, + launch_fattn split_kv_for_tail), 256 (131).
- b12973 target: fattn.cu:927 (TILE case), fattn-common.cuh:1308-1700 (launch_fattn; 130's split_kv_for_tail lands
  at the parallel_blocks loop, unchanged logic).
- Port: same ABI change as 102 in all three kernels: Q read as `const float *` = (float *)(Q + s03*seq + s02*head),
  row r at Q + r*(2*s01); mask = mask + s33*(seq % ne33) + s32*(head % ne32), row at + row*s31; K/V byte strides via
  launch_fattn<..., char, char>. Host check declines ggml_flash_attn_ext_has_bias(dst). KV_max (mask scan) layout
  unchanged (sequence*gridDim.x + blockIdx.x, fattn-common.cuh:1479-1494).
- Risk: launch_fattn's scan_mask condition now also triggers for kv_rows (not reachable here) and is skipped for
  bias/sparse; our kernels never get use_sparse = true.
- Card: FLASH_ATTN_EXT (all head sizes, masks with head dim, multi-sequence), TBO_MASKED_ROWS, the Qwen4 crossover
  above.

### 133 gcn4-dpp-butterfly (RE-PORT, partly upstreamed)
- Does: DPP/swizzle cross-lane steps for xor butterflies on gfx803; tile kernels choose shuffle vs DPP per tile.
- b12973 target: common.cuh:529-575 (warp_reduce_sum_impl, ec3dac264), :604-640 (all/any/max), quantize.cu:473,
  :580, :598, topk-moe.cu:285, :310, fattn-tile.cuh:560, :925.
- Upstream overlap: ec3dac264 ("HIP: implement a dpp path for sum reduction") gives warp_reduce_sum (int, float,
  float2) a DPP path on every HIP target including gfx803 (quad_perm, row_half_mirror, row_ror:8, row_bcast for
  64, swizzle for 32), plus `only_lane0_is_used`. The port keeps upstream's sum and drops 133's sum hunks. Note:
  upstream adds in ascending offset order (1, 2, 4, ...), 133's butterfly in descending order: sums are not
  bit-identical to b12734's, as in upstream's own change. 133 still covers warp_reduce_max (float, half2),
  warp_reduce_all/any, half2 warp_reduce_sum, quantize_mmq_mxfp4 / quantize_mmq_q8_1 butterflies, topk_moe's
  argmax butterflies, and flash_attn_tile_reduce_max/sum (shuffle for head > 256 or 256 with >= 32 columns).
  flash_attn_tile_reduce_sum's DPP branch is now upstream's warp_reduce_sum.
- Port change in quantize_mmq_q8_1: the sum of quantized values now calls upstream's
  `warp_reduce_sum_impl<int, vals_per_sum/4>` instead of a loop over ggml_cuda_butterfly_xor. With LLVM 24 that
  loop is not unrolled (4 x `-Wpass-failed=transform-warning` "loop not unrolled" at quantize.cu:539, absent in a
  pristine compile; bisected to that loop alone). Integer sum, so the bits do not depend on the order; on CUDA it is
  the same shuffle loop as before (width = lane group instead of WARP_SIZE, same partners).
- New upstream butterfly NOT converted: topk-moe.cu group_mask_warp_inplace (top-2 per group, DeepSeek V3 group
  routing, :106-111): symmetric combine, so the same argument would apply, but no model this stack runs uses
  group routing. Left as a shuffle.
- Risk: the tile spill numbers in 133's header were measured with 133's own sum butterfly; upstream's DPP sum
  may allocate differently. Card: test-backend-ops full (topk_moe, quantize via MUL_MAT, FA tile), static spill
  count of flash_attn_tile<256,256,4,8> and <128,...> tiles vs the header's table.

### 136 gcn4-fattn-prompt-head-order (CARRY)
- Kernel-internal block order of 130/131; applies on the ported kernels unchanged. Card: as 130/131.

### 138 gfx803-fattn-masked-rows (UPSTREAMED, dropped)
- Evidence: 2a335259c adds fattn_normalize() (fattn-common.cuh:41: value == 0 && rowsum == 0 -> 0) and uses it in
  the tile kernel (fattn-tile.cuh:1048-1064), vec (fattn-vec.cuh:538), mma (fattn-mma-f16.cuh:1810), the stream-k
  fixups (fattn-common.cuh:1136, :1247) and flash_attn_combine_results (:1305): every place 138 guarded. A fully
  masked row has numerator 0 and sum 0, so the result is 0 as 138 gave. 102's decode kernel keeps its own guard.
- Card: TBO_MASKED_ROWS run (stock + gcn4 cases).

### 144 gfx803-fattn-decode-d512 (CARRY on 102)
- Head-512 decode instance + the TILE-case hook; no ABI of its own. Card: Gemma 4 decode KLD.

### 145 gfx803-fattn-prompt-d512-gemm (RE-PORT, small)
- Host-only path (cuBLAS/hipBLAS SGEMM + softmax kernel), does not use fattn_kernel_t. Port: declines
  has_bias. get_alloc_size hook (fattn.cu:898) unchanged. Head 512 never meets the sparse rule at GQA 8.
- Card: Gemma 4 prompt KLD, FLASH_ATTN_EXT head 512 cases.

### 153 gfx803-fattn-prompt-bounds (CARRY)
- min_rows table in ggml_cuda_flash_attn_ext_gcn4_prompt; the bounds were taken against b12734's tile kernel. On
  b12973 the tile kernel's data loading was refactored (94a1e4b72) and its sum reduction changed (ec3dac264): the
  crossovers may have moved. Card: re-run the crossover sweep.

## Other upstream commits read
- 94a1e4b72 (FA data-loading refactor): moved flash_attn_tile_load_tile into fattn-common; source of 128's conflict.
- 786da8594 (mma ncols2): mma only; gfx803 never picks MMA (no mfma/wmma/turing).
- e38ea719b (576 odd GQA -> NONE): not a head size our kernels serve.
- 30b900181 (RDNA maskless -> MMA): RDNA only.
- 9e213cd93 (__restrict__ vs PDL): PDL is NVIDIA Hopper+; our kernels take no __restrict__ pointers.
- 5b1ba66b5 / 386e41466 (kv_rows in vec, f16 rows conversion): see the kv_rows row above.
- aa631e031 / 2a335259c (bias API, indexed bias): see above.

## Compile
b9-dev:r5, flags per the brief, gfx803, ninja -j4 nice 15: fattn.cu, quantize.cu, topk-moe.cu, norm.cu, softmax.cu,
fattn-vec f16-f16 and q8_0-q8_0, fattn-tile f16-f16 all 12 head-size instances (40 64 72 80 96 112 128 192/128
256 320/256 512 576/512): EXIT 0. Warnings: softmax.cu 12 link-time "loop not unrolled" = identical in a pristine
b12973 compile of the same file (upstream's). No warnings in any touched file. Not built: the rest of ggml-hip
(common.cuh changes reach every HIP object; mmq/mmvq instances etc. not compiled here), tests, the link.
