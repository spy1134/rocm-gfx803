# B9 survey, group S (server + sched patches), b12734 -> b12973 (Ollama v0.40.21)

Base for the port: 0305ad66d ("001 ollama compat" on b12973). Branch b9-sched in work/wt-sched.
NOTE for the lead: branches `new`, b9-fa, b9-mm and b9-sched all pointed at c59de6da5 (the 28-commit
cherry apply-test chain on b12973), not at b12973 + compat. b9-sched was reset to 0305ad66d; `new`
was left alone (shared). Any "applies on new" check run against `new` as it stands tests the wrong base.

Line numbers below are in the ported tree (wt-sched) unless marked "pristine".

## 090 mmproj-fit-target-device (llama-cpp-server)
- Purpose: add the mmproj memory to the fit target of the device the projector runs on (index into the
  model's device list, not the backend registry, which has the CPU first with dynamic backends).
- Apply: clean. Target tools/server/server-context.cpp:1317-1350 (the `[mtmd]` fit block).
- Verdict CARRY. b12973 still indexes fit_params_target by registry position (pristine
  server-context.cpp: `for i < ggml_backend_dev_count() ... fit_params_target[i] += size`).
- Upstream overlap: none. New input: `!is_resume` guard upstream (on resume the margin is already in);
  the patch keeps it.
- Ollama interaction: Ollama 0.40.21 also pads LLAMA_ARG_FIT_TARGET by mmproj size + 1 GiB
  (llm/llama_server.go extraEnvsForStart, since v0.31.2), but only when LLAMA_ARG_FIT_TARGET is not
  already in its environment. start-ollama.sh exports LLAMA_ARG_FIT_TARGET, so in our images only the
  server-side reservation applies. Without that export the projector is counted twice (as on b12734).
- Card check: vision model load (Qwen3.5 9B + mmproj) with the fit; projector placed on GPU; log line
  "adding ... MiB to fit_params_target for device ROCm0".

## 112 moe-shared-expert-overlap
- Purpose: llm_graph_context::moe_overlap; build_moe_ffn puts the shared expert right after the cached
  experts so the device computes it while the CPU computes the misses. LLAMA_MOE_OVERLAP=0 off switch.
- Apply: clean. Targets src/llama-graph.cpp:2758-2790 (build_moe_ffn, the cache.slots branch),
  src/llama-graph.h:1172, src/models/qwen35moe.cpp:471-499, qwen3next.cpp:553-578.
- Verdict CARRY (context moved; build_moe_ffn gained amax_src1 and mul_mat_id_ext, neither touches the
  callback the patch wraps).
- 800ae7e23 / a38695013: build_lora_mm_id now passes the expert scales as MUL_MAT_ID sources; the
  overlap hook is outside that and unaffected.
- Qwen4 (src/models/qwen4exp.cpp build_layer_ffn 1227-1280; also called from the MTP graph, :659): MoE
  + sigmoid-gated shared expert in the same order as qwen35moe, some layers dense (ffn_gate_inp null).
  It goes through build_moe_ffn, so 140/154/155 apply to it as-is. 112's hook is not a one-line change
  there (the shared expert has to be built before build_moe_ffn and its gate kept after), so 112 is NOT
  extended to Qwen4.
- Card check: KLD with LLAMA_MOE_OVERLAP=0 vs default (bit-identical expected), 35B generation speed.

## 139 sched-async-host-copies
- Purpose: host split -> device split hand-off no longer blocks the host until the device copied the
  host split's results (event instead of synchronize).
- Apply: clean. Target ggml/src/ggml-backend.cpp:1268, 2289-2510 (compute_splits input copies).
- Verdict CARRY. No upstream change to those lines between b12734 and b12973.
- Card check: KLD bit-identical with/without, Gemma/35B generation.

## 140 moe-hot-experts
- Purpose: --moe-cache-list / LLAMA_ARG_MOE_CACHE_LIST: calibrated list fills the MoE cache at load;
  with cpu-share 1 a fixed cache (one-token lookups through a device slot map + host CPU map); fit
  gives the surplus to the cache.
- Apply: conflict in src/llama-moe-cache.cpp (per-group tensor count). Targets: common/arg.cpp:2784,
  common/common.cpp:1279/1798, common/common.h:622, common/fit.cpp:738, include/llama.h:411,
  src/llama-context.cpp:358/598/4478, src/llama-cparams.h, src/llama-moe-cache.cpp 361-1146,
  src/llama-moe-cache.h.
- Verdict RE-PORT. a38695013 gave the MoE cache scale banks (scale_banks, scale_rows, n_scalar;
  get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT/INPUT); copy() uploads the scale rows with a missing
  expert; input-scale banks start at 1.0). The port:
  1. tensor count per group = (weights + present scale banks) x (1 + layers) + scalars + fixed maps;
  2. the list budget counts an expert's scale rows with its weights;
  3. load_list writes the listed experts' weight and input scale rows into their slots. Without (3) a
     cached Gemma 4 down expert would read an unwritten ffn_down_exps.scale row.
  The old header's "per-expert scales need nothing extra" no longer holds; rewritten.
- e7ec6361d (n_used set by build_lookup, read in copy()): only the dynamic path reaches copy(); the
  fixed slot map is a device tensor the callback never sees (layer_of holds slot_map/slot_map_cpu only),
  so the fixed path does not hit the n_used assert.
- New inputs: Hadamard-rotated experts (cpu_part false -> whole-tensor path), weight_before_ffn and
  LoRAs (same), loop passes on another backend (e7ec6361d; the fixed path only serves one-token
  ubatches on the cache's backend; a lookup from another backend's ids copy still works because the
  device slot map is read by get_rows on the cache's backend).
- Risks: scale banks with a fixed cache never re-uploaded (correct: the cache never changes);
  input-scale (NVFP4/FP8 models) untested here.
- Card check: KLD ub1 Gemma 4 (has down scales) list vs fit layers; speed vs B8p; tbo MUL_MAT_ID.

## 146 gemma4-dense-mlp-overlap
- Purpose: Gemma 4's dense MLP set as moe_overlap (112's hook).
- Apply: clean. Target src/models/gemma4.cpp:399 (before build_moe_ffn with the custom router logits).
- Verdict CARRY.
- Card check: Gemma KLD with LLAMA_MOE_OVERLAP=0 vs default.

## 149 moe-expert-scales-in-vram
- Purpose (b12734): keep blk.N.ffn_down_exps.scale out of the -ncmoe/fit expert regex so it stays in
  VRAM (avoid a blocking 512 B upload + 2 syncs per CPU layer).
- Verdict OBSOLETE, dropped. b12973 loader places a matmul scale with its weight before tensor
  overrides are checked (src/llama-model-loader.cpp:1285-1305), so the regex no longer moves scales.
  The scale is now a MUL_MAT_ID source (a38695013): keeping it on the device for a CPU expert layer
  would make the scheduler copy it device-to-host for every CPU split, the opposite of 149's aim.

## 151 sched-early-host-inputs
- Purpose: a device split whose results the next (CPU) split reads is computed as head + tail views;
  the device-to-host copies go out between them. GGML_SCHED_EARLY_HOST_INPUTS=0 off.
- Apply: clean. Target ggml/src/ggml-backend.cpp:1276-2520 (prefetch_inputs, prefetch_late,
  compute_splits).
- Verdict CARRY with one change: the consumer scan that extends the head stopped at the first NULL
  source (`t->src[k] != NULL` in the loop condition). MUL_MAT_ID with only an input scale (src[3]
  NULL, src[4] set) and flash attention with optional inputs have NULL sources before used ones, so
  the scan now skips NULL sources instead of stopping.
- a89559540 (no buft split on a size-0 tensor): allocation planning only; the head/tail views are
  ggml_graph_view of the split graph and are not allocated. No interaction.
- 713fee7fb (graph node budget for KV rotation): more nodes per graph; views do not add nodes. None.
- Card check: KLD with the off switch vs default bit-identical; rocprof D2H placement after the router.

## 152 moe-down-scale-after-merge
- Purpose (b12734): apply Gemma 4's per-expert down scale once after the cached + CPU merge.
- Verdict OBSOLETE, dropped. a38695013 moved the scale into ggml_mul_mat_id_ext (src[3]); the HIP
  backend applies it in one epilogue kernel (ggml_cuda_op_mul_mat_scale, skips ids < 0), the CPU in
  ggml_compute_forward_mul_mat_id_scale (skips ids < 0); the get_rows/repeat/mul chain 152 removed no
  longer exists. Dispatch count on Gemma 4 to be measured at the card gate (152 saved ~150/token).

## 154 moe-expert-prefetch (108 + 126 + 143 carried)
- Purpose: whole-tensor expert copies for large batches on a copy backend into N slots, overlapped
  with the previous split; fixed MoE cache experts come from the banks.
- Apply: clean (after 140/151). Targets ggml/include/ggml-backend.h:345,
  ggml/src/ggml-backend.cpp:1186-3090, src/llama-context.cpp:3188 (sched_copy_experts),
  src/llama-moe-cache.cpp:993, src/llama-moe-cache.h:72.
- Verdict CARRY. Only MUL_MAT_ID src[0] tensors are prefetched; the new scale sources src[3]/src[4]
  are ordinary inputs (small, copied by the scheduler as before).
- Upstream: sched_copy_experts gained an INKLING2_LOOP bail-out (loop passes select different experts
  from one device copy); kept in the port, below the NULL-graph (whole tensor) branch, which an
  INKLING2_LOOP model only reaches for prefetched splits (one copy per tensor, all experts).
- Card check: tbo MUL_MAT_ID/MUL_MAT; KLD on/off/2 slots; p2k/p8k reads.

## 155 moe-filtered-expert-slots
- Purpose: router-filtered copies of mid-size batches go into 154's slots on the copy stream; uploads
  before bank copies. GGML_SCHED_FILTERED_SLOTS=0 off.
- Apply: conflict in src/llama-moe-cache.cpp (copy_experts signature: 155 adds dry_run, HEAD had
  get_scales next to it). Resolved by keeping get_scales and adding dry_run.
- Verdict RE-PORT (signature merge only). The INKLING2_LOOP bail-out of b12973's sched_copy_experts is
  kept before the ids read; the filtered path reads ids from the split's first node as before.
- Card check: MMID tbo, KLD bit-identical to 154, 36-263 token prompt reads.

## Extras
- tbo-m1-cases.patch: applies to b12973 with offsets. Changes: (a) TBO_MASKED_ROWS now also masks rows
  of init_tensor_kq_mask_sparse (b12973 added sparse masks, n_kv_max > 0; the env would otherwise not
  reach those cases) via a shared helper; (b) the B3 skipped-id cases also run with a per-expert weight
  scale (scale_gran 1: Gemma 4's down experts carry one), since b12973's MUL_MAT_ID takes scales;
  (c) the head-512 odd-GQA exclusion comment no longer cites a b12734 line (b12973 still aborts there:
  fattn-tile.cuh:1290, pristine). test_flash_attn_ext / _mask_bcast / test_mul_mat_id constructors
  keep the argument order the cases use; backend_lacks_skipped_ids still gates the -1 cases.
- tbo-p100w-cases.patch: applies with offsets, no change needed.
- Perplexity edit: `common_tokenize(ctx, params.prompt, true);` still matches twice
  (tools/perplexity/perplexity.cpp:310 perplexity_v2, :473 perplexity); 4th argument is still
  parse_special (common/common.h:1214). 918fe468d only adds --chunks to kl_divergence, which reads
  tokens from the logits file and does not tokenize.
- Ollama gpu-refresh-timeout.patch: applies; target discover/runner.go:316-364 unchanged (fixed 3 s
  refresh deadline, "unable to refresh free memory, using old values"). Keep: the cause (ROCm library
  start ~3 s on gfx803) is unchanged, it costs nothing on fast GPUs; its symptom was not reproduced at
  B2, so it stays NOT YET RE-VERIFIED.
- Ollama tool-parameters-empty-schema.patch: does not apply (api/types.go: a5864fcb3 replaced the plain
  struct marshal with MarshalJSON via marshalWithExtra, to keep unmodeled schema keys). The bug looks
  still present by reading: that MarshalJSON writes Type "" and Properties null for a missing
  "parameters", and nothing in openai/ or server/ fills them in. Not in the b12734 images. Re-port =
  set the defaults inside the new MarshalJSON; not done here (outside group S).
- Ollama llm/llama_server.go (0.40.21): passes no MoE-cache or fit flags; llama-server inherits the
  whole environment (SetupLlamaServerCommandEnv copies os.Environ, extraEnvs override). So
  LLAMA_ARG_MOE_CACHE_LIST, LLAMA_ARG_MOE_CACHE_CPU_SHARE and GGML_SCHED_PREFETCH_SLOTS reach the
  server untouched; only LLAMA_ARG_FIT_TARGET is touched (mmproj pad, see 090). No conflict. Note:
  start-ollama.sh still exports LLAMA_ARG_MOE_HOT (the b11232 name): B8 must switch it to
  LLAMA_ARG_MOE_CACHE_LIST + LLAMA_ARG_MOE_CACHE_CPU_SHARE=1.

## For group M (MMID kernels)
b12973's MUL_MAT_ID can carry src[3] (weight scale) and src[4] (input scale). The HIP dispatcher
applies the weight scale in an epilogue (skips ids < 0) except for NVFP4 where it is folded. Our gfx803
MMID paths (118/141/148) must not ignore src[3]/src[4]: either decline in supports_op when present or
leave the epilogue to the dispatcher. Gemma 4 down experts and fixed-cache scale banks reach them.
