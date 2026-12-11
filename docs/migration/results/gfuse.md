# GF: fewer decode dispatches for Gemma 4 and Qwen3.6 MoE layers (patches 163-166)

## Result

Measured 2026-12-10 on the RX 590, headless. Branch perf-gemma (from main 9aa1ced). Image perf-ollama:gemma =
8aa670e07031, built from commit 8375ff8 (the M2 image's patch set plus 163-166, markers checked in both trees;
later commits on the branch change only text: docs and patch headers).

**Shipped** in `rocm-gfx803-ollama:latest` (bbd643ebf304, from main 922c8bf), together with patch 167 and the
reworked drafter pad ([dft2.md](dft2.md)). On that image through Ollama, headless, one round: Gemma 4 64k 34.62 tok/s
short set, 38.76 after a 2k prompt, 37.63 after 8k, reads 450.5 / 409.2 tok/s; Qwen3.6 35B 35.28 / 38.20 / 38.00,
reads 598.9 / 571.8. Test-backend-ops (MUL_MAT 2845, MUL_MAT_ID 1099, FLASH_ATTN_EXT 4466 and 4858 two-token,
RMS_NORM_MUL_ADD + MOE_REDUCE 158) and KL divergence (Qwen3.6 35B 0.005219) as below.

Greedy text depends on the size of the expert list cache, and the fit sets that size from the VRAM free when the
model loads. A few MiB more (3 more Gemma experts, 5 more for the 35B) changes answers from some point on, to
coherent alternatives. With the fit target pinned so that the cache holds the same 839 / 2,297 listed experts, the
shipped image gives this branch's texts, 11 of 11 for both models.

At one token the RX 590 pays about 6 us of idle time between any two kernels (the command processor plus the
vector-L1 invalidate every gfx8 dispatch needs), so a layer made of many small kernels loses much of its time
between them. Gemma 4 26B-A4B issued 1,308 dispatches per generated token on the M2 image, 43.6 per layer.
Four patches cut that to 958 with the same output bits:

| patch | what | switch | Gemma 4 dispatches/token |
|---|---|---|---|
| 163 moe-tail-post-norms-q8_1 | end of a Gemma 4 MoE layer (expert sum, two post-norms with their adds, layer scale, next layer's norm and q8_1) in one kernel: 7 -> 1 | GGML_CUDA_MOE_TAIL_POST_NORMS=0 | 1,308 -> 1,134 |
| 164 attn-out-norms | post-attention norm + residual, router input and both pre-FFN norms of the attention output in one kernel: 5 -> 1 | GGML_CUDA_ATTN_OUT_NORMS=0 | 1,134 -> 1,018 |
| 165 moe-reduction-sink | graph_optimize moves the weighted expert sum next to its first reader, so 116 and 163 also take layers whose experts all run on the device | GGML_CUDA_MOE_REDUCTION_SINK=0 | 0 with the hot list (see below) |
| 166 mmvq-glu-keep-inputs | keeps the dense MLP's input allocated until its GLU, so the existing gate/up/GLU mat-vec fusion is not refused | GGML_CUDA_MMVQ_GLU_KEEP_INPUTS=0 | 1,018 -> 958 |

Through Ollama on the image, Gemma 4 (64k tag) generates 7-9% faster at every depth (short set 32.23 -> 34.52 tok/s,
after a 2k prompt 35.52 -> 38.67, after 8k 34.44 -> 37.26); prompt reads are unchanged. Qwen3.6 35B is unchanged
(its tail already fused through 116 in the M2 configuration). Greedy output and KL divergence against the CPU
carry the same digits as the M2 image.

## How it was found

rocprofv3 kernel trace of llama-server with the arguments Ollama passes for the tags (Gemma 4: 64k context, q8_0
cache, `-b`/`-ub` 1024, the hot-expert list with CPU misses, fit target 790 MiB; Qwen3.6 35B: 32k, `-b`/`-ub` 2048,
the same list mode), one short chat prompt, 2 x 64 greedy tokens; a token is the interval between two LM-head
mat-vecs, median of 127 tokens. The count includes the runtime's copy kernels (about 70 per token).

Gemma 4, per layer, on the M2 image (kernel time in us):

- tail: ADD of the device and CPU expert halves (6), weighted sum (3), RMS norm * weight + MLP output (6.6), RMS norm
  * weight + residual (6.4), multiply by the layer scale (4), next layer's RMS norm * weight (5), q8_1 (3);
- after the attention projection: RMS norm * weight + residual (6.9), router RMS norm * scale (4.5), multiply by
  the router's input scale (4.3), the expert input's RMS norm * weight (5.1), and later the dense MLP input's RMS
  norm * weight (5.1);
- dense MLP: gate and up mat-vecs (19.8, 19.5) and a GEGLU kernel (3), although llama.cpp has a fused gate/up/GLU
  mat-vec for one token.

Each of those small kernels costs about as much in gap as in work. GPU timeline per token: 17.9 ms of kernels and
7.85 ms of gaps; at the 64k tag's 32.5 tok/s the token is 30.7 ms.

The fused gate/up/GLU mat-vec matched Gemma's MLP on every layer and was refused by
ggml_cuda_check_fusion_memory_ranges: the MLP input has no reader after the up product, so the allocator gave its
bytes to the GEGLU output, and the check refuses a fusion whose output overlaps an input outside the fused nodes. The
prompt-path version of the same fusion already keeps its inputs allocated for that reason; 166 does the same for
the decode path.

Qwen3.6 35B with the hot list: patch 116 (the Qwen form of the tail fusion) fires on 39 of 40 layers per token, the
last layer ends in the output norm instead. Without the list (`-fitt 1536`, experts in system RAM, the
configuration the B9 record measured) layers whose routed experts all sit on the device build the shared expert
between the weighted sum and the tail adds, and 116 fired on 31.7 of 40 layers. 165 moves the weighted sum past
those nodes: 38.7 of 40, 1,030 -> 1,009 dispatches per token.

## Numbers

Dispatches and GPU time per decode token (median of 127 tokens, kernel trace as above, development libraries built
from the same tree as the image):

| Gemma 4, 64k tag config | dispatches | kernels ms | gaps (<= 50 us) ms |
|---|---|---|---|
| M2 image | 1,308 | 17.94 | 7.85 |
| + 163 | 1,134 | 17.29 | 6.67 |
| + 163-165 | 1,018 | 16.62 | 6.04 |
| + 163-166 | 958 | 16.65 | 5.68 |

Each switch set to 0 on the 163-166 build (dispatches per token): 163 off 1,132 (+174), 164 off 1,074 (+116), 165 off
958 (+0: with the hot list every Gemma 4 layer has a CPU part, so the reduction already sits next to the tail), 166
off 1,018 (+60).

Qwen3.6 35B: with the list 1,286 dispatches before and after (116 already fires); without the list 1,030 -> 1,009,
and back to 1,030 with 165 switched off.

Through Ollama, perf-ollama:gemma against the M2 image's patch set (rocm-gfx803-ollama:m2), headless, two
rounds each, interleaved, each run started at a load average <= 4; tok/s, mean of the two rounds (rounds in brackets).
Short set = mean generation speed over six greedy chat requests (26-58 token prompts); after 2k / 8k = generation
after a 2,013- / 8,012-token prompt (Gemma), 2,052 / 8,141 (35B), two requests each. The Gemma tag runs with its
drafter off (`draft_num_predict 0`, the Gemma Modelfiles' setting).

| model, image | short set | after 2k | after 8k | 2k read | 8k read |
|---|---|---|---|---|---|
| Gemma 4 64k, m2 | 32.23 (32.14 / 32.31) | 35.52 (35.45 / 35.59) | 34.44 (34.46 / 34.41) | 459.3 (454.9 / 463.6) | 411.1 (409.3 / 412.9) |
| Gemma 4 64k, 163-166 | 34.52 (34.58 / 34.46) | 38.67 (38.70 / 38.65) | 37.26 (37.34 / 37.17) | 456.3 (453.6 / 459.0) | 412.1 (411.3 / 412.8) |
| change | +7.1% | +8.9% | +8.2% | -0.6% | +0.2% |
| Qwen3.6 35B 32k, m2 | 34.98 (35.31 / 34.66) | 38.18 (38.15 / 38.21) | 37.94 (37.91 / 37.97) | 600.8 (597.4 / 604.1) | 573.4 (572.3 / 574.5) |
| Qwen3.6 35B 32k, 163-166 | 35.23 (35.17 / 35.30) | 38.14 (38.16 / 38.13) | 37.98 (37.96 / 37.99) | 603.0 (604.5 / 601.5) | 573.1 (572.8 / 573.3) |

Peak VRAM is the same for both images (Gemma 7,604 MiB, 35B 7,595 MiB of 8,192). The saving is about 2.1 ms per
Gemma token (31.0 -> 29.0 ms short set). The kernel trace shows 350 fewer dispatches, 2.2 ms less gap time and 1.3 ms
less kernel time (fewer passes over the 2,816-float row and fewer kernel starts); the token gains less than the sum
because part of the GPU's time lies in the windows where it waits for the CPU's experts anyway.

## Correctness

- Greedy text: byte-identical to the M2 image's libraries (two 128-token chat requests, Gemma 4 and Qwen3.6
  35B, with the hot list), and the Ollama greedy set of the speed runs (all eleven requests, warm-up, chats and long
  prompts, identical in every round, both models).
- test-backend-ops on ROCm0 against the CPU, the development build with 163-165 (166 changes only allocation order,
  which test-backend-ops graphs do not exercise): MUL_MAT 2845/2845, MUL_MAT_ID 1099/1099, FLASH_ATTN_EXT 4466/4466,
  RMS_NORM 121/121, RMS_NORM_MUL_ADD 152/152, MOE_REDUCE 6/6; new cases for 163 (MOE_TAIL_POST_NORMS:
  2816 and 2048 columns, with and without the split add, one and three tokens) 6/6 and 164 (ATTN_OUT_NORMS: zero,
  one and two extra rows, 2816 and 1024 columns) 7/7. The new cases are in
  `patches/ollama/unapplied/163-164-test-cases.patch` (the image was built without them).
- KL divergence against CPU logits on the M2 gate's streams, image perf-ollama:gemma, the same digits as the M2
  image ([m2.md](m2.md)) in every field (perplexity, mean and maximum KLD, same-top share):

  | stream | perf-ollama:gemma | M2 |
  |---|---|---|
  | Qwen3.6 35B, plain text, q8_0 cache, `-ub 1`, list | 0.005219 ± 0.000179, same top 96.530% | 0.005219 ± 0.000179, 96.530% |
  | Gemma 4, chat format, q8_0 cache, `-ub 1`, list | 0.029214 ± 0.003854, PPL 2.236312, same top 96.888% | 0.029214, 2.236312, 96.888% |
  | Gemma 4, chat format, q8_0 cache, `-ub 2`, list | 0.027744 ± 0.004166, same top 97.133% | 0.027744, 97.133% |

- test-backend-ops of the image itself: RMS_NORM_MUL_ADD and MOE_REDUCE 158/158.

## Reproduce

Kernel trace: run the image's llama-server under `rocprofv3 --kernel-trace` with the tag's arguments (Ollama's log
prints them) and count dispatches between two LM-head mat-vecs (the `mul_mat_vec_q` over the 262,144-row vocabulary
for Gemma 4). Set a switch from the table to `0` to see that patch's share.

## Not done

- Gemma 4's K/V Hadamard rotations (`fwht_cuda`, 4 per layer, about 0.9 ms per token with their gaps) folded into the
  rope/norm kernels that feed them, and the q8_0 cache writes (`set_rows`, 2 per layer) folded with them.
- The router's mat-vec and top-k in one kernel (about 0.2 ms).
- Qwen3.6 35B's last layer, whose tail ends in the output norm instead of the next layer's norm, so 116 does not
  take it.
- Patch 116's own bit-identity on b12973 (its header keeps NOT YET RE-VERIFIED for that): the text and KL figures
  above compare images that both carry 116.
