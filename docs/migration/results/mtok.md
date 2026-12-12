# MT: the 2-4 token verify batch of speculative decoding (patches 176-177)

## Result

Measured 2026-12-12 on the RX 590, headless. Branch perf-mtok (from perf2 b3349e0: main plus patches 170, 175 and the
ROCclr cache-maintenance change of [launch.md](launch.md), on the R6 base). Image `mt-ollama:fin` = febf619937e8,
built from that branch with patches 176 and 177 (markers checked in both trees). Reference image
`rocm-gfx803-ollama:perf2` = 8f471ef813a6 (the same without 176-177).

A speculative decoder (Qwen3.5 9B's and Qwen4 35B's MTP heads, Gemma 4's drafter) checks its drafted tokens with one
batch of 2-4 tokens through the target model. On gfx803 that batch cost much more than its products: patch 156 made
the 2-column mat-vec only about 1.1x the 1-column one, but the batch lost the one-token fusions and kernels, so it
launched more and slower kernels. Two patches make it cheaper, both with bit-identical output:

| patch | what | helps | switch |
|---|---|---|---|
| 176 gcn4-mmvq-fusions-2-4-columns | a residual or bias add in the mat-vec epilogue, and patch 122's shared-input group, also at 2-4 columns | every model's verify batch, every mmvq quant type (the add); layers that read one input through several q4_K / q6_K products, i.e. the Gated DeltaNet projections of Qwen3.5 9B, Qwen3.6 35B, Qwen4 35B (the group) | `GGML_CUDA_GCN4_MMVQ_FUSE_COLS=0`, `GGML_CUDA_GCN4_MMVQ_GROUP_COLS=0` |
| 177 gcn4-mmvq-moe-paired-dot | patch 156's paired 24-bit dot products in the small-batch MoE expert kernel (mul_mat_vec_q_moe) | every MoE model with q4_K / q5_K / q6_K experts (Qwen4 35B, Qwen3.6 35B, Gemma 4's gate/up experts) when a batch of a few tokens goes through the experts | `GGML_CUDA_GCN4_MMVQ_MOE_PAIRS=0` |

Generation with MTP on Qwen3.5 9B is 2.5% faster at every depth, Qwen4's and Gemma 4's speculative paths up to
1.8%; without speculative decoding nothing changes. The defaults are decided again under Speed: Gemma 4's drafter
and the 9B's MTP head stay off, Qwen4's MTP head stays on.

## Speed

Through Ollama (Gemma 4 26B A4B 64k, Qwen3.5 9B 32k, Qwen3.6 35B 32k) and the Qwen4 start script, the shipped tags'
settings, generation in tok/s: short = mean of the six greedy answers, then after a 2k and after an 8k prompt. Two
rounds, the image order swapped in the second, each run started at a load average of at most 4, headless (64 MiB
held). Speculative decoding on = `draft_num_predict 1` per request (Ollama) or `DRAFT=1` (Qwen4); off = 0.

| model | speculative | perf2 short / 2k / 8k | with 176-177 | change |
|---|---|---|---|---|
| Qwen3.5 9B | MTP on | 48.92 / 43.53 / 48.69 | 50.12 / 44.59 / 49.90 | +2.5 / +2.4 / +2.5% |
| Qwen3.5 9B | off | 36.35 / 35.73 / 34.70 | 36.30 / 35.77 / 34.73 | level |
| Qwen4 35B A3B | MTP on | 33.27 / 35.14 / 33.25 | 33.30 / 35.70 / 33.41 | +0.1 / +1.6 / +0.5% |
| Qwen4 35B A3B | off | 29.67 / 32.56 / 30.00 | 29.67 / 32.70 / 29.91 | level |
| Gemma 4 | drafter on | 38.12 / 39.02 / 39.45 | 38.56 / 39.73 / 39.94 | +1.2 / +1.8 / +1.2% |
| Gemma 4 | off | 36.22 / 41.59 / 40.27 | 36.23 / 41.59 / 40.24 | level |
| Qwen3.6 35B | none (one round) | 40.67 / 45.76 / 44.41 | 40.56 / 45.52 / 44.27 | level |

Prompt reads are level on the 9B, Qwen4 and the 35B (2k: 272.1 / 399.5 / 600.2 tok/s with the patches, 272.3 /
398.0 / 600.9 without). Gemma 4's 2k reads in these runs averaged 454.1 tok/s with the patches against 460.7
without (four headless runs each). A separate check of the same images, two rounds in rotating order, read 462.6
with the patches, 463.6 without, and 463.9 with the patches switched off by their environment variables (8k:
415.3 / 415.2 / 414.5): the difference is within the run-to-run spread.

On Gemma 4 and Qwen4 the gain is small because their verify pass's extra time is mostly CPU-side experts and short
gaps, which these patches do not touch; in llama-server A/B runs of the same libraries (mean of six answers, two
rounds) neither moved beyond the run-to-run spread.

Beside 950 MiB of held VRAM (a desktop's share), one run per image, speculative decoding on:

| model | perf2 short / 2k / 8k | with 176-177 | free VRAM at peak |
|---|---|---|---|
| Qwen3.5 9B | 48.92 / 43.78 / 48.98 | 50.23 / 44.70 / 49.89 | 91 / 90 MiB |
| Qwen4 35B A3B | 31.71 / 33.61 / 30.93 | 31.83 / 34.01 / 31.08 | 432 / 431 MiB |
| Gemma 4 | 35.34 / 35.94 / 36.24 | 35.54 / 35.96 / 36.23 | 615 / 610 MiB |

The patches use no VRAM of their own (same compute buffers, same list-cache sizes at the same fit target).

### The speculative defaults, decided again

Speculative decoding ships on where it is faster or equal at every depth, headless and beside the desktop:

- **Gemma 4's drafter stays off.** With 176-177 it gains 6.4% on short answers but still loses 4.5% after a 2k
  prompt and 0.7% after 8k (without the patches: +5.2 / -6.2 / -2.0%). The rest of its verify pass is the
  one-token fusions it does not take at two tokens (163, 164 and the gate/up + GLU) and CPU-side experts.
- **Qwen3.5 9B's MTP head wins at every depth** (on against off with the patches: +38% short, +25% after 2k, +44%
  after 8k; prompt reads -7%), but beside 950 MiB of desktop VRAM it peaks with 90 MiB free. The head's first long
  prompt adds a step of about 400 MiB that the fit does not plan ([dft2.md](dft2.md)); until the fit counts it, a
  larger desktop would run the card out of memory, so the 9B tag keeps `draft_num_predict 0`.
- **Qwen4's MTP head stays on** (+12% short, +9% after 2k, +12% after 8k, prompt reads -9 to -10%; 431 MiB free
  beside the desktop).

## How it was found

rocprofv3 kernel traces of llama-server on the reference image, greedy, 300 tokens of a short chat answer, with the
MTP head or drafter drafting one token (`--spec-draft-n-max 1`, the setting the start scripts use). A step is the
interval between two target LM-head products; it splits at the drafter's last kernel into draft and verify.

- Qwen3.5 9B (all on the card): a plain token 28.97 ms, 616 kernels. MTP step: draft 4.83 ms (71 kernels), verify
  34.56 ms (1,064 kernels). The verify's 2-column products cost only 1.09x the 1-column ones (patch 156); the rest was
  about 450 more kernels than a plain token: every attention and MLP output projection plus a separate residual-add
  kernel, each Gated DeltaNet layer's four projections of one input as four launches plus a bias add (the one-token
  path runs them as one group, patch 122), the gate/up + GLU as three kernels, and the recurrent layers' replay
  operations (state gathers, concat, transpose, convolution), about 1.2 ms.
- Qwen4 35B: plain token 47.05 ms (2,035 kernels); verify 61.34 ms (2,456 kernels), draft 5.13 ms. Of the 14.3 ms the
  verify adds: CPU-side experts +6.9 ms (the union of both tokens' experts, near the memory-read floor), card time
  +5.3 ms, gaps +1.7 ms. On the card the experts' small-batch kernel took 2.4-3.1x the one-token kernels.
- Gemma 4 with its drafter: verify 54.05 ms against a 41.9 ms plain token; the extra is CPU-side experts (+3 ms), short
  gaps (+3 ms) and +417 kernels (Gemma's one-token fusions 122, 163, 164 and the GLU do not run at 2 tokens).

All column limits sat in `should_fuse_mul_mat_vec_q` / the mat-vec launcher (`dst->ne[1] != 1`), and in patch 122's
group matcher (`mm->ne[1] != 1`). The dense mat-vec kernel already carries a fused bias / add per column.

With 176 and 177 the same 9B trace gives a verify of 33.24 ms and 912 kernels (from 34.56 ms and 1,064), the draft
unchanged, and the same tokens (greedy text identical). In the Qwen4 trace the expert kernels take 13% less time
(q4_K 26.8 -> 23.3 us per call on average, q6_K 55.3 -> 47.6); per expert the two-token kernel now costs about what
two one-token kernels cost.

## What did not pay

- **Gate/up + GLU at 2-4 columns.** Fused the upstream way (one thread dots both matrices) it doubles a thread's
  registers: q4_K at two columns went from 62 to 116 VGPRs, the waves per SIMD halve, and the fused kernel took 365 us
  where the two separate products took 2 x 142 us. Giving the gate product its own warp kept 64 VGPRs (302 us against
  2 x 142 us plus the GLU kernel), but end to end it measured no faster (Qwen3.5 9B MTP, mean of 6 answers, 2 rounds:
  50.9 tok/s without it, 50.8 with it) and it changes the summation order. It stays at one column.
- **Register hints.** `amdgpu_waves_per_eu` on the fused kernel was ignored by the compiler, and a minimum-blocks
  launch bound forced spills.
- **Reading an expert once when both tokens chose it** (the next step for 177): at most about 1% of a Qwen4 verify
  step (the card's expert kernels are 3.5 ms of it), not attempted.
- **Recurrent replay operations** (Qwen3.5 family: gathers of the pending inputs, concat, transpose, convolution): about
  1.2 ms of a 9B verify step and 2.4 ms of a Qwen4 one. A fused replay path is the largest remaining card-side item
  of the verify step for those models; it is a graph and kernel change for that model family, not done here.

## Verification

On the image `mt-ollama:fin`, against the same image without 176-177 (`perf2`) where a comparison applies; no GPU
message in the kernel log during any step.

- test-backend-ops: MUL_MAT 2845/2845, MUL_MAT_ID 1099/1099, FLASH_ATTN_EXT 4466/4466, 4858/4858 with two-token
  eval cases, 6517/6517 with fully masked rows, the newer fusion cases 363/363 (all equal to perf2's counts). With
  the cases of `patches/ollama/unapplied/176-177-test-cases.patch` (MUL_MAT_ADD with q4_K and q6_K, MUL_MAT_FUSION at
  1-4 columns, MUL_MAT_SHARED_INPUT at 1-4 columns, MUL_MAT_ID and MUL_MAT_ID_FUSION with q4_K / q5_K / q6_K experts
  at 1-4 tokens): 1985/1985 for MUL_MAT_FUSION, MUL_MAT_SHARED_INPUT, MUL_MAT_ADD and MUL_MAT_ID_FUSION on the
  image's library, 3115/3115 with MUL_MAT_ID added (development build of the same source).
- KL divergence against the CPU backend, the same digits with and without the patches: Qwen3.6 35B (q8_0 cache,
  `-ub 1`) 0.005219; Gemma 4 chat stream `-ub 1` 0.028398, `-ub 2` 0.029520; Qwen3.5 9B default batch 0.003779,
  `-ub 2` (the MTP verify batch) 0.003792; Qwen4 with its shipped settings (`-ub 1`, q8_0 cache, expert list) and
  the MoE cache pinned to 4,600 MiB 0.014737. Left to the fit, Qwen4's list cache comes out 1.7 MiB smaller with
  the patches (their code is larger), which moves the figure to 0.014220 against 0.014305 (one standard error is
  0.0014); at a fit target one MiB lower, 0.014375.
- Greedy text: identical with and without the patches (11 of 11 answers) in 12 of the 13 pairs of speed runs. In the
  thirteenth, a Gemma 4 run without the drafter, the fit target came out 4 MiB lower (844
  against 848 MiB: the desktop measure varies by a few MiB), the cache held 4 MiB more experts, and 3 of 11 answers
  changed to coherent alternatives; that run differs in the same 3 answers from the first round of the same image.
- The two-column fusions fire: in a rocprofv3 trace of Qwen3.5 9B with MTP the verify pass ran 912 kernels
  instead of 1,064 (q4_K two-column launches 216 -> 112 per pass, q6_K 33 -> 17, separate add kernels
  112 -> 48, and 32 grouped launches), at 33.24 ms instead of 34.56 ms, with the same tokens.
