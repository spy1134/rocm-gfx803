# Baseline: the ROCm 6.4.4 stack on the RX 590

Reference results of today's images, measured 2026-11-29/30 on the card, for the gates of every later phase. Commands,
logs and the history of the run are in `migration/results/phase0.md`; raw logs, saved tensors and texts are under
`workspace/baseline-6.4.4/` in the main working tree. Each stage reruns with `migration/phase0/{base,llm,comfy}.sh
IMAGE OUT`.

## Conditions

| | |
| --- | --- |
| Images | `rocm-gfx803:rocm6.4.4` f0acfa35d7f8, `rocm-gfx803-comfyui:latest` 7c3a1bf01009, `rocm-gfx803-ollama:latest` 2e53cc14d817 |
| Host | kernel 6.18.57-3-lts-vcefix, Ryzen 7 2700X, 64 GB DDR4-2800, RX 590 8 GB at PCIe 3.0 x16 |
| Desktop | none (greeter only): 15-19 MiB of VRAM in use before every step |
| Card | memory clock pinned (power profile `manual`, mclk 2100 MHz), CWSR on |
| Memory | THP `always`, defrag `madvise`, `vm.compaction_proactiveness` 20, no swap |
| GPU faults | none in the kernel log for the whole run |

## Base image: libraries and PyTorch

| Check | Result | Time |
| --- | --- | --- |
| `rocminfo` KERNEL_DISPATCH agents | 2 (CPU + gfx803) | 2 s |
| `verify.py` | all checks passed | 11 s |
| `shim_alpha0_check.py` | pass, 0 failing | 5 s |
| `shim_equal.py` (46 GEMMs) | saved as the reference `base/shim_equal.pt`; 44 of 46 bit-identical to the 2026-10-04 file (see below) | 9 s |
| `probe_rocblas.py --max-n 64 --reps 6` | all 511 cases pass | 5 s |
| same, `CLR_GFX8_TC_INVALIDATE=0` | stops at case 225 (`sgemm_strided_batched` m=n=k=8 b=4, err 0.9413), as required | 5 s |
| `linalg_check.py` | 204/204 in three runs; 60 cases skipped (cholesky, lstsq: no MAGMA) | 9 s each |
| `rocprim_ops_check.py` | 118/118 | 10 s |
| `topk_check.py` (ComfyUI image) | 798/798; HF warpers 150/150 | 8 s |
| `eigh_batched_check.py` 33x4 x300, 31x8 x40, 34x8 x40 | 0 bad in each; worst residual 1.5e-6 / 2.0e-6 / 1.7e-6 | 5-6 s |
| `rocsparse_csrsort_check.cpp` | exit 0 (0 wrong rows) | 23 s |
| `rocprim_merge_sort_repro.hip` | exit 0 | 10 s |
| `sparse_coalesce_check.py`, `softmax_smem_check.py` | 0 failing | 5 s |
| `torchvision_ops_check.py` | bad=0 | 6 s |
| `libtest.py` fft, stft, rand, sparse, vision | bad=0 each | 5-26 s |
| `bn_bwd_driver.sh` (MIOpenDriver BN backward, -V 1) | every verification passed | 23 s |
| `blas4.py` (speed reference) | fp32 / fp16 TFLOPS: 2560x8192x320 and four more shapes, log `base/blas4.log`; largest shape 10240x512x1280 fp32 4.08, fp16 4.88 | 7 s |
| correctness suite `run_all.sh` | 25/25 sweeps pass (op sweeps 15, conv solver sweeps 10); `groupnorm_sweep` counts 2 "WRONG" that are MIOpen's "No solver found" on two boundary shapes, which the sweep treats as expected | 91 s (+68 s build) |
| tc-staleness `loadpaths.hip` | invalidate on: 0 stale reads in every row. Off: stale reads only for buffer loads with bit 27 clear (vector 999/1000, scalar 989/1000), the expected pattern; the program exits 1 because the off leg found stale reads | 10 s |
| tc-staleness `probe.py`, `soak.py` | clean | 5 s, 15 s |
| OpInfo `test_compare_cpu`, fp32 | 584 ok, 94 skip, 11 xfail, 2 ERROR | 576 s |
| OpInfo fp16 sweep | 501 ok, 130 skip, 54 FAIL, 8 ERROR, 1 DIED | 104 s |

**`imgvalidate.sh rocm-gfx803:rocm6.4.4`** (340 s, `base/imgval/logs/`): dispatch agents 2; `verify` all checks
passed; `ms3` 480 checks 0 anomalies; `ms4` 960 / 0; `ms2` 480 / 0; `conbrace` 0 anomalies; `xprobe` 60 trials 0;
`pinned` 60 trials 0; `graph` 120 checks 0; rocBLAS staleness probe invalidate on ALL OK, off WRONG at m=n=k=8 b=4
(required); fp16 GEMM/conv sweep 27/27, same with the shim's takeover off 27/27; triton canary skipped (the image has no
triton); `torch_op_suite` 118 PASS, 0 BAD, 0 NONFINITE, 0 ERROR; kernel log 0 resets.

**shim_equal.** The two cases that differ from the 2026-10-04 reference (`workspace/scratch/fp16/eq_image.pt`) are
`s mm 1x77x1000 ta0 tb1` (818 of 1000 elements differ, max abs 9.5e-6, max rel 3.5e-7) and `s mm 1x77x1000 ta1 tb1`
(855 of 1000, max abs 9.5e-6, max rel 3.1e-7): one-row products with B transposed. The SGEMM shim's small-n kernel
(added 2026-10-11, after that reference) takes these shapes and sums in a different order; its verification then
recorded the same "44/46, 2 n=1 cases 3e-7". Both files are kept. Later phases compare against
`base/shim_equal.pt` (today's image), bit for bit.

**OpInfo failures by operator.** Both lists are identical to the run of 2026-10-25.

- fp32, unsupported: `linalg_cholesky`, `linalg_cholesky_ex` (need MAGMA, which this PyTorch is built without).
- fp16, unsupported or harness error (9): `sparse_mm_reduce` (no SparseCsrCUDA kernel); `jiterator_unary`,
  `jiterator_binary`, `jiterator_binary_return_by_ref`, `jiterator_4inputs_with_extra_args`,
  `jiterator_2inputs_2outputs` (jiterator is not available on ROCm: internal assert in the HIP guard);
  `_softmax_backward_data` (Half passed to a Float-only path by the sweep); `__rsub__` (comparison helper
  TypeError); `nonzero_static` (process died; cause not determined).
- fp16, not comparable with the CPU (24): random sampling or uninitialized output: `bernoulli`, `cauchy`,
  `exponential`, `geometric`, `log_normal`, `multinomial`, `normal`, `normal_in_place`, `normal_number_mean`,
  `uniform`, `rand_like`, `randn_like`, `randint_like`, `nn_functional_dropout`, `dropout2d`, `dropout3d`,
  `alpha_dropout`, `feature_alpha_dropout_with_train`, `nn_functional_rrelu`, `fractional_max_pool2d`,
  `fractional_max_pool3d`, `empty_like`, `new_empty`, `new_empty_strided`.
- fp16, indices differ from the CPU (3): `sort` (values match, indices differ), `argsort` (49% of indices),
  `mode` (index output). Ties among fp16 values are the suspected reason; not confirmed.
- fp16, wrong result against the CPU, not triaged (27): `as_strided_partial_views`; float-to-integer casts `byte`,
  `char`, `int`, `long`, `short` (sample 14, out-of-range and non-finite inputs); `div_trunc_rounding` (1 of 812);
  `matrix_exp` (NaN); `nan_to_num`; `nextafter`; `round_decimals_3` (inf); `mvlgamma_mvlgamma_p_3`, `_p_5` (inf near
  the pole); `nn_functional_soft_margin_loss` (inf); `nn_functional_hardsigmoid` (NaN); `binary_cross_entropy_with_logits`
  (one scalar 0.27 vs 0.49); `conv_transpose2d`, `conv_transpose3d` (1 element each, 0.05-0.07); `scaled_dot_product_attention`
  (64 of 96, sample 2); `multi_head_attention_forward`; `native_batch_norm`, `_native_batch_norm_legit` (saved-statistics
  output has shape [2] where the CPU returns [0]); `fft_fft2`, `fft_hfft`, `fft_hfft2`, `fft_rfft2` (1-3 elements,
  0.02-0.1); `linalg_multi_dot` (1 of 4, abs 18 at rel 1e-2).

## ComfyUI image: convolutions, UNet, SDXL, training

| Check | Result | Time |
| --- | --- | --- |
| `conv_check16.py base fp16` | 0 bad; forward total 20.0 ms, input-gradient total 20.5 ms | 101 s |
| `conv_check16.py base fp32` | 0 bad; 28.4 ms / 25.8 ms | 122 s |
| `gfx803_unet_check.py --ckpt SD15/v1-5-pruned-emaonly` | stage 1: 0 ops failing; stage 2: 0 failing GPU runs | 148 s |
| `attention_check.py` | pass, 0 failing | 17 s |
| `attention_train_check.py` | pass | 7 s |
| SD 1.5 UNet step (`unet_breakdown.py`, 512 px, CFG batch 2, gfx803 attention node) | 343.1 ms per step | 115 s |

The attention checks and the UNet step load `libgfx803_attn.so` and its siblings, which are build products git does
not track; the drivers read them from the main tree's `tools/`. Without the library the UNet step falls back to
ComfyUI's attention and reads 392.2 ms.

**SDXL** (`sdxl.py`): Pony Diffusion V6 XL, 1024 x 1024, 20 euler steps, normal schedule, CFG 7, seed 42, fp16-fix
SDXL VAE; ComfyUI with the image's command line (`--lowvram --use-split-cross-attention --fp16-vae`) and the gfx803
attention node; fresh MIOpen database; cache dropped and models unloaded between runs.

| Run | Wall | Sampling | Latent md5 (float32, 1x4x128x128) | Image pixels md5 |
| --- | --- | --- | --- | --- |
| run0 (fills the MIOpen database) | 265.9 s | 127 s / 20 steps | 987e2a6eb9e71c079f1ee5633ccdb42a | a1e9f5d8935a7ae02f415bde2652c0b5 |
| run1 | 73.3 s | 56 s, 2.8 s per step | 987e2a6eb9e71c079f1ee5633ccdb42a | a1e9f5d8935a7ae02f415bde2652c0b5 |
| run2 | 99.3 s | 56 s, 2.8 s per step | 987e2a6eb9e71c079f1ee5633ccdb42a | a1e9f5d8935a7ae02f415bde2652c0b5 |

Peak whole-card VRAM 7,185 MiB. The three latents and images are bit-identical (max abs difference 0), so the
tolerance a later build is held to is the numerical one of its own change; there is no run-to-run noise on this
stack. Latent mean 0.325784, std 4.603357. Files: `comfy/sdxl/out/` (images, `latents/`), `comfy/sdxl/hashes.txt`.

**LoRA training** (`train_ab.sh`, SD 1.5, Sherlock data, 512 px buckets, batch 1, gradient accumulation 4, fp16, dim 8,
20 steps):

| Run | Steps 10-20 | Steps 5-20 | Final avr_loss | Peak VRAM |
| --- | --- | --- | --- | --- |
| cold: empty MIOpen user database | 6.90 s/step | | 0.200 | 3,745 MiB |
| warm: database from the cold run | **2.60 s/step** | 2.53 s/step | 0.192 | 3,522 MiB |

Later phases compare against the warm figure, measured the same way (a first run fills the database, the second is
timed). In the cold run, each new bucket shape costs a MIOpen kernel search of 50-100 s; steps without a new shape
take about 2.5 s. The long-recorded ~2.47 s/step was taken over steps 5-20; over that window this run reads 2.53, and
tqdm's one-second resolution allows about 0.07 s/step over 15 steps, so the two agree. The run of 2026-10-25 (same
window as here, steps 10-20) read 2.60. The per-step loss (TensorBoard `loss/current`) is noisy, 0.002-0.9 per step,
and differs between runs; the final running average lies in 0.19-0.20 (0.177 on 2026-10-25). Logs:
`comfy/train/runs-{cold,warm}/`, per-step tables `comfy/train_tb_loss_{cold,warm}.log`.

## LLMs: Ollama image (llama.cpp b11232 + patches up to 150)

**test-backend-ops** (all ops on ROCm0 against the CPU, the image's libggml): 16503/16503 pass (`llm/tbo.log`). A first
run the same night failed one case, `ADD_ADD(type=f16,type_addend=f16,ne=[64,5,4,3])` with error 1.03e-7 against a
limit of 1e-7 (`llm/tbo-run1.log`); the same case passed in the second run and in the full runs of 2026-10-09,
10-16 and 10-23. The test draws new random inputs each run, so this case sits at the edge of its tolerance.

**KL divergence against CPU logits** (`kld.sh`; references in `llm/ref/`). The CPU references are bit-identical
(md5) to the ones made on 2026-11-23 (Gemma) and 2026-11-15 (Qwen3.8 27B); the Qwen3.6 35B reference is new.

| Model and text | GPU run | Mean KLD | Same top token | PPL GPU / CPU |
| --- | --- | --- | --- | --- |
| Gemma 4 26B-A4B (heretic-ara i1-Q4_K_M), chat-format text 6 x 2048 | default batch | 0.012253 ± 0.001859 | 97.49% | 1.6564 / 1.6432 |
| | one-token decode (-ub 1) | 0.013736 ± 0.001499 | 97.36% | 1.6600 |
| | -ub 1, hot list (3,963 MiB of experts on the card) | 0.010364 ± 0.001011 | 97.74% | 1.6502 |
| Qwen3.6 35B-A3B (heretic Q4_K_M), plain text 2 x 2048 | default batch | 0.005327 ± 0.000234 | 97.21% | 3.9245 / 3.9217 |
| | -ub 1, hot list (5,151 MiB) | 0.005694 ± 0.000270 | 96.92% | 3.9154 |
| Qwen3.8 27B (UD-Q4_K_M), plain text 2 x 2048 | default batch | 0.001655 ± 0.000045 | 97.75% | 4.7630 / 4.7582 |
| | -ub 2 (MTP verify batch) | 0.001668 ± 0.000052 | 97.85% | 4.7749 |
| Qwen3.5 9B (Heretic Q4_K_M), plain text 2 x 2048 | default batch | 0.003833 ± 0.000117 | 96.48% | 5.5039 / 5.5003 |
| | -ub 2 (MTP verify batch) | 0.003786 ± 0.000103 | 97.07% | 5.5020 |

The hot-list figure depends on the hot budget, which follows free VRAM at load (here `LLAMA_ARG_FIT_TARGET=2200`).
The Gemma 4 text is chat-formatted, but in the reference file its turn markers are tokenized as plain text
(`<|turn>` = `<`, `|`, `turn`, `>`), not as control tokens: llama-perplexity of this stack does not parse them, although
its source carries the special-token change. The Gemma 4 figures above are therefore valid for that token stream only.
On the stream with control tokens, which is what a chat request produces, the same GPU libraries score 0.035110 against
a CPU reference made by llama.cpp b12734, with single tokens above 15 nats (`migration/results/b1.md` on
`llama-b12734`, sections 5 and 7). A later gate that uses this text states which stream it scores. Plain-prose
figures are not comparable with either.

**Greedy text and speed** (`llmbench.py`, `prompts.json`: six short prompts at 256 tokens (27B: 200), a 2k and an 8k
prompt at 128 tokens, each long prompt twice; thinking off; temperature 0, top_k 1, seed 1). Gemma 4 and Qwen3.6 35B
through Ollama (`start-ollama.sh` defaults, q8_0 KV cache, hot lists from `ollama/moe-hot`), two loads each; Qwen3.8
27B through the image's llama-server (32k, q8_0 KV), plain and with its MTP head (one drafted token).

| Model | Gen tok/s (short set) | 2k prompt read / gen | 8k prompt read / gen | VRAM loaded | Hot experts | Greedy-set md5 |
| --- | --- | --- | --- | --- | --- | --- |
| Gemma 4 26B :64k, load 1 | 31.32 | 450.6 / 33.45 | 398.5 / 32.63 | 7,934 MiB | 935 in 30 layers, 3,524 MiB | aaed2ac3d84b |
| Gemma 4 26B :64k, load 2 | 31.26 | 450.8 / 33.45 | 414.0 / 32.54 | 7,934 MiB | same | aaed2ac3d84b |
| Qwen3.6 35B :32k, load 1 | 36.19 | 596.9 / 37.97 | 568.3 / 37.94 | 7,807 MiB | 2,454 in 40 layers, 4,452 MiB | 8f5586045dad |
| Qwen3.6 35B :32k, load 2 | 36.12 | 589.5 / 38.00 | 568.3 / 37.85 | 7,807 MiB | same | 8f5586045dad |
| Qwen3.8 27B plain | 3.31 | 62.5 / 3.20 | 61.6 / 2.74 | 7,809 MiB | | b59f1286715d |
| Qwen3.8 27B MTP n1 (79% accepted) | 4.14 | 60.0 / 3.46 | 59.1 / 2.87 | 8,140 MiB | | 2bf65f4d4420 |
| Qwen3.5 9B plain, load 1 | 31.41 | 263.7 / 30.93 | 254.7 / 30.28 | 6,290 MiB | | 04e82b07516f |
| Qwen3.5 9B plain, load 2 | 31.46 | 264.3 / 31.05 | 255.1 / 30.36 | 6,241 MiB | | 04e82b07516f |
| Qwen3.5 9B MTP n1 (83% accepted) | 31.89 | 254.6 / 29.29 | 244.7 / 30.34 | | | f0ba4c61b463 |

Prompt sizes: 2,013 / 8,012 tokens (Gemma), 2,052 / 8,141 (Qwen). All 11 texts are identical between the two loads
of each Ollama model. Qwen3.8 27B with MTP gives text different from plain in 7 of 11 requests (the verify batch has
different numerics), coherent in both; compare MTP with MTP. The MTP run fills the card to 8,140 MiB. The Qwen3.5 9B rows (measured 2026-12-05 with `phase0/llm9b.sh`, same image, its llama-server, 32k, q8_0
KV; the model file carries its own MTP head) replace the 27B as the dense gate model, whose file is no longer kept;
the whole 9B runs on the card, so its rows measure GPU kernels and not the CPU. Its MTP head gains only 1.5%: a
verify batch of two tokens costs nearly two single-token passes on this stack. Texts and
timings: `llm/bench/<label>.json`; the md5 is of the JSON list of the six greedy texts.

## Missing or not measured

- `probe_rocblas.py`'s `NOFREE=1` control does not work with `tools/tc-staleness/_hip.py`: the docstring and README
  describe it, but only the scratch copy `workspace/scratch/par-1015/S/pad/_hip.py` implements it. Its run here
  failed at case 225 like the plain invalidate-off run.
- Triton canary: skipped, the image has no triton.
- No `test-backend-ops` built from the shipped image's own build tree exists; the binary used was built from the
  `p148dev` tree (same ggml 0.25.3 and ggml patches; patches 149 and 150 touch only libllama and common).
