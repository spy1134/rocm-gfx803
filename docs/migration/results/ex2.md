# EX2 result: three upstream llama.cpp changes ported (CPU MoE chunks, staged HIP uploads, reduced top-k calibration)

## Result

Measured 2026-12-16 on the `perf-ex2` branch. Image `ex2-ollama:cand` = 37a60b5cda22 (a test image): the shipped
perf3 image's tree (main 66b938c) plus the three ports below, on the R6 base. Gated against
`rocm-gfx803-ollama:perf3`.

| Patch | Upstream | What it does | Outcome |
|---|---|---|---|
| 187 | [#34600](https://github.com/ggml-org/llama.cpp/pull/34600) | the CPU's MUL_MAT_ID takes one-token expert products in 16 x 16 chunks from a counter instead of a static per-thread split | same bits; generation Gemma 4 +1.6%, Qwen3.6 35B +0.8%, Qwen 4 and Qwen3.5 9B level; kept |
| 188 | [#33482](https://github.com/ggml-org/llama.cpp/pull/33482) | synchronous uploads of 128 MiB or more from host memory go through pinned 1 MiB staging buffers | no measurable gain on this host; not kept |
| 189 | [#34752](https://github.com/ggml-org/llama.cpp/pull/34752) (draft) | opt-in `--moe-norm-cal`: with fewer experts per token than trained, the selected routing weights are divided by the trained top-k's sum | off by default and then the same graph; Qwen3.6 35B at 5 of 8 experts KLD 0.114 -> 0.062; Gemma 4 within error bars; kept |

## Gate: candidate against perf3

- test-backend-ops on the card against the CPU: MUL_MAT 2845/2845, MUL_MAT_ID 1099/1099, with the PK test binary
  2901/2901 and 1104/1104, FLASH_ATTN_EXT 4466/4466 and 4858/4858 (two-token cases), fusion groups 1985/1985, new
  ops 363/363. All equal to perf3.
- KL divergence against CPU logits, candidate and perf3 back to back with the same fit placement: identical digits.
  Qwen3.6 35B q8_0 cache `-ub 1` 0.005219; Gemma 4 chat text `-ub 1` 0.028398, `-ub 2` 0.029520; Qwen 4 with the
  cache pinned at 4600 MiB `-ub 1` 0.012304; Qwen3.5 9B 0.003779, `-ub 2` 0.003792.
- Greedy texts: 19/19 identical on Gemma 4 64k, Qwen3.6 35B, Qwen 4 and Qwen3.5 9B, in both rounds.
- Speed, headless, two rounds, image order swapped in the second, through Ollama (Gemma 4, 35B, 9B: Modelfile
  defaults) or `start-qwen4.sh` (Qwen 4, MTP on). Means of two rounds, tok/s:

| Model | Image | Generation (greedy set) | After a 2k prompt | After 8k | 2k read | 8k read |
|---|---|---|---|---|---|---|
| Gemma 4 64k | cand | 36.46 | 41.73 | 39.27 | 455.95 | 412.40 |
| | perf3 | 35.90 | 41.38 | 38.95 | 458.00 | 412.75 |
| Qwen3.6 35B | cand | 40.95 | 45.83 | 44.42 | 601.75 | 571.80 |
| | perf3 | 40.61 | 45.75 | 44.37 | 601.10 | 571.65 |
| Qwen 4 | cand | 33.78 | 35.56 | 31.81 | 362.00 | 362.10 |
| | perf3 | 33.62 | 35.62 | 31.80 | 363.20 | 362.15 |
| Qwen3.5 9B | cand | 36.23 | 35.79 | 34.62 | 279.65 | 272.45 |
| | perf3 | 36.27 | 35.77 | 34.67 | 280.55 | 272.40 |

Chat turns of 30, 100 and 300 tokens took the same time on both images (within 1%, Qwen 4's 100-token turn 1.7%
in one round).

## 187: CPU MoE products in dynamic chunks

In token generation each selected expert multiplies one token. Its chunk count (rows / 64) is then below
`nth * 4`, and the CPU split the expert statically: thread i computed its fixed slice of every expert and took
nothing else, so a thread slowed by an interrupt or a cold page held up the other seven at the end of each layer.
With the patch the expert is cut into 16 x 16 chunks that every thread takes from the expert's counter. Each output
value is still computed by the same dot product over the same rows, so the output is bit-identical. Larger batches
and the NUMA split are unchanged. `GGML_CPU_MMID_DYNAMIC_CHUNKS=0` restores the static split.

The switch in one image (dev libraries mounted into perf3, headless, two rounds), generation tok/s on/off: Gemma 4
36.47/36.42 against 36.10/35.97, Qwen3.6 35B 40.82/40.90 against 40.65/40.58. Texts are identical whenever the fit
gives the expert list cache the same size; Qwen 4's one mismatch came with a 1546 against a 1555 MiB cache.

The gain is in the models with experts in system RAM. Qwen3.5 9B runs on the card alone and is level.

## 188: staged uploads from host memory (not kept)

On HIP, an upload of 128 MiB or more from pageable memory would go through two alternating 1 MiB pinned buffers
instead of `hipMemcpyAsync` straight from the source. Upstream targets the pins that fail on a read-only file
mapping (each logs `amdgpu: init_user_pages: Failed to get user pages: -1`) and a hang when a large pinned range
exceeds the resident limit.

Measured with llama-server reading the model through mmap (`MMAP=1`) and with `--load-mode none`, patch on, patch
off (`GGML_HIP_STAGED_UPLOADS=0`) and the perf3 image:

| Model, load | Variant | Ready after | `init_user_pages` lines during load | during the prompt sets | 2k read |
|---|---|---|---|---|---|
| Qwen3.5 9B, mmap | on | 28.1 s | 4112 | 0 | 282.0 tok/s |
| | off | 28.0 s | 4908 | 0 | 283.6 tok/s |
| | perf3 | 28.2 s | 4908 | 0 | 281.8 tok/s |
| Gemma 4, mmap | on | 4.1 s | 3966 | 31665 | 445.6 tok/s |
| | off | 4.2 s | 4544 | 31665 | 445.2 tok/s |
| | perf3 | 4.2 s | 4544 | 31665 | 445.8 tok/s |
| Gemma 4, `--load-mode none` | on | 80.1 s | 0 | 0 | 458.8 tok/s |
| | perf3 | 79.5 s | 0 | 0 | 460.5 tok/s |

Round 1 is shown; round 2 gave the same line counts. Its load times follow the page cache (7-80 s for the same
file), and it overlapped a period of other CPU-heavy work on the host, so its timings are not quoted.

Only tensors of 128 MiB or more are staged, so the failed pins during a load drop by 13-16% and no more. The
31,665 lines while Gemma 4 runs come from later copies (expert uploads), which the patch does not touch. Load time
and prompt speed are the same. The shipped Modelfiles set `use_mmap false` and `start-qwen4.sh` reads the model with
`-lm none`, so the shipped configuration never takes this path. KFD queue evictions (`evicted_ms`) were 0 in most
runs and appeared in some runs of every variant, patch or not. The patch file is not part of the branch.

## 189: routing calibration for reduced top-k

Running a MoE model with fewer experts per token than it was trained with (`--override-kv
<arch>.expert_used_count=int:K`) saves the reads of the dropped experts. For the models here that keep most experts
in system RAM, generation is bound by those reads. Models that renormalize their routing weights over the selected
experts then give the survivors the whole weight mass, which inflates the MoE output. With `--moe-norm-cal` (env
`LLAMA_ARG_MOE_NORM_CAL`) the top-K probabilities are divided by the sum of the top-k_train probabilities instead
(Eq. 4 of "Watch Your Norms", arXiv 2612.13386). k_train is the expert count in the GGUF metadata, read without
`--override-kv`. A GGUF whose metadata was edited to the lower count (such as a `k5` tag's copy) records that count
as trained, so the calibration needs the original file plus the override. Shared experts are not scaled.

KL divergence against CPU logits at the trained top-k (8), on the card, q8_0 cache, list cache and fit target as
shipped, default batch:

| Model | K | Without | With calibration |
|---|---|---|---|
| Qwen3.6 35B-A3B (2 x 2048 tokens) | 8 | 0.005163 | (same graph) |
| | 6 | 0.052773 (PPL 4.170) | 0.031997 (PPL 4.016) |
| | 5 | 0.114046 (PPL 4.459) | 0.061924 (PPL 4.153) |
| Gemma 4 26B-A4B (6 chunks of chat text) | 8 | 0.040932 | identical digits |
| | 6 | 0.127657 | 0.125896 |
| | 5 | 0.175471 | 0.172394 |
| | 4 | 0.307376 | 0.314932 |

On the 35B the calibration removes 40-45% of the divergence at K 5 and 6. On Gemma 4 the change is within the error
bars (0.009-0.015).

The card computes the calibrated graph as the CPU does. Against CPU logits of the 35B at K 5 with calibration, the
card's K 5 with calibration gives 0.008877 (same top token 95.8%), the same order as K 8 card against K 8 CPU. The
card's uncalibrated K 5 gives 0.099349 against that reference. On Gemma 4 the same check cannot separate the two
(0.060 calibrated, 0.057 not), because the calibration moves the output less than the card differs from the CPU.
The 35B KL divergence runs overlapped a period of other CPU-heavy work on the host; that changes no digit, and no
timing from them is quoted.

The option is off in the shipped settings. Running the 35B at 5 or 6 experts with it is a speed option not measured
here: the Gemma 4 measurements of 2026-11-23/24 put 5 experts at +24% generation.
