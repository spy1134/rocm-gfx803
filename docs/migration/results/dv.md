# DV: the fused decode norms for the 2-4 token verify batch (patch 196)

## Result

Measured 2026-12-20 on the RX 590. Branch perf-dv (from main 1939143: the shipped image's patch set through 192).
Image `dv-ollama:cand` = 366bd3e79d08, built by `Dockerfile-Ollama` from that branch (marker checked). Reference
image `rocm-gfx803-ollama:latest` = cc149943da2e (the same without 196).

A speculative decoder checks its drafted token with one batch of two tokens through the target model (Gemma 4 26B-A4B
with Google's assistant drafter; Qwen4 35B-A3B and Qwen3.5 9B with their MTP heads; Ollama and `start-qwen4.sh` draft
one token per step). On gfx803 each dispatch leaves the card idle for a few microseconds, so a batch that launches
more kernels than a one-token step pays for them even when their work is tiny. The fused norm kernels at the end of
each layer (116 for Qwen3.5/3.6, 163 and 164 for Gemma 4) matched only one row; the verify batch ran them unfused.

| patch | what | helps | switch |
|---|---|---|---|
| 196 fused-decode-norms-2-4-rows | 116, 163 and 164 for 1-4 rows, one block per row; prompt batches (more than 4 tokens) keep the unfused graph, so the compute buffer the fit plans for is unchanged | Gemma 4's drafter verify (290 fewer dispatches per step); the same tail on any Qwen3.5/3.6 MoE layer at 2-4 tokens | `GGML_CUDA_FUSED_NORMS_ROWS=1` (one token only) |

Output is bit-identical to the reference image: same KL divergence digits at `-ub 1` and `-ub 2` on every model, same
greedy texts. Gemma 4 with its drafter on generates 2.7-3.5% faster than on the reference image; nothing else
changes. The drafter now wins in 11 of the 12 depth/desktop cells of the decision rule ([dft2.md](dft2.md)) and
loses 2.0% in one (64k after a 2k prompt beside a 950 MiB desktop), so it still ships off; before 196 it lost
4.9-8.1% after a 2k prompt.

## Where the verify batch's time goes

rocprof traces through llama-server, one drafted token per step, chat prompts, headless (`out/pf-*`, analysed per
window between host syncs). Per step: wall time, GPU busy time, kernels launched.

| model | step | wall | GPU busy | kernels |
|---|---|---|---|---|
| Gemma 4 64k | plain token (no drafter) | 33.1 ms | 15.0 ms | 967 |
| Gemma 4 64k | verify, reference image | | | 1,318 |
| Gemma 4 64k | verify, 196 | 48.0 ms | 18.9 ms | 1,028 |
| Gemma 4 64k | drafter step | 4.2 ms | 2.6 ms | 98 |
| Qwen3.5 9B | plain token | 28.8 ms | 25.6 ms | 615 |
| Qwen3.5 9B | verify (2 tokens) | 33.1 ms | 29.2 ms | 912 |
| Qwen3.5 9B | MTP draft step | 4.6 ms | 3.4 ms | 67 |
| Qwen4 35B-A3B | verify (2 tokens) | 55.6 ms | 28.5 ms | 2,434 |
| Qwen4 35B-A3B | MTP draft step | 3.9 ms | 1.8 ms | 157 |

(The reference image's Gemma verify ran while the CPU was loaded; only its kernel count is used.)

- **Gemma 4.** With 196 a verify step launches 61 kernels more than a plain token (the GLU of the 30 dense MLPs at
  two columns; fusing it gained nothing in [mtok.md](mtok.md)). The rest of its extra time is the CPU's half: the
  union of both tokens' experts in the layers whose experts sit in system RAM (gaps of about 22 ms against 12.5 ms
  for one token, memory-bound), and about 2.4 ms of host synchronisation around the soft-capped logits and the
  output norm. The GPU's own work grows by 3.9 ms (two-column mat-vecs about 1.2x one column, attention +0.4 ms).
- **Qwen3.5 9B.** The 2-column mat-vecs take 24.8 ms against 23.0 ms for one column (patch 156). The other ~300
  extra kernels are the Gated DeltaNet's replay path at two tokens (get_rows, concat, transpose, ssm_conv and copies
  of the conv state, 1.1 ms of kernels plus their gaps), where one token takes the fused conv step of patch 115.
  196 does not change the 9B (dense FFN: no MoE tail).
- **Qwen4.** Half of the verify step's wall time is idle card time while the CPU runs the experts in system RAM.
  Qwen4's layer tail (MoE + shared expert, then the hyper-connection post op) is not the pattern 116 matches, at any
  batch size.

## Correctness

- test-backend-ops against the CPU, new cases (MOE_TAIL_POST_NORMS, ATTN_OUT_NORMS, MOE_TAIL_NORM at 1-5 tokens,
  with the other fused-norm cases) 251/251, the same with `GGML_CUDA_FUSED_NORMS_ROWS=1` 251/251; MUL_MAT
  2845/2845, MUL_MAT_ID 1099/1099, the mat-vec fusion groups 1985/1985 (library build); the image's own test
  binary 195/195.
- KL divergence against the CPU, candidate and reference image, digits identical in every pair:

| model, stream | `-ub 2` | `-ub 1` |
|---|---|---|
| Gemma 4 chat format, q8_0 cache | 0.032920 (max 18.959072, same top 97.019%) | 0.028398 (max 15.180973) |
| Qwen3.6 35B text, q8_0 cache | 0.005550 | 0.005219 |
| Qwen3.5 9B text | 0.003792 | 0.003779 |
| Qwen4 35B-A3B, pinned list | | 0.012304 (same top 96.471%) |

  The Gemma `-ub 2` KLD of the Dockerfile image equals the library build's.
- Greedy texts through Ollama / `start-qwen4.sh`, candidate against reference, 11 of 11 identical on each of Gemma 4
  64k with the drafter on, Qwen3.5 9B with MTP on, Qwen3.6 35B, Qwen4 with MTP on.

## Speed

Through Ollama (the shipped tags' settings) and `start-qwen4.sh`, generation in tok/s: short = mean of the six
greedy answers, then after a 2k and after an 8k prompt. Each run started at a load average of at most 4; runs during
which the load went above 6 (two, overlapping a build) and one run with an isolated slow reply after the 2k prompt
(h 32k off, 37.3 against 43.6 in its other rounds) are left out. Desktop: s = 950 MiB held by another process (the
stand-in for a desktop session), h = headless (64 MiB held).

**Gemma 4's drafter, decision rule** (on = `draft_num_predict 1` per request; candidate image; rounds 2-4 per cell):

| desktop, context | drafter off: short / 2k / 8k | drafter on | change | reads 2k / 8k off, on |
|---|---|---|---|---|
| s, 64k | 34.46 / 39.30 / 38.11 | 37.05 / 38.50 / 39.67 | +7.5 / **-2.0** / +4.1% | 459.9 / 413.0, 457.6 / 412.8 |
| s, 32k | 35.70 / 41.73 / 40.42 | 39.49 / 42.15 / 42.98 | +10.6 / +1.0 / +6.3% | 427.4 / 390.9, 425.7 / 389.2 |
| h, 64k | 36.58 / 41.95 / 40.69 | 40.45 / 44.03 / 43.64 | +10.6 / +4.9 / +7.3% | 458.0 / 411.9, 453.9 / 411.1 |
| h, 32k | 38.45 / 43.61 / 42.13 | 42.62 / 44.50 / 46.60 | +10.9 / +2.0 / +10.6% | 431.6 / 392.2, 430.9 / 388.5 |

The losing cell is steady: four clean runs with the drafter on read 38.42-38.53 after the 2k prompt, three without
39.09-39.68. On the shipped image before 196 the same cells were -8.1% (s, 64k, after 2k) and -4.9% (h, 64k, after
2k) ([dft2.md](dft2.md)). Beside a desktop the drafter's fit pad (about 457 MiB) comes out of the 64k tag's expert
list, so more experts run from RAM, and a verify batch reads the union of two tokens' experts there.

**Candidate against reference**, beside 950 MiB, one run each, back to back:

| model | reference short / 2k / 8k | candidate | change |
|---|---|---|---|
| Gemma 4 64k, drafter on | 35.83 / 37.13 / 38.11 | 36.95 / 38.42 / 39.15 | +3.1 / +3.5 / +2.7% |
| Qwen4 35B-A3B, MTP on (76% accepted) | 32.03 / 33.45 / 31.55 | 31.91 / 33.36 / 31.53 | level |
| Qwen3.5 9B, MTP on | 49.95 / 44.67 / 49.87 | 49.74 / 44.76 / 50.09 | level |
| Qwen3.6 35B | 39.68 / 45.67 / 44.42 | 39.35 / 45.38 / 43.90 | -0.8 / -0.6 / -1.2% (one run) |

Qwen3.6 35B runs no batch of 2-4 tokens here (no drafter, one-token decode, prompts of hundreds of tokens), so its
graph is the reference's; the difference is run-to-run spread. Prompt reads are unchanged in principle (batches
above 4 tokens keep the reference graph): Gemma 4 2k / 8k 453.3 / 401.0 against 461.9 / 413.7 in this pair, but
457.6 / 412.8 as the mean of the candidate's four drafter-on rule runs. Peak VRAM is the same in every pair (Gemma
4 64k drafter on 7,564 MiB, Qwen4 7,692, 9B 7,628, 35B 7,595).

## Leads

- **Gated DeltaNet replay at 2-4 tokens** (Qwen3.5 9B, Qwen3.6 35B, Qwen4): the verify batch replays the conv state
  through get_rows / concat / transpose / ssm_conv / copy, about 300 kernels and 1.1 ms of kernel time per 9B verify
  step that the one-token conv step (115) does in one kernel. A conv-step fusion for 2-4 tokens is worth an
  estimated 3-4% on the 9B with MTP.
- **CPU experts of a verify batch** (Gemma 4, Qwen4): the union of two tokens' experts is read from RAM once per
  layer; at memory bandwidth that is close to 2x a token's expert bytes. Only a larger hot list (fewer experts in
  RAM) shrinks it.
- **Gemma 4's drafter beside a desktop at 64k**: the one losing cell of the rule. The fit pad for the drafter
  (about 457 MiB) shrinks the expert list; trimming the pad further or keeping a few of the most used experts on
  the card for the verify batch would decide it.
- **Gemma's drafter head**: its lm_head is the full 262,144-row vocabulary (about 1.25 ms of a 4.1 ms draft step).
  Patch 158's vocabulary prefix does not transfer: Gemma's token ids are not frequency-ordered (76% of chat tokens
  have an id below 98,304, 61% of code tokens).

## Compatibility

196 reads only the outputs of the MoE weighted sum. It does not touch patch 159's fixed expert tables (1-4 tokens)
or the handling of an expert id of -1, so a change that extends the tables or adds -1 handling to the matrix kernels
leaves it as it is.
