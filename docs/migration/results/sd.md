# SD result: Qwen4 sparse attention, decode reads only the selected rows (patch 199)

## Result

Measured 2026-12-20 on the `perf-sd` branch, headless. Shipped image `rocm-gfx803-ollama:latest` = cc149943da2e
(patches up to 192); test library = the same llama.cpp tree plus patch 199, mounted over the shipped image's
`libggml-hip.so`; test image `sd-ollama:cand` = 513a6d204003 (main 1939143 + 199).
Model: Qwen4 35B-A3B Q4_K_M (uncensored build) with its MTP head, llama-server with `start-qwen4.sh PRESET=long`'s
arguments (128k context, q4_0 cache, `-b/-ub 1024`, MTP n1, expert list cache, `-lm none -lzm off`).

- Qwen4's full-attention layers attend through a lightning indexer that keeps 2,048 cache cells per query (plus a
  tail of up to 3); the graph marks that mask as sparse with `n_kv_max` = 2051. Patches 102/190's decode kernel still
  read every cache row. Patch 199 lists the rows the mask keeps and reads only those, so one attention call costs
  about the same at any depth: head 256, 8 query heads per K/V head, q4_0 cache, 131,072 rows: one token
  984 -> 88 us, two tokens (the MTP verify pass) 2,255 -> 141 us.
- End to end, generation deep in a 128k context: +10% at 64k deep, +21% at 98k and +27% at 127k (20.5 -> 26.0 tok/s), +6% at 8k and +3% at 32k. Prompt reads, the empty context and all other models
  are unchanged (the prompt path and dense masks do not reach the new code; the dense kernel instances compile to the
  same code as before).
- Quality: the mask decides what the model sees, so the listed read is the same attention with the sums in another
  order. KL divergence of the sparse read against the full read over 8k-16k deep tokens is 0.017 (q4_0 cache) and
  0.0095 (q8_0), the same size as the difference between the full read at `-ub 1` and `-ub 2` (0.020): at that depth
  any change of rounding moves the indexer's choice of cells for some tokens. The planted code was found at every
  depth up to 127k with both libraries.

## Correctness

test-backend-ops on the card against the CPU:

| case set | test library | shipped library |
|---|---|---|
| sparse decode cases (Qwen4 shape: head 256, 2 K/V heads x 8, budget 2051; q8_0, q4_0 and both mixes; 8k-32k rows; 1 and 2 tokens; softcap, 2 sequences, budget 1) | 180/180 default, 180/180 with `GGML_CUDA_GCN4_FA_SPARSE=1`, 180/180 with pools of 4 cells as the indexer picks, 180/180 with `=0` | 180/180 |
| the same with 3 fully masked rows | 180/180 | - |
| all FLASH_ATTN_EXT cases | 4,466/4,466 | 4,466/4,466 |
| gfx803 decode cases (q8_0, head 64-512, 2-8 heads per K/V head, 1-2 tokens) | 4,858/4,858 | 4,858/4,858 |
| q4_0 set (patch 190's) | 5,609/5,609 | 5,609/5,609 |
| upstream test-backend-ops with `unapplied/199-test-cases.patch` (40 sparse quantized cases) | 4,506/4,506 | 4,506/4,506 |
| image `sd-ollama:cand`'s own library: sparse decode cases, gfx803 decode cases | 180/180, 4,858/4,858 | - |

KL divergence, llama-perplexity, one 16k chunk of repository documentation (the second half, 8k-16k deep, scored),
q4_0 cache unless noted; reference = the test library with the listed read off (`GGML_CUDA_GCN4_FA_SPARSE=0`, `-ub 1`):

| run | mean KLD | same top token |
|---|---|---|
| shipped library, `-ub 1` | 0.000000 | 100% (the full read is unchanged, bit for bit) |
| test library, listed read, `-ub 1` | 0.016962 +- 0.000397 | 94.37% |
| shipped library, `-ub 2` | 0.020055 +- 0.000440 | 93.62% |
| test library, listed read, `-ub 2` | 0.020533 +- 0.000480 | 93.80% |
| q8_0 cache: listed read against full read, `-ub 1` | 0.009517 +- 0.000234 | 95.72% |

Greedy texts of Gemma 4 26B and Qwen3.6 35B (Ollama tag arguments, two requests each) are byte-identical between the
two libraries: neither model has a sparse mask.

## Attention call timings

test-backend-ops perf, one call, head 256, 2 K/V heads x 8 query heads, budget 2051, microseconds, shipped -> 199:

| K/V | rows | 1 token | 2 tokens |
|---|---|---|---|
| q8_0 | 4,096 | 60.3 -> 60.6 (full read) | 91.8 -> 91.3 (full read) |
| q8_0 | 8,192 | 99.2 -> 63.8 | 155.5 -> 154.7 (full read) |
| q8_0 | 16,384 | 175.6 -> 64.2 | 285.8 -> 120.4 |
| q8_0 | 32,768 | 310.1 -> 66.5 | 515.8 -> 124.0 |
| q8_0 | 65,536 | 540.1 -> 69.5 | 971.7 -> 128.4 |
| q8_0 | 131,072 | 987.7 -> 72.1 | 1,881.9 -> 134.2 |
| q4_0 | 4,096 | 63.6 -> 64.2 (full read) | 102.7 -> 102.6 (full read) |
| q4_0 | 8,192 | 104.7 -> 72.3 | 179.1 -> 178.8 (full read) |
| q4_0 | 16,384 | 170.5 -> 73.2 | 334.2 -> 131.9 |
| q4_0 | 32,768 | 298.8 -> 75.8 | 609.4 -> 132.3 |
| q4_0 | 65,536 | 525.4 -> 82.4 | 1,160.1 -> 136.3 |
| q4_0 | 131,072 | 983.7 -> 88.0 | 2,255.5 -> 141.3 |

The same calls without a sparse mark (`n_kv_max` = 0) take the shipped times with both libraries (within 1.5%).

At 4,096 rows (and 8,192 for two tokens) the list would hold more than half the cache, and the kernel reads the
whole cache as before. The listed read rises from 72 to 88 us between 8k and 131k rows for one token: the list
kernels scan the whole mask (one f16 per row), about 0.13 us per 1,000 rows.

## End to end, Qwen4

llama-server, headless, two rounds with the library order swapped. A 256-token answer from an empty context, then
prompts that fill the context to each depth (a code planted in the first line; 128 tokens of answer each). Generation
tok/s, shipped -> 199 (mean of the two rounds):

| depth | empty | 8k | 32k | 64k | 98k | 127k |
|---|---|---|---|---|---|---|
| shipped | 30.77 | 28.26 | 27.48 | 23.76 | 22.36 | 20.48 |
| patch 199 | 30.65 | 29.87 | 28.19 | 26.18 | 26.96 | 25.97 |
| change | -0.4% | +5.7% | +2.6% | +10.2% | +20.6% | +26.8% |

Each library gave the same text in both rounds and the rounds agree within 1%. The texts differ between the libraries
from 8k on (the listed read rounds differently, see the KL divergence), so the number of accepted drafts per answer
differs a little; that, not the attention, is why patch 199 reads 98k faster than 64k. At 127k one decode step (a
two-token verify pass, about 1.9 accepted tokens, plus the draft) takes about 92 ms on the shipped library, of which
the two-token attention calls of the 10 full-attention layers take about 22 ms; patch 199 cuts those to about 1.4 ms,
which accounts for the measured gain.

Prompt read speed is the same with both libraries (8k 305, 32k 256, 64k 179, 98k 137, 127k 112 tok/s of new prompt).
Peak VRAM 7,733 MiB with both. MTP acceptance is unchanged (57-61 of 66-72 drafts per 128 tokens).

## Patch

`patches/ollama/llama-cpp/199-gfx803-fattn-decode-sparse.patch`; off switch `GGML_CUDA_GCN4_FA_SPARSE=0`.
Test cases: `patches/ollama/unapplied/199-test-cases.patch`.

## Open

- The list kernels scan the whole mask on every call; reading the indexer's chosen pools directly would skip that
  (about 16 us per call at 131k rows).
- The indexer itself (LIGHTNING_INDEXER, top-k) still scales with depth and is now the largest depth cost; not
  measured here.
- The MTP head's own attention (f16 cache, upstream tile path) is untouched.
