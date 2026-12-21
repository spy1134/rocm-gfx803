# SP result: short prompts through the MoE cache's fixed tables (patches 193, 194)

## Result

Measured 2026-12-20 on the `perf-sp` branch, RX 590, ROCm 10.2 R6 base, headless. The test libraries were mounted
into the shipped image of patch 192 (`rocm-gfx803-ollama:latest` = cc149943da2e); the image built from the branch is
`sp-ollama:cand` (its gate is at the end).

With a calibrated expert list and CPU share 1 (`start-ollama.sh`, `start-qwen4.sh`), a prompt ubatch of 5 to 31
tokens read every routed expert from system RAM on the CPU, although 54-58% of its selections sit in VRAM. Now the
card computes the cached ones:

| prompt time, ms (cold / after a cached 1,024-token prefix) | 16 tokens | 24 tokens | 31 tokens | 40-300 tokens |
| --- | --- | --- | --- | --- |
| Qwen3.6 35B-A3B, without -> with | 323 -> 275 / 368 -> 316 | 389 -> 309 / 456 -> 354 | 473 -> 374 / 517 -> 375 | level (+-1%) |
| Gemma 4 26B-A4B | 402 -> 292 / 480 -> 399 | 467 -> 358 / 603 -> 479 | 572 -> 451 / 699 -> 550 | level |
| Qwen 4 35B-A3B (stock) | 641 -> 584 / 450 -> 405 | 491 -> 429 / 539 -> 455 | 561 -> 485 / 609 -> 483 | level |
| Qwen3.5 9B (dense) | level | level | level | level |

Generation is level (greedy chat set, within 0.5% on all three MoE models), KL divergence at `-ub 16` is not worse,
and every quantized MUL_MAT_ID test with skipped slots passes on the card.

## The two patches

**193** (`patches/ollama/llama-cpp/193-mmid-skip-negative-ids.patch`, HIP, generic). An expert id of -1 means "skip
this slot, its output row is zero" (`ggml.h`). The device honoured that only in `mul_mat_vec_q` and
`mul_mat_vec_q_moe` (patch 141), which MUL_MAT_ID uses for up to 4 tokens on GCN. From 5 tokens on it takes MMQ or
the fp32 tiles of patches 118/148/181, and both build their per-expert column lists with `mm_ids_helper`. That helper
counted -1 slots among the columns of earlier experts but stored them nowhere, so the first compact positions and the
seam tile specs came from unwritten memory. Now block 0 of the helper collects the -1 slots (they sort before expert
0) and gives them empty tiles, which the matmul kernels already skip, and a small kernel zeroes their dst rows.

**194** (`patches/ollama/llama-cpp-sched/194-moe-fixed-tables-below-offload.patch`, libllama). Patch 159 limited the
list cache's fixed tables to ubatches of 1 to 4 tokens because of the device limit above. With 193 the tables serve
every ubatch whose expert misses stay on the CPU (below the op-offload threshold, 32 tokens), for layers whose expert
tensors are all quantized types; a layer with F16, BF16 or F32 experts keeps the 4-token limit, because their
MUL_MAT_ID path needs every id valid. `LLAMA_MOE_FIXED_MAX_TOKENS=N` lowers the limit (4 = patch 159's behaviour).
194 replaces 159's 4-token constant, so 159's marker moved to 194.

## Correctness

test-backend-ops on the card (headless):

| set | result |
| --- | --- |
| MUL_MAT_ID | 1099/1099 |
| MUL_MAT | 2845/2845 |
| skipped-id set (`GGML_TBO_SKIPIDS=1`, `unapplied/193-194-test-cases.patch`): Q4_K, Q5_K, Q6_K, Q8_0, Q5_0, Q4_0 experts, 16 and 300 experts, 8 used, 5-100 tokens, k 2048/512 and 2816/704, plus all-valid controls | 1612/1612 |

`GGML_TBO_SKIPIDS` makes `backend_lacks_skipped_ids` pass quantized MUL_MAT_ID nodes to the ROCm backend (it reports
them unsupported otherwise) and adds the cases. The first form of the change lifted the -1 limit for every expert
type: F32 experts then took the generic path, which asserts on -1 (`ggml-cuda.cu`, `ids_to_sorted_host`). That is why
194 checks the layer's expert types. The unpatched kernels were not run with -1 ids at 5-31 tokens: the defect was
read from the source, and a stray read can fault the card.

KL divergence against the CPU reference, list cache, CPU share 1, q8_0 cache, `-ub 16`, so that every prompt ubatch
takes the tables:

| model, text | without | with |
| --- | --- | --- |
| Qwen3.6 35B-A3B, 2 x 2048 text | 0.005613 +- 0.000218, same top 96.24% | 0.005011 +- 0.000177, 96.63% |
| Gemma 4 26B-A4B, 6 x 2048 chat text | 0.031533 +- 0.005220, 97.04% | 0.030214 +- 0.004431, 97.04% |

Greedy texts (6 chat turns and one 300-token generation per model): identical where no prompt ubatch has 5-31
tokens, different where one has (the cached experts now run on the card, another rounding). Qwen3.6 35B: 4 of 7
identical, Gemma 4: 4 of 7, Qwen 4: 2 of 7. Some of the differing prompts are longer than 31 tokens; llama-server
splits a prompt into more than one ubatch on these models (the last tokens become a checkpoint ubatch), which
probably gives them a short ubatch too. This was not traced.

## Speed

Two rounds, two repeats each, load under 4, llama-server with Ollama's arguments (fit, list cache, CPU share 1, q8_0
cache). The table above is the median. 8-token prompts are level: their ubatches already took the tables through
159 (one of up to 4 tokens, plus the 4-token checkpoint ubatch).

Where the time went, Qwen3.6 35B-A3B, one cold prompt (rocprofv3 trace):

| | 16 tokens without / with | 31 tokens without / with |
| --- | --- | --- |
| prompt time | 415 / 328 ms | 578 / 388 ms |
| device kernels | 121 / 148 ms | 213 / 181 ms |
| device idle (host work, CPU experts) | 325 / 215 ms | 393 / 215 ms |

### The misses on the CPU beyond the offload threshold

`LLAMA_MOE_FIXED_MAX_OFFLOAD=N` (default 0, off) extends the tables to ubatches of up to N tokens that the card
would otherwise offload (it copies the experts they use over PCIe). The miss branch is then pinned to the CPU. At
N = 300:

| prompt, cold, ms | 40 | 64 | 96 | 128 | 192 | 300 |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3.6 35B-A3B, off / on | 641 / 437 | 764 / 575 | 939 / 804 | 932 / 831 | 1162 / 1294 | 1354 / 2240 |
| Gemma 4 26B-A4B | 723 / 527 | 782 / 751 | 885 / 1084 | 965 / 1240 | 1071 / 1896 | 1087 / 3112 |
| Qwen 4 35B-A3B | 912 / 637 | 944 / 724 | 1106 / 983 | 1128 / 1060 | 1461 / 1650 | 1482 / 2615 |

It gains up to about 30% at 40-64 tokens and loses up to 2.9x beyond, and the crossover depends on the model (Gemma 4
about 64 tokens, the Qwen models 128-192). So it stays off by default. A per-model limit of 64 would help every model
here at 32-64 tokens; that is a lead, not measured as a default. These rows used the test library before the
expert-type check (the four models have only quantized experts, so the check does not change their path), one round.

## Image gate

`sp-ollama:cand` = 1a7c910d3304, built from `perf-sp` (main 1939143 + 193 + 194) on the R6 base and toolchain;
both trees' markers present. Card-light gate, headless:

| check | result |
| --- | --- |
| test-backend-ops MUL_MAT_ID (image binary) | 1099/1099 |
| test-backend-ops MUL_MAT (image binary) | 2845/2845 |
| skipped-id set (the 193-194 cases, image libraries) | 1612/1612 |
| KLD Qwen3.6 35B-A3B, `-ub 16`, list cache | 0.005011 +- 0.000177, same top 96.63% (= the test library's digits; `:latest` 0.005613) |

The kernel log shows only the known `init_user_pages` notice (a read-only file mapping refuses a writable pin and the
copy takes the staged path), no fault. No speed rounds on the image: the numbers above come from the same code as
test libraries.
