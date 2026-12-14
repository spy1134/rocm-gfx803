# MF result: the MTP head's unplanned VRAM step, and whether Qwen3.5 9B ships with MTP on

## Result

Measured 2026-12-13 on the `perf-mf` branch. Image `mf-ollama:s1` = 6bf91da89577 (a test image): the MT image
(`mt-ollama:fin`, patches up to 177) plus llama.cpp patch 186.

- Qwen3.5 9B's MTP head made VRAM jump by about 400 MiB on the first long prompt, a step the fit does not plan.
  Beside 950 MiB of desktop VRAM the model peaked with ~90 MiB of the card free, so its tag shipped with
  `draft_num_predict 0` although the head is 25-44% faster ([mtok.md](mtok.md)).
- Cause: patch 106's prompt GEMM dequantizes the whole weight into an fp32 copy, and that copy came from the backend
  context's memory pool. The pool never shrinks and nothing in the fit counts it. The MTP head runs in a second
  llama context with its own backend context and pool, so it held a second set of copies.
- Fix (patch 186): one fp32 weight buffer per device, shared by every backend context, ordered across streams by an
  event. Same bits, same speed.
- 9B with MTP, headless, peak VRAM over a short, a 2k and an 8k prompt: 7,152 -> 6,709 MiB (-443 MiB). Without the
  head: 6,258 -> 6,138 MiB (-120 MiB: one copy is held instead of two sizes).
- Qwen3.5 9B's MTP head can ship on, once the run beside the desktop stand-in confirms it. The fit plans the
  same as before, and the peak above the plan is 443 MiB lower, so beside 950 MiB of desktop VRAM the expected
  free memory at the peak is about 530 MiB instead of 90 (Qwen4, whose MTP head ships on, has 431 MiB there). That
  run through Ollama is not done yet (Speed below); until it is, the 9B tag keeps `draft_num_predict 0`.
- Qwen4 with its MTP head, headless: peak 7,910 -> 7,835 MiB.

## Cause

llama-server with Ollama's runner arguments for the 9B tag (32k context, q8_0 cache, `-fa auto`, 512-token batches,
`--spec-type draft-mtp --spec-draft-n-max 1`), headless, VRAM sampled every 0.1 s, `AMD_LOG_LEVEL=3` for the
hipMalloc trace:

| moment | VRAM | what was allocated |
|---|---|---|
| after load | 6,327 MiB | weights, cache, compute buffers (the fit planned 6,003) |
| first 2k prompt, target context | 6,744 MiB | 32 MiB rocBLAS workspace, 134.9 MiB fp32 copy of an 8192 x 4096 weight, 8.4 MiB padded activations, 16.8 MiB padded output, 202.4 MiB fp32 copy of a 12288 x 4096 weight |
| ~2 s later, MTP draft context | 7,152 MiB | the same set again, in the draft context's pool |

The pool keeps one buffer per size it was asked for: the smaller weight copy is allocated first and cannot hold the
larger one, so both stay. Ollama's fixed 768 MiB margin covers buffers the fit does not see; 1,149 MiB above the
plan is more than it. Qwen4 with its MTP head grows the same way at its 2048-token batches (+243 MiB target,
+197 MiB draft).

## Why not a smaller copy

Dequantizing and multiplying the weight in blocks of rows caps the copy and is correct (test-backend-ops MUL_MAT
2865/2865 with extra block-boundary cases), but it is slower. The SGEMM shim takes its fast 64x128 tile only when a
call has at least 12 output tiles per CU (`gfx803_w2_pick_bn`), and a 4096-row down projection at 512 columns is
already at that edge; any split falls back to the older tile. llama-bench pp512 on the 9B:

| copy | tok/s |
|---|---|
| whole weight | 279.4 |
| blocks of at most 128 MiB | 265.1 |
| 64 MiB | 240.2 |
| 32 MiB | 222.9 |

## The fix: one shared buffer

`ggml_cuda_gcn4_weight_buffer` holds the buffer, a mutex, an event and the set of backend contexts that used it.
Patch 106's path takes the mutex, makes its stream wait on the event recorded after the previous use, dequantizes,
runs the SGEMM, records the event and releases the mutex. Growing the buffer synchronizes on the event before
freeing the old one. Destroying the last context that used it frees it. The values and the SGEMM call are unchanged.

What stays unplanned per context: the rocBLAS workspace (32 MiB) and the pool's padded activations and output
(8-27 MiB). They are small enough for the margin.

## Correctness

- test-backend-ops MUL_MAT 2845/2845 with the image's binary (as MT); MUL_MAT_ID 1099/1099, FLASH_ATTN_EXT
  4466/4466 and 4858/4858, the fused ops 363/363 (all equal to MT).
- Two contexts on the card, one with an 8192 x 4096 and one with a 12288 x 4096 q4_K weight (so the buffer grows
  while the other context's GEMM is queued), 512 columns, run the GEMM from two threads at once, 100 times each;
  then the second context is destroyed while the first keeps running and a third runs beside it. All outputs equal
  each context's solo output bit for bit: 0 of 752 differ (the library built in the image passes the same test). With the stream's wait on the event
  removed, 310 of 756 differ, so the test sees a missing order.
- KL divergence against the CPU, candidate and MT image in one session, the same digits on
  both: Qwen3.6 35B 0.005219 (-ub 1); Gemma 4 0.028398 (-ub 1) and 0.029520 (-ub 2); Qwen4 with the cache pinned at
  4600 MiB 0.014737 (-ub 1) and 0.012466 (default batch, 106's GEMM runs); Qwen3.5 9B 0.003779 (default batch) and
  0.003792 (-ub 2).
- Greedy texts through Ollama, Qwen3.5 9B with and without MTP: 11/11 identical to MT.

## Speed

llama-bench pp512 / pp2048 on the 9B (106's GEMM runs), two rounds: MT 278.5 / 278.3 and 278.4 / 278.0 tok/s,
with 186 279.2 / 278.6 and 279.9 / 279.6.

Through Ollama, Qwen3.5 9B 32k, headless, one round, generation in tok/s after a short / 2k / 8k prompt and the
2k / 8k prompt reads:

| 9B | MT | with 186 |
|---|---|---|
| MTP on, generation | 50.22 / 44.60 / 49.73 | 50.25 / 44.68 / 49.87 |
| MTP on, reads | 253.5 / 245.1 | 252.7 / 245.1 |
| MTP off, generation | 36.37 / 35.92 / 34.75 | 36.31 / 35.68 / 34.61 |
| MTP off, reads | 271.9 / 262.4 | 271.6 / 263.4 |

Not measured yet: the second round, Gemma 4, Qwen4 and Qwen3.6 35B through Ollama on the candidate, and the runs
beside 950 MiB of held VRAM (a desktop's share) that decide the 9B's MTP default.

## How to reproduce

The hipMalloc trace: run llama-server from the image with `AMD_LOG_LEVEL=3` and the 9B tag's runner arguments plus
`--spec-type draft-mtp --spec-draft-n-max 1`, send one 2k-token prompt, and read the `hipMalloc` lines with their
sizes; without 186 the 134.9 and 202.4 MiB allocations appear twice, with it once.
