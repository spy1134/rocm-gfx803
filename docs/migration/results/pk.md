# PK: chat-length prompts past parity (patches 181, 182)

## Result

Measured 2026-12-13/14 on the RX 590 (gfx803, 8 GB): the library A/B runs headless, the image gate and speed
rounds with a desktop session up (labwc with a browser and a chat client, about 480 MiB of VRAM). Branch perf-pk (from d1f858c, the mt patch set:
main + perf2 + 176/177). Image pk-ollama:p182 = f657214d33fd, built from commit 343ffed (markers checked).

Reading a 2k or 8k prompt is already at or past the ROCm 6.4.4 stack on every model here (b8p.md, ov.md). What
remained slow were chat turns of 30 to 500 new tokens, the common case once a conversation sits in the prompt
cache. In that range most products ran on mmq, whose int8 dot products GCN4 emulates at about three VALU
instructions each, and whose Q4_K tiles keep scratch under the ROCm 10.2 compiler. Two patches move them onto the
fp32 tiles of patches 118/148 (`mmid-f32.cuh`), which dequantize inside the GEMM:

- **181** lowers the tokens-per-expert threshold of the grouped fp32 MoE GEMM per weight type: Q8_0 from 1, Q4_K
  and Q5_0 from 8, Q6_K stays at 16.
- **182** runs plain (dense) products with a Q4_K, Q5_0, Q8_0 or Q6_K weight on the same tiles, at 16-512 columns
  where the grid fills the card: the attention and shared-expert projections of the MoE models and every product
  of a dense model.

Prompt time, development libraries mounted on mt-ollama:fin, llama-server with each model's shipped settings, two
rounds with the order swapped, four requests per chat size and two per read (time with the patch over without):

| model | 35-68 tokens | 159-166 | 440-465 | 2k read | 8k read | generation |
|---|---|---|---|---|---|---|
| 181 alone: Qwen3.6 35B-A3B | 1.00 | 1.00 | 0.95 | 1.00 | - | 1.00 |
| 181 alone: Qwen 4 35B-A3B | 1.00 | 1.00 | 0.97 | 1.00 | - | 1.00 |
| 181 alone: Gemma 4 26B-A4B | 1.00 | 1.00 | 0.99 | 1.00 | - | 1.00 |
| 182 on 181: Qwen3.5 9B | 0.57 (586 -> 333 ms) | 0.75 | 0.88 | 0.965 | 0.965 | 1.00 |
| 182 on 181: Qwen3.6 35B-A3B | 0.94 | 0.97 | 0.99 | 1.00 | 1.00 | 1.00 |
| 182 on 181: Qwen 4 35B-A3B | 0.97 | 0.98 | 0.96 | 1.00 | 1.00 | 1.00 |
| 182 on 181: Gemma 4 26B-A4B | 0.97 | 1.00 | 0.98 | 1.00 | 1.00 | 1.00 |

Both together: 440-465-token turns 7% faster on both 35B MoE models, chat turns of the 9B 1.15-1.8x faster, reads
and generation unchanged. The ratios of 1.00 at the short MoE turns are real: there the routed experts are uploaded
to the card per batch, and those copies, not the kernels, set the time (see below).

### The image

pk-ollama:p182 against mt-ollama:fin, llama-server with each model's shipped settings, two rounds with the order
swapped, **taken with the desktop up** (so the fit places about 480 MiB less on the card than headless, and timings
carry desktop noise). Prompt time cand / ref, mean of four requests per chat size and two per read; generation in
tok/s:

| model | 35-79 tokens | 159-177 | 440-465 | 2k read | 8k read | generation ref -> cand |
|---|---|---|---|---|---|---|
| Qwen3.6 35B-A3B | 0.98 | 0.97 | 0.94 | 1.00 | 1.00 | 40.16 -> 39.80 |
| Gemma 4 26B-A4B | 0.98 | 1.00 | 0.97 | 1.00 | 1.00 | 32.07 -> 31.80 |
| Qwen 4 35B-A3B | 0.84 (*) | 0.97 | 0.93 | 1.00 | 1.00 (**) | 29.52 -> 29.56 |
| Qwen3.5 9B | 0.67 (528 -> 353 ms) | 0.75 | 0.86 | 0.96 | 0.96 | 35.94 -> 35.88 |

(*) one reference request stalled (3.06 s against 1.71-1.87 s for the same prompt elsewhere); without it the short
Qwen 4 turns are level. (**) In the two speed rounds the candidate's 8k read took 21.9 and 22.1 s against 20.0 and
20.1 s; eight more runs in one session, with only the reads and with the full request set, gave 20.00-20.44 s for the
candidate and 20.01-20.49 s for the reference, and the development library gave 20.07 s headless: the slow pair was
transient, not the patches (a dense product of 8k columns never reaches the tiles). Decode is untouched by both
patches (one-token batches never reach the tiles); the generation differences above are run-to-run noise with the
desktop up. Replies are not bit-identical: the first reply token agrees on most chat prompts (not on
Qwen3.6's shortest set or Qwen 4's 159-465-token sets), and the 300-token greedy generations share their opening and
then diverge, as expected once prompt logits move by rounding (KL divergence below).

## Where a chat turn's time goes

rocprof kernel traces of mt-ollama:fin, llama-server with the shipped settings:

- **2k read.** Gemma 4: shim SGEMM 38% of kernel time, MoE fp32 tiles 32%, attention 10%, plus bank-to-slot copies
  overlapped with compute. Qwen3.6 35B: SGEMM 34%, MoE tiles 34%, attention 7%, Gated DeltaNet 4%. Qwen3.5 9B: SGEMM
  78% (about 5.6 TFLOPS) and the dequantization ahead of it 11% (the default ubatch of 512 dequantizes every weight
  four times per 2k).
- **440-465 tokens.** 4 to 14 tokens per expert, below 118's threshold of 16, so the MoE products ran on mmq: its Q4_K
  J16 kernels took 387-530 ms of a 1.5 s (35B) to 2.7 s (Qwen 4) turn. Patch 181 moves most of them.
- **30-160 tokens.** The card mostly waits: every MUL_MAT_ID first waits for the selected experts' upload to its
  prefetch slots (patch 155), 435-920 ms of an 850-1,900 ms turn on the MoE models. A 64-token Qwen3.6 turn selects
  most experts of every layer, so it moves an estimated 5-9 GB at 12.4 GB/s. That is host bandwidth; no kernel
  change shortens it.
- **9B, any chat turn.** Every product is dense and below 128 columns ran on mmq, from 128 on the dequantize + SGEMM
  path: 1,648 ms of a 454-token turn in the shim's general kernel (454 is not a multiple of 64) plus 214 ms of
  dequantization. Patch 182 takes this whole range.

## Measurements behind the rules

test-backend-ops perf on the card, one case per shape at each model's real weight shapes, two rounds. The tables
with all shapes are in the two patch headers; the crossovers:

- **MUL_MAT_ID (181).** fp32 tiles forced against mmq: Gemma 4's Q8_0 down experts gain from one token per expert
  (1.21x at 1, 2.0x at 16), Q4_K and Q5_0 from eight (1.16-1.19x; six is a tie), Q6_K (Qwen3.6 down) loses up to 2x
  below 16 and stays at 16. A chat turn's MUL_MAT_IDs all span the full expert count (a debug build logged every call
  of 54-64-token turns: no slot views), so the average tokens per expert is the right measure.
- **Dense MUL_MAT (182).** The fp32 tiles against the current route at 16-2048 columns on 24 shapes of the four
  models. They win 0.53-0.80x at 16-457 columns on every shape with 4096 rows or more, and 0.79-0.97x at 512. They
  lose where the grid holds fewer than 32 blocks of 128 x 64 (36 compute units, two blocks each: 2816 rows at 16-64
  columns, 1024 or 512 rows below ~200), from 256 columns with a short K and few rows (2048x2048, 2048x512,
  512x2048: 1.05-2.0x), and for Q6_K outside 48-255 columns. From 1024 columns the shim is level or ahead
  everywhere, so 512 is the upper bound.

The fp32 tiles compute with fp32 activations where mmq rounds them to 8 bits, so the logits of batches they take
move by rounding (KL divergence below). Batches of one to four tokens never reach them: decode, the drafters' verify
batches and the -ub 1 / -ub 2 KL divergence runs keep the shipped kernels and digits.

## Gate

On the image, desktop up:

- **test-backend-ops.** MUL_MAT 2845/2845, MUL_MAT_ID 1099/1099, the new cases of 181/182 (MUL_MAT 2901/2901 and
  MUL_MAT_ID 1104/1104 with `patches/ollama/unapplied/181-182-test-cases.patch` applied), the mt fusion set
  1985/1985 and the new-op set 363/363. Flash attention is not touched by either patch.
- **KL divergence against the CPU** (same streams and settings as the earlier gates; cand and ref in one session
  where the fit decides placement, because the desktop changes it):

| run | mt-ollama:fin | pk-ollama:p182 |
|---|---|---|
| Qwen3.6 35B, q8 cache, -ub 1 | 0.005219 headless (0.005330 desktop up) | 0.005219 |
| Qwen3.6 35B, -ub 128 | 0.005046 | 0.005001 |
| Gemma 4 chat stream, -ub 1 / -ub 2 | 0.028398 / 0.029520 headless | 0.028398 / 0.029520 |
| Gemma 4 chat stream, -ub 128 | 0.033913 +- 0.005075 | 0.042479 +- 0.006054 |
| Gemma 4 chat stream, -ub 1024 (shipped ubatch) | 0.038305 +- 0.005488 | (same path) |
| Qwen3.5 9B, default ub / -ub 2 | 0.003779 / 0.003792 | 0.003779 / 0.003792 |
| Qwen3.5 9B, -ub 128 | 0.003778 | 0.003724 |
| Qwen 4 35B, experts pinned, -ub 1 | 0.012304 | 0.012304 |
| Qwen 4 35B, experts pinned, -ub 128 | 0.013757 | 0.013713 |

Batches of one or two tokens give the reference digits exactly. At 128 tokens the 35B, the 9B and Qwen 4 come out
level or slightly closer to the CPU. Gemma 4 at 128 tokens moves from 0.0339 to 0.0425; the development libraries
on the reference image put all of that on 181 (181 alone 0.0427, 182 adds nothing), and it is the numerics of the
fp32 tiles, not a new error: at its shipped ubatch of 1024 every Gemma 4 prompt already runs its experts on those
tiles, and that run measures 0.0383 with the same 90th percentile (0.040) as 181 at 128 tokens; the PPL ratio to the
CPU improves (0.0294 -> 0.0194). The CPU reference rounds activations to 8 bits as mmq does, so a path that keeps
them in fp32 reads as further away on the bulk of tokens (median KLD 0.000042 -> 0.000081) without being less
accurate. Gemma 4's chat stream is dominated by a few ill-conditioned turn-marker tokens (maximum 18-20 nats on every
path), which is why its standard errors are wide.

## Leads closed or left open

- **CLR copy pacing (closed).** A copy trace of a 64-token Qwen3.6 turn shows the expert uploads paced at 60-65 us per
  copy, which pointed at CLR 10.2 adding a CPU-side wait between consecutive SDMA copies (HwQueueTracker::WaitingSignal
  with ROC_CPU_WAIT_FOR_SIGNAL=1). It is the tracer: the same turn takes 862 ms untraced, 848 ms with a kernel trace
  and 1,216 ms with a copy trace. A probe (back-to-back hipMemcpyAsync from hipHostMalloc memory) measures about 3 us
  of fixed cost per copy (64 KiB in 8.3 us, 576 KiB in 47 us = 12.4 GB/s). A scratch CLR that lets in-order copies on
  one SDMA engine skip that wait saves 1.3 us per copy: not worth a base change.
- **MoE tile efficiency at 2k (open).** At 2k the MoE fp32 tiles run at about 3.7 TFLOPS against the shim's 5.6. The
  kernel uses 105-111 VGPRs and 24 KB of LDS per block, which fixes it at two blocks per compute unit, and each lane
  computes an 8x4 block from three float4 LDS reads per K step, close to the LDS read rate. A larger per-lane block
  would need more than 128 VGPRs and halve the occupancy. Raising the tiles to the shim's rate would shorten MoE 2k
  reads by up to ~8%.
- **9B prompt reads (setting).** At the default ubatch of 512 the 9B dequantizes its weights four times per 2k
  prompt; with 182 most of those products now skip the dequantization at 512 columns. A larger ubatch would amortize
  the rest, at the cost of compute-buffer memory.
- **Gemma 4's shared FFN (open).** Its gate and up weights have 2112 rows, not a multiple of the tiles' 128, and stay
  on mmq and the shim.
- **Upload bandwidth (host side).** Short MoE turns are bound by the expert uploads; patch 155 already overlaps them
  with compute. Fewer bytes per turn is the only lever left there.
