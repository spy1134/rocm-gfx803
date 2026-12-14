# MV: one-token mat-vec bandwidth per weight format (patch 170)

## Result

Measured 2026-12-11 on the RX 590 (gfx803, 8 GB GDDR5, memory clock 2100 MHz, engine clock 1560 MHz under load).
Branch perf-mv (from main 1451737). Image mv-ollama:170 = 51dafe783dca, built from commit 96951eb (the shipped
image's patch set plus 170, markers checked).

At one token the generation of every model here is a chain of matrix-vector products whose time should be the
weights' bytes divided by the card's read bandwidth. The card reads about 240 GB/s, and the large products of every
weight format reach 90-100% of that. The short rows do not: MoE expert down projections (K = 512 and 704) ran at
31-67%, because a block left up to two thirds of its lanes idle there. Patch 170 gives those rows one wave with
four rows per block; their kernels get 12-35% faster with the same output bits. The other shortfalls found are
below 1% of a token each, or come from the missing integer dot product on gfx803 (two or more columns), and are
listed with their measurements below.

**Shipped** in perf3 ([perf3.md](perf3.md)). End to end, through Ollama and start-qwen4.sh on the image, headless, the gain is up to 1%
(mean of two rounds, tok/s, shipped image -> with 170):

| model | short set | after a 2k prompt | after 8k | 2k read | greedy texts |
|---|---|---|---|---|---|
| Gemma 4 26B (64k tag, drafter off) | 34.42 -> 34.54 | 38.72 -> 38.94 | 37.65 -> 37.72 | 458 -> 461 | identical |
| Qwen3.6 35B (32k tag) | 35.24 -> 35.17 | 38.08 -> 38.24 | 37.91 -> 38.21 | 602 -> 601 | identical |
| Qwen4 35B (start-qwen4.sh, MTP) | 30.35 -> 30.70 | 31.64 -> 31.68 | 30.45 -> 30.56 | 360 -> 362 | identical |

The kernels it changes lose 0.1-0.3 ms per token; at 26-33 ms per token that is at most 1%, and part of it falls
in time the card spends waiting on the CPU half of the MoE layers. KL divergence and greedy text carry the digits of
the shipped image, so it can ship whenever a rebuild happens; it does not justify one on its own.

## Read bandwidth of the card

A streaming read kernel (16-byte loads, enough blocks to fill the card, sum written once per block) over 64 MiB to
1 GiB buffers: 236-242 GB/s (16 MiB: 205-210). The figure does not change with how many 4 MiB buffers rotate (1 to
384), so the TLB and DRAM page policy cost nothing measurable. During the runs below the card held 1560 MHz engine
and 2100 MHz memory clock in about 84% of the busy samples (the DPM profile 3D_FULL_SCREEN). The percentages below
use 240 GB/s.

Every dispatch also costs a fixed time (about 6 us between two dependent kernels, 2 us of it the launch), so a
product of under 1 MB cannot reach the bandwidth figure whatever its kernel does.

## Kernel bandwidth by format and shape

test-backend-ops perf mode with the cases of the models' tensor shapes, one case per process, kernel time from a
rocprofv3 trace (median), weights bytes only. n = number of columns (tokens; MTP and drafter verify batches use
2-4). K = row length (inner dimension), M = rows. `mmid` = MUL_MAT_ID with the number of experts and the number
used per token. GB/s and percent of 240 GB/s; main = the shipped patch set, before 170.

| shape (type:K:M or mmid:type:experts:used:K:M) | MB | n=1 | n=2 | n=3 | n=4 |
|---|---:|---:|---:|---:|---:|
| mm:q4_K:4096:14336 | 33.03 | 229 (96%) | 191 (80%) | 138 (58%) | 99 (41%) |
| mm:q4_K:14336:4096 | 33.03 | 224 (93%) | 205 (86%) | 151 (63%) | 115 (48%) |
| mm:q5_K:4096:14336 | 40.37 | 217 (91%) | 195 (81%) | 150 (62%) | 115 (48%) |
| mm:q5_K:14336:4096 | 40.37 | 228 (95%) | 211 (88%) | 162 (68%) | 127 (53%) |
| mm:q6_K:4096:14336 | 48.17 | 222 (93%) | 218 (91%) | 180 (75%) | 162 (67%) |
| mm:q6_K:14336:4096 | 48.17 | 217 (90%) | 210 (88%) | 186 (77%) | 161 (67%) |
| mm:q8_0:4096:14336 | 62.39 | 240 (100%) | 232 (97%) | 225 (94%) | 205 (85%) |
| mm:q8_0:14336:4096 | 62.39 | 237 (99%) | 224 (93%) | 208 (87%) | 187 (78%) |
| mm:q5_0:4096:14336 | 40.37 | 231 (96%) | 195 (81%) | 152 (63%) | 117 (49%) |
| mm:q5_0:14336:4096 | 40.37 | 227 (95%) | 188 (78%) | 132 (55%) | 105 (44%) |
| mm:iq4_xs:4096:14336 | 31.20 | 182 (76%) | 165 (69%) | 111 (46%) | 74 (31%) |
| mm:iq4_xs:14336:4096 | 31.20 | 212 (88%) | 183 (76%) | 120 (50%) | 90 (38%) |
| mm:iq4_nl:4096:14336 | 33.03 | 224 (93%) | 190 (79%) | 138 (58%) | 118 (49%) |
| mm:iq4_nl:14336:4096 | 33.03 | 222 (92%) | 201 (84%) | 95 (40%) | 118 (49%) |
| mm:q4_0:4096:14336 | 33.03 | 230 (96%) | 212 (88%) | 158 (66%) | 124 (52%) |
| mm:q4_0:14336:4096 | 33.03 | 225 (94%) | 196 (82%) | 144 (60%) | 129 (54%) |
| mm:bf16:4096:14336 | 117.44 | 239 (100%) | 196 (82%) | 132 (55%) | 99 (41%) |
| mm:bf16:14336:4096 | 117.44 | 240 (100%) | 239 (100%) | 124 (52%) | 96 (40%) |
| mm:f16:4096:14336 | 117.44 | 233 (97%) | 182 (76%) | 126 (52%) | 96 (40%) |
| mm:f16:14336:4096 | 117.44 | 238 (99%) | 170 (71%) | 123 (51%) | 97 (40%) |
| mm:q4_K:2816:4096 | 6.49 | 199 (83%) | 149 (62%) | 109 (45%) | 80 (34%) |
| mm:q4_K:2816:2048 | 3.24 | 178 (74%) | 133 (56%) | 101 (42%) | 74 (31%) |
| mm:q4_K:4096:2816 | 6.49 | 205 (85%) | 170 (71%) | 128 (53%) | 94 (39%) |
| mm:q4_K:2816:2112 | 3.35 | 180 (75%) | 135 (56%) | 102 (42%) | 74 (31%) |
| mm:q4_K:2816:8192 | 12.98 | 214 (89%) | 159 (66%) | 114 (48%) | 82 (34%) |
| mm:q4_K:8192:2816 | 12.98 | 211 (88%) | 192 (80%) | 143 (60%) | 106 (44%) |
| mm:q6_K:2816:2048 | 4.73 | 187 (78%) | 170 (71%) | 138 (58%) | 128 (53%) |
| mm:q8_0:2112:2816 | 6.32 | 211 (88%) | 193 (80%) | 174 (72%) | 146 (61%) |
| mm:q5_0:2112:2816 | 4.09 | 146 (61%) | 115 (48%) | 93 (39%) | 75 (31%) |
| mm:q6_K:2048:8192 | 13.76 | 216 (90%) | 206 (86%) | 162 (68%) | 152 (63%) |
| mm:q4_K:2048:8192 | 9.44 | 209 (87%) | 159 (66%) | 115 (48%) | 83 (34%) |
| mm:q4_K:2048:4096 | 4.72 | 193 (80%) | 151 (63%) | 112 (47%) | 80 (33%) |
| mm:q4_K:4096:2048 | 4.72 | 193 (80%) | 165 (69%) | 122 (51%) | 93 (39%) |
| mm:q4_K:2048:512 | 0.59 | 119 (50%) | 84 (35%) | 61 (26%) | 50 (21%) |
| mm:q6_K:512:2048 | 0.86 | 105 (44%) | 62 (26%) | 49 (20%) | 57 (24%) |
| mm:q4_K:512:2048 | 0.59 | 75 (31%) | 42 (18%) | 33 (14%) | 23 (10%) |
| mm:q6_K:2048:12288 | 20.64 | 220 (92%) | 210 (88%) | 162 (67%) | 156 (65%) |
| mm:q4_K:2048:12288 | 14.16 | 217 (91%) | 164 (68%) | 118 (49%) | 84 (35%) |
| mm:bf16:8192:260 | 4.26 | 175 (73%) | 147 (61%) | 102 (43%) | 90 (37%) |
| mm:bf16:256:8192 | 4.19 | 180 (75%) | 141 (59%) | 66 (27%) | 57 (24%) |
| mm:bf16:2048:512 | 2.10 | 226 (94%) | 162 (67%) | 136 (57%) | 109 (46%) |
| mm:q4_K:4096:12288 | 28.31 | 228 (95%) | 190 (79%) | 137 (57%) | 101 (42%) |
| mm:q6_K:12288:4096 | 41.29 | 213 (89%) | 207 (86%) | 183 (76%) | 156 (65%) |
| mm:q4_K:12288:4096 | 28.31 | 223 (93%) | 209 (87%) | 148 (62%) | 113 (47%) |
| mm:q6_K:4096:8192 | 27.53 | 219 (91%) | 213 (89%) | 182 (76%) | 158 (66%) |
| mm:q4_K:4096:4096 | 9.44 | 212 (88%) | 179 (74%) | 132 (55%) | 97 (40%) |
| mm:f32:2816:128 | 1.44 | 184 (77%) | 155 (65%) | 145 (61%) | 134 (56%) |
| mm:f32:2048:256 | 2.10 | 222 (93%) | 182 (76%) | 154 (64%) | 141 (59%) |
| mm:q6_K:2816:262144 | 605.55 | 227 (94%) | 215 (90%) |  |  |
| mm:q6_K:2048:248320 | 417.18 | 230 (96%) | 220 (92%) |  |  |
| mm:q6_K:4096:248320 | 834.36 | 227 (95%) | 222 (93%) |  |  |
| mmid:q4_K:128:8:2816:1408 | 17.84 | 219 (91%) | 178 (74%) | 174 (72%) | 169 (71%) |
| mmid:q8_0:128:8:704:2816 | 16.85 | 228 (95%) | 219 (91%) | 215 (90%) | 209 (87%) |
| mmid:q5_0:128:8:704:2816 | 10.90 | 142 (59%) | 146 (61%) | 142 (59%) | 139 (58%) |
| mmid:q4_K:256:8:2048:512 | 4.72 | 190 (79%) | 170 (71%) | 172 (72%) | 173 (72%) |
| mmid:q6_K:256:8:512:2048 | 6.88 | 160 (67%) | 114 (47%) | 112 (47%) | 112 (47%) |
| mmid:q4_K:256:8:512:2048 | 4.72 | 119 (50%) | 83 (35%) | 83 (35%) | 82 (34%) |
| mmid:q4_K:128:2:2816:1408 | 4.46 | 186 (77%) |  |  |  |
| mmid:q4_K:128:4:2816:1408 | 8.92 | 206 (86%) |  |  |  |
| mmid:q4_K:128:6:2816:1408 | 13.38 | 215 (90%) |  |  |  |
| mmid:q8_0:128:2:704:2816 | 4.21 | 200 (83%) |  |  |  |
| mmid:q8_0:128:4:704:2816 | 8.43 | 218 (91%) |  |  |  |
| mmid:q8_0:128:6:704:2816 | 12.64 | 224 (94%) |  |  |  |
| mmid:q5_0:128:2:704:2816 | 2.73 | 118 (49%) |  |  |  |
| mmid:q5_0:128:4:704:2816 | 5.45 | 133 (56%) |  |  |  |
| mmid:q5_0:128:6:704:2816 | 8.18 | 140 (58%) |  |  |  |
| mmid:q4_K:256:2:2048:512 | 1.18 | 157 (65%) |  |  |  |
| mmid:q4_K:256:4:2048:512 | 2.36 | 192 (80%) |  |  |  |
| mmid:q4_K:256:6:2048:512 | 3.54 | 180 (75%) |  |  |  |
| mmid:q6_K:256:2:512:2048 | 1.72 | 131 (55%) |  |  |  |
| mmid:q6_K:256:4:512:2048 | 3.44 | 147 (61%) |  |  |  |
| mmid:q6_K:256:6:512:2048 | 5.16 | 157 (65%) |  |  |  |
| mmid:q4_K:256:2:512:2048 | 1.18 | 94 (39%) |  |  |  |
| mmid:q4_K:256:4:512:2048 | 2.36 | 110 (46%) |  |  |  |
| mmid:q4_K:256:6:512:2048 | 3.54 | 116 (48%) |  |  |  |

What the table says:

- One column, large products (10 MB of weights and more): 90-100% for every format, IQ4_XS at
  K = 4096 the exception (76%; its 32-weight sub-blocks with a table lookup per weight make the kernel ALU bound).
  These are the large dense layers and the LM head, most of each token's bytes. Products of 3-6 MB (Gemma 4's
  dense layers) reach 74-88%: the ramp-up and tail of a kernel of 15-30 us cost a few microseconds of it.
- One column, short rows (K = 512, 704): 31-67% before 170. These are the MoE expert down projections of all three
  MoE models.
- Two to four columns: the K-quant kernels fall to 35-60% at n = 3-4, Q8_0 and Q6_K hold 65-90%. gfx803 has no
  packed integer dot product (no `v_dot4`), so each extra column adds ALU work per weight; the kernel becomes ALU
  bound from two columns. Patch 156 (paired dot products) already took the cheap part of that; the rest is the
  hardware.
- F32 weights (the MoE routers, 2048 x 256 and 2816 x 128): 77-93% in the standalone case, 50-60% in the models
  (see below).

## Where the time goes per model

Per-token bytes of the weights (summed over the layers, experts counted at 8 per token) and the mat-vec kernel time
on the card, from rocprofv3 traces of llama-server with the arguments Ollama passes (Qwen4 with
start-qwen4.sh's), 254 decode tokens, before 170:

| model | weights per token | by format | mat-vec kernel time per token |
|---|---:|---|---:|
| Gemma 4 26B-A4B Q4_K_M | 1,895 MiB | Q4_K 66%, Q8_0 16%, Q5_0 12%, Q6_K 3%, F32 2% | 11.9 ms |
| Qwen3.6 35B-A3B Q4_K_M | 1,883 MiB | Q4_K 57%, Q6_K 39%, F32 4% | 10.7 ms |
| Qwen4 35B-A3B Q4_K_M | 2,607 MiB | Q4_K 39%, Q6_K 32%, BF16 26%, F32 3% | 15.8 ms |

Part of each model's experts runs on the CPU (the fit and the expert list put the rest in system RAM), so the
kernel time covers fewer bytes than the first column. Weighted by these traces, the kernels short of the bandwidth
by more than 0.1 ms per token were:

| kernel (model) | per token before | short of 240 GB/s | what |
|---|---:|---:|---|
| expert down q5_0 / q8_0 704 -> 2816 (Gemma 4) | 1.9 ms | ~0.45 ms | short rows: idle lanes (170) |
| expert down q4_K / q6_K 512 -> 2048 (Qwen3.6, Qwen4) | 1.5 ms | ~0.6 ms | short rows: idle lanes (170) |
| router F32 2048 -> 256, 2816 -> 128 (all three) | 0.3-0.7 ms | 0.13-0.36 ms | 128 threads per row, 8 dependent steps |
| BF16 hc_up 256 -> 8192 + epilogue (Qwen4) | 2.3 ms | ~0.9 ms | 256 x 8192 product with its stream epilogue |
| BF16 down_inject 8192 -> 260 (Qwen4) | 2.1 ms | ~0.6 ms | 260 rows: too few blocks for the card |
| fused Q4_K gate/up of the shared expert (Qwen3.6) | 1.2 ms | ~0.1 ms | two outputs per row |

## Patch 170: short rows

At one column the GCN4 parameter table gives the low-bit K-quants (Q2_K, Q3_K, Q4_K, Q6_K) one wave per two rows
and the other types two waves per row, and every lane walks its own blocks of K. A Q4_K row of K = 512 is two
256-weight blocks of 16 lanes: 32 of 64 lanes have no work. A Q5_0 row of K = 704 is 22 blocks of 2 lanes: 44 lanes
of the first wave work, the second wave adds zeros. The upstream small-K mode (rows per block = waves) needs more
than one wave per block, so it never takes the two-row types, and for the others it keeps the second wave.

170 launches one wave with four rows per block whenever the row has fewer blocks than two waves take in one step
(K below 2048 for Q4_K, Q5_K, Q4_0, Q5_0, IQ4_NL; below 1024 for Q6_K and Q8_0). A lane walks the same blocks in
the same order as the lane of either wave of the old launch, and the wave reduction is unchanged, so the result is
bit-identical. `GGML_CUDA_GCN4_MMVQ_SMALL_K=0` restores the old launch.

Kernel time, test-backend-ops, one column (us):

| case | main | 170 | other shapes tried |
|---|---:|---:|---|
| mmid q5_0 704 -> 2816, 16 of 128 | 152.2 | 118.4 | |
| mmid q5_0 704 -> 2816, 8 of 128 | 94.6 | 61.0 | eight rows: 58.1 |
| mmid q8_0 704 -> 2816, 8 of 128 | 74.2 | 77.0 | two waves, one row: 85.9 |
| mmid q4_K 512 -> 2048, 8 of 256 | 39.5 | 33.1 | eight rows: 36.0 |
| mmid q6_K 512 -> 2048, 8 of 256 | 42.9 | 38.1 | eight rows: 44.2 |
| mmid q4_K 1024 -> 2048, 8 of 256 | 49.3 | 45.3 | |
| mm q8_0 512 -> 4096 | 11.5 | 9.4 | |
| mm q4_0 512 -> 4096 | 16.3 | 9.6 | |
| mm q5_0 704 -> 2816 | 16.2 | 10.7 | |
| mm q4_K 1024 -> 4096 | 13.1 | 12.3 | |
| mm iq4_nl 1024 -> 4096 | 19.2 | 12.5 | |
| mm q6_K 768 -> 2048 | 8.8 | 8.2 | |
| mm q5_0 1408 -> 2816 | 18.4 | 18.1 | |

The one loss is Gemma 4's Q8_0 expert down (mmid q8_0 704, 14 of its 30 layers), where the old two-wave, two-row
launch already ran at 95%: +2.8 us per layer, against -25 to -35 us on its 16 Q5_0 layers.

In the models (kernel time per call in the traces): Qwen3.6 35B expert down q6_K 39.4 -> 34.5 us, q4_K 35.5 -> 29.9
us (-0.21 ms per token); Gemma 4 expert down q5_0 65.3 -> 49.6 us.

### Gate

Image mv-ollama:170 (51dafe783dca) against the shipped image (rocm-gfx803-ollama:perf1, bbd643ebf304), same
session, headless:

- test-backend-ops against the CPU: MUL_MAT 2845/2845, MUL_MAT_ID 1099/1099, FLASH_ATTN_EXT 4466/4466 and 4858/4858
  (two-token decode path), the fused norm, reduction, MUL_MAT + ADD and DSV4_HC tests 363/363.
- KL divergence against the CPU (chat format, q8_0 cache, the expert list as Ollama passes it), identical digits on
  both images: Qwen3.6 35B 0.005219 (-ub 1), Gemma 4 0.028398 (-ub 1) and 0.029520 (-ub 2), Qwen4 0.014305
  (-ub 1, start-qwen4.sh settings).
- Greedy texts: 6 of 6 identical per model and round, 2 rounds (Gemma 4: 3).
- Speed: table under Result. Peak VRAM the same on both images run for run (Gemma 4 7,608 MiB, Qwen3.6 7,597,
  Qwen4 7,828-7,891 headless).
  One Gemma 4 round with the patch was disturbed by other work on the host after its short set (8k-deep generation
  33.1 tok/s) and was repeated; the table uses the clean rounds.

## Measured and not adopted

- **F32 router through the BF16 kernel's layout** (one 256-lane row per block, two float4 loads per lane and step):
  router 2048 -> 256 17.8 -> 12.3 us per call in Qwen3.6 35B, shared-expert gate 5.1 -> 3.0 us: -0.32 ms per token
  (about 1%). The sums run in a different order, so the routing logits change in the last bits and the greedy text
  changes from some point on. Under 1% and not bit-identical: not adopted.
- **Qwen4 BF16 hc_up** (256 -> 8192 with the stream epilogue): reading the epilogue's inputs before the product
  (29.1 -> 26.6 us per call) and larger blocks (512: 27.7 us, 1024: 36.2 us); two to four rows per block were
  slower (32.3 us for two). Best case -0.2 ms per token (0.5%): not adopted. The same product alone, without the
  epilogue, takes 22.7 us in a standalone harness, so most of the gap to the bandwidth figure in the table above is
  the epilogue's own reads and the 4 MB product's fixed costs, not the mat-vec loop.
- **Qwen4 BF16 down_inject** (8192 -> 260) with 512 threads per row and one row per block: 25.8 -> 24.2 us per call,
  -0.13 ms per token, not bit-identical: not adopted.
- **Two waves per row for the short rows** (the GB10 halve-iterations shape on GCN4): slower (Q6_K expert down
  38.7 -> 39.5 us, Q4_K 35.5 -> 37.1).
- **Shared-expert fused gate/up without the gate output** (a no-gate instantiation of the fused Q4_K kernel):
  34.7 -> 32.5 us per call, 0.09 ms per token.
- **Eight rows per block** for 170: slower than four except for mmid q5_0 (see the table).

## How it was measured

- Bandwidth: a HIP read benchmark (`bw`), 50 timed repetitions after warm-up, best and median.
- Kernels: test-backend-ops perf mode with a list of model shapes (MUL_MAT and MUL_MAT_ID, n = 1-4), each case in
  its own process under rocprofv3 `--kernel-trace`, kernel time = median of the case's kernels; MB = bytes of the
  weights read once.
- Models: llama-server in the image with Ollama's arguments for the tag (fit target, hot-expert list, q8_0 cache,
  batch sizes), rocprofv3 kernel trace over 2 x 128 greedy tokens of a short prompt; a token is the interval between
  two LM-head mat-vecs. These runs shared the host with compiler jobs, so their tokens per second are not speed
  figures; their kernel times are.
- Correctness of every variant: test-backend-ops MUL_MAT (2845), MUL_MAT_ID (1099), MUL_MAT + fusion (1618),
  MUL_MAT_ID + fusion (13), MUL_MAT + ADD (168), DSV4_HC_PRE (18), DSV4_HC_POST (19), all passing, against the CPU.
