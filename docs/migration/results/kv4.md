# KV4 result: Qwen4 with a 4-bit KV cache, and patch 190

## Result

Measured 2026-12-18 on the `perf-kv4` branch, headless unless a row says otherwise. Shipped image
`rocm-gfx803-ollama:perf4` = 0bbee8eff4e3; test image `kv4-ollama:cand` = e67587fed97b (perf4 plus llama.cpp patch 190).
Most rows ran on a first build of the patch (cb89227cc2a9) that also read the query four values at a time in the
head-512 one-token q8_0 block; that block alone differs between the two builds (the built kernels were compared), so
only Gemma 4 can see the difference. The Gemma 4 rows, the head-512 timings, the operator tests, the Gemma 4 KLD and
one Qwen4 128k row were repeated on the final build.
Model: Qwen4 35B-A3B Q4_K_M (uncensored build) with its MTP head, llama-server with `start-qwen4.sh`'s arguments
(`-fa on -lm none -lzm off -b/-ub 2048`, expert list cache with `--moe-cache-cpu-share 1`, fit target = desktop + 1024 MiB).

- A q4_0 cache halves the attention cache (Qwen4's 10 attention layers plus its indexer cache, which follows `-ctk`):
  at 128k it is 900 MiB against 1,700 MiB for q8_0. That is what lets 128k stay on the card: q4_0 at 128k with
  `-ub 1024` keeps all 41 layers on the card with 460 MiB free, q8_0 at 128k moves 12 layers and part of the cache to
  the CPU.
- Quality: KL divergence against the CPU at 512-token context, cache pinned: f16 0.0131, q8_0 0.0123, q4_0 0.0169-0.0174
  (same top token 96.0-96.1% against 96.5%). The q4_0 cost is about 1.4x q8_0's divergence; the planted-code check
  found the code at every depth measured (8k, 32k, 61k, 98k, 127k) with both caches.
- Without patch 190 a q4_0 cache is slow on this card: one-token decode runs the generic vec kernel, and the two-token
  MTP verify or a mixed q8_0/q4_0 cache converts the whole layer cache to fp16 on every step. Patch 190 lets the gfx803
  decode kernel read q4_0 directly: per attention call 1.6-20x faster than perf4 for q4_0 and mixed caches (head 256,
  32k keys: one token 617 -> 296 us, two tokens 2,266 -> 612 us). End to end, 128k q4_0 with MTP generates 20.4 tok/s at
  127k deep against 12.0 on perf4 (+70%), and 27.5 against 21.0 at 32k deep.
- Patch 190 also reads the query four values at a time, except in the head-512 one-token q8_0 block, where four-value
  reads cost 20% per call at the same VGPR count (118 -> 143 us at 4k keys) and scalar reads stay. For q8_0 this is
  the same arithmetic in the same order: KLD
  digits equal perf4's (Qwen4 0.012304 at `-ub 1` and 0.012525 at `-ub 2`; Gemma 4 chat text at `-ub 1`, every
  attention call a one-token decode including its head-512 layers, 0.028398), test texts of Qwen3.6 35B, Gemma 4 and Qwen3.5 9B are
  byte-identical, and generation deep in a q8_0 cache is faster (Qwen4 64k without MTP, 61k deep: 20.6 -> 22.9 tok/s).
- Gemma 4 at 64k (Ollama tag arguments, q8_0 cache), two runs per image: generation 33.4 -> 33.6 tok/s empty,
  30.6 -> 30.7 at 8k deep, 27.7 -> 27.8 at 32k, 26.0 -> 26.3 at 61k, same text. Level or slightly faster everywhere.
- `start-qwen4.sh` at 64k with the MTP head overfills the card: the fit does not count the head's own context
  (KV 160 MiB, compute 660 MiB at 64k), and the first 8k prompt adds another ~500 MiB. Without the head, or at the
  shipped 32k, it fits.

## Shipped image with a q4_0 cache (no patch)

VRAM after load (headless, MTP on, `-ub 2048`, peak during a 256-token answer), what the fit placed, and generation
speed of that answer:

| cache | context | peak / free MiB | expert list cache MiB | attention cache on card + CPU MiB | compute buffer MiB | layers on card | gen tok/s |
|---|---|---|---|---|---|---|---|
| q4_0 | 64k | 7,628 / 564 | 1,252 | 450 + 0 | 1,522 | 41/41 | 32.1 |
| q4_0 | 96k | 7,532 / 660 | 343 | 675 + 0 | 1,811 | 41/41 | 29.8 |
| q4_0 | 128k | 7,440 / 752 | 0 | 450 + 450 | 2,404 | 21/41 | 19.1 |
| q8_0 | 64k | 8,086 / 106 | 852 | 850 + 0 | 1,522 | 41/41 | 31.5 |
| q8_0 | 96k | 7,477 / 715 | 0 | 893 + 383 | 2,062 | 27/41 | 22.3 |
| q8_0 | 128k | 7,508 / 684 | 0 | 680 + 1,020 | 2,500 | - | 17.4 |
| f16 | 64k | 7,493 / 699 | 112 | 1,600 + 0 | 1,330 | - | 31.4 |
| f16 | 96k | 7,328 / 864 | 0 | 1,200 + 1,200 | 1,795 | - | 20.3 |
| f16 | 128k | 7,429 / 763 | 0 | 960 + 2,240 | 2,100 | - | 18.2 |

The compute buffer grows with the context at `-ub 2048`; at 128k it pushes layers off the card. With `-ub 1024` the
128k q4_0 compute buffer is 1,494 MiB and all 41 layers stay on the card (588 MiB list cache, 460 MiB free at peak
with MTP); `-ub 512` saves 287 MiB more and was not needed. The MTP head's own cache stays f16 whatever `-ctk` says
(256 MiB at 128k); `-ctkd`/`-ctvd` exist and were not tested. The indexer cache takes the main cache's type (read in
the source; its buffer sizes scale with `-ctk` as expected).

KL divergence against the CPU (llama-perplexity, 512-token context, 8 chunks, `-fitt 1523`, list cache pinned at
4,600 MiB as in the perf4 gate):

| cache (K/V) | `-ub 1` | `-ub 2` | default ubatch |
|---|---|---|---|
| f16 | 0.013065 +- 0.000956 (97.11%) | - | 0.012613 +- 0.000818 (96.96%) |
| q8_0 | 0.012304 +- 0.000671 (96.47%) | 0.012525 +- 0.000689 (96.96%) | 0.012466 +- 0.000702 (97.35%) |
| q4_0 | 0.016883 +- 0.001026 (96.03%) | 0.017359 +- 0.001099 (95.64%) | 0.016562 +- 0.000927 (96.42%) |
| q8_0 / q4_0 | 0.015455 +- 0.000894 (96.37%) | - | - |

(percent = same top token). f16 is not better than q8_0 here: the difference is inside one standard error.

## Patch 190

### Correctness

test-backend-ops FLASH_ATTN_EXT on the card against the CPU, `kv4-ollama:cand`:

| case set | result |
|---|---|
| all FLASH_ATTN_EXT cases | 4,466/4,466 (both builds) |
| gfx803 decode cases (q8_0, head 64-512, 2-8 heads per K/V head, 1-2 tokens) | 4,858/4,858 (both builds) |
| q4_0 set: K/V q4_0/q4_0, q8_0/q4_0, q4_0/q8_0; head 64-512; 2-8 heads per K/V head; 256-32,768 keys; 1-2 tokens; sinks | 5,609/5,609 (both builds) |
| decode cases and q4_0 set with 7 fully masked rows (first build) | 6,517/6,517, 5,609/5,609 |

The q4_0 set aborts on perf4, and on the test image with `GGML_CUDA_GCN4_FA_DECODE_Q4=0`, at a head-512 case with
3 query heads per K/V head, two tokens and attention sinks (`fattn-tile.cuh:1464`). That case falls through every
gfx803 kernel (patch 145's head-512 GEMM path declines sinks) to the generic tile kernel, which has no head-512 variant
for an odd head ratio. Nothing in the patch set changes that path, and no model run here reaches it: Gemma 4 is the
only one with head 512, it has 8 query heads per K/V head and no sinks; Qwen4, Qwen3.6 35B and Qwen3.5 9B use head 256.

KL divergence on the test image, same settings as above:

| cache (K/V) | `-ub 1` | `-ub 2` | default |
|---|---|---|---|
| q8_0 | 0.012304 (= perf4) | 0.012525 (= perf4) | - |
| q4_0 | 0.017419 +- 0.001020 (96.08%) | 0.017494 +- 0.001154 (95.88%) | 0.016562 (= perf4: prompt path) |
| q8_0 / q4_0 | 0.015914 +- 0.001095 (96.72%) | - | - |
| q4_0 / q8_0 | 0.014763 +- 0.000861 (96.62%) | - | - |

q4_0 decode now reads the cache in the kernel instead of the vec kernel's path, so its digits move, within one
standard error of perf4's. Gemma 4 chat text at `-ub 1` on the final build: 0.028398 +- 0.003874 (= perf4).

### Attention call timings

test-backend-ops perf, one call, 2 K/V heads x 8 query heads unless noted, perf4 -> patch 190 in microseconds:

| K/V | head | keys | 1 token | 2 tokens |
|---|---|---|---|---|
| q8_0 | 256 | 4,096 | 68.8 -> 61.0 | 95.9 -> 91.6 |
| q8_0 | 256 | 32,768 | 603 -> 308 | 577 -> 518 |
| q8_0 | 256 | 131,072 | 2,084 -> 989 | 2,128 -> 1,903 |
| q4_0 | 256 | 4,096 | 100.7 -> 64.0 | 339 -> 102.7 |
| q4_0 | 256 | 32,768 | 617 -> 296 | 2,266 -> 612 |
| q4_0 | 256 | 131,072 | 2,370 -> 986 | 8,780 -> 2,266 |
| q8_0 / q4_0 | 256 | 32,768 | 2,461 -> 323 | 10,884 -> 598 |
| q4_0 / q8_0 | 256 | 32,768 | 2,458 -> 284 | 11,034 -> 526 |
| q4_0 | 512 | 32,768 | 12,133 -> 806 | 15,079 -> 1,107 |
| q8_0 | 512 | 4,096 | 118.0 -> 117.5 | 312 -> 143.4 |
| q8_0 | 512 | 32,768 | 755 -> 759 | 1,968 -> 881 |

Each row is the mean of two runs per image in one session, run in the order perf4, 190, 190, perf4; the runs of a
pair agree within 1% (one perf4 mixed-cache row within 8%). The head-512 rows are from a second such session on the
final build. At head 512 the two-token block fell from 129 to 125 VGPRs, two waves per SIMD instead of one, which is
most of its 2.2x. The one-token head-512 q8_0 block with four-value query reads (first build) used 107 VGPRs, two waves
per SIMD like perf4's 111, and still took 143.1 us at 4k keys and 934 us at 32k: the loss was in the instruction
stream, not occupancy; with scalar reads it is back to perf4's code and time. VGPRs per block in the built library,
perf4 -> 190 (q8_0 cache; q4_0 in brackets): head 256, one token, 2/4/8 query heads 69/97/193 -> 88/87/245
(84/107/230); head 256, two tokens 125 -> 109 (111); head 512, one token 111 -> 111 (84), two tokens 129 -> 125 (125).
No instance uses scratch.

### End to end, Qwen4

llama-server, headless, two rounds with the image order swapped (the rounds agree within 1%). A 256-token answer from
an empty context, then prompts that fill the context to each depth (a code planted in the first line; 128 tokens of
answer each). Generation tok/s, perf4 -> patch 190:

| cache, context, MTP | empty | 8k | 32k | 61k | 98k | 127k |
|---|---|---|---|---|---|---|
| q4_0, 128k, `-ub 1024`, MTP | 30.6 -> 30.8 | 27.5 -> 28.4 | 21.0 -> 27.5 | 16.3 -> 23.9 | 13.3 -> 22.4 | 12.0 -> 20.4 |
| q4_0, 128k, `-ub 1024`, no MTP | 28.6 -> 29.0 | 26.1 -> 26.5 | 22.7 -> 24.3 | 20.2 -> 22.8 | 17.4 -> 20.9 | 15.7 -> 19.8 |
| q8_0, 128k, `-ub 1024`, MTP (29/41 layers on card) | 23.0 -> 23.1 | 19.7 -> 19.9 | 16.2 -> 16.4 | 13.6 -> 14.1 | 11.5 -> 12.1 | 10.0 -> 10.9 |
| q4_0, 64k, `-ub 2048`, no MTP | 29.5 -> 29.8 | 25.9 -> 27.4 | 23.1 -> 24.8 | 20.3 -> 23.0 | | |
| q8_0, 64k, `-ub 2048`, no MTP | 29.6 -> 29.6 | 27.0 -> 27.2 | 22.9 -> 24.4 | 20.6 -> 22.9 | | |

The first row repeated on the final build: 30.8 / 28.3 / 27.5 / 23.9 / 22.4 / 20.4 tok/s, the same answers as the
first build. Reading speed is the same on both images (q4_0 128k: 308 tok/s for the first 8k, 112 tok/s for the last
30k before 127k). The planted code was found at every depth in every run. Peak VRAM: q4_0 128k with MTP 7,732 MiB, without
7,488; q4_0 or q8_0 64k without MTP 7,790.

The 64k runs with MTP (both caches, both images) were stopped by the harness at 8,123 MiB during the first 8k prompt,
6,200 tokens in. After load they stood at 7,628 MiB: the fit had planned 1,038 MiB free but does not count the MTP
head's context (160 MiB cache and a 660 MiB compute buffer at 64k), and the first long prompt adds about 300-500 MiB
in every configuration (7,437 -> 7,792 without MTP at 64k, 7,423 -> 7,732 with MTP at 128k). At 128k with `-ub 1024`
the fit leaves enough room for both.

Beside 950 MiB of held VRAM (a desktop stand-in, fit target 1,992 MiB), patch 190, MTP on:

| cache, context | layers on card | peak / free MiB | gen empty / 8k / 32k tok/s |
|---|---|---|---|
| q4_0, 64k, `-ub 2048` | 41/41 | stopped at 8,119 (same overfill as above) | - |
| q8_0, 64k, `-ub 2048` | 27/41 | 7,935 / 257 | 22.4 / 19.5 / 16.9 (61k: 12.8) |
| q4_0, 96k, `-ub 2048` | 18/41 | 7,950 / 242 | 18.6 / 16.5 / 14.1 |
| q4_0, 128k, `-ub 1024` | 24/41 | 7,777 / 415 | 20.6 / 17.8 / 16.0 |

### Other models, q8_0 cache

llama-server, perf4 -> patch 190, two rounds each; prompt times are means of short chat turns (30/100/300 tokens),
2k and 8k reads:

| model | prompt time ratio | generation tok/s | texts |
|---|---|---|---|
| Qwen3.6 35B (32k, `-ub 2048`, list cache) | 0.99-1.02 | 41.74 -> 41.81 | identical |
| Gemma 4 26B (64k, `-ub 1024`, list cache) | 1.00-1.02 | 33.50 -> 33.70 | identical |
| Qwen3.5 9B (32k) | 0.99-1.00 | 36.05 -> 36.03 | identical |

These are short-context generations on the first build. Gemma 4 deep in its context, on the final build, at 64k
(Ollama tag arguments: q8_0 cache, `-ub 1024`, list cache), headless, perf4 / 190 / 190 / perf4, a 256-token answer
then prompts filling the context:

| | empty | 8k deep | 32k deep | 61k deep |
|---|---|---|---|---|
| perf4 gen tok/s | 33.49, 33.27 | 30.57, 30.57 | 27.76, 27.65 | 26.01, 26.03 |
| 190 gen tok/s | 33.61, 33.63 | 30.73, 30.62 | 27.77, 27.87 | 26.29, 26.31 |

Reads equal (8k 412-415, 61k 110 tok/s), answers identical, the planted code found at every depth. The first build,
with four-value query reads in the head-512 one-token block, lost 2.3% at 32k deep and 4.2% at 61k in the same test.

## Qwen4 settings and patch 190

- Patch 190 is correct (operator tests, KLD digits, texts), is what makes a q4_0 cache usable, and costs no model
  measured here anything: Gemma 4 is level or slightly faster at every depth. It is ready to ship.
- Shipped default (32k, q8_0, `-ub 2048`, MTP on) stays: it fits beside a desktop with 370-460 MiB free (perf3 and MF
  stand-in runs), and with patch 190 its q8_0 decode is faster at depth with the same bits.
- For long context: 128k, q4_0 cache, `-ub 1024`, MTP on. Headless it keeps every layer on the card and generates
  28.4 tok/s at 8k deep and 20.4 at 127k; beside a 950 MiB desktop it moves 17 layers to the CPU (20.6 / 17.8 / 16.0).
  It needs patch 190: without it the same setting gives 12.0 tok/s at 127k. `start-qwen4.sh` has no knobs for the cache
  type or ubatch yet.
- 64k with MTP should not be offered by `start-qwen4.sh` until the fit counts the MTP head's context: it overfills
  the card on the first long prompt with either cache type. 64k without MTP fits (400 MiB free headless).
