# perf3: the shipped Ollama image with patches 170-186 and the ROCclr producers-only slot

## Result

Shipped 2026-12-14. `rocm-gfx803-ollama:latest` = perf3 = 68b7275f9ef5, built from main `ab3de65` on the R6 build:
toolchain `rocm-gfx803:rocm10.2-toolchain` = c6b366a0302e, base `rocm-gfx803:rocm10.2` = 03bb4ecaf944
([r6.md](r6.md)). `rocm-gfx803-comfyui:latest` = d85ae594cccd, R6's ComfyUI image. The image it replaces is perf1
(bbd643ebf304: patches up to 167 on the R5 build).

- **Correctness.** Every test-backend-ops count passes, the two risky sets pass headless, and every KL divergence
  pair gives the same digits on perf3 and on its reference image.
- **Speed**, through Ollama and `start-qwen4.sh`, headless, against perf1 in the same session: Gemma 4 26B-A4B
  generation +4.5-7.2%, Qwen3.6 35B-A3B +15-20%, Qwen3.5 9B +9-11% (+10-15% with its MTP head), Qwen4 35B-A3B with
  MTP +7.5-15%. Prompt reads are level, the 9B's 4% faster.
- **VRAM.** Beside 950 MiB held the way a desktop holds it, every model fits with 374 MiB or more free at its peak.
  Qwen3.5 9B with its MTP head now peaks with 565 MiB free (226 MiB without patch 186).

## What the image contains

perf1's patch set plus:

| Change | What it does | Results |
| --- | --- | --- |
| ROCclr `clr-gfx8-tc-producers-only-10.2` (in the R6 toolchain and base) | the gfx8 cache-maintenance slot goes only behind kernels whose code can leave a stale cache line, and after new allocations, instead of ahead of every dispatch; off switch `CLR_GFX8_TC_PRODUCERS_ONLY=0` | [launch.md](launch.md), [r6.md](r6.md) |
| 170 gcn4-mmvq-small-k-rows | short-K expert down rows (K = 512, 704) in the gfx803 mat-vec use the whole block | [mv.md](mv.md) |
| 175 sampler-penalties-by-id | the penalties sampler looks up only the tokens it has seen, not the whole vocabulary | [host.md](host.md) |
| 176 gcn4-mmvq-fusions-2-4-columns | the mat-vec's fused add and patch 122's shared-input group also at 2-4 columns (speculative verify batches) | [mtok.md](mtok.md) |
| 177 gcn4-mmvq-moe-paired-dot | patch 156's paired dot products in the small-batch MoE expert kernel | [mtok.md](mtok.md) |
| 181 gfx803-mmid-f32-per-type-threshold | per-type tokens-per-expert threshold for the grouped fp32 MoE GEMM | [pk.md](pk.md) |
| 182 gfx803-dense-mul-mat-f32-tiles | dense products of 16-512 columns on the same fp32 tiles | [pk.md](pk.md) |
| 186 gfx803-shared-fp32-weight-buffer | one fp32 weight buffer per device for patch 106's prompt GEMM, shared by every llama context (the MTP head's included) | [mf.md](mf.md) |

Patches 170, 175, 176, 177 and 186 give the same output bits as the image without them. 181 and 182 do not: the
products they move run with fp32 activations instead of q8_1 ones, and pk.md gives their KL divergence. The
Modelfiles are unchanged: the Gemma 4 drafter and the Qwen3.5 9B MTP head ship off (`draft_num_predict 0`), Qwen4's
MTP head ships on (`start-qwen4.sh` `DRAFT=1`).

Build, from the repository root on the R6 toolchain and base:

```
docker build --build-arg JOBS=8 -t rocm-gfx803-ollama:latest -f Dockerfile-Ollama .
```

## Gate

The reference image is `pk-ollama:p182`: the same patch set without 186. 186 changes where an fp32 weight copy lives,
not what is computed, so every KL divergence pair has to give the same digits. Raw logs are not published.

test-backend-ops on the image, every case against the CPU backend (run with a desktop session up). Some sets use a
test binary built with extra cases: the 176/177 and 181/182 case patches in `patches/ollama/unapplied/`, and for the
attention sets P3's measuring-only gfx803 cases, which are not published:

| Set | Passed |
| --- | --- |
| `MUL_MAT`, the image's binary | 2,845 / 2,845 |
| `MUL_MAT_ID`, the image's binary | 1,099 / 1,099 |
| `MUL_MAT` with the 181/182 cases (`patches/ollama/unapplied/181-182-test-cases.patch`) | 2,901 / 2,901 |
| `MUL_MAT_ID` with the 181/182 cases | 1,104 / 1,104 |
| `FLASH_ATTN_EXT` (P3's binary) | 4,466 / 4,466 |
| `FLASH_ATTN_EXT`, two-token gfx803 cases (P3's binary, `GGML_TBO_GCN4=eval2`) | 4,858 / 4,858 |
| 176/177 fusion groups with the 176/177 cases (`MUL_MAT_FUSION`, `MUL_MAT_SHARED_INPUT`, `MUL_MAT_ADD`, `MUL_MAT_ID_FUSION`) | 1,985 / 1,985 |
| fused-op cases `MOE_TAIL_POST_NORMS`, `ATTN_OUT_NORMS`, `MOE_REDUCE`, `RMS_NORM_MUL_ADD`, `DSV4_HC_PRE`, `DSV4_HC_POST`, `MUL_MAT_ADD`, the image's binary | 363 / 363 |

Risky sets, headless, with P3's binary (a wrong result there is an out-of-range read that can fault the card):
`MUL_MAT_ID` with skipped (-1) expert ids, 1,248 / 1,248; attention with every seventh query row fully masked,
6,517 / 6,517. No GPU message in the kernel log.

KL divergence against saved CPU logits, q8_0 KV cache, perf3 and the reference back to back per configuration:

| Model, configuration | perf3 | reference | Same top token |
| --- | --- | --- | --- |
| Qwen3.6 35B-A3B, plain text, `-ub 1`, desktop session up | 0.005364 | 0.005364 | 95.846% |
| Gemma 4 26B-A4B, chat text with control tokens, expert list, `-ub 1`, desktop session up | 0.029214 | 0.029214 | 96.888% |
| Gemma 4 26B-A4B, the same, `-ub 2`, headless | 0.029520 | 0.029520 | 96.970% |
| Qwen4 35B-A3B, expert cache fixed at 4,600 MiB, `-fitt 1523`, `-ub 1`, headless | 0.012304 | 0.012304 | 96.471% |
| Qwen3.5 9B, plain text, default batch / `-ub 2` | 0.003779 / 0.003792 | 0.003779 / 0.003792 | 96.334% / 96.725% |
| Qwen3.5 9B, against the 6.4.4 stack's CPU logits, default batch / `-ub 2` | 0.003833 / 0.003830 | 0.003833 / 0.003830 | 96.432% / 96.872% |
| Qwen3.6 35B-A3B, `-ub 1`, expert cache fixed at 5,234 MiB, headless | 0.005469 | 0.005469 | 96.041% |

The headless Gemma `-ub 2` and the 9B figures are also perf2's ([r6.md](r6.md)). The other rows read differently
from earlier records for a known reason. The expert list cache takes what VRAM the fit leaves free, so a desktop that
holds a few hundred MiB more or less puts other experts on the card, and a card expert rounds its input differently
from a CPU expert (q8_1 against q8_K). A desktop session that changes between two runs therefore changes the digits;
that is why each pair ran back to back. Fixing the cache at the size an earlier headless run got does not bring
that run's digits back either: the size is only part of the placement, and the fit's other choices still follow the
free VRAM at load. With the 35B's cache fixed at 5,234 MiB, perf3 and the reference both give 0.005469, against the
0.005219 of the unfixed headless run in r6.md. The same holds for Gemma 4 with its cache fixed at 4,085 / 4,084 MiB:
0.033095 at `-ub 1` and 0.032487 at `-ub 2` on perf3 (the reference was not run with those arguments), against
0.028398 / 0.029520 unfixed.

Greedy text: llama-server with each model's shipped arguments, one round per image, chat prompts of 30, 100 and 300
tokens (two each), the 2k and 8k reads and a 300-token generation. Every reply hash is the same on perf3 and the
reference for Qwen3.6 35B-A3B, Gemma 4, Qwen4 and Qwen3.5 9B. Prompt times agree within 4% except in the 30-token
set, which holds the first request after a server start, and that one varies from run to run (Gemma 4: 2.2 s on the
reference, 1.0 s on perf3; Qwen4: 2.0 s on the reference, 2.3 s on perf3). Generation is 0.0-0.9% apart.

## Speed against perf1

Through Ollama with the shipped Modelfiles and `start-ollama.sh` (q8_0 KV cache, expert lists, three prefetch
slots), Qwen4 through `start-qwen4.sh`; headless, one round per image, back to back per model, each run started at a
load average of 4 or less. tok/s; "short" is the mean generation of the six greedy short answers, then generation
after a 2k and an 8k prompt, and the two prompt reads. The 9B with MTP sets `draft_num_predict 1` per request.

| Model | Short | Gen after 2k | Gen after 8k | 2k read | 8k read | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| Gemma 4 26B-A4B, 64k, drafter off | 34.53 -> 36.07 (+4.5%) | 38.57 -> 41.35 (+7.2%) | 37.25 -> 39.70 (+6.6%) | 455.9 -> 450.5 | 412.0 -> 410.6 | 7,604 -> 7,587 |
| Qwen3.6 35B-A3B, 32k | 35.28 -> 40.58 (+15.0%) | 38.16 -> 45.63 (+19.6%) | 37.96 -> 44.21 (+16.5%) | 598.9 -> 602.8 | 570.8 -> 572.5 | 7,595 -> 7,594 |
| Qwen3.5 9B, 32k | 32.69 -> 36.14 (+10.6%) | 32.33 -> 35.65 (+10.3%) | 31.83 -> 34.80 (+9.3%) | 271.2 -> 281.4 | 262.8 -> 273.8 | 6,334 -> 6,215 |
| Qwen3.5 9B, 32k, MTP head on | 43.12 -> 49.48 (+14.7%) | 39.16 -> 44.55 (+13.8%) | 45.54 -> 50.03 (+9.9%) | 252.4 -> 260.7 | 245.7 -> 254.0 | 7,222 -> 6,762 |
| Qwen4 35B-A3B, 32k, MTP (default) | 30.79 -> 33.64 (+9.3%) | 31.68 -> 36.31 (+14.6%) | 30.41 -> 32.69 (+7.5%) | 360.2 -> 363.1 | 361.7 -> 352.9 | 7,891 -> 7,818 |

Where it comes from, from the per-change records: the ROCclr slot is +3.6% (9B) to +8.7% (35B) on its own
([launch.md](launch.md)); 175 adds 5-8% on the Qwen models, whose Modelfiles set a presence penalty, and nothing on
Gemma 4, whose does not ([host.md](host.md)); 176/177 add 2.5% to the 9B with MTP ([mtok.md](mtok.md)); 182 reads
the 9B's prompts 4% faster ([pk.md](pk.md)); 170 is worth up to 1% ([mv.md](mv.md)); 186 lowers the 9B's peak with
MTP by 460 MiB here. Qwen4's 8k read in this round is 2.4% under perf1; in the desktop stand-in round below perf3 and
the reference read it at 363.3 and 362.6, so that difference is run to run.

## Beside a desktop

950 MiB of VRAM held by a small Vulkan program the way a desktop holds it, so the fit plans around it; perf3 and the
reference (perf3 without 186) back to back, one round, otherwise as above. Free = what was left of the card at the
run's peak, the held memory included.

| Model | perf3: short / 2k read / 8k read | perf3 free at peak | reference: short / 2k read / 8k read | reference free at peak |
| --- | --- | --- | --- | --- |
| Gemma 4 26B-A4B, 64k, drafter off | 33.87 / 458.7 / 413.3 | 605 MiB | 33.84 / 457.0 / 412.9 | 587 MiB |
| Qwen3.6 35B-A3B, 32k | 39.36 / 601.5 / 572.1 | 598 MiB | 39.25 / 600.0 / 571.9 | 596 MiB |
| Qwen3.5 9B, 32k | 36.22 / 279.6 / 271.7 | 1,112 MiB | 36.26 / 280.5 / 272.3 | 994 MiB |
| Qwen3.5 9B, 32k, MTP head on | 49.79 / 259.9 / 252.8 | 565 MiB | 49.71 / 258.7 / 252.3 | 226 MiB |
| Qwen4 35B-A3B, 32k, MTP (default) | 31.79 / 364.0 / 363.3 | 374 MiB | 31.85 / 363.5 / 362.6 | 302 MiB |

Every model fits; the tightest is Qwen4 with its MTP head. Short-answer generation beside the desktop is 3-6% under
the headless figures for the MoE models (their expert list cache gets less VRAM) and level for the 9B.

**The Qwen3.5 9B MTP head is a user setting.** Its Modelfile still ships `draft_num_predict 0`. With patch 186 the
head's first long prompt no longer adds a VRAM step the fit does not plan ([mf.md](mf.md)), so it fits beside a
desktop with 565 MiB to spare. Turned on (`draft_num_predict 1` in a request, or in a copy of the Modelfile), it
generates 37% faster on short answers, 25% after a 2k prompt and 44% after an 8k prompt (headless), and reads
prompts 7% slower.

## How to reproduce

- Operator tests: `test-backend-ops test -b ROCm0 -o MUL_MAT` (and `MUL_MAT_ID`, `FLASH_ATTN_EXT`) inside the
  image, as in [STACK.md](../../STACK.md#verifying-llamacpp-on-hardware). For the 176/177 and 181/182 cases, build
  test-backend-ops with the matching patch from `patches/ollama/unapplied/` and mount it over the image's.
- KL divergence: `llama-perplexity --kl-divergence-base` on the CPU backend once, then `--kl-divergence` on the
  card with `-ctk q8_0 -ctv q8_0 -b 2048 -ub 1` (or `-ub 2`): plain text for the Qwen models, chat text with
  control tokens for Gemma 4. Compare two images back to back without changing what else holds VRAM.
- Speed: `./start-ollama.sh`, then `python3 tools/llm-bench/llmbench.py ollama <tag> <label> <outdir>`; for Qwen4
  `./start-qwen4.sh`, then `SERVER_URL=http://127.0.0.1:8092 python3 tools/llm-bench/llmbench.py server x <label>
  <outdir>`. Start each run at a load average of 4 or less, with no desktop session on the card for the headless
  figures.
