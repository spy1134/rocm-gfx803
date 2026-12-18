# perf4: the shipped Ollama image with patches 187 and 189

## Result

Shipped 2026-12-18. `rocm-gfx803-ollama:latest` = perf4 = 0bbee8eff4e3, built from main `a15ab72` on the R6 build
(toolchain c6b366a0302e, base 03bb4ecaf944, [r6.md](r6.md)). It replaces perf3 (68b7275f9ef5, [perf3.md](perf3.md)).
The ComfyUI image and the base are unchanged.

perf3's patch set plus two ports from upstream llama.cpp ([ex2.md](ex2.md)):

| Patch | What it does |
| --- | --- |
| 187 cpu-mmid-dynamic-chunks | the CPU's MUL_MAT_ID takes one-token expert products in 16 x 16 chunks from a shared counter instead of a static per-thread split; off switch `GGML_CPU_MMID_DYNAMIC_CHUNKS=0` |
| 189 moe-norm-cal | opt-in `--moe-norm-cal`: with fewer experts per token than the model was trained with, the selected routing weights are divided by the trained top-k's sum; off by default |

Both give the same output bits as perf3 with their default settings. The Modelfiles are unchanged.

## Gate: perf4 against perf3, back to back, headless

- test-backend-ops on the card against the CPU: MUL_MAT 2845/2845, MUL_MAT_ID 1099/1099, with the PK test binary
  2901/2901 and 1104/1104, FLASH_ATTN_EXT 4466/4466 and 4858/4858, fusion groups 1985/1985, new ops 363/363; risky
  sets: skipped expert ids 1248/1248, fully masked rows 6517/6517. All equal to perf3.
- KL divergence against CPU logits, identical digits on both images: Qwen3.6 35B q8_0 cache `-ub 1` 0.005219;
  Gemma 4 chat text `-ub 1` 0.028398, `-ub 2` 0.029520; Qwen 4 with the cache pinned `-ub 1` 0.012304; Qwen3.5 9B
  0.003779, `-ub 2` 0.003792.
- Greedy texts identical on all four models.
- Speed, two rounds with the image order swapped in the second, perf4 / perf3:

| Model | Generation | Chat prompt 30 tok | 100 tok | 300 tok | 2k read | 8k read |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3.6 35B-A3B | 41.71 / 41.42 tok/s (+0.7%) | 0.97x time | 1.00x | 1.01x | 1.00x | 1.00x |
| Gemma 4 26B-A4B | 33.50 / 33.10 (+1.2%) | 1.01x | 1.00x | 1.00x | 1.00x | 1.00x |
| Qwen4 35B-A3B | 30.14 / 29.93 (+0.7%) | 0.71x | 1.00x | 1.00x | 1.00x | 1.00x |
| Qwen3.5 9B | 36.06 / 35.98 (+0.2%) | 0.98x | 1.00x | 1.00x | 1.01x | 1.00x |

The Qwen4 30-token row is the first request after the server starts in one round; the other rows are level.

## LoRA adapters and the expert list

A LoRA adapter on a MoE model (tested: a rank-2 adapter on all routed experts of Qwen4-35B-A3B, 78 tensors) works
with the expert list: while an adapter is active (scale not 0), llama.cpp's MoE cache leaves its fixed list table
unused and runs the experts the plain way, once, with the adapter applied once
(`src/llama-moe-cache.cpp`, `cpu_part` is false whenever a LoRA is loaded and active). KL divergence with and without
the list, perf4, Qwen4 against the same reference logits: `-ub 1` 0.051457 / 0.052164, `-ub 2` 0.052100 / 0.052269
(within one standard error; the small difference is the fit placing experts differently). An adapter therefore
costs the list's speedup while it is on. At scale 0 the adapter is taken out of the graph and costs nothing: Qwen4
with the adapter loaded at scale 0 generates at 31.1 tok/s against 31.2 without it; at scale 1, 25.2 (-19%), and
reads a 2k prompt 11% slower. Per-request scales (`"lora": [{"id": 0, "scale": S}]` in a llama-server request)
switch it per message; a scale change re-reads the prompt unless the server's prompt cache holds a state made with
the same scale.
