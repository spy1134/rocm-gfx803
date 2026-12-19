# PROJ result: a directional-ablation edit as a projection of layer outputs (patch 191)

## Result

Measured 2026-12-18 on the `perf-proj` branch. Image `proj-ollama:cand` = 12193657d008 (a test image): the shipped
perf4 image's tree (main 5827ab6) plus patch 191, on the R6 base. Reference image `rocm-gfx803-ollama:perf4`
(0bbee8eff4e3). Model: the stock Qwen4-35B-A3B (ggml-org Q4_K_M + MTP Q4_0).

The edit is OpenUncensored's Qwen4-35B-A3B edit: `W' = W - s B B^T W` on the output rows of attn_output (6 layers),
ssm_out (20), ffn_down_shexp (26) and ffn_down_exps (26), layers 8-33, a rank-2 basis B per layer and s = 1.5. In
every layer all edited weights carry the same B and s, so the edit equals one projection of the token mixer's output
and one of the FFN's output: `y' = y - s B (B^T y)`. Patch 191 adds that as an adapter kind (`adapter.type =
"projection"`) that llama-server loads and switches per request like a LoRA; `tools/projection_adapter.py` converts
the published `edit.safetensors` (52 bases, 0.85 MB).

| | KL divergence (default batch) | generation, greedy set | after 2k | after 8k | 2k read | VRAM peak |
|---|---|---|---|---|---|---|
| stock | 0.084066 | 33.4 | 34.6 | 32.3 | 383 | 7,923 MiB |
| projection, scale 1 | 0.049889 | 32.5 | 34.0 | 31.5 | 380 | 7,925 MiB |
| LoRA form, scale 1 | 0.050020 | 24.8 | 22.7 | 22.6 | 337 | 8,062 MiB |

The projection gives the LoRA's divergence and costs 1.7-2.7% of the generation speed, against 26-35% for the LoRA.

## KL divergence

Against the CPU logits of OpenUncensored's own Q4_K_M file (`b9/gate/base-c512.bin`: 8 x 512 tokens of chat text),
on the card, `-fitt 1536`, f16 KV cache (as the reference).

| Configuration | default batch | `-ub 1` |
|---|---|---|
| stock, candidate | 0.084066 | 0.084779 |
| stock, perf4 (no 191) | 0.084066 | |
| projection scale 0 | 0.084066 | 0.084779 |
| projection scale 0.5 | 0.058662 | 0.061798 |
| projection scale 1 | 0.049889 | 0.052924 |
| LoRA scale 1 | 0.050020 | 0.051457 |
| with the expert list and CPU share: stock, candidate | 0.084066 | 0.086306 |
| same, perf4 | | 0.086306 |
| same, projection scale 0 | 0.084066 | 0.086306 |
| same, projection scale 1 | 0.049889 | 0.050918 |

Error bars are about +-0.003 (scale 1) and +-0.004 (stock). Scale 0 gives the stock digits in every case: a zero
scale keeps the adapter out of the graph. The projection and the LoRA agree within the error bars; only rounding
separates them (the LoRA's lora_a is B^T times the dequantized stock weight, the projection reads the output).
At the default batch (512-token ubatches) the expert list's fixed tables are not used, so list on and off give the
same digits; at `-ub 1` they are, and the projection keeps them in use (with a LoRA the cache's CPU share is off).
The uncensored file itself scores 0.0125 against its own CPU logits; the remaining 0.050 of the stock weights plus
the edit is the difference between the two quantizations (ggml-org's plain Q4_K_M against OpenUncensored's imatrix
Q4_K_M with Q6_K down projections), which no form of the edit can remove.

## Speed

llama-server with `start-qwen4.sh`'s settings (32k, q8_0 cache, MTP n1, `-b`/`-ub 2048`, shipped fit target) and the
expert list with CPU share 1 (the uncensored file's list under the stock file's name), headless, load <= 4, two
rounds, the second in reverse order. tok/s, means of two rounds (rounds within 0.7% of each other):

| Image, adapter | generation, greedy set | after a 2k prompt | after 8k | 2k read | 8k read |
|---|---|---|---|---|---|
| perf4, none | 33.40 | 34.61 | 32.29 | 383.1 | 380.3 |
| candidate, none | 33.44 | 34.61 | 32.29 | 383.4 | 380.7 |
| candidate, projection loaded at scale 0 | 33.42 | 34.64 | 32.28 | 383.8 | 381.0 |
| candidate, projection scale 1 | 32.55 | 33.98 | 31.47 | 380.2 | 377.5 |
| candidate, LoRA scale 1 | 24.79 | 22.69 | 22.61 | 336.8 | 337.2 |

Greedy texts: perf4, the candidate and the candidate with the projection at scale 0 give the same six texts; scale 1
gives the same six other texts in both rounds. The projection costs 208 small nodes per token (4 per edited output);
the LoRA costs a mul_mat_id pair per expert down product, on the CPU for the experts in system RAM, and turns off the
list.

## Per-request toggle

One server with the adapter loaded at scale 0 and the list on (`--lora-scaled FILE:0`), requests with no `lora` field,
`"lora":[{"id":0,"scale":0}]` and scale 1, each twice: 0 mismatches (no field = scale 0 = its repeat; scale 1 = its
repeat and differs from scale 0). A 2k prompt with `cache_prompt`: a scale change reads the prompt again (cache_n 0),
the same scale reuses it, and switching back to an earlier scale restores the saved prompt (cache_n 2051).

That server's scale-0 texts matched the stock server's in 2 of 6 prompts. Its list cache was 1,528 MiB instead of
1,524 MiB (free VRAM at its load), so a few experts ran on the other side of the CPU/GPU split. The bench servers
with the same 1,524 MiB cache gave identical texts with and without the adapter at scale 0.

## Use

```
PYTHONPATH=<llama.cpp>/gguf-py tools/projection_adapter.py edit.safetensors qwen4-ou-edit-proj.gguf
llama-server ... --lora-scaled qwen4-ou-edit-proj.gguf:0     # stock by default, per request "lora":[{"id":0,"scale":1}]
```

Any scale works; 1 is the edit as published (s = 1.5), 0.5 half of it.

## Slot save and restore with an adapter (patch 192)

llama-server keeps, per slot, the adapter scales its cached tokens were computed with, and clears the cache when a
request's scales differ. Slot files did not store those scales, and a restore left the slot's old list in place. With
the projection adapter loaded at scale 0, every restored conversation was therefore read again in full on its first
request; and a restore into a slot last used at another scale reused the file's cache under the wrong scale. Patch 192
appends the scales and adapter paths to the slot file and gives them back to the slot on restore; a file without them,
or saved under other adapter files, leaves the list empty, so the next request with an adapter reads the prompt again.

Measured 2026-12-19, image before the patch (ebb8906eff28, now `:pre-192`) against the image with it (cc149943da2e, now
`:latest`), stock Qwen4-35B-A3B with the projection adapter, 32k q8_0 cache, headless. A 5.4k-token conversation;
"park + resume" = slot save, server stop, new server at the current scale, slot restore. cache_n of the next request:

| Step | before | with 192 |
|---|---|---|
| park + resume at scale 0 | 0 (5,617 tokens read) | 5,594 (23 read) |
| scale 0 -> 1, next request | 0 | 0 |
| park + resume at scale 1 | 0 (5,834 read) | 5,813 (21 read) |
| scale 1 -> 0 on the restored cache | 0 | 0 |
| scale-1 file restored into a slot last used at scale 0, request at scale 0 | 5,813 (wrong state reused) | 0 |

With the patch the last request's reply is byte-identical to the same prompt computed fresh at scale 0; before it, the
reply differed. Replies after a reused restore are byte-identical to the old image's replies after the full re-read.
Three fresh prompts at scale 0 and three at scale 1 on a fresh server give the same replies on both images. KL
divergence: stock 0.084066, projection scale 1 0.049889, the digits of the table above. Resume with the 5.6k-token
conversation: 11.0-11.2 s (server start + restore); the re-read it saves cost 21-31 s.
