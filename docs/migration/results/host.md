# Host side: Ollama overhead and CPU experts (2026-12-11)

Measured on a Ryzen 7 2700X (8 cores, AVX2, DDR4-2800 dual channel) with an RX 590, on the
shipped Ollama image (llama.cpp b12973, ROCm 10.2). These are first-round results. The
candidate image and the full gate are not done yet.

## Ollama against its own llama-server

The same container, model placement and prompts were used for each path. Each prompt went
three ways: through Ollama's /api/chat, through /v1/chat/completions, and straight to the
llama-server child with the prompt that Ollama rendered. Each figure is the mean of 2 rounds,
in generated tok/s.

| model | path | short answers | after 2k prompt | after 8k prompt |
|---|---|---|---|---|
| Gemma 4 26B-A4B, 64k | Ollama | 33.17 | 38.36 | 33.99 |
| | direct | 33.02 | 38.23 | 34.65 |
| Qwen3.6 35B-A3B, 32k | Ollama | 35.28 | 37.70 | 37.65 |
| | direct | 37.71 | 41.12 | 40.07 |

Ollama's own request handling costs nothing measurable, and time to first token is the same
within noise. The 35B gap has a different cause. The Qwen Modelfiles set presence_penalty 1.5
(the model card's recommendation), and llama.cpp's penalties sampler then does a hash lookup
for every one of the 248,320 vocabulary entries on each generated token: 1.6 ms per token on
this CPU. Patch 175 (patches/ollama/llama-cpp-sched/175-sampler-penalties-by-id.patch) cuts
this to the at most penalty_last_n penalized tokens, and the output is identical.

These numbers come through Ollama, with the 35B and the patched libllama.so mounted into the
shipped image, in tok/s:

| | short answers | after 2k | after 8k | prompts 2k / 8k |
|---|---|---|---|---|
| without 175 | 35.35 | 38.25 | 38.03 | 599 / 570 |
| with 175 | 37.83 (+7.0%) | 41.44 (+8.3%) | 40.35 (+6.1%) | 600 / 573 |

All 11 greedy texts are identical. The sampler chain on its own takes 1,919 us per token
before the patch and 427 us after it; the same chain with no penalty takes 371 us. Every
model whose requests carry a repeat, frequency or presence penalty gains, and so does Qwen 4
when a client sends one. Gemma does not send a penalty and is unaffected.

## CPU experts

The CPU path was instrumented per graph during generation. One CPU graph is one layer's
listed-cache misses. The bandwidth floor is 40-41 GB/s (AVX2 read test, 2-16 threads).

| model | expert type | speed |
|---|---|---|
| Qwen3.6 35B-A3B | q4_K | 37 GB/s |
| | q6_K | 37.7 GB/s |
| Qwen 4 35B-A3B | q4_K | 36.5-37.6 GB/s |
| | q6_K | 36.8-37.5 GB/s |
| Gemma 4 | q8_0 | 37 GB/s |
| | q5_0 | 35 GB/s |
| | q4_K gate_up | 32.4 GB/s |

The CPU experts run at 90-94% of the floor. The one exception is Gemma's q4_K gate_up at
81%. Even if all of that gap sat on the critical path, closing it would be worth at most
about 1.2 ms of a 30.5 ms token. Waking the thread pool costs 1-1.5 us per graph, and the
other CPU ops cost less than 10 us.

- **Repacked q4_K (AVX2 8x8):** no gain for one-token expert products (253.8 vs 250.9 us on
  Gemma's shape, 8 threads). A repacked CPU copy of the experts is not worth its RAM.
- **Huge pages:** the pinned expert buffer is backed by them. Gemma has 15.6 GB of 16.0 GB
  RSS in AnonHugePages, the 35B 19.6 of 19.9 GB and Qwen 4 32.5 of 33.6 GB.
- **Threads:** 16 threads on 16 logical CPUs take 6.7 ms per expert product, against
  about 0.25 ms at 8, so 8 stays the default. Strict affinity and poll settings gave no
  consistent gain in the microbenchmark. The end-to-end thread sweep is still running.
