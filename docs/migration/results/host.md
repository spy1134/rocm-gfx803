# Host side: Ollama overhead and CPU experts (2026-12-11)

Measured on a Ryzen 7 2700X (8 cores, AVX2, DDR4-2800 dual channel) with an RX 590, on the
shipped Ollama image (Ollama 0.40.21, llama.cpp b12973, ROCm 10.2). One change came out of it:
patch 175 (patches/ollama/llama-cpp-sched/175-sampler-penalties-by-id.patch), 6-8% faster
generation for every model whose requests carry a repetition penalty.

## Ollama against its own llama-server

Same container, same model placement, same prompts. Each prompt went through Ollama's
/api/chat, through /v1/chat/completions, and straight to the llama-server child with the prompt
Ollama rendered. Mean of 2 rounds, generated tok/s:

| model | path | short answers | after 2k prompt | after 8k prompt |
|---|---|---|---|---|
| Gemma 4 26B-A4B, 64k | Ollama | 33.17 | 38.36 | 33.99 |
| | direct | 33.02 | 38.23 | 34.65 |
| Qwen3.6 35B-A3B, 32k | Ollama | 35.28 | 37.70 | 37.65 |
| | direct | 37.71 | 41.12 | 40.07 |

Ollama's own request handling costs nothing measurable. Time to first token is the same within
noise.

The 35B gap is the sampler. The Qwen Modelfiles set presence_penalty 1.5, as the model cards
recommend, and Ollama sends it with every request. llama.cpp's penalties sampler runs first in
llama-server's chain, so its candidate list is the whole vocabulary. It looked each of the
248,320 entries up in a hash map of recently generated tokens: 1.6 ms per generated token on
this CPU. Sampling runs between two decode steps, so the GPU and the CPU experts both wait for
it. One sampler chain of penalties, top-k 20, top-p, temperature and dist takes:

| | us per token |
|---|---|
| with presence_penalty 1.5, before patch 175 | 1,919 |
| with presence_penalty 1.5, with patch 175 | 427 |
| no penalty | 371 |

Patch 175 visits only the at most `penalty_last_n` penalized entries when the candidate list is
still in token order, and keeps the old loop otherwise. Each candidate gets the same arithmetic
as before, so the output does not change.

## Patch 175 on the image

Candidate image built from Dockerfile-Ollama with patch 175, against the shipped image. Same
Ollama settings (start-ollama.sh, fit target 857 MiB), greedy, 256 generated tokens, two
rounds. Figures are generated tok/s for each round, short chat answers / after a 2k prompt /
after an 8k prompt:

| model | without 175 | with 175 | gain |
|---|---|---|---|
| Qwen3.6 35B-A3B :32k (presence 1.5) | 35.46 / 38.25 / 38.00<br>35.27 / 38.23 / 37.97 | 38.10 / 41.41 / 40.30<br>38.11 / 41.53 / 40.40 | +7.8% / +8.4% / +6.2% |
| Qwen3.5 9B :32k (presence 1.5) | 32.59 / 32.11 / 31.70<br>32.84 / 32.29 / 31.94 | 34.81 / 34.39 / 33.39<br>34.77 / 34.33 / 33.40 | +6.3% / +6.7% / +5.0% |
| Gemma 4 26B-A4B :64k (no penalty) | 34.59 / 38.70 / 37.26<br>34.38 / 38.67 / 37.33 | 34.62 / 38.66 / 37.32<br>34.48 / 38.63 / 37.26 | none |

- Prompt reads did not change (35B 2k / 8k: 603-607 / 571-573 tok/s with and without).
- Greedy texts were identical in every pair, 11 of 11 per model and round.
- The 35B's KL divergence against the CPU (chat text, -ub 1, q8_0 cache) was 0.005219 ± 0.000179
  on both images. Logits do not pass through the sampler, so this is expected.
- Gemma's Modelfile sets no penalty, so Gemma is the control and stays level.
- Qwen 4 starts its own llama-server (start-qwen4.sh, no penalty set). It gains the same way
  whenever a client sends a penalty.

## CPU experts

The CPU path was instrumented per graph during generation. One CPU graph covers one layer's
misses of the hot-expert list cache. The host's read bandwidth floor is 40-41 GB/s (AVX2 read
test, 2-16 threads).

| model | expert type | bandwidth |
|---|---|---|
| Qwen3.6 35B-A3B | q4_K | 37 GB/s |
| | q6_K | 37.7 GB/s |
| Qwen 4 35B-A3B | q4_K | 36.5-37.6 GB/s |
| | q6_K | 36.8-37.5 GB/s |
| Gemma 4 | q8_0 down | 37 GB/s |
| | q5_0 down | 35 GB/s |
| | q4_K gate_up | 32.4 GB/s |

The experts run at 90-94% of the floor. The one exception is Gemma's q4_K gate_up at 81%.
Closing that gap would save at most about 1.2 ms of CPU time per 30.5 ms token, and less of it
lies on the critical path. Waking the thread pool costs 1-1.5 us per graph, and the other CPU
ops cost less than 10 us.

- **Isolated kernels:** one-token expert products on the models' shapes reach the floor
  outside the model. Quiet host, 5 experts, 8 threads:

  | type | GB/s |
  |---|---|
  | q4_K, Gemma shape | 38.9-40.4 |
  | q4_K, 35B shape | 36.5-41.2 |
  | q8_0 | 41.4-41.7 |
  | q5_0 | 39.7-39.9 |
  | q6_K | 38.1 |

  Gemma's q4_K loses the extra time only inside the model. The cause is not known; the
  35B's q4_K reaches 92% there.
- **Repacked q4_K (AVX2 8x8 layout):** no gain for one-token expert products. Gemma's shape
  takes 279.9 vs 275.9 us and the 35B's 81.4 vs 71.7 us, at 8 threads. AVX2 repacking exists
  only for Q4_0, Q4_K, IQ4_NL and MXFP4, so Gemma's Q8_0/Q5_0 experts and the Qwen models'
  Q6_K experts cannot use it at all. A repacked CPU copy of the experts is not worth its RAM,
  and --no-host, which exists to allow that repacking, is not worth its loss of prompt
  offload.
- **Huge pages:** the pinned expert buffer is backed by them.

  | model | AnonHugePages | RSS |
  |---|---|---|
  | Gemma | 15.6 GB | 16.0 GB |
  | 35B | 19.6 GB | 19.9 GB |
  | Qwen 4 | 32.5 GB | 33.6 GB |

- **Threads, end to end** (llama-server, list cache, greedy set, generated tok/s):

  | | t6 | t7 | t8 | t12 | t16 | t8 strict 0-7 | t8 poll 100 | t8 poll 0 |
  |---|---|---|---|---|---|---|---|---|
  | Gemma 4 64k | 34.03 | 34.31 | 34.49 | 33.80 | 5.79 | 32.31 | 33.95 | 30.41 |
  | Qwen3.6 35B 32k | 37.66 | 37.82 | 37.79 | 35.91 | 34.71 | 37.94 | 37.90 | 34.79 |

  8 threads, the default, stays. 16 threads on 8 cores with SMT collapses on Gemma: the
  thread pool's barrier spins against the runtime's own threads. Poll 0 costs 7-12%.

Nothing in the CPU expert path reaches the 3% bar, so the path is left unchanged.

## Upstream report draft (not filed)

> **llama-sampler: penalties sampler does a hash lookup per vocabulary entry (1.5 ms/token at
> a 250k vocabulary)**
>
> `llama_sampler_penalties_apply` loops over every candidate and calls
> `token_count.find(cur_p->data[i].id)`. In llama-server's default chain the penalties sampler
> runs first, so the candidates are the whole vocabulary. With Qwen3.5/3.6/4 (248,320 tokens)
> and presence_penalty 1.5, which the Qwen model cards recommend, this costs 1.6 ms per
> generated token on a Ryzen 7 2700X. A sampler chain of penalties, top-k 20, top-p,
> temperature and dist measures 1,919 us per token, against 298 us without the penalty.
> Generation runs 6-8% slower than without the penalty with a 35B-A3B MoE at ~38 tok/s, and
> the share grows with generation speed.
>
> Suggested fix: when every penalized token `t` has `cur_p->data[t].id == t` (the candidate
> list is still the vocabulary in token order), apply the penalties to those at most
> `penalty_last_n` entries directly. Otherwise keep the existing loop. Candidate ids are
> unique, so both paths change the same entries with the same arithmetic. With this change the
> chain takes 427 us per token, generation matches the no-penalty speed, and greedy output is
> unchanged.
