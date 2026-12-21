# rocm-gfx803: ROCm 10.2 for AMD Polaris (gfx803)

Run local language models, Stable Diffusion and LoRA training on Radeon RX 460-590 and R9 Fury/Nano cards, fast and
with results you can trust.

AMD dropped these cards (gfx803, "Polaris") from ROCm in version 6.0. Stock ROCm 10.2 does not even see the card,
and the parts that can be made to run often return wrong numbers or run far below what the hardware can do. This
project rebuilds the parts of ROCm 10.2, PyTorch 2.15 and llama.cpp/Ollama that are wrong or slow on gfx8, and
checks every fix against a CPU reference, because the usual failure on this hardware is a program that finishes and
returns wrong results. Everything ships as Docker images built from this repository.

## What runs

| Workload | Image | Start with | Headline (RX 590 8 GB, no desktop on the card) |
| --- | --- | --- | --- |
| Local language models through Ollama, including mixture-of-experts (MoE) models whose experts stay in system RAM | `rocm-gfx803-ollama:latest` | `./start-ollama.sh` | Gemma 4 26B-A4B (64k context) 37.1 tok/s, reads a 2,000-token prompt at 462 tok/s; Qwen3.6 35B-A3B 41.5 tok/s, 601 tok/s |
| Qwen 4 35B-A3B through llama-server (Ollama cannot load it yet), with vision and its MTP drafter | `rocm-gfx803-ollama:latest` | `./start-qwen4.sh` | 33.6 tok/s, 2,000-token prompt at 348-363 tok/s (401 without the drafter); 26.6 tok/s 127k tokens deep with `PRESET=long` |
| ComfyUI: Stable Diffusion 1.5 and SDXL, with a gfx803 attention node | `rocm-gfx803-comfyui:latest` | `./start-comfyui.sh` | SD 1.5 UNet step 342 ms (512 px, CFG); SDXL 1024 px about 2.9 s per step |
| LoRA training for SD 1.5 (sd-scripts, `gfx803-train`) in 8 GB | `rocm-gfx803-comfyui:latest` | `./start-comfyui.sh bash` | 2.5-2.6 s per step (fp16, batch 1, gradient accumulation 4) |
| Your own PyTorch 2.15 code on gfx803 | `rocm-gfx803:rocm10.2` | `container-args.sh` | rocBLAS, MIOpen, rocSOLVER, rocSPARSE and PyTorch rebuilt for gfx803 |

The full tables with the configuration of every row are in
[`docs/migration/results/m3.md`](docs/migration/results/m3.md) (language models) and
[`docs/migration/BASELINE.md`](docs/migration/BASELINE.md) (image generation, training, the earlier stack).

## Qwen 4 35B-A3B: built to run fast here

Qwen 4 35B-A3B has 256 experts, sparse attention with an indexer, and an n-gram table beside its weights. On an 8 GB
card most of it lives in system RAM. Stock llama.cpp runs it, but slowly; this stack generates about 1.8x faster and
reads prompts about 12x faster than stock llama.cpp on HIP, with the same accuracy against the CPU.

| Build | Settings | Generation (tok/s) | Prompt read (tok/s) | KL divergence vs CPU |
| --- | --- | --- | --- | --- |
| Stock llama.cpp b12997, HIP, on this stack's ROCm libraries | 8k context, f16 KV cache, default batch, no drafter, `-fitt 1536` | 18.3 | 32.8 (2,595 tokens) | 0.0132 |
| Stock llama.cpp b12997, Vulkan (RADV), `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` | same, `-fitt 2048` | 20.2 | 171 (2,595 tokens) | 0.0132 |
| This stack, the llama.cpp port alone | same as the first row | 20.6 | 280 (2,595 tokens) | 0.0125 |
| This stack, `start-qwen4.sh DRAFT=0` | 32k context, q8_0 KV cache, `-b/-ub 2048`, expert list, patches 156-162 | 27.1 | 401 (2k), 403 (8k) | 0.0143 (q8_0 cache, `-ub 1`) |
| This stack, `start-qwen4.sh` (default) | same + MTP drafter, one token per step | 33.6 | 348 (2k), 363 (8k) | |

All rows: Qwen4-35B-A3B-Uncensored-Q4_K_M (from OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF, the file
`start-qwen4.sh` defaults to), greedy, weights and n-gram table read into RAM at start (`-lm none -lzm off`; left
memory-mapped, generation falls to 4-7 tok/s), headless. The first three rows were measured in one session
([`b9.md`](docs/migration/results/b9.md)), the fourth on an earlier build of the shipped image
([`m2.md`](docs/migration/results/m2.md)), the last on the shipped image
([`m3.md`](docs/migration/results/m3.md); its 2k read includes one slow read, the other round read 363). Where the
difference comes from:

- **Prompts:** the Q4_K matrix kernels. Stock llama.cpp picks a Q4_K tile that spills registers on gfx803, and ROCm
  10.2's compiler stopped forming the 24-bit multiply-add these kernels use for byte products; patch 100 and the
  compiler patch 0010 fix both. Batches of 2,048 tokens copy each expert to the card once per batch (+40%).
- **Generation:** the q8_0 KV cache runs a gfx803 decode attention kernel (+19% at 8k tokens deep), the most-used
  experts stay on the card (+9.5% with 3.6 GB of them), and three Qwen 4 kernels (BF16 mat-vec, shared-expert work
  overlapped with the CPU, fused hyper-connections: patches 160-162) add 19-23%. The HIP runtime's gfx8
  cache-maintenance packet runs only behind the kernels that can leave a stale cache line instead of ahead of every
  kernel, which shortens the gap between the ~2,000 kernels of a token.
- **Long context:** the gfx803 decode attention kernel also reads a q4_0 KV cache (patch 190), so 128k tokens fit
  beside a light desktop, and at that depth it reads only the cache rows Qwen 4's indexer keeps (patch 199):
  `PRESET=long` generates 28.8 tok/s at 8k tokens deep and 26.6 at 127k.
- **Drafting:** the MTP head has the card verify two tokens at once; patches 156-158 make that cheap on hardware
  without integer dot products, 176 and 177 keep the mat-vec fusions and paired dot products at 2-4 tokens, and 159
  keeps the expert list working for those batches.

[`docs/FINDINGS.md`](docs/FINDINGS.md) explains each cause;
[`docs/OPTIMIZATION_TARGETS.md`](docs/OPTIMIZATION_TARGETS.md) lists what could still get faster.

## Compared with upstream and with the earlier stack

Stock ROCm 10.2 does not enumerate a gfx803 card at all. The "upstream" column runs upstream Ollama 0.40.19 with
llama.cpp b12734, without this repository's llama.cpp patches, on gfx803-rebuilt ROCm libraries
([`b1.md`](docs/migration/results/b1.md)). The earlier stack is this repository's ROCm 6.4.4 images
([`BASELINE.md`](docs/migration/BASELINE.md)). All through Ollama's server, headless, q8_0 KV cache, mean of the
greedy short-answer set.

| Model and measurement | Upstream llama.cpp | Earlier stack (ROCm 6.4.4) | This stack (ROCm 10.2) |
| --- | --- | --- | --- |
| Gemma 4 26B-A4B heretic-ara i1-Q4_K_M, 64k: generation | 20.0 tok/s | 31.3 tok/s | **37.1 tok/s** |
| same, 2,000-token prompt read | 24.7 tok/s | 451 tok/s | **462 tok/s** |
| Qwen3.6 35B-A3B heretic Q4_K_M, 32k: generation | 24.4 tok/s | 36.2 tok/s | **41.5 tok/s** |
| same, 2,000-token prompt read | 30.0 tok/s | 597 tok/s | **601 tok/s** |
| Qwen3.5-9B-Heretic-Q4_K_M (dense), 32k: generation | | 31.4 tok/s | **36.1 tok/s** |
| same, with its MTP head as drafter (the earlier stack through llama-server) | | 31.9 tok/s | **50.2 tok/s** |
| Qwen 4 35B-A3B | does not load in Ollama 0.40.19 | does not run | **33.6 tok/s** (`start-qwen4.sh`) |

| Image generation and training | Earlier stack (ROCm 6.4.4) | This stack (ROCm 10.2) |
| --- | --- | --- |
| SD 1.5 UNet step, 512 px, CFG batch 2, gfx803 attention node | 343 ms | 342 ms |
| SDXL 1024 px, 20 euler steps (Pony Diffusion V6 XL, fp16) | 2.8 s per step | 2.86-2.94 s per step (measured with other work on the host) |
| SD 1.5 LoRA training step (fp16, warm MIOpen database) | 2.60 s | 2.50-2.60 s |
| SDXL fp16 UNet error against a float32 CPU UNet | 1x | 0.97-0.98x |

Generation is mostly limited by memory bandwidth, so the move to 10.2 kept it level or better; the 10.2 compiler and
runtime needed their own fixes to get there (SDMA copies, paged host memory, the compiler patches 0006-0010). The
whole parity table is in [`docs/migration/README.md`](docs/migration/README.md).

## Quick start

```
git clone https://github.com/spy1134/rocm-gfx803.git
cd rocm-gfx803
./setup.sh                        # check the machine and build the images
./start-ollama.sh                 # Ollama at http://127.0.0.1:11434
./start-ollama.sh run qwen3:8b    # chat with a small model in the terminal
./start-comfyui.sh                # ComfyUI at http://localhost:8188
./start-qwen4.sh                  # Qwen 4 at http://127.0.0.1:8092/v1 (model files: see --help)
```

`setup.sh` reports anything missing, asks which parts to build, and can be stopped and resumed. It builds the
compiler stage, the base, ComfyUI and Ollama in that order. The first build compiles LLVM, the math libraries and
PyTorch for gfx803 and takes many hours; later rebuilds reuse that work. Each start script explains its options in
its header (`./start-qwen4.sh --help`). [`docs/STACK.md`](docs/STACK.md) covers building, running, fitting models
into 8 GB and troubleshooting.

## Requirements

- **A gfx803 card:** RX 460, 470, 480, 540, 550, 560, 570, 580, 590 or R9 Fury/Nano. Everything here is measured on
  an RX 590 8 GB; the others share the instruction set and are untested. 8 GB of VRAM is needed for training and for
  the larger models.
- **Linux with Docker** and the buildx plugin, and your user in the `docker` group. Tested on kernel 6.18 LTS;
  kernels 6.12 and 6.13 have been reported to crash with these cards.
- **System RAM for MoE models:** their routed experts live in system RAM, so a 26-35B MoE model at Q4_K_M needs most
  of its file size free in RAM (16-34 GB). The measurements here come from a 64 GB host.
- **Disk:** about 100 GB free during the first build. The finished images share their layers: the base is about
  27 GB, ComfyUI adds about 4.4 GB and Ollama about 0.3 GB.

## What to expect, and limits

- **8 GB is the whole budget.** A desktop on the same card takes VRAM too. The start scripts read how much is in use
  at start and leave a margin beyond it (768 MiB for Ollama, 1,024 MiB for Qwen 4). With 950 MiB held the way a
  desktop holds it, every shipped model still fits; the tightest is Qwen 4 with its drafter (437 MiB free at peak).
  Start the servers with your usual programs already open.
- **A desktop on the same card** slows the MoE models a little (Gemma 4 37.1 -> 34.8 tok/s with 950 MiB held), and
  very long single GPU jobs can starve the compositor; run long benchmarks or stress tests with no desktop session on
  the card.
- **Gemma 4's drafter ships off.** It makes short answers 7-11% faster and wins after long prompts headless, but at
  64k beside a desktop it still loses 2% after a 2,000-token prompt: its VRAM pad comes out of the expert list
  ([`dv.md`](docs/migration/results/dv.md)). Turn it on per request with `draft_num_predict 1`.
- **Qwen3.5 9B's MTP head ships off, and is yours to turn on.** It fits beside a desktop (563 MiB free at peak with
  950 MiB held) and generates 37% faster on short answers and 25-44% faster after long prompts, but reads prompts 7%
  slower. Send `draft_num_predict 1` with a request, or set it in a copy of the Modelfile
  ([`perf3.md`](docs/migration/results/perf3.md), [`m3.md`](docs/migration/results/m3.md)).
- **Not in the 10.2 images:** MIGraphX and ONNX Runtime (use the `rocm-6.4.4` branch), and HIP image/texture objects
  (ROCm 10.2's image library no longer supports gfx8).
- **Rare 1-2 s pauses** can happen when the host compacts memory under pressure and the driver briefly evicts the GPU
  queues; the images make them rare (the earlier stack had them too). The cause and the host settings that reduce
  them are in [`docs/FINDINGS.md`](docs/FINDINGS.md).
- **Mining-edition cards** often ship with memory clocked above its rating, which causes faults and freezes that look
  like software bugs. Check the memory clock first ([`docs/STACK.md`](docs/STACK.md)).
- **Keep the driver's compute-wave save and restore on** (`amdgpu.cwsr_enable`, default 1). With it off, a
  device-side assert resets the whole GPU instead of ending one program.
- **If you write your own HIP code:** an atomic on fine-grained host memory whose result the kernel does not use
  stores its operand instead of updating the value (`atomicAdd()` of 5 to 1 leaves 5). Use the returned value, or
  keep such counters in device memory.

## How correctness is checked

Every fix is held against a CPU reference, never against "it runs":

- **llama.cpp:** the full `test-backend-ops` suite against the CPU (22,431 of 22,431 cases on the shipped
  llama.cpp, plus gfx803-specific attention, skipped-expert and masked-row cases), and KL divergence of whole models
  against the CPU backend (Qwen3.6 35B 0.0052, Qwen3.5 9B 0.0038, Qwen 4 0.0125-0.0143).
- **PyTorch:** OpInfo sweeps against the CPU in fp32 and fp16, plus checks of the operators whose kernels count lanes
  per warp.
- **Math libraries and the runtime:** library-level checks of rocBLAS, rocSOLVER, MIOpen and the HIP runtime
  (`tools/gate/`), stale-cache probes (`tools/tc-staleness/`), and a sweep of every Tensile assembly GEMM that uses a
  work-group mapping above 1.
- **Images:** the SDXL UNet in fp16 against a float32 CPU UNet, block by block (`tools/sdxl-check/`).

[`docs/FINDINGS.md`](docs/FINDINGS.md) gives each bug's symptom, cause, fix and how to reproduce the check.

## Where to dig

| Document | What it holds |
| --- | --- |
| [`docs/STACK.md`](docs/STACK.md) | How the images are built and run: components and pins, every patch set, the compiler flags, the start scripts, fitting 8 GB, host caveats |
| [`docs/FINDINGS.md`](docs/FINDINGS.md) | What breaks on gfx803, why, and how each fix was checked |
| [`docs/OPTIMIZATION_TARGETS.md`](docs/OPTIMIZATION_TARGETS.md) | Where the time goes, what has been measured, what could still get faster |
| [`docs/migration/`](docs/migration/README.md) | The move from ROCm 6.4.4 to 10.2, phase by phase, with every measurement |
| [`docs/history/`](docs/history/README.md) | Investigations of the earlier stack, with the method used to find the GEMM bugs |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | How changes are made and checked here |

| Path | What it holds |
| --- | --- |
| `Dockerfile`, `Dockerfile-ComfyUI`, `Dockerfile-Ollama` | the base (ROCm 10.2 with the gfx803 runtime, compiler, math libraries and PyTorch), ComfyUI with training, Ollama with llama.cpp |
| `setup.sh`, `start-*.sh`, `container-args.sh` | the setup check, the builds and the launchers |
| `patches/` | every source patch the images apply, each with a header that says why |
| `runtime/`, `training/` | Python fixes installed into the base image; the training tools in the ComfyUI image |
| `tools/` | correctness checks, benchmarks, the ComfyUI attention node, host setup and hang capture ([`tools/README.md`](tools/README.md)) |

## The earlier stack

The ROCm 6.4.4 stack (PyTorch 2.8, MIGraphX and ONNX Runtime for gfx803) lives on the
[`rocm-6.4.4` branch](https://github.com/spy1134/rocm-gfx803/tree/rocm-6.4.4).

## Origin and credit

This project grew out of [Schaka/rocm-gfx803](https://github.com/Schaka/rocm-gfx803). Schaka built the original ROCm
6.4.4 setup for Polaris, found and fixed its first rocBLAS and MIOpen bugs, and wrote the first SGEMM shim, the
correctness suite, the stale-cache probes, the host setup notes and the investigations archived in
[`docs/history/`](docs/history/README.md), including the method that found the GEMM bugs. Much of this repository
rests on that work. Thank you, Schaka.

- [robertrosenbusch/gfx803_rocm](https://github.com/robertrosenbusch/gfx803_rocm) and
  [woodrex83/ROCm-For-RX580](https://github.com/woodrex83/ROCm-For-RX580) showed that ROCm 6.x with libraries rebuilt
  for gfx803 works and which settings Polaris needs; gfx803_rocm is also the source of the kernel-version warning.
- The root-cause analysis in [ROCm/clr#269](https://github.com/ROCm/clr/issues/269) and the patched runtime in
  [lucbruni-amd/TheRock](https://github.com/lucbruni-amd/TheRock/tree/lb/gfx803-polaris-support) explained why newer
  ROCm drops Polaris at the runtime level.
- Built on AMD's [ROCm](https://github.com/ROCm) and [TheRock](https://github.com/ROCm/TheRock),
  [LLVM](https://github.com/llvm/llvm-project), [PyTorch](https://github.com/pytorch/pytorch),
  [llama.cpp](https://github.com/ggml-org/llama.cpp), [Ollama](https://github.com/ollama/ollama),
  [ComfyUI](https://github.com/comfyanonymous/ComfyUI) and [sd-scripts](https://github.com/kohya-ss/sd-scripts).

## License

This repository is under the MIT license ([`LICENSE`](LICENSE)). Some files carry code written by Schaka for the
original rocm-gfx803, which he also released under MIT; [`NOTICE`](NOTICE) lists those files. The patches modify
upstream projects, and the patched files stay under their upstream projects' licenses.
