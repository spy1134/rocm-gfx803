# tools/

Checks, benchmarks and debugging aids for the gfx803 stack. "Base image" is
`rocm-gfx803:rocm10.2`, "ComfyUI image" `rocm-gfx803-comfyui:latest`, "Ollama
image" `rocm-gfx803-ollama:latest`; "host" means outside any container. Card
checks need `--device=/dev/kfd --device=/dev/dri --group-add video`.

## Benchmarks and accuracy runs

| tool | what it does | runs in |
| --- | --- | --- |
| `llm-bench/llmbench.py` | LLM speed and greedy text through Ollama or llama-server: a fixed greedy prompt set, plus 2k and 8k prompts for prompt-read and generation speed | host, against the Ollama image or a llama-server |
| `llm-bench/kldpos.py` | per-position KL divergence between two `llama-perplexity --kl-divergence-base` files, with the worst positions in context | host (numpy) |
| `llm-bench/textcmp.py` | how many leading words two `llmbench.py` result files' greedy texts share | host |
| `sdxl-check/sdxl.py`, `sdxl_compare.py` | a fixed SDXL txt2img run queued on ComfyUI, then its latents and images against a baseline run | host, against the ComfyUI image |
| `sdxl-check/unet_eval.py`, `unet_compare.py` | one SDXL UNet evaluation per noise level with every block's output saved, compared block by block against a float32 CPU reference | ComfyUI image |
| `copy-overlap/bwprobe.hip` | host-to-device copy bandwidth and copy/compute overlap on two streams, the way patch 154 uses them | base image (hipcc) |
| `unet_breakdown.py` | an SD 1.5 UNet step broken down by operation type | ComfyUI image |
| `train_ab.sh` | a 20-step LoRA training run on a fixed data set, with its own MIOpen find database and peak VRAM | host, starts the ComfyUI image |
| `train_steps.py`, `train_tb_loss.py` | step times and losses from a training log; per-step losses from its TensorBoard record | host; `train_tb_loss.py` needs tensorboard (the ComfyUI image has it) |
| `imgvalidate.sh` | validates a freshly built base image: its own end-state check, then smoke test, coherence probes, the SGEMM shim sweep and the op suite on the card | host, starts the image it is given |

## Correctness checks

| tool | what it does | runs in |
| --- | --- | --- |
| `correctness-suite/` | MIOpen sweeps of single ops against a CPU reference (`*_sweep.cpp`, `shapes/`, `build.sh`, `run_all.sh`), the PyTorch op suite (`torch_op_suite.py`), the fp16 GEMM sweep of the SGEMM shim (`fp16_gemm_sweep.py`), and PyTorch-level checks in `pytorch/`; see its README | base image (ComfyUI image where a check needs transformers or ComfyUI) |
| `correctness-suite/model_bisect.py` | bisects an ONNX model node by node against the CPU execution provider | rocm-6.4.4 branch's images only: the 10.2 images have no ONNX Runtime |
| `correctness-suite/pytorch/migraphx_check.py` | MIGraphX integer reductions and fp16 dot | rocm-6.4.4 branch's images only: the 10.2 images have no MIGraphX |
| `correctness-suite/triton_dot_probe.py` | whether Triton can compile an fp16 or i8 dot for gfx803 | needs Triton, which the images do not ship |
| `gate/bringup/` | does the ROCm 10.2 runtime run the card: rocminfo, HIP and HSA vector adds, queue sizes, image calls | base image |
| `gate/runtime/` | the runtime fixes: cache maintenance across dispatches, device printf, queue eviction, copies under churn, pageable memory | base image |
| `gate/compiler/` | one card reproducer per gfx8 code generation patch in `patches/llvm` and for comgr's device libraries | base image |
| `gate/blas/` | rocBLAS, the SGEMM shim and rocSOLVER called directly, without PyTorch | base image (plus a numpy/scipy virtual environment) |
| `gate/miopen/` | MIOpen fusion, batch norm and convolutions at library level, and which comgr MIOpen loads | base image |
| `gate/pytorch/` | PyTorch 2.15 checks the older suite does not cover: warp-size kernels, `torch._int_mm`, the compiler reproducers, torchaudio | base image |
| `tc-staleness/` | probes of the cross-dispatch L1 staleness bug that `patches/clr/clr-gfx8-tc-invalidate-10.2.patch` fixes | base image |
| `reduce-harness/` | MIOpen's reduction kernels driven through hipModule with buffer address reuse, the minimal repro of the same staleness bug | base image (rebuild its code objects first) |
| `repros/` | older single-bug reproducers for rocBLAS and MIOpen, from the investigations recorded in `docs/history/` | base image |

## Debugging a hang or a fault

| tool | what it does | runs in |
| --- | --- | --- |
| `gpu-hang-capture/` | continuous card logging, and a capture of queue state and the running kernel the moment a compute queue stops making progress | host, as root |
| `gfx803-wave-debug/` | reads the hung waves' PCs, registers and code through debugfs; `repro-and-capture.sh` reruns a workload until it hangs | host, as root (debugfs) |
| `host-setup/` | a systemd unit that clears ASPM in the card's PCIe link control registers at every boot, for boards whose firmware keeps ASPM control from Linux; its PCI addresses are one host's, edit them first | host |

## LLM tooling

| tool | what it does | runs in |
| --- | --- | --- |
| `moe_hot_calibrate.py` | chooses the hot experts of an Ollama MoE model (patch 140's list) from transcripts of `moe_hot_prompts.json` (chat; `--prompts moe_hot_prompts_code.json` for a coding model) | host, starts the Ollama image's llama.cpp programs |
| `projection_adapter.py` | converts a directional-ablation edit (`<weight>.B` / `<weight>.s` safetensors, W' = W - s B B^T W) into a projection adapter for llama-server (patch 191): one basis per layer output, loaded with `--lora` and switched per request | host (numpy, gguf-py of a llama.cpp checkout) |

## Stable Diffusion kernels

| tool | what it does | runs in |
| --- | --- | --- |
| `ComfyUI-gfx803-attention/` | the ComfyUI node that hooks attention, GEGLU and GroupNorm + SiLU to the kernels below; `install.sh` links it into a ComfyUI tree | ComfyUI image (built in) |
| `gfx803_fused_attention.hip`, `gfx803_attention.py` | fused online-softmax attention for gfx803 and its PyTorch wrapper | ComfyUI image (built into `/opt/gfx803-attn`) |
| `gfx803_geglu.hip`, `gfx803_geglu.py` | fused GEGLU | ComfyUI image |
| `gfx803_group_norm_silu.hip`, `gfx803_norm.py` | fused GroupNorm + SiLU | ComfyUI image |
