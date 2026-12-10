# Phase 0 result: baseline of the 6.4.4 stack

## Result

Measured 2026-11-29/30 on the RX 590. Every check that a later gate names has a number or a pass count in
[`BASELINE.md`](../BASELINE.md); no GPU fault in the kernel log for the whole run. Raw logs, saved tensors and texts
are not published. The baseline froze the 6.4.4 stack's outputs and speeds as files, so every later phase compared
against data instead of memory.

## How it ran

Three phase driver scripts (not published) ran the checks: one for the base image, one for the Ollama image, one for
the ComfyUI image. Each step writes its own log, runs under `timeout`, is followed by a kernel-log check (stop at the
first GPU fault) and leaves a marker file for resuming. A step is `FAILED` when it exits non-zero or its log holds a
Python traceback other than an "Exception ignored in" destructor message at exit; `EXPECTED-FAIL` marks the runs that
must fail (the rocBLAS probe with the invalidate off). Each driver exits non-zero when a step failed.

| Driver | Image | What |
| --- | --- | --- |
| base | `rocm-gfx803:rocm6.4.4` | library-level and PyTorch checks, correctness suite, tc-staleness, `imgvalidate.sh`, OpInfo sweeps |
| LLM | `rocm-gfx803-ollama:latest` | `test-backend-ops`, KL divergence, greedy text and speed (`tools/llm-bench/llmbench.py`, `prompts.json`) |
| ComfyUI | `rocm-gfx803-comfyui:latest` | conv, UNet, top-k, attention checks, SD 1.5 step, SDXL (`tools/sdxl-check/sdxl.py`), LoRA training cold and warm |

Image ids run: f0acfa35d7f8 (base), 7c3a1bf01009 (ComfyUI), 2e53cc14d817 (Ollama). The host state is in
[`BASELINE.md`](../BASELINE.md) ("Conditions").

## Inventory of checks

"Added" = brought into `tools/` in this phase because a later gate names it. Time = wall time of the step in this
run.

| Check | Script | Command (as run) | Time |
| --- | --- | --- | --- |
| card enumerates | | `rocminfo`, count of `KERNEL_DISPATCH` agents (want 2) | 2 s |
| on-card smoke test | `verify.py` | `python3 -u verify.py` | 11 s |
| shim alpha=0 / K=0 | `tools/correctness-suite/pytorch/shim_alpha0_check.py` | as is | 5 s |
| shim bit identity (46) | `tools/correctness-suite/pytorch/shim_equal.py` (added) | `shim_equal.py OUT.pt`, then `torch.equal` per key against a reference file | 9 s |
| rocBLAS staleness probe (511) | `tools/tc-staleness/probe_rocblas.py` | `--max-n 64 --reps 6`; again with `CLR_GFX8_TC_INVALIDATE=0` (must stop at case 225) | 5 s each |
| linalg (204) | `tools/correctness-suite/pytorch/linalg_check.py` | as is, three runs | 9 s |
| rocPRIM ops (118) | `tools/correctness-suite/pytorch/rocprim_ops_check.py` | as is | 10 s |
| top-k (798) | `tools/correctness-suite/pytorch/topk_check.py` | in the ComfyUI image: it needs `transformers`, which the base image lacks | 8 s |
| batched eigh loop | `tools/correctness-suite/pytorch/eigh_batched_check.py` (added) | `33 4 300`, `31 8 40`, `34 8 40` | 5-6 s |
| rocSPARSE csrsort | `tools/correctness-suite/pytorch/rocsparse_csrsort_check.cpp` | `hipcc -O2 --offload-arch=gfx803 ... -lrocsparse` | 23 s |
| rocPRIM merge sort | `tools/correctness-suite/pytorch/rocprim_merge_sort_repro.hip` | `hipcc -O2 -std=c++17 --offload-arch=gfx803` | 10 s |
| sparse coalesce, softmax smem, torchvision ops | `tools/correctness-suite/pytorch/*_check.py` | as is | 5-6 s |
| library launches (fft, stft, rand, sparse, vision) | `tools/correctness-suite/pytorch/libtest.py` (added) | `libtest.py <lib>` | 5-26 s |
| MIOpen BN backward, MIOpenDriver -V 1 | `tools/correctness-suite/miopen/bn_bwd_driver.sh` + `bn_bwd_driver_cmds.txt` (added) | 30 MIOpenDriver lines | 23 s |
| GEMM speed reference | `tools/correctness-suite/pytorch/blas4.py` (added) | as is | 7 s |
| correctness suite (MIOpen op and solver sweeps) | `tools/correctness-suite/build.sh`, `run_all.sh` | `build.sh OUT/suite-bin /opt/rocm`; `run_all.sh OUT/suite-bin OUT/suite-results` | 68 s + 91 s |
| tc-staleness | `tools/tc-staleness/` | `loadpaths.hip` with the invalidate on and off; `probe.py`; `soak.py` | 10 s, 5 s, 15 s |
| image gate | `tools/imgvalidate.sh` | `IMGVAL_DIR=... REPO_DIR=<this tree> imgvalidate.sh rocm-gfx803:rocm6.4.4` | 340 s |
| OpInfo sweeps | `tools/correctness-suite/pytorch/opinfo_compare_cpu.sh` | `opinfo_compare_cpu.sh WORK IMAGE`, and `--fp16`; the test file and pytest come from an earlier work folder, no download | 576 s, 104 s |
| conv_check16 | `tools/correctness-suite/pytorch/conv_check16.py` (added) | `conv_check16.py base fp16` / `fp32` in the ComfyUI image | 101 s, 122 s |
| gfx803_unet_check stages 1, 2 | `training/gfx803_unet_check.py` (image copy `/opt/gfx803-training/`) | `--ckpt .../SD15/v1-5-pruned-emaonly.safetensors` | 148 s |
| attention kernels | `tools/correctness-suite/pytorch/attention_check.py`, `attention_train_check.py` | `GFX803_TOOLS=/tools`, a `tools/` folder that holds the built `.so` files | 17 s, 7 s |
| SD 1.5 UNet step | `tools/unet_breakdown.py` | `NODE=1`, same `tools/` folder | 115 s |
| SDXL fixed workflow | `tools/sdxl-check/sdxl.py` (added) | three runs, cache dropped between them | 517 s |
| LoRA training, 20 steps | `tools/train_ab.sh` (added; output folder a parameter, `FRESH_DB=1` for an empty MIOpen database), `tools/train_steps.py` (prints every step), `tools/train_tb_loss.py` (per-step loss from the TensorBoard log) | cold then warm run under one label | 466 s, 92 s |
| llama.cpp test-backend-ops | a `test-backend-ops` binary built from a development tree of the shipped llama.cpp (same ggml), placed beside the image's libraries | `test-backend-ops test -b ROCm0` | 334 s |
| KL divergence | the LLM driver (not published) | `llama-perplexity` with `parse_special` over the image's libraries | 36 s - 13 min |
| greedy text, tokens per second | `tools/llm-bench/llmbench.py`, `prompts.json` | Ollama API (Gemma, Qwen3.6 35B); the image's llama-server (Qwen3.8 27B, Qwen3.5 9B) | 2-15 min |

## Driver faults found during the run

Each of these was a fault of the drivers, not of the stack. Each affected step was rerun alone after the fix, and only
the reruns are in [`BASELINE.md`](../BASELINE.md).

1. Two runs of the base driver overlapped (the queue waited on the PID of `setsid`, which had already exited), so the
   correctness suite and `loadpaths` ran concurrently. Those results were discarded; the queue now waits on the
   summary line.
2. A missing execute bit and a function exported before it was defined made the KL-divergence and Qwen3.8 steps exit
   126 and 127. The drivers did not count failed steps; they do now.
3. The attention checks and the UNet step need the git-ignored attention `.so` files in the mounted `tools/`. Without
   them the UNet step runs without the fused attention (392.2 ms instead of 343.1 ms).
4. SDXL: ComfyUI needs a writable `/opt/ComfyUI/user`; the attention node must be mounted at its real path (without it
   runs 1 and 2 returned ComfyUI's cached result of run 0 in 0.5 s, a zero difference that measured nothing); the
   cache-drop call returns no JSON. With those fixed all three runs executed.
5. Training: a run from an empty MIOpen database reads 6.90 s/step (kernel searches inside the timed window). It is
   recorded as the cold figure beside a warm run.
6. `test-backend-ops`: one case at the edge of its tolerance in a first run ([`BASELINE.md`](../BASELINE.md)); the
   rerun passed every case.

## Findings for later gates

- A4 names the `NOFREE=1` control of `probe_rocblas.py`; `tools/tc-staleness/_hip.py` does not implement it. As run
  here it fails at case 225 like the plain invalidate-off run, so it proves nothing.
- `topk_check.py` needs `transformers`: A6 and A7 run it in the ComfyUI image.
- The attention, GEGLU and norm libraries in `tools/` are build products; a gate that runs the attention checks has to
  build them first.
- The SDXL baseline is bit-identical run to run, so A7's tolerance is set by the change under test, not by noise.
- The OpInfo failure lists match the run of 2026-10-25 operator for operator; 27 fp16 operators give wrong results
  against the CPU and are not triaged (list in [`BASELINE.md`](../BASELINE.md)).
- Qwen3.8 27B with MTP fills the card to 8,140 MiB with no desktop running.
