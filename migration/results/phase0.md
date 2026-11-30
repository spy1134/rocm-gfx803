# Phase 0 result: baseline of the 6.4.4 stack

## Status

- Running (started 2026-11-29 21:17): `migration/phase0/queue.sh` = base checks, then the LLM set, then ComfyUI,
  SDXL and training. Logs under `workspace/baseline-6.4.4/` in the main working tree; one summary line per step in
  `base/summary.txt`, `llm/summary.txt`, `comfy/summary.txt`. Resume: rerun `queue.sh` (finished steps are skipped).
- Done: inventory; scratch-only checks copied into `tools/`.
- Next: fill `migration/BASELINE.md` from the summaries.
- Blocked: nothing so far.
- Run note: at 21:22-21:24 a second `base.sh` started by the first version of `queue.sh` (it waited on the PID of
  `setsid`, which had already exited) ran `suite_run` and `tc_loadpaths` at the same time as the first. Both results
  are discarded (`base/suite-results-concurrent-invalid/`) and the two steps rerun alone after the rest; the kernel
  log stayed clean. `queue.sh` now waits on the summary line instead.

## How it ran

Drivers in `migration/phase0/` (each step: its own log, `timeout`, kernel-log check afterwards, stop at the first
GPU fault, `<step>.done` marker for resuming):

| Script | Image | What |
| --- | --- | --- |
| `base.sh [IMAGE] [OUT]` | `rocm-gfx803:rocm6.4.4` | library-level and PyTorch checks, correctness suite, tc-staleness, `imgvalidate.sh`, OpInfo sweeps |
| `llm.sh [OUT]` | `rocm-gfx803-ollama:latest` | `test-backend-ops`, KL divergence, greedy text and speed (`llmbench.py`, `prompts.json`) |
| `comfy.sh [IMAGE] [OUT]` | `rocm-gfx803-comfyui:latest` | conv, UNet, top-k, attention checks, SD 1.5 step, SDXL (`sdxl.py`), LoRA training |
| `kld.sh` | Ollama image | one KL-divergence run (used by `llm.sh`) |
| `queue.sh` | | the three in order |

Every script takes the image as a parameter so later phases can rerun the same set against a new image and
compare with these files.

## Inventory of checks

Location is in this branch unless marked "main tree". "Copied" = existed only in `workspace/scratch/` and was copied
into `tools/` here because a later gate names it. Time = wall time measured in this run.

| Check | Script | Command (as run) | Time |
| --- | --- | --- | --- |
| card enumerates | | `rocminfo`, count of `KERNEL_DISPATCH` agents (want 2) | 2 s |
| on-card smoke test | `verify.py` | `python3 -u verify.py` | 11 s |
| shim alpha=0 / K=0 | `tools/correctness-suite/pytorch/shim_alpha0_check.py` | as is | 5 s |
| shim bit identity (46) | `tools/correctness-suite/pytorch/shim_equal.py` (copied from `scratch/shim_equal.py`) | `shim_equal.py OUT.pt`, then `torch.equal` per key against a reference file | 9 s |
| rocBLAS staleness probe (511) | `tools/tc-staleness/probe_rocblas.py` | `--max-n 64 --reps 6`; again with `CLR_GFX8_TC_INVALIDATE=0` (must stop at case 225) | 5 s each |
| linalg (204) | `tools/correctness-suite/pytorch/linalg_check.py` | as is, three runs | 8-9 s |
| rocPRIM ops (118) | `tools/correctness-suite/pytorch/rocprim_ops_check.py` | as is | 10 s |
| top-k (798) | `tools/correctness-suite/pytorch/topk_check.py` | in the ComfyUI image (needs `transformers`) | |
| batched eigh loop | `tools/correctness-suite/pytorch/eigh_batched_check.py` (copied from `scratch/away-1025/eigh/repro.py`) | `33 4 300`, `31 8 40`, `34 8 40` | |
| rocSPARSE csrsort | `tools/correctness-suite/pytorch/rocsparse_csrsort_check.cpp` | `hipcc -O2 --offload-arch=gfx803 ... -lrocsparse` | 23 s |
| rocPRIM merge sort | `tools/correctness-suite/pytorch/rocprim_merge_sort_repro.hip` | `hipcc -O2 -std=c++17 --offload-arch=gfx803` | 10 s |
| sparse coalesce, softmax smem, torchvision ops | `tools/correctness-suite/pytorch/*_check.py` | as is | 5-6 s |
| library launches (fft, stft, rand, sparse, vision) | `tools/correctness-suite/pytorch/libtest.py` (copied from `scratch/par-1015/audit/libtests/`) | `libtest.py <lib>` | 5 s each |
| MIOpen BN backward, MIOpenDriver -V 1 | `tools/correctness-suite/miopen/bn_bwd_driver.sh` + `bn_bwd_driver_cmds.txt` (copied from `scratch/par-1015/verify/miopen_bn_driver.sh`, `H2/cmds.txt`) | 30 MIOpenDriver lines | 23 s |
| GEMM speed reference | `tools/correctness-suite/pytorch/blas4.py` (copied from `scratch/par-1015/`) | as is | 7 s |
| correctness suite (MIOpen op and solver sweeps) | `tools/correctness-suite/build.sh`, `run_all.sh` | `build.sh OUT/suite-bin /opt/rocm`; `run_all.sh OUT/suite-bin OUT/suite-results` | build 68 s |
| tc-staleness | `tools/tc-staleness/` | `loadpaths.hip` with the invalidate on and off; `probe.py`; `soak.py` | |
| image gate | `tools/imgvalidate.sh` | `IMGVAL_DIR=... REPO_DIR=<this tree> imgvalidate.sh rocm-gfx803:rocm6.4.4` | |
| OpInfo sweeps | `tools/correctness-suite/pytorch/opinfo_compare_cpu.sh` | `opinfo_compare_cpu.sh WORK IMAGE` and `--fp16` | |
| conv_check16 | `tools/correctness-suite/pytorch/conv_check16.py` (copied from `scratch/fp16/`) | `conv_check16.py base fp16` / `fp32` in the ComfyUI image | |
| gfx803_unet_check stages 1, 2 | `training/gfx803_unet_check.py` (image copy `/opt/gfx803-training/`) | `--ckpt .../SD15/v1-5-pruned-emaonly.safetensors` | |
| attention kernels | `tools/correctness-suite/pytorch/attention_check.py`, `attention_train_check.py` | `GFX803_TOOLS=/tools` | |
| SD 1.5 UNet step | `tools/unet_breakdown.py` | `NODE=1` | |
| SDXL fixed workflow | `migration/phase0/sdxl.py` (new) | see the SDXL section | |
| LoRA training, 20 steps | `tools/train_ab.sh` (copied from `scratch/away-1025/train_ab.sh`, output folder made a parameter), `tools/train_steps.py` (from `scratch/fp16/steps.py`, prints every step), `tools/train_tb_loss.py` (new: per-step loss from the TensorBoard log) | `TRAIN_OUT=... train_ab.sh baseline` | |
| llama.cpp test-backend-ops | binary from the `p148dev` container (`/tmp/test-backend-ops`) | `test-backend-ops test -b ROCm0` with the image's libggml | |
| KL divergence | `migration/phase0/kld.sh` | see the LLM section | |
| greedy text, tokens per second | `migration/phase0/llmbench.py`, `prompts.json` | see the LLM section | |
