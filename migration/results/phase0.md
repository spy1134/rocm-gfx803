# Phase 0 result: baseline of the 6.4.4 stack

## Status

Done 2026-11-30 00:30; gate passed the same night (the summary lines, hashes and divergence figures in
`migration/BASELINE.md` were checked against the raw logs). Every check has a result in `migration/BASELINE.md`; no GPU fault in
the whole run; all containers stopped, GPU idle, Ollama stopped. Raw logs: `workspace/baseline-6.4.4/` in the main
working tree (`base/`, `llm/`, `comfy/`, each with `summary.txt`). Earlier, invalid attempts of a step are kept in
`comfy/run1/`, `run2/`, `run3/`, `llm/tbo-run1.log` and `base/suite-results-concurrent-invalid/`.

Left over: an empty root-owned directory `/ComfyUI/custom_nodes/ComfyUI-gfx803-attention` that Docker
created on the host during a failed SDXL attempt (a mount source path that lacked its prefix). Removing it needs
root: `sudo rmdir /ComfyUI/custom_nodes/ComfyUI-gfx803-attention /ComfyUI/custom_nodes`. `/ComfyUI/models` was
there before this run and is not part of it.

## How it ran

Drivers in `migration/phase0/`. Each step writes its own log, runs under `timeout`, is followed by a kernel-log
check (stop at the first GPU fault) and leaves `<step>.done` for resuming. A step is `FAILED` when it exits non-zero
or its log holds a Python traceback other than an "Exception ignored in" destructor message at exit; `EXPECTED-FAIL`
marks the runs that must fail (the rocBLAS probe with the invalidate off). Each driver exits non-zero when a step
failed, and `queue.sh` reports it in its final rc.

| Script | Image | What |
| --- | --- | --- |
| `base.sh [IMAGE] [OUT]` | `rocm-gfx803:rocm6.4.4` | library-level and PyTorch checks, correctness suite, tc-staleness, `imgvalidate.sh`, OpInfo sweeps |
| `llm.sh [OUT]` | `rocm-gfx803-ollama:latest` | `test-backend-ops`, KL divergence (`kld.sh`), greedy text and speed (`llmbench.py`, `prompts.json`) |
| `comfy.sh [IMAGE] [OUT]` | `rocm-gfx803-comfyui:latest` | conv, UNet, top-k, attention checks, SD 1.5 step, SDXL (`sdxl.py`), LoRA training cold and warm |
| `queue.sh` | | the three in order |

Image ids run: f0acfa35d7f8 (base), 7c3a1bf01009 (ComfyUI), 2e53cc14d817 (Ollama). Host state at the start:
`workspace/baseline-6.4.4/host/host-state-start.txt`.

## Inventory of checks

"Copied" = existed only in `workspace/scratch/` and was copied into `tools/` on this branch because a later gate
names it. Time = wall time of the step in this run.

| Check | Script | Command (as run) | Time |
| --- | --- | --- | --- |
| card enumerates | | `rocminfo`, count of `KERNEL_DISPATCH` agents (want 2) | 2 s |
| on-card smoke test | `verify.py` | `python3 -u verify.py` | 11 s |
| shim alpha=0 / K=0 | `tools/correctness-suite/pytorch/shim_alpha0_check.py` | as is | 5 s |
| shim bit identity (46) | `tools/correctness-suite/pytorch/shim_equal.py` (copied from `scratch/shim_equal.py`) | `shim_equal.py OUT.pt`, then `torch.equal` per key against a reference file | 9 s |
| rocBLAS staleness probe (511) | `tools/tc-staleness/probe_rocblas.py` | `--max-n 64 --reps 6`; again with `CLR_GFX8_TC_INVALIDATE=0` (must stop at case 225) | 5 s each |
| linalg (204) | `tools/correctness-suite/pytorch/linalg_check.py` | as is, three runs | 9 s |
| rocPRIM ops (118) | `tools/correctness-suite/pytorch/rocprim_ops_check.py` | as is | 10 s |
| top-k (798) | `tools/correctness-suite/pytorch/topk_check.py` | in the ComfyUI image: it needs `transformers`, which the base image lacks | 8 s |
| batched eigh loop | `tools/correctness-suite/pytorch/eigh_batched_check.py` (copied from `scratch/away-1025/eigh/repro.py`) | `33 4 300`, `31 8 40`, `34 8 40` | 5-6 s |
| rocSPARSE csrsort | `tools/correctness-suite/pytorch/rocsparse_csrsort_check.cpp` | `hipcc -O2 --offload-arch=gfx803 ... -lrocsparse` | 23 s |
| rocPRIM merge sort | `tools/correctness-suite/pytorch/rocprim_merge_sort_repro.hip` | `hipcc -O2 -std=c++17 --offload-arch=gfx803` | 10 s |
| sparse coalesce, softmax smem, torchvision ops | `tools/correctness-suite/pytorch/*_check.py` | as is | 5-6 s |
| library launches (fft, stft, rand, sparse, vision) | `tools/correctness-suite/pytorch/libtest.py` (copied from `scratch/par-1015/audit/libtests/`) | `libtest.py <lib>` | 5-26 s |
| MIOpen BN backward, MIOpenDriver -V 1 | `tools/correctness-suite/miopen/bn_bwd_driver.sh` + `bn_bwd_driver_cmds.txt` (copied from `scratch/par-1015/verify/miopen_bn_driver.sh`, `H2/cmds.txt`) | 30 MIOpenDriver lines | 23 s |
| GEMM speed reference | `tools/correctness-suite/pytorch/blas4.py` (copied from `scratch/par-1015/`) | as is | 7 s |
| correctness suite (MIOpen op and solver sweeps) | `tools/correctness-suite/build.sh`, `run_all.sh` | `build.sh OUT/suite-bin /opt/rocm`; `run_all.sh OUT/suite-bin OUT/suite-results` | 68 s + 91 s |
| tc-staleness | `tools/tc-staleness/` | `loadpaths.hip` with the invalidate on and off; `probe.py`; `soak.py` | 10 s, 5 s, 15 s |
| image gate | `tools/imgvalidate.sh` | `IMGVAL_DIR=... REPO_DIR=<this tree> imgvalidate.sh rocm-gfx803:rocm6.4.4` | 340 s |
| OpInfo sweeps | `tools/correctness-suite/pytorch/opinfo_compare_cpu.sh` | `opinfo_compare_cpu.sh WORK IMAGE`, and `--fp16`; the test file and pytest come from an earlier work folder, no download | 576 s, 104 s |
| conv_check16 | `tools/correctness-suite/pytorch/conv_check16.py` (copied from `scratch/fp16/`) | `conv_check16.py base fp16` / `fp32` in the ComfyUI image | 101 s, 122 s |
| gfx803_unet_check stages 1, 2 | `training/gfx803_unet_check.py` (image copy `/opt/gfx803-training/`) | `--ckpt .../SD15/v1-5-pruned-emaonly.safetensors` | 148 s |
| attention kernels | `tools/correctness-suite/pytorch/attention_check.py`, `attention_train_check.py` | `GFX803_TOOLS=/tools`, the main tree's `tools/` (it holds the built `.so` files) | 17 s, 7 s |
| SD 1.5 UNet step | `tools/unet_breakdown.py` | `NODE=1`, main tree's `tools/` | 115 s |
| SDXL fixed workflow | `migration/phase0/sdxl.py` (new) | three runs, cache dropped between them | 517 s |
| LoRA training, 20 steps | `tools/train_ab.sh` (copied from `scratch/away-1025/train_ab.sh`; output folder a parameter, `FRESH_DB=1` for an empty MIOpen database), `tools/train_steps.py` (from `scratch/fp16/steps.py`, prints every step), `tools/train_tb_loss.py` (new: per-step loss from the TensorBoard log) | cold then warm run under one label | 466 s, 92 s |
| llama.cpp test-backend-ops | binary from the `p148dev` container (`/tmp/test-backend-ops`), placed beside the image's libraries | `test-backend-ops test -b ROCm0` | 334 s |
| KL divergence | `migration/phase0/kld.sh` | llama-perplexity with parse_special (from `workspace/scratch/hot-1125/kbin`) over the image's libraries (`llm/kbin`, md5 list `llm/kbin.md5`) | 36 s - 13 min |
| greedy text, tokens per second | `migration/phase0/llmbench.py`, `prompts.json` | Ollama API (Gemma, Qwen3.6 35B); llama-server `workspace/scratch/q38/srv.sh` (Qwen3.8 27B) | 2-15 min |

## What failed in the run and why

All of these were faults of the drivers, not of the stack; each affected step was rerun alone after the fix, and
only the reruns are in BASELINE.md.

1. A second `base.sh` ran `suite_run` and `tc_loadpaths` concurrently with the first (the first `queue.sh` waited on
   the PID of `setsid`, which had already exited). Results discarded; `queue.sh` now waits on the summary line.
2. `kld.sh` lacked the execute bit (every KL-divergence step: rc 126) and `q38_run` was exported before it was
   defined (both Qwen3.8 runs: rc 127). The first queue still ended `QUEUE DONE rc=0` because the drivers did not
   count failed steps; they do now.
3. The attention checks and the UNet step mounted this branch's `tools/`, which lacks the git-ignored `.so` files.
   The UNet step then ran without the fused attention (392.2 ms instead of 343.1 ms).
4. SDXL, first attempt: ComfyUI could not create `/opt/ComfyUI/user` as the invoking user. Second: the node mount
   path lacked its prefix (`R` was not exported into the function), so ComfyUI ran without the gfx803 node, and runs
   1 and 2 returned ComfyUI's cached result of run 0 in 0.5 s (a zero difference that measured nothing). Third: the
   cache-drop call expected a JSON reply. Fourth attempt: all three runs executed.
5. Training: the first run started from an empty MIOpen database and read 6.90 s/step (kernel searches inside the
   timed window). It is now recorded as the cold figure beside a warm run.
6. `test-backend-ops`, first run: one case at the edge of its tolerance (BASELINE.md); the rerun passed every case.

## Findings for later gates

- A4 names the `NOFREE=1` control of `probe_rocblas.py`; `tools/tc-staleness/_hip.py` does not implement it (the
  scratch copy `workspace/scratch/par-1015/S/pad/_hip.py` does, together with `PAD_BYTES`/`PAD_FILL`). As run here
  it fails at case 225 like the plain invalidate-off run, so it proves nothing.
- `topk_check.py` needs `transformers`: A6 and A7 must run it in the ComfyUI image, or the base image needs the
  package.
- The attention, GEGLU and norm libraries in `tools/` are build products; a gate that runs the attention checks
  from the `rocm10.2` worktree has to build them there or mount the main tree's copies.
- The SDXL baseline is bit-identical run to run, so A7's tolerance is set by the change under test, not by noise.
- The OpInfo failure lists match 2026-10-25 operator for operator; 27 fp16 operators give wrong results against the
  CPU and are not triaged (list in BASELINE.md).
- Qwen3.8 27B with MTP fills the card to 8,140 MiB with no desktop running.
