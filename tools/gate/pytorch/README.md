# PyTorch checks for the ROCm 10.2 image

Checks of the gfx803 PyTorch 2.15 build (`patches/pytorch/*-2.15.*`) that the older suite in
`tools/correctness-suite/pytorch/` does not cover. Each runs inside the image with the card passed through
(`--device=/dev/kfd --device=/dev/dri --group-add video`); `tools/gate/runtime/run.sh step` does that in a fresh
container and checks the kernel log afterwards. Every reference is computed on the CPU, in float64 or exact
integers, from the same rounded inputs. NaN counts as wrong everywhere.

| Check | What it compares | Exit code |
| --- | --- | --- |
| `tiny.py CASE` | One small case per process, for the first contact with a new build: `avail` (device, arch, warp size), `matmul` (64x64 fp32), `topk24` (top-k of a float32 [2, 4], k=2), `topk_s` (top-k over slice sizes 1 to 256, the warp merge-sort path), `sort_s` (sort over sizes 2 to 128, the same path; values and stable indices), `sort16` (10,000 fp16 values) | 0 if the case matches the CPU |
| `warp_checks.py GROUP...` | Operators whose kernels count lanes per warp: `reduce` (sum of ones and of random values, max, argmax, var, logsumexp, norm, sizes 1 to 1M), `layernorm` (80 random shapes plus 11 fixed ones, forward and all gradients, fp32 and fp16), `groupnorm` (forward and gradients, including 1x1 spatial with more than 128 rows), `indexput` (index_put with accumulate, 1,000 to 3 million repeated indices, slice widths 1 to 100), `embedding` (embedding backward 1 to 4,096 indices, dims 1 to 65; embedding_bag sum/mean/max), `batchnorm` (training mode, native kernels and the default MIOpen route, NCHW and NHWC, H*W at and away from multiples of 4 and above 4096; output, gradients, running statistics), `topk`, `kthvalue`, `median`, `mode` (slice sizes 1 to 151,936 and 1M, fp32/fp16/int64; a returned index must point at the returned value; for mode, ties may pick another value with the same count) | 0 if every case of every group matches |
| `int_mm.py` | `torch._int_mm` on 18 cases (six shapes, plain and transposed inputs) against the exact integer product (float64 on the CPU, exact at these sizes); times 2048^3 | 0 if all 18 are bit-exact |
| `compiler_repro.py [mixed\|mode\|sort]` | The PyTorch reproducers of the four compiler fixes in `patches/llvm`: eight mixed fp16/fp32 binary ops at 1,000, 1,052,672 and 1,048,577 elements; `torch.mode` in fp16 (the 7-element case and slices to 20,000); fp16 `sort`/`argsort` to 1M elements | 0 if every case matches |
| `shim_accuracy.py [--cpu-inputs] [--ref LOG]` | The 46 GEMMs of `shim_equal.py` with each result's error against a float64 product of the same inputs, and md5 digests of inputs and results. `shim_equal.py` draws its inputs on the GPU, and the GPU's `torch.randn` differs between builds in the last bits of 0.6% of its values (its transcendental functions are compiled code), so two builds can multiply different numbers; `--cpu-inputs` draws them on the CPU. `--ref` compares the digests with an earlier run's output; `ref/shim_accuracy-rocm6.4.4-cpu-inputs.log` is the ROCm 6.4.4 image's | 0 if every case is within 1e-5 and, with `--ref`, every result is bit-identical to the reference |
| `audio_check.py` | torchaudio's HIP kernels (`lfilter` in fp32 and fp64, `forced_align`) against the CPU; reports whether `torchaudio.save`/`load` work (they need torchcodec) | 0 if the GPU results match |
| `opinfo_diff.py BASE NEW` (no GPU) | Two result files of `correctness-suite/pytorch/opinfo_compare_cpu.sh` (fp32 `results.txt` or `--fp16` `fp16.txt`) test by test: regressions, fixes, new tests that fail | 0 if no test that was ok in BASE is not ok in NEW |
| `compare_pt.py REF NEW` | Two `shim_equal.py` result files key by key; prints element count, largest absolute and relative difference of every key that is not bit-identical | 0 if all keys are bit-identical |

Groups that end in a device assert when a warp count is wrong (`topk`, `kthvalue`, `median`, `mode`, and the
`tiny.py` sort and top-k cases) belong one per process, with `AMD_SERIALIZE_KERNEL=3 HIP_LAUNCH_BLOCKING=1` so
that a trap names its kernel.
