# MIOpen checks for the ROCm 10.2 image

Library-level checks of the gfx803 MIOpen build (`patches/miopen/*-10.2.*`), without PyTorch, so they also run on build stages of the image that come before it. Each check runs inside the image with the card passed through
(`--device=/dev/kfd --device=/dev/dri --group-add video`); `tools/gate/runtime/run.sh step` does that
in a fresh container and checks the kernel log afterwards.

Build the C++ checks and the correctness suite first (no GPU needed):

    sh tools/gate/miopen/build.sh OUT

| Check | What it compares | Exit code |
| --- | --- | --- |
| `OUT/bin/fusion_grouped` | Convolution + bias + ReLU through a fusion plan, grouped (depthwise, 2 to 8 groups) and plain, against a float64 host reference. The weights buffer is followed by NaN, so a kernel that indexes grouped weights as if each filter spanned every input channel returns NaN instead of faulting. A grouped plan that no fusion solver accepts reports NOT FUSED, which is the right answer on gfx8 | 0 if no shape is WRONG and every plain shape larger than 1x1 is OK (a 1x1 plan may be NOT FUSED: no gfx8 fusion solver takes 1x1) |
| `OUT/bin/bn_fwd_train` | Spatial batch-norm forward training, NCHW fp32: output, saved mean and saved inverse variance against float64, with H*W above and below 4096, a multiple of 4 and not | 0 if every shape is within 1e-4 of the largest reference value |
| `conv_drv.sh fp32\|fp16 [DIRS] [SOLVER]` | MIOpenDriver on the 3x3 convolutions of `correctness-suite/pytorch/conv_check16.py` (17 shapes), forward, input gradient and weight gradient, each verified by MIOpenDriver against its CPU reference (`MIOPEN_DRIVER_USE_GPU_REFERENCE=0`); prints the solution that ran and its kernel time. With SOLVER, that solver alone (immediate mode) | 0 if every run prints "Verifies OK" |
| `bn_drv.sh [CMDS]` | MIOpenDriver batch-norm backward `-V 1` for `correctness-suite/miopen/bn_bwd_driver_cmds.txt` (saved and recomputed statistics) | 0 if every command passes dx, dscale and dbias |
| `imgcheck.sh` (no GPU) | One libMIOpen file, the one its SONAME link resolves to, carrying the patched kernel sources; MIOpenDriver loads it; every needed library resolves; prints whether the image has a gfx803 MIOpen database and the user-database name | 0 if every check passes |
| `comgr_route.sh` | Which compiler libraries a MIOpen process maps while it builds a kernel at run time, with their checksums, and the comgr probes of `patches/llvm/check-comgr-10.2.sh` against the mapped file | 0 if exactly one libamd_comgr is mapped, it is the image's file and the probes show the patched code |

The correctness suite itself runs with `sh tools/correctness-suite/run_all.sh OUT/suite-bin RESULTS`
(exit 0 if every sweep passes; a conv sweep counts a shape its forced solver does not take as SKIP).

NaN counts as wrong in every check. For a run that should not reuse earlier kernel searches, point
`MIOPEN_USER_DB_PATH` and `MIOPEN_CUSTOM_CACHE_DIR` at empty directories.
