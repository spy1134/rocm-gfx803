# gate/blas: rocBLAS, the SGEMM shim and rocSOLVER at library level

Checks of the gfx803 math libraries of the ROCm 10.2 image, called directly
through their C APIs, without PyTorch. They are the library-level twins of the
PyTorch checks in `tools/correctness-suite/pytorch/` (`shim_equal.py`,
`linalg_check.py`, `eigh_batched_check.py`, `blas4.py`). Each prints one line
per case and exits 0 when everything is right, 1 on a wrong result and 2 when a
call fails.

The Python checks need numpy and scipy, which the image does not ship; a
virtual environment with both (`python3 -m venv DIR && DIR/bin/pip install
numpy scipy`) mounted into the container is enough. `ROCM_LIB` points them at
another library directory (default `/opt/rocm/lib`).

| file | what it checks |
| --- | --- |
| `stock.py sgemm\|dgemm\|sscal\|sgetrf` | one small call each, to tell a library without gfx803 code (call error or abort) from a wrong one |
| `gemm.py check` | the 46 shapes of `shim_equal.py` (mm with all four transposes, bmm, addmm, baddbmm), each through `rocblas_gemm_ex` or `rocblas_gemm_strided_batched_ex` with fp32 operands, the same with fp16 operands and fp32 compute, and `rocblas_sgemm` or `rocblas_sgemm_strided_batched`: 138 cases against a float64 product |
| `gemm.py speed` | fp32 and fp16 time and TFLOPS for the five shapes of `blas4.py`, laid out as `torch.mm(x, w.t())` |
| `smallgemm.cpp` | every rocBLAS solution, assembly and source, for fp32 strided-batched GEMMs of 1 to 16 cubed (NN) and 1 to 8 cubed (NT, TN, TT), batch 4, forced by index on buffers that are freed and allocated again per shape and refilled before each call, against the exact product |
| `wgmsweep.cpp [reps] [s|d|sd] [NN,NT,TN,TT]` | every solution rocBLAS offers for 17 fp32/fp64 shapes (1x1x1 to 2048x2048x1), forced by index, NaN-filled C, against a double-precision CPU product; one CSV row per shape and solution. `WGMSWEEP_EXTRA=FILE` adds the solution indices listed in FILE, `WGMSWEEP_ONLY=1` runs only those, `WGMSWEEP_ATOMICS=1` allows atomics, which the GlobalSplitU > 1 assembly solutions require. `wgm-solutions-gfx803.txt` lists the 74 gfx803 assembly solutions with WorkGroupMapping > 1 (indices of the library built from rocm-libraries 8faffed0); run without the SGEMM shim (`env -u LD_PRELOAD`) so that rocBLAS's own kernels run |
| `solver.py linalg [max_n]` | the rocSOLVER routines behind the `torch.linalg` calls of `linalg_check.py`, fp32 and fp64, n = 2 to 257, unbatched and batch 4, judged by residuals with the limits of `linalg_check.py` |
| `solver.py eigh N BATCH CALLS` | `rocsolver_ssyevd_strided_batched` called repeatedly on one batch, as `eigh_batched_check.py` does through `torch.linalg.eigh` |
| `solver.py gecon` | `rocsolver_[sd]gecon` against LAPACK's `gecon` on the same LU factors, n = 16 to 1000 |

## How the checks reach the libraries

`gemm.py` calls the four GEMM entry points by name in the process's global
symbol scope, so with the shim in `LD_PRELOAD` (as the image sets it) the calls
reach the shim, and with `LD_PRELOAD` empty or `GFX803_SGEMM_SHIM_DISABLE=1`
they reach rocBLAS. `GFX803_SGEMM_SHIM_VERBOSE=N` makes the shim log which calls
it took. The operands are laid out the way PyTorch lays out row-major tensors
for these calls (C^T = op(B^T) op(A^T) in column-major terms), so the shapes,
transposes and leading dimensions are the ones the PyTorch checks produce.

`solver.py` calls the routines that PyTorch 2.15 reaches on ROCm for each
`torch.linalg` call (read from its `BatchLinearAlgebra*.cpp`, hipSOLVER and
hipBLAS sources):

| torch call | unbatched | batched (4) | here |
| --- | --- | --- | --- |
| `lu_factor_ex`, `det` | `getrf` | `getrf_batched` | same |
| `solve` | `getrs` (n <= 64), triangular solves above | `getrs_batched` | `getrs` / `getrs_batched` at every n |
| `inv` | `getrs` (n <= 16), `trsm` with the LU factors above | same | `trsm` at n >= 33, unbatched only |
| `cholesky` | `potrf` (64-bit hipSOLVER entry) | `potrf_batched` | `potrf` / `potrf_batched` |
| `eigh` | `syevd_64` | `syevd_strided_batched` | `syevd` / `syevd_strided_batched` |
| `qr` | `geqrf_64` + `orgqr` | `geqrf_ptr_batched` + `orgqr` | `geqrf` / `geqrf_batched` + `orgqr` |
| `svd` | `gesvdj_notransv` (n >= 33), strided batched below | `gesvdj_notransv_strided_batched` | `gesvdj` / `gesvdj_strided_batched` |
| `lstsq` | `geqrf` + `ormqr` + `trsm` (m > 256 or few rhs), else `gels_batched` | `gels_batched` | `gels` / `gels_batched` |

Where the table differs from PyTorch: the 64-bit (`_64`) and the internal
`notransv` entry points are the same templates instantiated with other index
types or a transposed output, so the public 32-bit routine stands in for them;
`solve` above n = 64, `inv` below n = 33 and the `ormqr` path of `lstsq` are not
called in the form PyTorch calls them. The PyTorch-level checks themselves
cover those paths once PyTorch exists on the image.

## Running them

`run.sh` in `tools/gate/runtime` runs one check in a fresh container with the
GPU devices and checks the kernel log afterwards; mount this directory and the
virtual environment with its docker arguments, for example

```
tools/gate/runtime/run.sh step rocm-gfx803:rocm10.2-a4 OUT gemm 900 \
    -v "$PWD/tools/gate/blas:/t:ro" -v "$VENV:/venv:ro" -- /venv/bin/python -u /t/gemm.py check
```

`smallgemm.cpp` builds with the image's hipcc:
`hipcc -O2 --offload-arch=gfx803 smallgemm.cpp -lrocblas -o smallgemm`, and `wgmsweep.cpp` the same way.
