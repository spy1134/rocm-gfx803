# History

Records of the earlier ROCm 6.4.4 stack, kept for their methods and root causes. The 6.4.4 images, patches and
checks themselves live on the [`rocm-6.4.4` branch](https://github.com/spy1134/rocm-gfx803/tree/rocm-6.4.4).

| File | What it is |
| --- | --- |
| [`KERNEL_BUGS-6.4.4.md`](KERNEL_BUGS-6.4.4.md) | The kernel-level investigations of the 6.4.4 stack, most of them by Schaka: the pervasive fp32 GEMM miscompute and the solution-bisection method that located it, the small-shape assembly GEMM, ONNX Runtime TopK and MultiHeadAttention, MIOpen's grouped direct convolution, the ReduceSum allocator-reuse mystery and the stale vector L1 cache behind several of them |
| [`sweep_results_2026-08-06.csv`](sweep_results_2026-08-06.csv), [`.log`](sweep_results_2026-08-06.log) | The overnight rocBLAS shape sweep (`tools/repros/rocblas_sweep.cpp`) on the 6.4.4 stack that KERNEL_BUGS cites |
