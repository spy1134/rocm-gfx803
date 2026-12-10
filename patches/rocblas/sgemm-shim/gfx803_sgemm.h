// The original replacement SGEMM for gfx803: one plain 16x16 tile, fp32 only.
// The image builds it next to the batched shim (patches/sgemm-shim-batched/)
// for A/B comparisons; nothing loads it by default.
//
// WHY
// ---
// On the stock runtime every rocBLAS/Tensile SGEMM solution tested on gfx803
// (RX 470, ROCm 6.4.4) returned wrong results intermittently: all 55
// solutions rocblas_gemm_ex_get_solutions returns for 40x72x800, and aligned
// (128x128x1024), tiny (8x8x8) and large (512^3) shapes, at ~1% to ~100% of
// output elements per call, the first call always right. rocBLAS built from
// rocm-5.7.0, the last release that supported gfx803, did the same; forcing
// GlobalSplitU=1 in every gfx803 logic file changed nothing. The cause is the
// per-CU vector L1 cache, which the stock runtime does not drop between
// kernel dispatches on gfx7/8, so a kernel can read the old contents of
// memory that was just rewritten; patches/clr/clr-gfx8-tc-invalidate-10.2.patch
// fixes it in libamdhip64, and with that fix rocBLAS's own path is right on
// ROCm 10.2 (docs/migration/results/a4.md, section 3). This kernel uses no
// split-K and no scratch memory and was right on the stock runtime too.
//
// On ROCm 10.2 it is slower than rocBLAS's fp32 path (0.67-0.96 against
// 1.27-1.73 TFLOPS on SD1.5/SDXL's linear shapes, a4.md section 8), and much
// slower than the batched shim's kernels.
//
// WHAT
// ----
// A plain tiled SGEMM: 16x16 LDS tiles, one accumulator register per thread,
// no prefetching, no vectorized loads, no split-K. Checked clean (0 corrupted
// iterations) on 40x72x800, aligned, misaligned and tiny shapes and 512^3,
// each for 100-500 runs with random inputs. See sgemm_shim.cpp for how it is
// wired into rocBLAS's dispatch.
#pragma once
#include <hip/hip_runtime.h>
#include <cstddef>

#define GFX803_SGEMM_TILE 16

// C[MxN] = alpha * op(A) * op(B) + beta * C, column-major storage (BLAS/
// rocBLAS convention), matching rocblas_sgemm/rocblas_gemm_ex semantics:
//   transA/transB: false = N (no transpose), true = T (transpose)
//   A is (transA ? K x M : M x K) with leading dimension lda, column-major
//   B is (transB ? N x K : K x N) with leading dimension ldb, column-major
//   C is M x N with leading dimension ldc, column-major
__global__ void gfx803_sgemm_kernel(int M, int N, int K,
                                    float alpha,
                                    const float* __restrict__ A, int lda, bool transA,
                                    const float* __restrict__ B, int ldb, bool transB,
                                    float beta,
                                    float* __restrict__ C, int ldc) {
    __shared__ float As[GFX803_SGEMM_TILE][GFX803_SGEMM_TILE];
    __shared__ float Bs[GFX803_SGEMM_TILE][GFX803_SGEMM_TILE];

    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * GFX803_SGEMM_TILE + ty; // 0..M-1 (C row index)
    int col = blockIdx.x * GFX803_SGEMM_TILE + tx; // 0..N-1 (C col index)

    float acc = 0.0f;
    int n_tiles = (K + GFX803_SGEMM_TILE - 1) / GFX803_SGEMM_TILE;

    for (int t = 0; t < n_tiles; t++) {
        int a_k = t * GFX803_SGEMM_TILE + tx; // K-index for A load
        int b_k = t * GFX803_SGEMM_TILE + ty; // K-index for B load

        // transA=false: A physically MxK, op(A)(row,k) = A[k*lda + row]
        // transA=true:  A physically KxM, op(A)(row,k) = A[row*lda + k]
        if (row < M && a_k < K) {
            As[ty][tx] = transA ? A[(size_t)row * lda + a_k] : A[(size_t)a_k * lda + row];
        } else {
            As[ty][tx] = 0.0f;
        }

        // transB=false: B physically KxN, op(B)(k,col) = B[col*ldb + k]
        // transB=true:  B physically NxK, op(B)(k,col) = B[k*ldb + col]
        if (col < N && b_k < K) {
            Bs[ty][tx] = transB ? B[(size_t)b_k * ldb + col] : B[(size_t)col * ldb + b_k];
        } else {
            Bs[ty][tx] = 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < GFX803_SGEMM_TILE; k++) {
            acc += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        size_t idx = (size_t)col * ldc + row;
        C[idx] = alpha * acc + (beta != 0.0f ? beta * C[idx] : 0.0f);
    }
}

inline void gfx803_sgemm(int M, int N, int K,
                         float alpha,
                         const float* A, int lda, bool transA,
                         const float* B, int ldb, bool transB,
                         float beta,
                         float* C, int ldc,
                         hipStream_t stream = 0) {
    dim3 block(GFX803_SGEMM_TILE, GFX803_SGEMM_TILE);
    dim3 grid((N + GFX803_SGEMM_TILE - 1) / GFX803_SGEMM_TILE,
             (M + GFX803_SGEMM_TILE - 1) / GFX803_SGEMM_TILE);
    hipLaunchKernelGGL(gfx803_sgemm_kernel, grid, block, 0, stream,
                       M, N, K, alpha, A, lda, transA, B, ldb, transB, beta, C, ldc);
}
