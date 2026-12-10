// Every rocBLAS solution for small fp32 strided-batched GEMMs, forced one at a time by index, against the exact
// product, on buffers that are freed and allocated again for each shape and refilled before each call.
//
// gfx803's shader caches are not kept coherent between dispatches by the stock runtime: a kernel can read the old
// contents of memory that a copy has just refilled. Small GEMMs read every operand once and show it as wrong
// products; the rocBLAS small-shape patch of the ROCm 6.4.4 stack (branch rocm-6.4.4) steered problems with m, n, k <= 8 away from Tensile's
// assembly kernels for that reason. With the cache fix in libamdhip64 every solution, assembly or source, must be
// exact here, and with CLR_GFX8_TC_INVALIDATE=0 most of them are wrong in most calls.
//
// Shapes: NN for m, n, k = 1..16; NT, TN, TT for m, n, k = 1..8 (the range the patch covered); batch 4.
// Operands are small integers, so the exact product is representable and the check is equality.
// Also runs the default dispatch (solution index 0) once per shape.
//
//   hipcc -O2 --offload-arch=gfx803 smallgemm.cpp -lrocblas -o smallgemm && ./smallgemm [reps]
// Exit 0: no wrong product. 1: wrong products. 2: a call failed.
#define ROCBLAS_BETA_FEATURES_API
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <vector>

#define CHECK_HIP(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); exit(2); } } while (0)
#define CHECK_RB(x) do { rocblas_status s_ = (x); if (s_ != rocblas_status_success) { fprintf(stderr, "%s: status %d\n", #x, (int)s_); exit(2); } } while (0)

static std::set<int32_t> offered;
static long calls = 0, wrong_calls = 0, solutions_seen = 0, default_wrong = 0;

static void one_shape(rocblas_handle h, rocblas_operation ta, rocblas_operation tb, int m, int n, int k, int reps) {
    const int batch = 4;
    const int lda = ta == rocblas_operation_none ? m : k, ldb = tb == rocblas_operation_none ? k : n, ldc = m;
    const long sa = (long)lda * (ta == rocblas_operation_none ? k : m);
    const long sb = (long)ldb * (tb == rocblas_operation_none ? n : k);
    const long sc = (long)ldc * n;
    std::vector<float> a(sa * batch), b(sb * batch), c(sc * batch), ref(sc * batch), got(sc * batch);
    for (auto& v : a) v = (float)(rand() % 7 - 3);
    for (auto& v : b) v = (float)(rand() % 7 - 3);
    for (auto& v : c) v = (float)(rand() % 7 - 3);
    const float alpha = 1.0f, beta = 1.0f;
    for (int p = 0; p < batch; p++)
        for (int j = 0; j < n; j++)
            for (int i = 0; i < m; i++) {
                float s = 0;
                for (int l = 0; l < k; l++) {
                    float x = ta == rocblas_operation_none ? a[p * sa + i + (long)l * lda] : a[p * sa + l + (long)i * lda];
                    float y = tb == rocblas_operation_none ? b[p * sb + l + (long)j * ldb] : b[p * sb + j + (long)l * ldb];
                    s += x * y;
                }
                ref[p * sc + i + (long)j * ldc] = alpha * s + beta * c[p * sc + i + (long)j * ldc];
            }
    float *da, *db, *dc;
    CHECK_HIP(hipMalloc(&da, a.size() * 4));
    CHECK_HIP(hipMalloc(&db, b.size() * 4));
    CHECK_HIP(hipMalloc(&dc, c.size() * 4));
    auto call = [&](rocblas_gemm_algo algo, int32_t idx, uint32_t flags) {
        return rocblas_gemm_strided_batched_ex(h, ta, tb, m, n, k, &alpha, da, rocblas_datatype_f32_r, lda, sa, db,
                                               rocblas_datatype_f32_r, ldb, sb, &beta, dc, rocblas_datatype_f32_r, ldc,
                                               sc, dc, rocblas_datatype_f32_r, ldc, sc, batch, rocblas_datatype_f32_r,
                                               algo, idx, flags);
    };
    rocblas_int size = 0;
    CHECK_RB(rocblas_gemm_strided_batched_ex_get_solutions(
        h, ta, tb, m, n, k, &alpha, da, rocblas_datatype_f32_r, lda, sa, db, rocblas_datatype_f32_r, ldb, sb, &beta, dc,
        rocblas_datatype_f32_r, ldc, sc, dc, rocblas_datatype_f32_r, ldc, sc, batch, rocblas_datatype_f32_r,
        rocblas_gemm_algo_solution_index, 0, nullptr, &size));
    std::vector<rocblas_int> sols(size);
    if (size)
        CHECK_RB(rocblas_gemm_strided_batched_ex_get_solutions(
            h, ta, tb, m, n, k, &alpha, da, rocblas_datatype_f32_r, lda, sa, db, rocblas_datatype_f32_r, ldb, sb, &beta,
            dc, rocblas_datatype_f32_r, ldc, sc, dc, rocblas_datatype_f32_r, ldc, sc, batch, rocblas_datatype_f32_r,
            rocblas_gemm_algo_solution_index, 0, sols.data(), &size));
    sols.insert(sols.begin(), 0);  // the default dispatch
    solutions_seen += size;
    offered.insert(sols.begin(), sols.end());
    for (int32_t idx : sols) {
        for (int r = 0; r < (idx == 0 ? 1 : reps); r++) {
            CHECK_HIP(hipMemcpy(da, a.data(), a.size() * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(db, b.data(), b.size() * 4, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(dc, c.data(), c.size() * 4, hipMemcpyHostToDevice));
            rocblas_status s = idx == 0 ? call(rocblas_gemm_algo_standard, 0, rocblas_gemm_flags_none)
                                        : call(rocblas_gemm_algo_solution_index, idx, rocblas_gemm_flags_none);
            if (s != rocblas_status_success) {
                fprintf(stderr, "solution %d for %c%c %dx%dx%d: status %d\n", idx, ta == rocblas_operation_none ? 'N' : 'T',
                        tb == rocblas_operation_none ? 'N' : 'T', m, n, k, (int)s);
                exit(2);
            }
            CHECK_HIP(hipMemcpy(got.data(), dc, got.size() * 4, hipMemcpyDeviceToHost));
            calls++;
            long bad = 0;
            for (size_t i = 0; i < got.size(); i++) bad += got[i] != ref[i];
            if (bad) {
                if (wrong_calls < 10)
                    printf("WRONG solution %d %c%c m=%d n=%d k=%d: %ld of %zu elements\n", idx,
                           ta == rocblas_operation_none ? 'N' : 'T', tb == rocblas_operation_none ? 'N' : 'T', m, n, k,
                           bad, got.size());
                wrong_calls++;
                default_wrong += idx == 0;
            }
        }
    }
    CHECK_HIP(hipFree(da));
    CHECK_HIP(hipFree(db));
    CHECK_HIP(hipFree(dc));
}

int main(int argc, char** argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 3;
    srand(11);
    rocblas_handle h;
    CHECK_RB(rocblas_create_handle(&h));
    const rocblas_operation N = rocblas_operation_none, T = rocblas_operation_transpose;
    long shapes = 0;
    for (int m = 1; m <= 16; m++)
        for (int n = 1; n <= 16; n++)
            for (int k = 1; k <= 16; k++, shapes++) one_shape(h, N, N, m, n, k, reps);
    const rocblas_operation pairs[3][2] = {{N, T}, {T, N}, {T, T}};
    for (auto& p : pairs)
        for (int m = 1; m <= 8; m++)
            for (int n = 1; n <= 8; n++)
                for (int k = 1; k <= 8; k++, shapes++) one_shape(h, p[0], p[1], m, n, k, reps);
    printf("smallgemm: %ld shapes, %ld solutions offered, %ld calls, %ld wrong (default dispatch: %ld of %ld shapes)\n",
           shapes, solutions_seen, calls, wrong_calls, default_wrong, shapes);
    // rocBLAS solution indices of the Tensile library are -(tensile index) - 11; -1 to -10 name rocBLAS's own kernels.
    printf("solution indices offered:");
    for (int32_t i : offered) printf(" %d", i);
    printf("\n");
    return wrong_calls ? 1 : 0;
}
