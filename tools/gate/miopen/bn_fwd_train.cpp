// Spatial batch-norm forward training (NCHW, fp32) against a float64 host
// reference: output, saved mean and saved inverse variance. The shapes cover
// H*W above and below 4096 (where MIOpen's variant-1 kernel switches to
// four-element reads) with H*W a multiple of 4 and not.
//
// Exit code: 0 if every shape is within 1e-4 (relative to the largest
// reference value of each output, NaN counts as wrong), else 1.
#include <miopen/miopen.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK_HIP(x)                                                                    \
    do                                                                                  \
    {                                                                                   \
        hipError_t e = (x);                                                             \
        if(e != hipSuccess)                                                             \
        {                                                                               \
            fprintf(stderr, "HIP error %s at line %d\n", hipGetErrorString(e), __LINE__); \
            exit(2);                                                                    \
        }                                                                               \
    } while(0)

static double rel_err(const std::vector<double>& ref, const std::vector<float>& got)
{
    double ref_max = 0, worst = 0;
    for(double v : ref)
        ref_max = std::fmax(ref_max, std::fabs(v));
    for(size_t i = 0; i < ref.size(); i++)
    {
        if(!std::isfinite(got[i]))
            return NAN;
        worst = std::fmax(worst, std::fabs(got[i] - ref[i]));
    }
    return worst / (ref_max > 0 ? ref_max : 1);
}

static bool run(int N, int C, int H, int W)
{
    const int HW = H * W;
    const size_t n = (size_t)N * C * HW;
    const double eps = 1e-5;
    std::mt19937 rng(31 + N + C + HW);
    std::normal_distribution<float> dist(0.f, 1.f);
    std::vector<float> x(n), scale(C), bias(C), y(n), smean(C), sinv(C), rmean(C, 0), rvar(C, 1);
    // A different offset per channel, so that reading a neighbouring
    // channel's values shifts the statistics visibly.
    for(size_t i = 0; i < n; i++)
        x[i] = dist(rng) * 1.5f + (float)((i / HW) % C) * 0.25f;
    for(auto& v : scale)
        v = dist(rng) * 0.5f + 1.f;
    for(auto& v : bias)
        v = dist(rng) * 0.1f;

    std::vector<double> ry(n), rm(C), ri(C);
    for(int c = 0; c < C; c++)
    {
        double s = 0, s2 = 0;
        for(int b = 0; b < N; b++)
            for(int i = 0; i < HW; i++)
                s += x[((size_t)b * C + c) * HW + i];
        const double mean = s / ((double)N * HW);
        for(int b = 0; b < N; b++)
            for(int i = 0; i < HW; i++)
            {
                const double d = x[((size_t)b * C + c) * HW + i] - mean;
                s2 += d * d;
            }
        const double inv = 1.0 / std::sqrt(s2 / ((double)N * HW) + eps);
        rm[c] = mean;
        ri[c] = inv;
        for(int b = 0; b < N; b++)
            for(int i = 0; i < HW; i++)
            {
                const size_t k = ((size_t)b * C + c) * HW + i;
                ry[k] = (x[k] - mean) * inv * scale[c] + bias[c];
            }
    }

    void *dx, *dy, *dscale, *dbias, *drm, *drv, *dsm, *dsi;
    CHECK_HIP(hipMalloc(&dx, n * 4));
    CHECK_HIP(hipMalloc(&dy, n * 4));
    CHECK_HIP(hipMalloc(&dscale, C * 4));
    CHECK_HIP(hipMalloc(&dbias, C * 4));
    CHECK_HIP(hipMalloc(&drm, C * 4));
    CHECK_HIP(hipMalloc(&drv, C * 4));
    CHECK_HIP(hipMalloc(&dsm, C * 4));
    CHECK_HIP(hipMalloc(&dsi, C * 4));
    CHECK_HIP(hipMemcpy(dx, x.data(), n * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dscale, scale.data(), C * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dbias, bias.data(), C * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(drm, rmean.data(), C * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(drv, rvar.data(), C * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemset(dy, 0, n * 4));

    miopenHandle_t h;
    miopenCreate(&h);
    miopenTensorDescriptor_t xd, bnd;
    miopenCreateTensorDescriptor(&xd);
    miopenCreateTensorDescriptor(&bnd);
    miopenSet4dTensorDescriptor(xd, miopenFloat, N, C, H, W);
    miopenDeriveBNTensorDescriptor(bnd, xd, miopenBNSpatial);
    float one = 1.f, zero = 0.f;
    const miopenStatus_t st = miopenBatchNormalizationForwardTraining(h, miopenBNSpatial, &one, &zero,
        xd, dx, xd, dy, bnd, dscale, dbias, 1.0, drm, drv, eps, dsm, dsi);
    CHECK_HIP(hipDeviceSynchronize());

    bool ok;
    printf("N=%d C=%d H=%d W=%d (H*W %% 4 = %d): ", N, C, H, W, HW % 4);
    if(st != miopenStatusSuccess)
    {
        printf("EXEC FAILED status %d  <-- WRONG\n", (int)st);
        ok = false;
    }
    else
    {
        CHECK_HIP(hipMemcpy(y.data(), dy, n * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(smean.data(), dsm, C * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(sinv.data(), dsi, C * 4, hipMemcpyDeviceToHost));
        const double ey = rel_err(ry, y), em = rel_err(rm, smean), ei = rel_err(ri, sinv);
        ok = ey < 1e-4 && em < 1e-4 && ei < 1e-4;
        printf("y %.2e  mean %.2e  inv-variance %.2e%s\n", ey, em, ei, ok ? "  OK" : "  <-- WRONG");
    }
    fflush(stdout);
    miopenDestroyTensorDescriptor(xd);
    miopenDestroyTensorDescriptor(bnd);
    miopenDestroy(h);
    for(void* p : {dx, dy, dscale, dbias, drm, drv, dsm, dsi})
        hipFree(p);
    return ok;
}

int main()
{
    struct Case
    {
        int N, C, H, W;
    } cases[] = {
        {1, 16, 65, 65},   // H*W 4225
        {2, 16, 65, 65},
        {4, 16, 65, 65},
        {2, 3, 129, 129},  // 16641
        {1, 1, 65, 66},    // 4290, % 4 = 2
        {2, 8, 65, 67},    // 4355, % 4 = 3
        {2, 64, 33, 33},   // 1089, below 4096
        {2, 16, 64, 64},   // 4096, % 4 = 0
        {1, 16, 80, 80},   // 6400
        {2, 3, 128, 128},  // 16384
        {2, 16, 32, 32},   // 1024
    };
    int total = 0, wrong = 0;
    for(const auto& c : cases)
    {
        total++;
        wrong += !run(c.N, c.C, c.H, c.W);
    }
    fprintf(stderr, "\nSUMMARY: %d cases tested, %d WRONG\n", total, wrong);
    return wrong ? 1 : 0;
}
