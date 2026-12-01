// Convolution + bias + ReLU through a MIOpen fusion plan, grouped and plain,
// against a float64 host reference.
//
// The weights buffer is allocated as large as a filter tensor that spans all
// input channels, and everything after the real weights is NaN. A kernel that
// indexes grouped weights as if every filter spanned all input channels reads
// that tail and returns NaN instead of faulting, so the out-of-bounds read is
// visible without a GPU page fault.
//
// For each shape the result is one of:
//   OK          the plan compiled and the output matches the reference
//   NOT FUSED   no fusion solver accepted the plan (the caller runs the ops
//               separately); expected for grouped shapes on gfx8, and for 1x1
//               there, where no fusion solver takes 1x1 filters
//   WRONG       the plan compiled and the output is wrong (NaN included)
// Exit code: 0 if no shape is WRONG and every plain shape with a filter larger
// than 1x1 is OK, else 1.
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
#define CHECK_MIO(x)                                                         \
    do                                                                       \
    {                                                                        \
        miopenStatus_t st_ = (x);                                            \
        if(st_ != miopenStatusSuccess)                                       \
        {                                                                    \
            fprintf(stderr, "MIOpen error %d at line %d\n", (int)st_, __LINE__); \
            exit(2);                                                         \
        }                                                                    \
    } while(0)

struct Shape
{
    int N, C, H, W, K, R, G;
};

static void reference(const std::vector<float>& x,
                      const std::vector<float>& w,
                      const std::vector<float>& b,
                      std::vector<double>& y,
                      const Shape& s)
{
    const int cg = s.C / s.G, kg = s.K / s.G, pad = s.R / 2;
    y.assign((size_t)s.N * s.K * s.H * s.W, 0.0);
    for(int n = 0; n < s.N; n++)
        for(int k = 0; k < s.K; k++)
        {
            const int g = k / kg;
            for(int oh = 0; oh < s.H; oh++)
                for(int ow = 0; ow < s.W; ow++)
                {
                    double acc = b[k];
                    for(int c = 0; c < cg; c++)
                        for(int r = 0; r < s.R; r++)
                            for(int q = 0; q < s.R; q++)
                            {
                                const int ih = oh + r - pad, iw = ow + q - pad;
                                if(ih < 0 || ih >= s.H || iw < 0 || iw >= s.W)
                                    continue;
                                acc += (double)x[(((size_t)n * s.C + g * cg + c) * s.H + ih) * s.W + iw] *
                                       w[(((size_t)k * cg + c) * s.R + r) * s.R + q];
                            }
                    y[(((size_t)n * s.K + k) * s.H + oh) * s.W + ow] = acc > 0 ? acc : 0;
                }
        }
}

// Returns 0 OK, 1 NOT FUSED, 2 WRONG.
static int run(const Shape& s)
{
    const size_t x_n = (size_t)s.N * s.C * s.H * s.W, y_n = (size_t)s.N * s.K * s.H * s.W;
    const size_t w_n = (size_t)s.K * (s.C / s.G) * s.R * s.R;
    const size_t w_alloc = (size_t)s.K * s.C * s.R * s.R;
    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.f, 1.f);
    std::vector<float> x(x_n), w(w_alloc, NAN), b(s.K), y(y_n);
    for(auto& v : x)
        v = dist(rng);
    for(size_t i = 0; i < w_n; i++)
        w[i] = dist(rng) * 0.2f;
    for(auto& v : b)
        v = dist(rng) * 0.1f;
    std::vector<double> ref;
    reference(x, w, b, ref, s);

    void *dx, *dw, *dy, *db;
    CHECK_HIP(hipMalloc(&dx, x_n * 4));
    CHECK_HIP(hipMalloc(&dw, w_alloc * 4));
    CHECK_HIP(hipMalloc(&dy, y_n * 4));
    CHECK_HIP(hipMalloc(&db, s.K * 4));
    CHECK_HIP(hipMemcpy(dx, x.data(), x_n * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dw, w.data(), w_alloc * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(db, b.data(), s.K * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemset(dy, 0, y_n * 4));

    miopenHandle_t h;
    CHECK_MIO(miopenCreate(&h));
    miopenTensorDescriptor_t xd, wd, yd, bd;
    CHECK_MIO(miopenCreateTensorDescriptor(&xd));
    CHECK_MIO(miopenCreateTensorDescriptor(&wd));
    CHECK_MIO(miopenCreateTensorDescriptor(&yd));
    CHECK_MIO(miopenCreateTensorDescriptor(&bd));
    CHECK_MIO(miopenSet4dTensorDescriptor(xd, miopenFloat, s.N, s.C, s.H, s.W));
    CHECK_MIO(miopenSet4dTensorDescriptor(wd, miopenFloat, s.K, s.C / s.G, s.R, s.R));
    CHECK_MIO(miopenSet4dTensorDescriptor(yd, miopenFloat, s.N, s.K, s.H, s.W));
    CHECK_MIO(miopenSet4dTensorDescriptor(bd, miopenFloat, 1, s.K, 1, 1));
    miopenConvolutionDescriptor_t cd;
    CHECK_MIO(miopenCreateConvolutionDescriptor(&cd));
    CHECK_MIO(miopenInitConvolutionDescriptor(
        cd, miopenConvolution, s.R / 2, s.R / 2, 1, 1, 1, 1));
    CHECK_MIO(miopenSetConvolutionGroupCount(cd, s.G));

    miopenFusionPlanDescriptor_t plan;
    CHECK_MIO(miopenCreateFusionPlan(&plan, miopenVerticalFusion, xd));
    miopenFusionOpDescriptor_t conv_op, bias_op, activ_op;
    CHECK_MIO(miopenCreateOpConvForward(plan, &conv_op, cd, wd));
    CHECK_MIO(miopenCreateOpBiasForward(plan, &bias_op, bd));
    CHECK_MIO(miopenCreateOpActivationForward(plan, &activ_op, miopenActivationRELU));

    int result;
    double worst = 0;
    if(miopenCompileFusionPlan(h, plan) != miopenStatusSuccess)
    {
        result = 1;
    }
    else
    {
        miopenOperatorArgs_t args;
        CHECK_MIO(miopenCreateOperatorArgs(&args));
        float one = 1.f, zero = 0.f;
        CHECK_MIO(miopenSetOpArgsConvForward(args, conv_op, &one, &zero, dw));
        CHECK_MIO(miopenSetOpArgsBiasForward(args, bias_op, &one, &zero, db));
        CHECK_MIO(miopenSetOpArgsActivForward(args, activ_op, &one, &zero, 0.0, 0.0, 0.0));
        CHECK_MIO(miopenExecuteFusionPlan(h, plan, xd, dx, yd, dy, args));
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipMemcpy(y.data(), dy, y_n * 4, hipMemcpyDeviceToHost));
        double ref_max = 0;
        for(double v : ref)
            ref_max = std::fmax(ref_max, std::fabs(v));
        bool finite = true;
        for(size_t i = 0; i < y_n; i++)
        {
            if(!std::isfinite(y[i]))
                finite = false;
            else
                worst = std::fmax(worst, std::fabs(y[i] - ref[i]) / ref_max);
        }
        result = (finite && worst < 1e-5) ? 0 : 2;
        if(!finite)
            worst = NAN;
        miopenDestroyOperatorArgs(args);
    }
    printf("N=%d C=%d H=%d W=%d K=%d R=%d groups=%d: %s",
           s.N, s.C, s.H, s.W, s.K, s.R, s.G,
           result == 0 ? "OK" : result == 1 ? "NOT FUSED" : "WRONG");
    if(result != 1)
        printf(" (max error %.2e of the largest output)", worst);
    printf("\n");
    fflush(stdout);

    miopenDestroyFusionPlan(plan);
    miopenDestroyConvolutionDescriptor(cd);
    miopenDestroyTensorDescriptor(xd);
    miopenDestroyTensorDescriptor(wd);
    miopenDestroyTensorDescriptor(yd);
    miopenDestroyTensorDescriptor(bd);
    miopenDestroy(h);
    hipFree(dx);
    hipFree(dw);
    hipFree(dy);
    hipFree(db);
    return result;
}

int main()
{
    const Shape shapes[] = {
        {1, 240, 16, 50, 240, 3, 240}, // depthwise
        {1, 64, 32, 32, 64, 3, 4},
        {2, 32, 24, 24, 64, 3, 2},
        {1, 64, 32, 32, 64, 5, 8},
        {1, 16, 32, 32, 16, 3, 1}, // plain controls
        {2, 32, 24, 24, 64, 3, 1},
        {1, 64, 32, 32, 64, 5, 1},
        {1, 64, 32, 32, 24, 1, 1}, // 1x1, padding 0: must not be WRONG
    };
    int wrong = 0, plain_bad = 0, total = 0;
    for(const auto& s : shapes)
    {
        const int r = run(s);
        total++;
        wrong += (r == 2);
        plain_bad += (s.G == 1 && s.R > 1 && r != 0);
    }
    fprintf(stderr, "\nSUMMARY: %d shapes tested, %d WRONG, %d plain shapes larger than 1x1 not OK\n",
            total, wrong, plain_bad);
    return (wrong || plain_bad) ? 1 : 0;
}
