// Makes MIOpen compile one HIP kernel at run time (a spatial batch-norm forward training, which
// MIOpen ships as source), then prints every mapped file of this process whose name belongs to the
// run-time compiler: libamd_comgr, libhiprtc, libLLVM. Run it with an empty
// MIOPEN_CUSTOM_CACHE_DIR, or MIOpen takes the code object from its cache and compiles nothing.
#include <miopen/miopen.h>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>

int main()
{
    const int N = 2, C = 3, H = 65, W = 65;
    const size_t n = (size_t)N * C * H * W;
    void *x, *y, *s, *b, *rm, *rv, *sm, *si;
    for(void** p : {&x, &y})
        if(hipMalloc(p, n * 4) != hipSuccess)
            return 2;
    for(void** p : {&s, &b, &rm, &rv, &sm, &si})
        if(hipMalloc(p, C * 4) != hipSuccess)
            return 2;
    hipMemset(x, 0, n * 4);
    hipMemset(s, 0, C * 4);
    hipMemset(b, 0, C * 4);
    miopenHandle_t h;
    miopenCreate(&h);
    miopenTensorDescriptor_t xd, bd;
    miopenCreateTensorDescriptor(&xd);
    miopenCreateTensorDescriptor(&bd);
    miopenSet4dTensorDescriptor(xd, miopenFloat, N, C, H, W);
    miopenDeriveBNTensorDescriptor(bd, xd, miopenBNSpatial);
    float one = 1.f, zero = 0.f;
    const miopenStatus_t st = miopenBatchNormalizationForwardTraining(
        h, miopenBNSpatial, &one, &zero, xd, x, xd, y, bd, s, b, 1.0, rm, rv, 1e-5, sm, si);
    hipDeviceSynchronize();
    printf("batch-norm status %d\n", (int)st);

    FILE* maps = fopen("/proc/self/maps", "r");
    char line[4096];
    std::set<std::string> seen;
    while(fgets(line, sizeof line, maps))
    {
        const char* path = strchr(line, '/');
        if(path == nullptr)
            continue;
        std::string p(path);
        p.erase(p.find_last_not_of("\n") + 1);
        if((p.find("comgr") != std::string::npos || p.find("hiprtc") != std::string::npos ||
            p.find("libLLVM") != std::string::npos) &&
           seen.insert(p).second)
            printf("mapped %s\n", p.c_str());
    }
    fclose(maps);
    return st == miopenStatusSuccess ? 0 : 1;
}
