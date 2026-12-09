// Compile and behaviour probe for b12734's HIP warp helpers on gfx803 (wave64)
// with ROCm 6.4.4's headers. ggml-cuda/vendors/hip.h defines
// HIP_ENABLE_WARP_SYNC_BUILTINS and common.cuh reduces through
// __shfl_xor_sync(uint64 mask, v, lane_mask, width) with a full 64-bit mask and
// width = ggml_cuda_get_physical_warp_size() (64 on gfx8), or 32 where a caller
// passes WARP_SIZE. The probe runs the same butterfly sums the ggml helpers
// produce, at block sizes 64 and 32 (a 32-thread block leaves half the wave
// inactive, so the full mask names lanes that do not run), and compares with
// the plain __shfl_xor result and with a host sum.
#define HIP_ENABLE_WARP_SYNC_BUILTINS 1
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>

typedef uint64_t mask_t;
static constexpr mask_t FULL = 0xffffffffffffffffULL;

template <int width>
__global__ void sum_sync(const float * x, float * out) {
    float v = x[blockIdx.x * blockDim.x + threadIdx.x];
#pragma unroll
    for (int off = width / 2; off > 0; off >>= 1) {
        v += __shfl_xor_sync(FULL, v, off, width);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = v;
}

template <int width>
__global__ void sum_plain(const float * x, float * out) {
    float v = x[blockIdx.x * blockDim.x + threadIdx.x];
#pragma unroll
    for (int off = width / 2; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, width);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = v;
}

__global__ void ballot_sync(int * out) {
    const mask_t b = __ballot_sync(FULL, threadIdx.x & 1);
    out[blockIdx.x * blockDim.x + threadIdx.x] = __popcll(b);
}

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("HIP error %s at %d\n", hipGetErrorString(e), __LINE__); return 2; } } while (0)

template <int width>
static int run(int block, const char * name, bool sync, const std::vector<float> & h, float * dx, float * dy) {
    const int nblk = 8, n = nblk * block;
    if (sync) sum_sync<width><<<nblk, block>>>(dx, dy); else sum_plain<width><<<nblk, block>>>(dx, dy);
    CK(hipGetLastError()); CK(hipDeviceSynchronize());
    std::vector<float> y(n);
    CK(hipMemcpy(y.data(), dy, n * sizeof(float), hipMemcpyDeviceToHost));
    int bad = 0;
    for (int i = 0; i < n; ++i) {
        const int g0 = i / width * width;  // lanes of one width-group
        float ref = 0; for (int j = 0; j < width; ++j) ref += (g0 + j < n && (g0 + j) / block == i / block) ? h[g0 + j] : 0;
        if (y[i] != ref) ++bad;
    }
    printf("%-6s width %2d block %2d: %d of %d wrong\n", name, width, block, bad, n);
    return bad != 0;
}

int main() {
    hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, 0));
    printf("device %s warpSize %d\n", p.gcnArchName, p.warpSize);
    const int nmax = 8 * 64;
    std::vector<float> h(nmax);
    for (int i = 0; i < nmax; ++i) h[i] = (float)((i * 37) % 101) / 8.0f;  // exact in fp32 for any summation order
    float *dx, *dy; CK(hipMalloc(&dx, nmax * 4)); CK(hipMalloc(&dy, nmax * 4));
    CK(hipMemcpy(dx, h.data(), nmax * 4, hipMemcpyHostToDevice));
    int fails = 0;
    fails += run<64>(64, "sync", true, h, dx, dy);
    fails += run<64>(64, "plain", false, h, dx, dy);
    fails += run<32>(64, "sync", true, h, dx, dy);
    fails += run<32>(64, "plain", false, h, dx, dy);
    fails += run<32>(32, "sync", true, h, dx, dy);
    fails += run<32>(32, "plain", false, h, dx, dy);
    int * db; CK(hipMalloc(&db, 64 * 4));
    ballot_sync<<<1, 64>>>(db); CK(hipDeviceSynchronize());
    int hb[64]; CK(hipMemcpy(hb, db, sizeof(hb), hipMemcpyDeviceToHost));
    printf("ballot_sync block 64: popcount %d (want 32)\n", hb[0]);
    fails += hb[0] != 32;
    printf("PROBE %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
