// A non-inlined function that writes M0, followed by LDS accesses in the
// caller. On gfx6-gfx8 the calling convention preserves M0 across calls, and
// the caller relies on it: it sets M0 = -1 once for the LDS accesses on both
// sides of the call. pick() indexes a vector held in registers with a uniform
// runtime index, which compiles to s_movrels/v_movrels through M0 = index.
// If pick() returns with M0 = 0, the caller's LDS store after the call is
// dropped and its LDS load returns 0. Exits 0 when every lane is right, 1 otherwise.
#include <hip/hip_runtime.h>
#include <cstdio>

#define CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
    printf("HIP error %s at %s:%d\n", hipGetErrorString(e), __FILE__, __LINE__); return 2; } } while (0)

typedef float f8 __attribute__((ext_vector_type(8)));
__constant__ int g_sel;

__attribute__((noinline)) __device__ float pick(f8 v) { return v[g_sel]; }

__global__ void k(float *out, const float *in) {
    __shared__ float s[64];
    int t = threadIdx.x;
    float a = in[t];
    s[t] = a;
    __syncthreads();
    float b = a + s[(t + 1) & 63];
    f8 v = {b, b + 1, b + 2, b + 3, b + 4, b + 5, b + 6, b + 7};
    float p = pick(v);
    __syncthreads();
    s[t] = 2.0f * a;
    __syncthreads();
    out[t] = s[63 - t] + p;
}

int main() {
    const int n = 64, sel = 0;
    float h_in[n], h_out[n];
    for (int i = 0; i < n; i++) h_in[i] = i + 1;
    float *d_in, *d_out;
    CHECK(hipMalloc(&d_in, sizeof h_in));
    CHECK(hipMalloc(&d_out, sizeof h_out));
    CHECK(hipMemcpy(d_in, h_in, sizeof h_in, hipMemcpyHostToDevice));
    CHECK(hipMemset(d_out, 0, sizeof h_out));
    CHECK(hipMemcpyToSymbol(HIP_SYMBOL(g_sel), &sel, sizeof sel));
    k<<<1, n>>>(d_out, d_in);
    CHECK(hipGetLastError());
    CHECK(hipMemcpy(h_out, d_out, sizeof h_out, hipMemcpyDeviceToHost));
    int wrong = 0;
    for (int t = 0; t < n; t++) {
        float b = h_in[t] + h_in[(t + 1) & 63];
        float want = 2.0f * h_in[n - 1 - t] + (b + sel);
        if (h_out[t] != want) {
            if (wrong < 4) printf("lane %d: %g, want %g\n", t, h_out[t], want);
            wrong++;
        }
    }
    printf("m0call: %d of %d lanes wrong\n", wrong, n);
    return wrong ? 1 : 0;
}
