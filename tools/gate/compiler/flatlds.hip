// Patch 0002 (M0 for FLAT accesses on gfx6-gfx8). A non-inlined function returns a pointer that is
// either in LDS or in global memory, so the caller's accesses through it stay generic (FLAT). On
// gfx8 a FLAT access that lands in LDS is range-checked against M0; without the patch M0 is not
// set, so the access depends on whatever M0 holds: below the address, the stores are dropped and the
// loads return 0. M0 is not initialised at wave start, so the first kernel's result depends on what
// the hardware left there; the second kernel first sets M0 to 0, as an s_sendmsg or an inline-asm
// block can leave it, which makes the outcome deterministic. Each lane stores t + 1 through the
// pointer and reads back its mirror lane's value. Exit 0 when all values are right.
// The callee's LDS-to-generic cast also needs patch 0001; without it this kernel faults instead.
#include <hip/hip_runtime.h>
#include <cstdio>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("FAIL %s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); return 2; } } while (0)

__attribute__((noinline)) __device__ int* slot(int i, int* g, bool useg) {
    __shared__ int a[64];
    return useg ? g + i : a + i;
}

template <bool ZeroM0> __global__ void k(int* out, int* g, bool useg) {
    // The clobber tells the compiler that M0 no longer holds anything it set, so an LDS access after
    // it needs its own initialisation; clang warns about clobbering a reserved register, as intended.
    if (ZeroM0) asm volatile("s_mov_b32 m0, 0" ::: "m0");
    int t = threadIdx.x;
    *slot(t, g, useg) = t + 1;
    __syncthreads();
    out[t] = *slot(63 - t, g, useg);
}

int main() {
    int *out, *g;
    CK(hipMalloc(&out, 64 * sizeof(int)));
    CK(hipMalloc(&g, 64 * sizeof(int)));
    int total = 0;
    for (int zero = 0; zero < 2; zero++) {
        int bad[2] = {0, 0};
        for (int useg = 0; useg < 2; useg++) {
            CK(hipMemset(out, 0, 64 * sizeof(int)));
            CK(hipMemset(g, 0, 64 * sizeof(int)));
            if (zero) k<true><<<1, 64>>>(out, g, useg);
            else k<false><<<1, 64>>>(out, g, useg);
            CK(hipDeviceSynchronize());
            int h[64];
            CK(hipMemcpy(h, out, sizeof(h), hipMemcpyDeviceToHost));
            for (int t = 0; t < 64; t++) if (h[t] != 64 - t) bad[useg]++;
        }
        printf("%s: through LDS %d of 64 wrong, through global memory %d of 64 wrong\n",
               zero ? "M0 set to 0 first" : "M0 as found", bad[0], bad[1]);
        total += bad[0] + bad[1];
    }
    return total ? 1 : 0;
}
