// Patch 0004 (clamp bit kept when a literal is folded into a carry-out add/sub on gfx8). Saturating
// unsigned subtract of 1000 and add of 65536: without the patch the literal is folded into the VOP2
// form, which has no clamp bit, and the results wrap. Exit 0 when all lanes match the host.
#include <hip/hip_runtime.h>
#include <cstdio>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("FAIL %s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); return 2; } } while (0)

__global__ void k(const unsigned* in, unsigned* sub, unsigned* add) {
    unsigned t = threadIdx.x;
    sub[t] = __builtin_elementwise_sub_sat(in[t], 1000u);
    add[t] = __builtin_elementwise_add_sat(in[t], 65536u);
}

int main() {
    const int n = 64;
    unsigned h[n], s[n], a[n];
    for (int i = 0; i < n; i++) h[i] = i < 32 ? i * 37u : 0xFFFFFFFFu - (i - 32) * 4099u;
    h[0] = 5;
    unsigned *din, *ds, *da;
    CK(hipMalloc(&din, sizeof(h)));
    CK(hipMalloc(&ds, sizeof(s)));
    CK(hipMalloc(&da, sizeof(a)));
    CK(hipMemcpy(din, h, sizeof(h), hipMemcpyHostToDevice));
    k<<<1, n>>>(din, ds, da);
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(s, ds, sizeof(s), hipMemcpyDeviceToHost));
    CK(hipMemcpy(a, da, sizeof(a), hipMemcpyDeviceToHost));
    int bs = 0, ba = 0;
    for (int i = 0; i < n; i++) {
        unsigned es = h[i] < 1000u ? 0u : h[i] - 1000u;
        unsigned ea = h[i] > 0xFFFFFFFFu - 65536u ? 0xFFFFFFFFu : h[i] + 65536u;
        if (s[i] != es) bs++;
        if (a[i] != ea) ba++;
    }
    printf("sub_sat(x, 1000): %d of %d wrong (5 -> %u); add_sat(x, 65536): %d of %d wrong\n",
           bs, n, s[0], ba, n);
    return bs || ba ? 1 : 0;
}
