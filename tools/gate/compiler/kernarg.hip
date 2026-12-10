// Patch 0001 (callee implicit kernel arguments). A non-inlined device function that makes a generic
// pointer to its own stack needs the private aperture base, which gfx8 reads from the kernel's
// implicit arguments. Without the patch the callee reads it from address 0xc0 instead of through
// the implicit-argument pointer: a GPU memory access fault at a low address. With it every lane
// gets its sum.
//
//   kernarg          the stack-pointer cast; exit 0 when every lane is right
//   kernarg trap     a non-inlined function that calls __builtin_trap(); it must end the process
//                    with a trap report (HSA_STATUS_ERROR_EXCEPTION), not with a memory fault
//                    caused by reading the queue pointer from address 0xc8. Run it under a time limit.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("FAIL %s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); return 2; } } while (0)

__attribute__((noinline)) __device__ void fill(int* p, int n, int base) {
    for (int i = 0; i < n; i++) p[i] = base + i;
}

__attribute__((noinline)) __device__ int stack_sum(int base) {
    volatile int a[8];
    fill((int*)a, 8, base);
    int s = 0;
    for (int i = 0; i < 8; i++) s += a[i];
    return s;
}

__global__ void k_stack(int* out) {
    int t = threadIdx.x + blockIdx.x * blockDim.x;
    out[t] = stack_sum(t);
}

__attribute__((noinline)) __device__ void stop_here(int t) {
    if (t >= 0) __builtin_trap();
}

__global__ void k_trap(int* out) {
    stop_here(threadIdx.x);
    out[threadIdx.x] = 1;
}

int main(int argc, char** argv) {
    const int n = 256;
    int* d;
    CK(hipMalloc(&d, n * sizeof(int)));
    CK(hipMemset(d, 0, n * sizeof(int)));
    if (argc > 1 && !strcmp(argv[1], "trap")) {
        k_trap<<<1, 64>>>(d);
        hipError_t e = hipDeviceSynchronize();
        printf("trap kernel returned %s\n", hipGetErrorString(e));
        return 1;
    }
    k_stack<<<n / 64, 64>>>(d);
    CK(hipDeviceSynchronize());
    int h[n];
    CK(hipMemcpy(h, d, sizeof(h), hipMemcpyDeviceToHost));
    int bad = 0;
    for (int t = 0; t < n; t++) if (h[t] != 8 * t + 28) bad++;
    printf("stack-pointer cast in a callee: %d of %d lanes wrong\n", bad, n);
    return bad ? 1 : 0;
}
