// Patch 0003 (16-byte alignment of dynamic LDS on gfx8). With fp16, the static `mode` is the
// kernel's only static LDS (2 bytes); without the patch the dynamic buffer starts at byte 2. gfx8
// executes a 4-byte LDS access at the aligned-down address, so a 4-byte store at byte 2 overwrites
// `mode` with the low half of 1000 (5.96e-05 as fp16). This is the pattern of PyTorch's torch.mode.
// Where the compiler sees the buffer's address it splits the store into byte stores (right but
// slow); a non-inlined function that gets the buffer as a pointer cannot, and stores 4 bytes.
// Exit 0 when out[0] is in[3] for fp16 and fp32, written inline and through the function.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("FAIL %s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); return 2; } } while (0)

__attribute__((noinline)) __device__ void put(unsigned* p, unsigned i, unsigned v) { p[i] = v; }

template <typename T, bool Call> __global__ void k(const T* in, T* out) {
    extern __shared__ char shmem[];
    T* smem = reinterpret_cast<T*>(shmem);
    smem[threadIdx.x] = in[threadIdx.x];
    __syncthreads();
    __shared__ T mode;
    if (threadIdx.x == 0) mode = smem[3];
    __syncthreads();
    if (threadIdx.x < 16) {
        if (Call) put(reinterpret_cast<unsigned*>(shmem), threadIdx.x, 1000u + threadIdx.x);
        else reinterpret_cast<unsigned*>(shmem)[threadIdx.x] = 1000u + threadIdx.x;
    }
    __syncthreads();
    if (threadIdx.x == 0) out[0] = mode;
}

template <typename T, bool Call> int run(const char* name) {
    T h[64], r;
    for (int i = 0; i < 64; i++) h[i] = T(float(i) + 0.5f);
    T *din, *dout;
    CK(hipMalloc(&din, sizeof(h)));
    CK(hipMalloc(&dout, sizeof(T)));
    CK(hipMemcpy(din, h, sizeof(h), hipMemcpyHostToDevice));
    k<T, Call><<<1, 64, 64 * sizeof(unsigned)>>>(din, dout);
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(&r, dout, sizeof(T), hipMemcpyDeviceToHost));
    bool ok = float(r) == 3.5f;
    printf("%s: out[0] = %g, expected 3.5: %s\n", name, float(r), ok ? "right" : "WRONG");
    return ok ? 0 : 1;
}

int main() {
    int bad = run<__half, false>("fp16, inline");
    bad |= run<float, false>("fp32, inline");
    bad |= run<__half, true>("fp16, through a function");
    bad |= run<float, true>("fp32, through a function");
    return bad ? 1 : 0;
}
