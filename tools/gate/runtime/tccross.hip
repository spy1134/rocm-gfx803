// Reader and copy directions of the gfx803 cache bug that do not go through a same-stream kernel
// read: the host copy of a buffer a kernel just wrote, and a consumer on another stream after an
// event. Stands for tools/tc-staleness/conbrace3.py (same-stream host copy), ms3.py and
// multistream2.py (cross-stream host copy after an event) and xprobe2.py (cross-stream kernel
// reader after an event), which need PyTorch.
//
// Every trial allocates the buffer again, so it comes back at the same address from ROCr's
// fragment heap, and a writer kernel spread over every CU writes a new value into it:
//   same-d2h    : writer, then hipMemcpy to pageable host memory on the same stream
//   cross-d2h   : writer on stream P, event, stream C waits, hipMemcpyAsync to pinned host on C
//   cross-read  : writer on stream P, event, stream C waits, a reader kernel on C (buffer loads
//                 with descriptor bit 27 clear, the load path the vector L1 serves)
// Sizes 4 KiB (CLR's own shader copy) and 64 KiB and 1 MiB (copies that CLR hands to ROCr, which
// runs them as blit kernels on its own queue: ROCr 10.2 has no SDMA engine for gfx8).
//
// Build: hipcc --offload-arch=gfx803 -O2 tccross.hip -o tccross
// Run:   ./tccross [trials]       (default 500 per mode and size)
// Exits 1 when any trial saw wrong data.
#include "common.h"
#include <vector>

__global__ void writer(float* buf, int n, float v) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) buf[i] = v;
}

// Every block reads the whole buffer, so every CU has its lines in L1 for the next trial.
__global__ void reader(const float* buf, int n, float v, unsigned* bad) {
    int32x4_t rsrc = make_rsrc(buf, n * 4);
    unsigned wrong = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) wrong += raw_buffer_load_f32(rsrc, i * 4, 0, 0) != v;
    if (wrong) atomicAdd(bad, 1u);
}

enum Mode { SAME_D2H, CROSS_D2H, CROSS_READ, NMODE };
static const char* mode_name[NMODE] = {"same-d2h", "cross-d2h", "cross-read"};

static int run(Mode m, int n, int trials, hipStream_t P, hipStream_t C, float* pinned, std::vector<float>& host,
               unsigned* bad) {
    int stale = 0;
    hipEvent_t ev;
    CK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
    for (int t = 0; t < trials; ++t) {
        float v = (float)(t % 97 + 1);
        float* buf;
        CK(hipMalloc(&buf, n * 4));
        if (m == SAME_D2H) {
            writer<<<144, 64, 0, P>>>(buf, n, v);
            CK(hipMemcpyAsync(host.data(), buf, n * 4, hipMemcpyDeviceToHost, P));
            CK(hipStreamSynchronize(P));
            for (int i = 0; i < n; ++i) if (host[i] != v) { ++stale; break; }
        } else {
            writer<<<144, 64, 0, P>>>(buf, n, v);
            CK(hipEventRecord(ev, P));
            CK(hipStreamWaitEvent(C, ev, 0));
            if (m == CROSS_D2H) {
                CK(hipMemcpyAsync(pinned, buf, n * 4, hipMemcpyDeviceToHost, C));
                CK(hipStreamSynchronize(C));
                for (int i = 0; i < n; ++i) if (pinned[i] != v) { ++stale; break; }
            } else {
                CK(hipMemsetAsync(bad, 0, 4, C));
                reader<<<144, 64, 0, C>>>(buf, n, v, bad);
                unsigned nb = 0;
                CK(hipMemcpyAsync(&nb, bad, 4, hipMemcpyDeviceToHost, C));
                CK(hipStreamSynchronize(C));
                stale += nb != 0;
            }
        }
        CK(hipStreamSynchronize(P));
        CK(hipFree(buf));
    }
    CK(hipEventDestroy(ev));
    return stale;
}

int main(int argc, char** argv) {
    int trials = argc > 1 ? atoi(argv[1]) : 500;
    printf("tccross: %d trials, CLR_GFX8_TC_INVALIDATE=%s CLR_GFX8_TC_RECORD_FENCE=%s\n", trials,
           env_or("CLR_GFX8_TC_INVALIDATE", "(unset)"), env_or("CLR_GFX8_TC_RECORD_FENCE", "(unset)"));
    hipStream_t P, C;
    CK(hipStreamCreateWithFlags(&P, hipStreamNonBlocking));
    CK(hipStreamCreateWithFlags(&C, hipStreamNonBlocking));
    const int sizes[] = {1024, 16384, 262144};
    float* pinned;
    unsigned* bad;
    CK(hipHostMalloc(&pinned, 262144 * 4, hipHostMallocDefault));
    CK(hipMalloc(&bad, 4));
    std::vector<float> host(262144);
    int total = 0;
    printf("%-12s %10s %10s %10s\n", "mode", "4 KiB", "64 KiB", "1 MiB");
    for (int m = 0; m < NMODE; ++m) {
        printf("%-12s", mode_name[m]);
        for (int n : sizes) {
            int s = run((Mode)m, n, trials, P, C, pinned, host, bad);
            total += s;
            printf(" %10d", s);
            fflush(stdout);
        }
        printf("\n");
    }
    return total ? 1 : 0;
}
