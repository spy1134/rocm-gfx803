// Pinned and pageable host-to-device and device-to-host copies under allocation churn.
//
// On another ROCm 10.x stack for gfx803, device-to-host and host-to-device copies through pinned
// or registered host memory were reported to fault ("Page not present, write from TC") when
// allocations and frees churned around them. This loop looks for that on the plain runtime: each
// iteration picks a size (4 KiB to 8 MiB), a host-memory kind (hipHostMalloc, hipHostRegister on
// malloc memory, or plain malloc memory that HIP stages) and synchronous or stream-ordered
// copies; copies a pattern in, adds 1 on the GPU, copies it back and checks every element; then
// frees everything, with unrelated allocations made and freed in between so that addresses and
// pages are recycled. Device memory in use stays under 64 MiB.
//
// Build: hipcc --offload-arch=gfx803 -O2 copychurn.hip -o copychurn
// Run:   ./copychurn [iterations] [seed]     (default 3000, 1)
// Exits 1 on any wrong element; a GPU fault ends the process.
#include "common.h"
#include <random>
#include <vector>

__global__ void inc(unsigned* p, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] += 1;
}

enum HostKind { PINNED, REGISTERED, PAGEABLE, NKIND };
static const char* kind_name[NKIND] = {"hipHostMalloc", "hipHostRegister", "pageable"};

int main(int argc, char** argv) {
    int iters = argc > 1 ? atoi(argv[1]) : 3000;
    unsigned seed = argc > 2 ? atoi(argv[2]) : 1;
    printf("copychurn: %d iterations, seed %u\n", iters, seed);
    std::mt19937 rng(seed);
    const size_t sizes[] = {4096, 16384, 65536, 1 << 20, 8 << 20};
    hipStream_t s;
    CK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    long bad[NKIND] = {0}, runs[NKIND] = {0};
    std::vector<void*> junk;
    for (int it = 0; it < iters; ++it) {
        size_t bytes = sizes[rng() % 5];
        size_t n = bytes / 4;
        HostKind k = (HostKind)(rng() % NKIND);
        bool async = rng() & 1;
        unsigned *src, *dst, *dev;
        void *raw_src = nullptr, *raw_dst = nullptr;
        if (k == PINNED) {
            CK(hipHostMalloc(&src, bytes, hipHostMallocDefault));
            CK(hipHostMalloc(&dst, bytes, hipHostMallocDefault));
        } else {
            raw_src = aligned_alloc(4096, bytes);
            raw_dst = aligned_alloc(4096, bytes);
            src = (unsigned*)raw_src;
            dst = (unsigned*)raw_dst;
            if (k == REGISTERED) {
                CK(hipHostRegister(src, bytes, hipHostRegisterDefault));
                CK(hipHostRegister(dst, bytes, hipHostRegisterDefault));
            }
        }
        CK(hipMalloc(&dev, bytes));
        for (size_t i = 0; i < n; ++i) src[i] = (unsigned)(it * 2654435761u + i);
        memset(dst, 0xAB, bytes);
        if (async) {
            CK(hipMemcpyAsync(dev, src, bytes, hipMemcpyHostToDevice, s));
            inc<<<144, 256, 0, s>>>(dev, n);
            CK(hipMemcpyAsync(dst, dev, bytes, hipMemcpyDeviceToHost, s));
            CK(hipStreamSynchronize(s));
        } else {
            CK(hipMemcpy(dev, src, bytes, hipMemcpyHostToDevice));
            inc<<<144, 256>>>(dev, n);
            CK(hipMemcpy(dst, dev, bytes, hipMemcpyDeviceToHost));
        }
        ++runs[k];
        for (size_t i = 0; i < n; ++i)
            if (dst[i] != src[i] + 1) {
                if (bad[k]++ < 5)
                    printf("WRONG it %d %s %s %zu bytes: element %zu is %08x, want %08x\n", it, kind_name[k],
                           async ? "async" : "sync", bytes, i, dst[i], src[i] + 1);
                break;
            }
        // Unrelated allocations of other sizes, freed in a different order, so the heap and the
        // host registrations keep moving.
        if (junk.size() < 16) {
            void* j;
            CK(hipMalloc(&j, sizes[rng() % 4]));
            junk.push_back(j);
        } else {
            for (size_t i = 0; i < junk.size(); i += 2) CK(hipFree(junk[i]));
            std::vector<void*> keep;
            for (size_t i = 1; i < junk.size(); i += 2) keep.push_back(junk[i]);
            junk.swap(keep);
        }
        CK(hipFree(dev));
        if (k == PINNED) {
            CK(hipHostFree(src));
            CK(hipHostFree(dst));
        } else {
            if (k == REGISTERED) {
                CK(hipHostUnregister(src));
                CK(hipHostUnregister(dst));
            }
            free(raw_src);
            free(raw_dst);
        }
    }
    for (void* j : junk) CK(hipFree(j));
    printf("kfd queues: %s\n", kfd_queue_types().c_str());
    long total = 0;
    for (int k = 0; k < NKIND; ++k) {
        printf("%-16s %6ld iterations, %ld wrong\n", kind_name[k], runs[k], bad[k]);
        total += bad[k];
    }
    return total ? 1 : 0;
}
