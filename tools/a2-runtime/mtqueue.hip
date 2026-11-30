// Several host threads launching onto one stream, and more streams than hardware queues.
//
// gfx803 rings its queues with the legacy 32-bit doorbell protocol (patches/rocr), in which ROCR
// serialises producers with a lock and keeps a software write pointer that only moves forward.
// Two ways to have several producers on one ring:
//   one-stream : T threads launch K kernels each onto one shared stream.
//   streams    : T threads, each with its own stream. CLR opens at most GPU_MAX_HW_QUEUES (4)
//                hardware queues per device, so with T > 4 several streams share one ring and
//                reserve slots in it concurrently.
// Each kernel takes a ticket from a device counter (to count launches that ran) and adds its
// thread's id into a per-thread slot (to check that every thread's kernels ran exactly once).
// Every kernel also spins a little so that launches overlap the GPU work.
//
// Build: hipcc --offload-arch=gfx803 -O2 mtqueue.hip -o mtqueue
// Run:   timeout 300 ./mtqueue [threads] [kernels per thread]   (default 16, 2000)
// Exits 1 on a wrong count.
#include "common.h"
#include <thread>
#include <vector>

__global__ void work(unsigned* ticket, unsigned long long* per_thread, int tid) {
    if (threadIdx.x == 0) {
        atomicAdd(ticket, 1u);
        atomicAdd(per_thread + tid, (unsigned long long)(tid + 1));
    }
    long long t0 = clock64();
    while (clock64() - t0 < 2000) {}
}

static int check(const char* what, unsigned* ticket, unsigned long long* per_thread, int T, int K) {
    unsigned got = 0;
    std::vector<unsigned long long> h(T);
    CK(hipMemcpy(&got, ticket, 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(h.data(), per_thread, T * 8, hipMemcpyDeviceToHost));
    int bad = got != (unsigned)(T * K);
    for (int t = 0; t < T; ++t) bad += h[t] != (unsigned long long)K * (t + 1);
    printf("%-11s: %u of %d kernels ran, %d wrong counts\n", what, got, T * K, bad);
    return bad;
}

int main(int argc, char** argv) {
    int T = argc > 1 ? atoi(argv[1]) : 16;
    int K = argc > 2 ? atoi(argv[2]) : 2000;
    printf("mtqueue: %d threads x %d kernels, GPU_MAX_HW_QUEUES=%s\n", T, K, env_or("GPU_MAX_HW_QUEUES", "(unset)"));
    unsigned* ticket;
    unsigned long long* per_thread;
    CK(hipMalloc(&ticket, 4));
    CK(hipMalloc(&per_thread, T * 8));
    int bad = 0;

    CK(hipMemset(ticket, 0, 4));
    CK(hipMemset(per_thread, 0, T * 8));
    hipStream_t shared;
    CK(hipStreamCreate(&shared));
    {
        std::vector<std::thread> th;
        for (int t = 0; t < T; ++t)
            th.emplace_back([=] {
                for (int k = 0; k < K; ++k) work<<<1, 64, 0, shared>>>(ticket, per_thread, t);
            });
        for (auto& x : th) x.join();
    }
    CK(hipStreamSynchronize(shared));
    bad += check("one-stream", ticket, per_thread, T, K);

    CK(hipMemset(ticket, 0, 4));
    CK(hipMemset(per_thread, 0, T * 8));
    std::vector<hipStream_t> st(T);
    for (auto& s : st) CK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    {
        std::vector<std::thread> th;
        for (int t = 0; t < T; ++t)
            th.emplace_back([=] {
                for (int k = 0; k < K; ++k) work<<<1, 64, 0, st[t]>>>(ticket, per_thread, t);
                CK(hipStreamSynchronize(st[t]));
            });
        for (auto& x : th) x.join();
    }
    CK(hipDeviceSynchronize());
    bad += check("streams", ticket, per_thread, T, K);
    printf("kfd queues: %s\n", kfd_queue_types().c_str());
    return bad ? 1 : 0;
}
