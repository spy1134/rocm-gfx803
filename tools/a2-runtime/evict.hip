// Kernels launched while KFD evicts and restores this process's queues.
//
// KFD evicts every queue of a process (unmaps it from the hardware scheduler) when memory the
// process has mapped for the GPU moves, and restores the queues afterwards. On restore it reloads
// the queue's write pointer from user memory; with the legacy doorbell protocol that gfx803 uses
// (patches/rocr) the pointer is ROCR's software watermark, not the AQL write index. A wrong reload
// loses or replays packets.
//
// The evictor thread registers 64 MiB of malloc memory with hipHostRegister (a userptr buffer
// object) and repeatedly discards its pages with madvise(MADV_DONTNEED): the kernel's MMU notifier
// invalidates the buffer object, and amdgpu then evicts the process's queues and restores them
// once the pages are mapped again. Meanwhile the main thread launches small kernels that each add
// 1 to a device counter, synchronising every 1,000 launches to check the count. KFD's per-process
// eviction time (/sys/class/kfd/kfd/proc/<pid>/stats_*/evicted_ms) shows whether evictions
// happened; inside a container this needs --pid=host.
//
// Build: hipcc --offload-arch=gfx803 -O2 evict.hip -o evict
// Run:   timeout 600 ./evict [seconds] [madvise interval ms]   (default 60, 5)
// Exits 1 on a wrong count or when no eviction was recorded.
#include "common.h"
#include <atomic>
#include <chrono>
#include <sys/mman.h>
#include <thread>

__global__ void tick(unsigned long long* count) {
    // One count per launch, whatever the grid size.
    if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(count, 1ull);
    long long t0 = clock64();
    while (clock64() - t0 < 1000) {}
}

int main(int argc, char** argv) {
    int seconds = argc > 1 ? atoi(argv[1]) : 60;
    int interval_ms = argc > 2 ? atoi(argv[2]) : 5;
    printf("evict: %d s, madvise every %d ms\n", seconds, interval_ms);
    unsigned long long* count;
    CK(hipMalloc(&count, 8));
    CK(hipMemset(count, 0, 8));
    const size_t bytes = 64 << 20;
    char* reg = (char*)aligned_alloc(4096, bytes);
    memset(reg, 1, bytes);
    CK(hipHostRegister(reg, bytes, hipHostRegisterDefault));
    hipStream_t s;
    CK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    tick<<<1, 64, 0, s>>>(count);
    CK(hipStreamSynchronize(s));
    long ev0 = kfd_evicted_ms();

    std::atomic<bool> stop{false};
    std::atomic<long> discards{0};
    std::thread evictor([&] {
        while (!stop.load()) {
            if (madvise(reg, bytes, MADV_DONTNEED) != 0) { perror("madvise"); exit(3); }
            // Touch the pages again so the restore has something to map.
            for (size_t o = 0; o < bytes; o += 4096) reg[o] = 1;
            ++discards;
            std::this_thread::sleep_for(std::chrono::milliseconds(interval_ms));
        }
    });

    unsigned long long launched = 1, got = 0;
    int bad = 0;
    auto end = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    while (std::chrono::steady_clock::now() < end) {
        for (int i = 0; i < 1000; ++i) tick<<<4, 64, 0, s>>>(count);
        launched += 1000;
        CK(hipStreamSynchronize(s));
        CK(hipMemcpy(&got, count, 8, hipMemcpyDeviceToHost));
        if (got != launched) {
            printf("WRONG: %llu kernels counted, %llu launched\n", got, launched);
            ++bad;
            launched = got;
        }
    }
    stop = true;
    evictor.join();
    long ev1 = kfd_evicted_ms();
    printf("launched %llu kernels, counted %llu; %ld discards; evicted_ms %ld -> %ld\n", launched, got,
           discards.load(), ev0, ev1);
    printf("kfd queues: %s\n", kfd_queue_types().c_str());
    CK(hipHostUnregister(reg));
    free(reg);
    if (ev0 < 0 || ev1 <= ev0) {
        printf("NO EVICTION RECORDED: the test did not exercise a queue restore\n");
        return 1;
    }
    return bad ? 1 : 0;
}
