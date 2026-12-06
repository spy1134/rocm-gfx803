// bwprobe: host-to-device copy bandwidth and copy/compute overlap on two non-blocking streams, the way llama.cpp's
// patch 154 uses them (pinned host buffer from hipHostMalloc, expert-sized chunks, events without timing).
// Usage: bwprobe [spin_ms]   Prints one line per test.
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); exit(1); } } while (0)

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

__global__ void spin(float * out, int iters) {
    float a = threadIdx.x, b = 1.0001f;
    for (int i = 0; i < iters; i++) a = a * b + 0.5f;
    if (a == 12345.0f) out[0] = a;
}

static const size_t MiB = 1 << 20;

static double copy_h2d(hipStream_t s, char * dst, const char * src, size_t total, size_t chunk) {
    double t0 = now();
    for (size_t off = 0; off < total; off += chunk)
        CK(hipMemcpyAsync(dst + off, src + off, std::min(chunk, total - off), hipMemcpyHostToDevice, s));
    CK(hipStreamSynchronize(s));
    return now() - t0;
}

static double copy_d2d(hipStream_t s, char * dst, const char * src, size_t total, size_t chunk) {
    double t0 = now();
    for (size_t off = 0; off < total; off += chunk)
        CK(hipMemcpyAsync(dst + off, src + off, std::min(chunk, total - off), hipMemcpyDeviceToDevice, s));
    CK(hipStreamSynchronize(s));
    return now() - t0;
}

int main(int argc, char ** argv) {
    double spin_ms = argc > 1 ? atof(argv[1]) : 400.0;
    hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, 0));
    printf("device %s %s, HSA_ENABLE_SDMA=%s ROC_CPU_WAIT_FOR_SIGNAL=%s\n", p.name, p.gcnArchName,
           getenv("HSA_ENABLE_SDMA") ? getenv("HSA_ENABLE_SDMA") : "unset",
           getenv("ROC_CPU_WAIT_FOR_SIGNAL") ? getenv("ROC_CPU_WAIT_FOR_SIGNAL") : "unset");

    const size_t total = 1024 * MiB;
    char *hp, *dp, *dp2; float * dout;
    CK(hipHostMalloc((void **) &hp, total, hipHostMallocDefault));
    memset(hp, 1, total);
    char * pg = (char *) malloc(256 * MiB); memset(pg, 2, 256 * MiB);
    CK(hipMalloc((void **) &dp, total));
    CK(hipMalloc((void **) &dp2, total));
    CK(hipMalloc((void **) &dout, 4));
    hipStream_t sa, sb;
    CK(hipStreamCreateWithFlags(&sa, hipStreamNonBlocking));
    CK(hipStreamCreateWithFlags(&sb, hipStreamNonBlocking));

    // warm-up
    copy_h2d(sb, dp, hp, 64 * MiB, 64 * MiB);
    copy_d2d(sb, dp2, dp, 64 * MiB, 64 * MiB);

    for (size_t chunk : {64 * MiB, (size_t) (3.5 * MiB), 1 * MiB, 256 * 1024ul}) {
        double t = copy_h2d(sb, dp, hp, total, chunk);
        printf("H2D pinned   chunk %8zu KiB: %6.3f s for 1 GiB = %5.2f GiB/s, %6.1f us/call\n", chunk / 1024, t,
               1.0 / t, t * 1e6 / (total / chunk));
    }
    {
        double t = copy_h2d(sb, dp, pg, 256 * MiB, 64 * MiB);
        printf("H2D pageable chunk    65536 KiB: %6.3f s for 0.25 GiB = %5.2f GiB/s\n", t, 0.25 / t);
    }
    for (size_t chunk : {64 * MiB, (size_t) (3.5 * MiB), 1 * MiB}) {
        double t = copy_d2d(sb, dp2, dp, total, chunk);
        printf("D2D          chunk %8zu KiB: %6.3f s for 1 GiB = %5.2f GiB/s, %6.1f us/call\n", chunk / 1024, t,
               1.0 / t, t * 1e6 / (total / chunk));
    }
    {
        double t0 = now();
        CK(hipMemcpyAsync(hp, dp, 256 * MiB, hipMemcpyDeviceToHost, sb)); CK(hipStreamSynchronize(sb));
        double t = now() - t0;
        printf("D2H pinned   chunk   262144 KiB: %6.3f s = %5.2f GiB/s\n", t, 0.25 / t);
    }

    // calibrate the spin kernel to spin_ms on the whole card
    const int grid = 36 * 4 * 8, block = 256;
    int iters = 100000;
    for (int k = 0; k < 4; k++) {
        double t0 = now();
        spin<<<grid, block, 0, sa>>>(dout, iters); CK(hipStreamSynchronize(sa));
        double t = (now() - t0) * 1e3;
        iters = (int) (iters * spin_ms / t);
    }
    double t0 = now();
    spin<<<grid, block, 0, sa>>>(dout, iters); CK(hipStreamSynchronize(sa));
    double tk = now() - t0;
    double tc = copy_h2d(sb, dp, hp, total, (size_t) (3.5 * MiB));
    printf("alone: kernel %.3f s, copy 1 GiB in 3.5 MiB chunks %.3f s\n", tk, tc);

    // both at once: kernel on stream A, copies on stream B, completion of each seen by polling events
    for (int rep = 0; rep < 2; rep++) {
        hipEvent_t ea, eb;
        CK(hipEventCreateWithFlags(&ea, hipEventDisableTiming));
        CK(hipEventCreateWithFlags(&eb, hipEventDisableTiming));
        double s0 = now();
        spin<<<grid, block, 0, sa>>>(dout, iters);
        CK(hipEventRecord(ea, sa));
        const size_t chunk = (size_t) (3.5 * MiB);
        for (size_t off = 0; off < total; off += chunk)
            CK(hipMemcpyAsync(dp + off, hp + off, std::min(chunk, total - off), hipMemcpyHostToDevice, sb));
        CK(hipEventRecord(eb, sb));
        double issued = now() - s0, da = -1, db = -1;
        while (da < 0 || db < 0) {
            if (da < 0 && hipEventQuery(ea) == hipSuccess) da = now() - s0;
            if (db < 0 && hipEventQuery(eb) == hipSuccess) db = now() - s0;
        }
        double wall = std::max(da, db);
        double ov = (tk + tc - wall) / std::min(tk, tc);
        printf("together: issue %.3f s, kernel done %.3f s, copy done %.3f s, wall %.3f s (serial %.3f, overlap %.0f%% of "
               "the shorter)\n", issued, da, db, wall, tk + tc, 100 * ov);
        CK(hipEventDestroy(ea)); CK(hipEventDestroy(eb));
    }

    // 154's pattern: 3 slots, copy stream waits for the slot's previous compute, compute waits for the copy;
    // the next copy is issued after the compute that uses the current slot is submitted.
    {
        const int nslot = 3, n = 24;
        const size_t slot = 272 * MiB, chunk = (size_t) (3.5 * MiB);
        int kit = (int) (iters * 0.03 * 1000 / spin_ms);  // ~30 ms of compute per split
        double tk1, tc1;
        { double a = now(); spin<<<grid, block, 0, sa>>>(dout, kit); CK(hipStreamSynchronize(sa)); tk1 = now() - a; }
        tc1 = copy_h2d(sb, dp, hp, slot, chunk);
        hipEvent_t cd[nslot], kd[nslot];
        for (int i = 0; i < nslot; i++) {
            CK(hipEventCreateWithFlags(&cd[i], hipEventDisableTiming));
            CK(hipEventCreateWithFlags(&kd[i], hipEventDisableTiming));
            CK(hipEventRecord(kd[i], sa));
        }
        auto issue_copy = [&](int i) {
            int s = i % nslot;
            CK(hipStreamWaitEvent(sb, kd[s], 0));
            for (size_t off = 0; off < slot; off += chunk)
                CK(hipMemcpyAsync(dp + s * slot + off, hp + (i % 3) * slot + off, std::min(chunk, slot - off),
                                  hipMemcpyHostToDevice, sb));
            CK(hipEventRecord(cd[s], sb));
        };
        double s0 = now();
        issue_copy(0);
        for (int i = 0; i < n; i++) {
            int s = i % nslot;
            CK(hipStreamWaitEvent(sa, cd[s], 0));
            spin<<<grid, block, 0, sa>>>(dout, kit);
            CK(hipEventRecord(kd[s], sa));
            if (i + 1 < n) issue_copy(i + 1);
        }
        CK(hipStreamSynchronize(sa)); CK(hipStreamSynchronize(sb));
        double wall = now() - s0;
        printf("slots: %d splits, kernel %.1f ms, copy %.1f ms (272 MiB) each: wall %.3f s, serial %.3f, ideal %.3f "
               "(%.0f%% of the copy hidden)\n", n, tk1 * 1e3, tc1 * 1e3, wall, n * (tk1 + tc1),
               n * std::max(tk1, tc1) + std::min(tk1, tc1), 100 * (n * (tk1 + tc1) - wall) / (n * std::min(tk1, tc1)));
    }
    printf("DONE\n");
    return 0;
}
