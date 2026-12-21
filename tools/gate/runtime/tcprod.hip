// Cells for CLR_GFX8_TC_PRODUCERS_ONLY, where a kernel dispatch gets the cache-maintenance slot only
// while a kernel that may keep lines (buffer, image or scalar-buffer instructions) has no retired
// slot behind it. Each cell creates lines, rewrites the page by a path that carries no slot, and
// reads it again. Nothing is allocated inside a cell, so the allocation epoch never forces a slot,
// and no CLR synchronisation is used between the kernels of a trial (it fences): the host polls
// completion flags that the kernels write into host memory, and cross-stream order comes from
// events recorded with hipEventDisableSystemFence, which carry no slot. A host write is the one
// exception: HIP only promises it to a later kernel after a stream synchronisation.
//
// Cells (keeper = reader with buffer loads through a descriptor whose MTYPE, word3 bits 29:27, is
// MTYPE_NC_NV (0), ncload = the same loads through a constant descriptor with MTYPE_NC (1), the
// form patch 168 gives llama.cpp's mat-vec kernels and the runtime's code scan accepts, flat =
// reader with flat loads, nk = a tiny kernel that touches nothing):
//   kind-<mem>   : keeper, host or GPU rewrite, keeper            (mem = dev, host, hostnc, reg, managed)
//   kf-<mem>     : keeper, host or GPU rewrite, flat reader       (mem as above)
//   nc-<mem>     : ncload, host or GPU rewrite, flat reader       (mem as above)
// A keeper as the last reader would itself leave lines that the next trial's first kernel reads, so
// the nc cells read with flat loads, which hit the lines a buffer instruction left (kf, k-nk-flat).
//   k-nk-flat    : keeper, nk, rewrite, flat reader
//   flat-nk-k    : flat reader, nk, rewrite, keeper               (no keeper ahead: no slot at all)
//   st-nk-k      : flat stores of the old value, nk, rewrite, keeper
//   at-nk-k      : flat atomics on the page, nk, rewrite, keeper
//   bst-nk-k     : buffer stores of the old value, nk, rewrite, keeper
//   xq           : stream A keeper, record E (DisableSystemFence), A nk; stream B waits E, rewrites
//                  with a flat writer and reads with a keeper, all enqueued at once. With STREAMS > 2,
//                  A and B rotate over all of them.
//   xql          : the same, but B's work is enqueued only after the host saw A's keeper finish, so
//                  A's slot (ahead of nk) may or may not have retired when B's dispatches decide.
//   xqkf, xqlkf  : xq and xql with a flat reader in place of B's keeper.
//   xqnc, xqlnc  : xqkf and xqlkf with ncload in place of A's keeper.
// GPU rewrites (device pages) are a flat writer on a second stream after an event recorded with
// hipEventDisableSystemFence; host pages are rewritten by the CPU.
//
// Build: hipcc --offload-arch=gfx803 -O2 tcprod.hip -o tcprod
// Run:   ./tcprod CELL TRIALS [STREAMS]     prints "CELL stale N of TRIALS"; exits 1 when N > 0.
//        TCPROD_EVICT=1 adds the evictor of evict.hip (madvise on 64 MiB of registered memory every
//        5 ms), so KFD keeps evicting and restoring this process's queues during the cell; inside
//        a container the evicted_ms line needs --pid=host.
#include "common.h"
#include <atomic>
#include <chrono>
#include <sys/mman.h>
#include <thread>
#include <cstring>
#include <vector>

constexpr int kBlocks = 144, kThreads = 64, kN = 1024;  // 4 KiB page, every CU reads all of it

__device__ void raw_buffer_store_f32(float v, int32x4_t rsrc, int voffset, int soffset, int aux) __asm("llvm.amdgcn.raw.buffer.store.f32");

// Completion goes through per-block slots in host memory, written with plain stores: this host
// does not complete PCIe atomics from the GPU (a system-scope atomic add from 144 blocks counts 1),
// and CLR synchronisation would put a slot in the way. Each launch gets a fresh ticket; the host
// spins until every block has stored it.
struct Rep { unsigned done[kBlocks]; unsigned bad[kBlocks]; };
__device__ inline void report(unsigned wrong, Rep* r, unsigned ticket) {
    __shared__ unsigned blk;
    if (threadIdx.x == 0) blk = 0;
    __syncthreads();
    if (wrong) atomicAdd(&blk, 1u);
    __syncthreads();
    if (threadIdx.x == 0) {
        // Release only: an acquire or a system fence would add buffer_wbinvl1 to every kernel.
        __hip_atomic_store(&r->bad[blockIdx.x], blk, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&r->done[blockIdx.x], ticket, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ void keeper(const float* p, float v, Rep* r, unsigned tk) {
    int32x4_t rsrc = make_rsrc(p, kN * 4);
    unsigned wrong = 0;
    for (int i = threadIdx.x; i < kN; i += blockDim.x) wrong += raw_buffer_load_f32(rsrc, i * 4, 0, 0) != v;
    report(wrong, r, tk);
}
// The descriptor of patch 168's gcn4_rsrc: a uniform base, and word3 a literal the code scan can
// follow to the load. DATA_FORMAT_32 with MTYPE_NC.
__global__ void ncload(const float* p, float v, Rep* r, unsigned tk) {
    const unsigned long long a = (unsigned long long)p;
    const unsigned long long u = ((unsigned long long)(unsigned)__builtin_amdgcn_readfirstlane((int)(a >> 32)) << 32) |
                                 (unsigned)__builtin_amdgcn_readfirstlane((int)a);
    const __amdgpu_buffer_rsrc_t rsrc = __builtin_amdgcn_make_buffer_rsrc((void*)u, (short)0, kN * 4, 0x08020000);
    unsigned wrong = 0;
    for (int i = threadIdx.x; i < kN; i += blockDim.x)
        wrong += __builtin_bit_cast(float, __builtin_amdgcn_raw_buffer_load_b32(rsrc, i * 4, 0, 0)) != v;
    report(wrong, r, tk);
}
__global__ void flat_reader(const float* p, float v, Rep* r, unsigned tk) {
    unsigned wrong = 0;
    for (int i = threadIdx.x; i < kN; i += blockDim.x) wrong += p[i] != v;
    report(wrong, r, tk);
}
__global__ void flat_store(float* p, float v, Rep* r, unsigned tk) {
    for (int i = threadIdx.x; i < kN; i += blockDim.x) p[i] = v;
    report(0, r, tk);
}
__global__ void flat_atomic(float* p, Rep* r, unsigned tk) {
    for (int i = threadIdx.x; i < kN; i += blockDim.x)
        __hip_atomic_fetch_add(reinterpret_cast<unsigned*>(p) + i, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    report(0, r, tk);
}
__global__ void buffer_store(float* p, float v, Rep* r, unsigned tk) {
    int32x4_t rsrc = make_rsrc(p, kN * 4);
    for (int i = threadIdx.x; i < kN; i += blockDim.x) raw_buffer_store_f32(v, rsrc, i * 4, 0, 0);
    report(0, r, tk);
}
// The GPU rewrite: one block per CU writes a slice, so the new bytes reach the page through L2.
__global__ void writer(float* p, float v, Rep* r, unsigned tk) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < kN; i += gridDim.x * blockDim.x) p[i] = v;
    report(0, r, tk);
}
__global__ void nk(Rep* r, unsigned tk) { report(0, r, tk); }

enum Role { R_SETUP, R_NK, R_WRITE, R_CELL, NROLE };
static Rep* rep;  // host memory, fine grained, one per role
static unsigned ticket_[NROLE];
static unsigned next_ticket = 1;
static unsigned tk(Role role) { return ticket_[role] = next_ticket++; }

// Waits for the last launch of a role; returns how many of its blocks saw wrong data.
static unsigned wait_role(Role role, int blocks) {
    auto t0 = std::chrono::steady_clock::now();
    for (int b = 0; b < blocks; ++b) {
        while (__atomic_load_n(&rep[role].done[b], __ATOMIC_ACQUIRE) != ticket_[role]) {
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10)) {
                printf("TIMEOUT role %d block %d ticket %u have %u\n", role, b, ticket_[role],
                       __atomic_load_n(&rep[role].done[b], __ATOMIC_ACQUIRE));
                fflush(stdout);
                exit(4);
            }
        }
    }
    unsigned bad = 0;
    for (int b = 0; b < blocks; ++b) bad += __atomic_load_n(&rep[role].bad[b], __ATOMIC_RELAXED) != 0;
    return bad;
}

int main(int argc, char** argv) {
    if (argc < 3) { printf("usage: tcprod CELL TRIALS [STREAMS]\n"); return 2; }
    std::string cell = argv[1];
    int trials = atoi(argv[2]);
    int ns = argc > 3 ? atoi(argv[3]) : 2;
    CK(hipHostMalloc(&rep, sizeof(Rep) * NROLE, hipHostMallocCoherent));
    memset(rep, 0, sizeof(Rep) * NROLE);
    std::vector<hipStream_t> s(ns < 2 ? 2 : ns);
    for (auto& x : s) CK(hipStreamCreateWithFlags(&x, hipStreamNonBlocking));
    hipEvent_t ev;
    CK(hipEventCreateWithFlags(&ev, hipEventDisableTiming | hipEventDisableSystemFence));

    std::string mem = "dev";
    if (cell.rfind("kind-", 0) == 0) mem = cell.substr(5);
    if (cell.rfind("nc-", 0) == 0 || cell.rfind("kf-", 0) == 0) mem = cell.substr(3);
    float* p = nullptr;
    float* hostp = nullptr;  // CPU view for host pages
    bool host_page = true;
    if (mem == "dev") { CK(hipMalloc(&p, kN * 4)); host_page = false; }
    else if (mem == "host") { CK(hipHostMalloc(&p, kN * 4, hipHostMallocCoherent)); hostp = p; }
    else if (mem == "hostnc") { CK(hipHostMalloc(&p, kN * 4, hipHostMallocNonCoherent)); hostp = p; }
    else if (mem == "reg") {
        hostp = static_cast<float*>(aligned_alloc(4096, kN * 4));
        CK(hipHostRegister(hostp, kN * 4, hipHostRegisterDefault));
        CK(hipHostGetDevicePointer(reinterpret_cast<void**>(&p), hostp, 0));
    } else if (mem == "managed") { CK(hipMallocManaged(&p, kN * 4)); hostp = p; }
    else { printf("unknown memory kind %s\n", mem.c_str()); return 2; }
    // Every cell starts from a known page and caches emptied by a slot-bearing synchronisation.
    {
        std::vector<float> z(kN, 0.f);
        if (host_page) memcpy(hostp, z.data(), kN * 4);
        else CK(hipMemcpy(p, z.data(), kN * 4, hipMemcpyHostToDevice));
        CK(hipDeviceSynchronize());
    }

    std::atomic<bool> stop{false};
    std::thread evictor;
    char* reg = nullptr;
    const size_t reg_bytes = 64 << 20;
    long ev0 = kfd_evicted_ms();
    if (getenv("TCPROD_EVICT") && atoi(getenv("TCPROD_EVICT"))) {
        reg = static_cast<char*>(aligned_alloc(4096, reg_bytes));
        memset(reg, 1, reg_bytes);
        CK(hipHostRegister(reg, reg_bytes, hipHostRegisterDefault));
        CK(hipDeviceSynchronize());
        evictor = std::thread([&] {
            while (!stop.load()) {
                if (madvise(reg, reg_bytes, MADV_DONTNEED) != 0) { perror("madvise"); exit(3); }
                for (size_t o = 0; o < reg_bytes; o += 4096) reg[o] = 1;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        });
    }

    // Rewrite with value v. A device page is rewritten by a flat writer on stream `by`, ordered
    // after `from` and back by events recorded without a slot.
    auto rewrite = [&](hipStream_t from, hipStream_t by, float v) {
        if (host_page) {
            // A host write is only promised to reach a later kernel after the host synchronised
            // through HIP: CLR then gives the next dispatch a system-scope acquire. A kernel-written
            // flag alone leaves CLR on agent scope, and L2 keeps the old line on every library.
            CK(hipStreamSynchronize(from));
            for (int i = 0; i < kN; ++i) __atomic_store_n(reinterpret_cast<unsigned*>(hostp) + i,
                                                        *reinterpret_cast<unsigned*>(&v), __ATOMIC_RELAXED);
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            return;
        }
        CK(hipEventRecord(ev, from));
        CK(hipStreamWaitEvent(by, ev, 0));
        writer<<<kBlocks, kThreads, 0, by>>>(p, v, &rep[R_WRITE], tk(R_WRITE));
        CK(hipEventRecord(ev, by));
        CK(hipStreamWaitEvent(from, ev, 0));
        wait_role(R_WRITE, kBlocks);
    };

    int stale = 0, setup = 0;  // setup = misses of the reads that only establish old lines
    for (int t = 0; t < trials; ++t) {
        float old_v = (float)(2 * (t % 97) + 1), new_v = old_v + 1.f;
        hipStream_t A = s[t % ns], B = s[(t + 1) % ns];
        rewrite(A, B, old_v);
        const bool xflat = cell == "xqkf" || cell == "xqlkf" || cell == "xqnc" || cell == "xqlnc";
        const bool xlate = cell == "xql" || cell == "xqlkf" || cell == "xqlnc";
        if (cell == "xq" || cell == "xql" || xflat) {
            if (cell == "xqnc" || cell == "xqlnc") ncload<<<kBlocks, kThreads, 0, A>>>(p, old_v, &rep[R_SETUP], tk(R_SETUP));
            else keeper<<<kBlocks, kThreads, 0, A>>>(p, old_v, &rep[R_SETUP], tk(R_SETUP));
            CK(hipEventRecord(ev, A));
            nk<<<1, 64, 0, A>>>(&rep[R_NK], tk(R_NK));
            if (xlate) setup += wait_role(R_SETUP, kBlocks) != 0;
            CK(hipStreamWaitEvent(B, ev, 0));
            writer<<<kBlocks, kThreads, 0, B>>>(p, new_v, &rep[R_WRITE], tk(R_WRITE));
            if (xflat) flat_reader<<<kBlocks, kThreads, 0, B>>>(p, new_v, &rep[R_CELL], tk(R_CELL));
            else keeper<<<kBlocks, kThreads, 0, B>>>(p, new_v, &rep[R_CELL], tk(R_CELL));
            stale += wait_role(R_CELL, kBlocks) != 0;
            if (!xlate) setup += wait_role(R_SETUP, kBlocks) != 0;
            wait_role(R_NK, 1);
            wait_role(R_WRITE, kBlocks);
            continue;
        }
        // Step 1: leave lines of old_v.
        Rep* r0 = &rep[R_SETUP];
        const bool nc_cell = cell.rfind("nc-", 0) == 0;
        if (nc_cell) ncload<<<kBlocks, kThreads, 0, A>>>(p, old_v, r0, tk(R_SETUP));
        else if (cell.rfind("kind-", 0) == 0 || cell.rfind("kf-", 0) == 0 || cell == "k-nk-flat") keeper<<<kBlocks, kThreads, 0, A>>>(p, old_v, r0, tk(R_SETUP));
        else if (cell == "flat-nk-k") flat_reader<<<kBlocks, kThreads, 0, A>>>(p, old_v, r0, tk(R_SETUP));
        else if (cell == "st-nk-k") flat_store<<<kBlocks, kThreads, 0, A>>>(p, old_v, r0, tk(R_SETUP));
        else if (cell == "at-nk-k") flat_atomic<<<kBlocks, kThreads, 0, A>>>(p, r0, tk(R_SETUP));
        else if (cell == "bst-nk-k") buffer_store<<<kBlocks, kThreads, 0, A>>>(p, old_v, r0, tk(R_SETUP));
        else { printf("unknown cell %s\n", cell.c_str()); return 2; }
        setup += wait_role(R_SETUP, kBlocks) != 0;
        const bool mem_cell = cell.rfind("kind-", 0) == 0 || cell.rfind("kf-", 0) == 0 || nc_cell;
        if (!mem_cell) { nk<<<1, 64, 0, A>>>(&rep[R_NK], tk(R_NK)); wait_role(R_NK, 1); }
        // Step 2: rewrite without a slot, step 3: read again.
        rewrite(A, B, new_v);
        if (cell == "k-nk-flat" || cell.rfind("kf-", 0) == 0 || nc_cell) flat_reader<<<kBlocks, kThreads, 0, A>>>(p, new_v, &rep[R_CELL], tk(R_CELL));
        else keeper<<<kBlocks, kThreads, 0, A>>>(p, new_v, &rep[R_CELL], tk(R_CELL));
        stale += wait_role(R_CELL, kBlocks) != 0;
    }
    if (reg) { stop = true; evictor.join(); }
    CK(hipDeviceSynchronize());
    printf("evicted_ms %ld -> %ld\n", ev0, kfd_evicted_ms());
    printf("%s stale %d of %d (setup misses %d, streams %d) CLR_GFX8_TC_INVALIDATE=%s CLR_GFX8_TC_PRODUCERS_ONLY=%s\n", cell.c_str(),
           stale, trials, setup, ns, env_or("CLR_GFX8_TC_INVALIDATE", "(unset)"), env_or("CLR_GFX8_TC_PRODUCERS_ONLY", "(unset)"));
    return stale ? 1 : 0;
}
