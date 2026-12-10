// Shared helpers for the A2 runtime probes.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <string>
#include <unistd.h>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("FAIL %s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); fflush(stdout); exit(2); } } while (0)

typedef int int32x4_t __attribute__((ext_vector_type(4)));
__device__ float raw_buffer_load_f32(int32x4_t rsrc, int voffset, int soffset, int aux) __asm("llvm.amdgcn.raw.buffer.load.f32");

// Descriptor word3: float, data format 32, bit 27 clear, as Tensile and MIOpen build them. Loads
// through such a descriptor are served by the vector L1 (tools/tc-staleness/loadpaths.hip).
constexpr int kWord3 = 0x00027000;

__device__ inline int32x4_t make_rsrc(const void* p, int bytes) {
    unsigned long long a = (unsigned long long)p;
    return int32x4_t{__builtin_amdgcn_readfirstlane((int)(unsigned)a),
                     __builtin_amdgcn_readfirstlane((int)(unsigned)(a >> 32)),
                     __builtin_amdgcn_readfirstlane(bytes), __builtin_amdgcn_readfirstlane(kWord3)};
}

// An agent-scope atomic load is a glc load on gfx8, which the vector L1 does not serve. Checking
// kernels read through it so that only the probed load path can see stale data.
__device__ inline unsigned load_glc(const unsigned* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ inline float load_glc(const float* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

static inline const char* env_or(const char* name, const char* dflt) {
    const char* v = getenv(name);
    return v ? v : dflt;
}

// The KFD queues of this process, by type, from /sys/class/kfd/kfd/proc/<pid>/queues. The pid is
// the global one, so a container needs --pid=host for this to find anything.
static inline std::string kfd_queue_types() {
    std::string dir = "/sys/class/kfd/kfd/proc/" + std::to_string(getpid()) + "/queues";
    std::string out;
    DIR* d = opendir(dir.c_str());
    if (!d) return "(no " + dir + ")";
    while (dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        std::string f = dir + "/" + e->d_name + "/type";
        FILE* fp = fopen(f.c_str(), "r");
        if (!fp) continue;
        char buf[64] = {0};
        if (fgets(buf, sizeof buf, fp)) {
            buf[strcspn(buf, "\n")] = 0;
            out += std::string(e->d_name) + ":" + buf + " ";
        }
        fclose(fp);
    }
    closedir(d);
    return out.empty() ? "(none)" : out;
}

// Sum of evicted_ms over the GPUs of this process (KFD's per-process eviction time).
static inline long kfd_evicted_ms() {
    std::string dir = "/sys/class/kfd/kfd/proc/" + std::to_string(getpid());
    DIR* d = opendir(dir.c_str());
    if (!d) return -1;
    long total = 0;
    bool found = false;
    while (dirent* e = readdir(d)) {
        if (strncmp(e->d_name, "stats_", 6) != 0) continue;
        std::string f = dir + "/" + e->d_name + "/evicted_ms";
        FILE* fp = fopen(f.c_str(), "r");
        if (!fp) continue;
        long v = 0;
        if (fscanf(fp, "%ld", &v) == 1) { total += v; found = true; }
        fclose(fp);
    }
    closedir(d);
    return found ? total : -1;
}
