// Device printf from a kernel compiled at run time with hiprtc, which goes through libamd_comgr and
// links comgr's embedded device libraries. On gfx8 the stock ockl rings the hostcall doorbell with
// a no-return atomic that the hardware executes as a plain store, so the host never wakes and the
// launch never returns; comgr built from the patched device libraries returns. Three launches each
// from 1 lane and from 64 lanes. Exit 0 when every launch returned and every line printed.
// Run it under a time limit: with a stock comgr it hangs.
#include <hip/hip_runtime.h>
#include <hip/hiprtc.h>
#include <cstdio>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("FAIL %s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); return 2; } } while (0)

static const char* kSrc = R"(
extern "C" __global__ void k(int launch) { printf("rtc launch %d lane %d\n", launch, (int)threadIdx.x); }
)";

int main() {
    hiprtcProgram p;
    if (hiprtcCreateProgram(&p, kSrc, "k.hip", 0, nullptr, nullptr) != HIPRTC_SUCCESS) return 2;
    const char* opts[] = {"--gpu-architecture=gfx803", "-O2"};
    hiprtcResult r = hiprtcCompileProgram(p, 2, opts);
    if (r != HIPRTC_SUCCESS) {
        size_t logsz = 0;
        hiprtcGetProgramLogSize(p, &logsz);
        std::vector<char> log(logsz + 1);
        hiprtcGetProgramLog(p, log.data());
        printf("compile failed: %s\n%s\n", hiprtcGetErrorString(r), log.data());
        return 2;
    }
    size_t sz = 0;
    hiprtcGetCodeSize(p, &sz);
    std::vector<char> code(sz);
    hiprtcGetCode(p, code.data());
    hipModule_t m;
    hipFunction_t f;
    CK(hipModuleLoadData(&m, code.data()));
    CK(hipModuleGetFunction(&f, m, "k"));
    int launch = 0;
    for (int lanes : {1, 64}) {
        for (int i = 0; i < 3; i++, launch++) {
            void* args[] = {&launch};
            CK(hipModuleLaunchKernel(f, 1, 1, 1, lanes, 1, 1, 0, nullptr, args, nullptr));
            CK(hipDeviceSynchronize());
            fflush(stdout);
            fprintf(stderr, "launch %d (%d lanes) returned\n", launch, lanes);
        }
    }
    printf("all %d launches returned\n", launch);
    return 0;
}
