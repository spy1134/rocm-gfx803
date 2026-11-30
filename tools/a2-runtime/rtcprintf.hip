// Which ockl a runtime compilation links: compiles a kernel that calls printf with hiprtc (through
// comgr) for gfx803 and writes the code object to a file. Runs without the card; disassemble the
// output and look at the signal update in the hostcall path:
//   flat_atomic_add_x2 v[..], v[..], v[..] glc   returning atomic: the patched ockl
//   flat_atomic_add_x2 v[..], v[..]              no-return atomic: a stock ockl, printf hangs
//
// Build: hipcc --offload-arch=gfx803 -O2 rtcprintf.hip -o rtcprintf -lhiprtc
// Run:   ./rtcprintf OUT.co && llvm-objdump -d --mcpu=gfx803 OUT.co | grep flat_atomic_add_x2
#include "common.h"
#include <hip/hiprtc.h>
#include <vector>

static const char* kSrc = R"(
extern "C" __global__ void k(int x) { printf("x %d\n", x); }
)";

int main(int argc, char** argv) {
    if (argc < 2) { printf("usage: rtcprintf OUT.co\n"); return 2; }
    hiprtcProgram p;
    if (hiprtcCreateProgram(&p, kSrc, "k.hip", 0, nullptr, nullptr) != HIPRTC_SUCCESS) return 2;
    const char* opts[] = {"--gpu-architecture=gfx803", "-O2"};
    hiprtcResult r = hiprtcCompileProgram(p, 2, opts);
    size_t logsz = 0;
    hiprtcGetProgramLogSize(p, &logsz);
    if (logsz > 1) {
        std::vector<char> log(logsz);
        hiprtcGetProgramLog(p, log.data());
        printf("%s\n", log.data());
    }
    if (r != HIPRTC_SUCCESS) { printf("compile failed: %s\n", hiprtcGetErrorString(r)); return 2; }
    size_t sz = 0;
    hiprtcGetCodeSize(p, &sz);
    std::vector<char> code(sz);
    hiprtcGetCode(p, code.data());
    FILE* f = fopen(argv[1], "wb");
    fwrite(code.data(), 1, sz, f);
    fclose(f);
    printf("wrote %zu bytes to %s\n", sz, argv[1]);
    return 0;
}
