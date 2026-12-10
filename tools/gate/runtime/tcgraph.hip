// Does a replayed HIP graph read stale vector L1 lines on gfx803? (roadmap decision D5)
//
// One step is four kernels on one stream: bump (one thread advances a generation counter), fill
// (one block, so one CU, writes the generation into a 4 KiB buffer), sum (144 blocks over every
// CU read the buffer through a buffer descriptor with bit 27 clear, the load path the vector L1
// serves) and check (counts the blocks whose sum is not generation * n). Every CU keeps the
// buffer's lines from the previous step's sum, so a sum that is not preceded by a vector L1
// invalidate reads the previous generation on every CU but fill's.
//
// The same steps run twice: launched directly (CLR puts its cache-maintenance slot ahead of each
// dispatch), and captured once into a graph that is then replayed (CLR copies the captured
// packets into the ring in bulk). Set DEBUG_HIP_GRAPH_CLASSIC_PATH=1 to replay through CLR's
// per-command path instead.
//
// Build: hipcc --offload-arch=gfx803 -O2 tcgraph.hip -o tcgraph
// Run:   ./tcgraph [steps]       (default 1000)
// Prints the stale count per mode; exits 1 when any mode read stale data.
#include "common.h"

// Everything except sum's loads goes through load_glc, so a stale count can only come from sum.
__global__ void bump(unsigned* gen) { atomicAdd(gen, 1u); }

__global__ void fill(float* buf, int n, const unsigned* gen) {
    float v = (float)(load_glc(gen) % 97 + 1);
    for (int i = threadIdx.x; i < n; i += blockDim.x) buf[i] = v;
}

__global__ void sum(const float* buf, float* out, int n) {
    int32x4_t rsrc = make_rsrc(buf, n * 4);
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += raw_buffer_load_f32(rsrc, i * 4, 0, 0);
    for (int o = 32; o > 0; o >>= 1) s += __shfl_down(s, o);
    if (threadIdx.x == 0) out[blockIdx.x] = s;
}

__global__ void check(const float* out, int blocks, int n, const unsigned* gen, unsigned* bad) {
    if (threadIdx.x != 0) return;
    float want = (float)(load_glc(gen) % 97 + 1) * n;
    for (int b = 0; b < blocks; ++b)
        if (load_glc(out + b) != want) { atomicAdd(bad, 1u); break; }
}

constexpr int kBlocks = 144, kN = 1024;

static void enqueue_step(hipStream_t s, float* buf, float* out, unsigned* gen, unsigned* bad) {
    bump<<<1, 1, 0, s>>>(gen);
    fill<<<1, 64, 0, s>>>(buf, kN, gen);
    sum<<<kBlocks, 64, 0, s>>>(buf, out, kN);
    check<<<1, 64, 0, s>>>(out, kBlocks, kN, gen, bad);
}

int main(int argc, char** argv) {
    int steps = argc > 1 ? atoi(argv[1]) : 1000;
    printf("tcgraph: %d steps per mode, CLR_GFX8_TC_INVALIDATE=%s DEBUG_HIP_GRAPH_CLASSIC_PATH=%s\n", steps,
           env_or("CLR_GFX8_TC_INVALIDATE", "(unset)"), env_or("DEBUG_HIP_GRAPH_CLASSIC_PATH", "(unset)"));
    hipStream_t s;
    CK(hipStreamCreate(&s));
    float *buf, *out;
    unsigned *gen, *bad;
    CK(hipMalloc(&buf, kN * 4));
    CK(hipMalloc(&out, kBlocks * 4));
    CK(hipMalloc(&gen, 4));
    CK(hipMalloc(&bad, 4));
    CK(hipMemset(gen, 0, 4));

    unsigned direct = 0, graph = 0;
    CK(hipMemset(bad, 0, 4));
    for (int i = 0; i < steps; ++i) enqueue_step(s, buf, out, gen, bad);
    CK(hipStreamSynchronize(s));
    CK(hipMemcpy(&direct, bad, 4, hipMemcpyDeviceToHost));
    printf("direct launches : stale steps %u of %d\n", direct, steps);

    hipGraph_t g;
    hipGraphExec_t ge;
    CK(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
    enqueue_step(s, buf, out, gen, bad);
    CK(hipStreamEndCapture(s, &g));
    CK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    CK(hipMemset(bad, 0, 4));
    for (int i = 0; i < steps; ++i) CK(hipGraphLaunch(ge, s));
    CK(hipStreamSynchronize(s));
    CK(hipMemcpy(&graph, bad, 4, hipMemcpyDeviceToHost));
    printf("graph replays   : stale steps %u of %d\n", graph, steps);

    CK(hipGraphExecDestroy(ge));
    CK(hipGraphDestroy(g));
    return (direct || graph) ? 1 : 0;
}
