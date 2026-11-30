// Partial sums served from the vector L1 after a split-K style accumulation (the access pattern
// of rocBLAS's split-K GEMMs and of rocSOLVER's eigensolver merge; stands in for
// tools/tc-staleness/probe_rocblas.py until a gfx803 rocBLAS exists).
//
// accum: 288 workgroups; tile t of C (64 floats) is read by 8 of them and added into by 8 others.
// A workgroup reads tile t through a buffer descriptor with bit 27 clear (as Tensile reads C),
// which puts the tile's lines into its CU's vector L1, and then adds 1 to every element of tile
// t + 1 with an atomic at L2. The atomics of other CUs leave the copy in the reader's L1 as it
// was. (Adding into the tile it just read would not do: on gfx8 the issuing CU's own atomic takes
// the line out of its L1 again.)
// read: 288 workgroups read every tile through the same kind of descriptor and count elements
// that differ from 8 times the iteration count (C is never cleared, so a line left over from an
// earlier iteration also reads wrong). The host enqueues all iterations without waiting, so each read is
// dispatched while the accum ahead of it is still running.
//
// With CLR's slot on (CS_PARTIAL_FLUSH, then vector L1 invalidate), the read starts on clean
// caches after accum has finished. With CLR_GFX8_TC_INVALIDATE=0 nothing invalidates the L1.
//
// Build: hipcc --offload-arch=gfx803 -O2 splitk.hip -o splitk
// Run:   ./splitk [iterations]   (default 300)
// Exits 1 when any element was read wrong.
#include "common.h"

constexpr int kTiles = 36, kPartners = 8, kTile = 64;

__global__ void accum(float* c) {
    int tile = blockIdx.x % kTiles;
    int32x4_t rsrc = make_rsrc(c, kTiles * kTile * 4);
    float v = raw_buffer_load_f32(rsrc, (tile * kTile + threadIdx.x) * 4, 0, 0);
    // Keep the load: its only purpose is to fill the L1.
    asm volatile("" :: "v"(v));
    atomicAdd(c + ((tile + 1) % kTiles) * kTile + threadIdx.x, 1.f);
}

__global__ void read(const float* c, int iter, unsigned* bad) {
    int tile = blockIdx.x % kTiles;
    int32x4_t rsrc = make_rsrc(c, kTiles * kTile * 4);
    float v = raw_buffer_load_f32(rsrc, (tile * kTile + threadIdx.x) * 4, 0, 0);
    if (v != (float)(kPartners * (iter + 1))) atomicAdd(bad, 1u);
}

int main(int argc, char** argv) {
    int iters = argc > 1 ? atoi(argv[1]) : 300;
    printf("splitk: %d iterations, CLR_GFX8_TC_INVALIDATE=%s\n", iters, env_or("CLR_GFX8_TC_INVALIDATE", "(unset)"));
    float* c;
    unsigned* bad;
    CK(hipMalloc(&c, kTiles * kTile * 4));
    CK(hipMalloc(&bad, 4));
    CK(hipMemset(bad, 0, 4));
    CK(hipMemset(c, 0, kTiles * kTile * 4));
    for (int i = 0; i < iters; ++i) {
        accum<<<kTiles * kPartners, kTile>>>(c);
        read<<<kTiles * kPartners, kTile>>>(c, i, bad);
    }
    CK(hipDeviceSynchronize());
    unsigned nbad = 0;
    CK(hipMemcpy(&nbad, bad, 4, hipMemcpyDeviceToHost));
    printf("wrong elements read: %u of %d\n", nbad, iters * kTiles * kPartners * kTile);
    return nbad ? 1 : 0;
}
