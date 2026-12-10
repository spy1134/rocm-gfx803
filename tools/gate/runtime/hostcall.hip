// Device printf from one lane and from 64 lanes, several launches in a row.
//
// printf goes through hostcall: the wave writes a packet and rings an HSA signal with
// __ockl_hsa_signal_add, and CLR's listener thread waits for the signal's value to change. On
// gfx8 the stock ockl's no-return atomic writes the operand instead of adding it, the value stops
// changing after the first call, and the program hangs in hipDeviceSynchronize
// (patches/device-libs). Each launch below must print its lines and return.
//
// Build: hipcc --offload-arch=gfx803 -O2 hostcall.hip -o hostcall
// Run:   timeout 60 ./hostcall
// Prints "hostcall: all launches returned" and exits 0 on success.
#include "common.h"

__global__ void one_lane(int launch) {
    if (threadIdx.x == 0) printf("one lane, launch %d\n", launch);
}

__global__ void all_lanes(int launch) {
    printf("lane %d of 64, launch %d\n", (int)threadIdx.x, launch);
}

int main() {
    for (int l = 0; l < 3; ++l) {
        one_lane<<<1, 64>>>(l);
        CK(hipDeviceSynchronize());
        printf("host: one-lane launch %d returned\n", l);
        fflush(stdout);
    }
    for (int l = 0; l < 3; ++l) {
        all_lanes<<<1, 64>>>(l);
        CK(hipDeviceSynchronize());
        printf("host: 64-lane launch %d returned\n", l);
        fflush(stdout);
    }
    printf("hostcall: all launches returned\n");
    return 0;
}
