// What HIP does with plain (pageable, unregistered) host memory on a GPU that cannot reach it.
//
// gfx803 has no XNACK and no SVM: a kernel can only reach host memory that was pinned or
// registered. CLR decides from HSA_AMD_SYSTEM_INFO_SVM_ACCESSIBLE_BY_DEFAULT whether "pageable
// memory access" is available (hipDeviceProp_t::pageableMemoryAccess) and, from that, whether to
// accept a device-kind copy between two pageable pointers and hipMemPrefetchAsync or hipMemAdvise
// on pageable memory. Each call below prints its return code and, for the copy, whether the bytes
// arrived. Run it on two runtimes and compare.
//
// Mode "api" (default) makes only API calls. Mode "kernel" also passes a malloc pointer to a
// kernel, which no HIP version checks; on a GPU without XNACK the access is a GPU page fault and
// the process is ended by the runtime. Run "kernel" last and alone.
//
// Build: hipcc --offload-arch=gfx803 -O2 pageable.hip -o pageable
// Run:   ./pageable [api|kernel]
#include "common.h"

__global__ void touch(unsigned* p, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] += 1;
}

static void report(const char* what, hipError_t e) {
    printf("%-58s -> %d (%s)\n", what, (int)e, hipGetErrorName(e));
    hipGetLastError();
}

int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "api";
    int v = -1;
    CK(hipDeviceGetAttribute(&v, hipDeviceAttributePageableMemoryAccess, 0));
    printf("hipDeviceAttributePageableMemoryAccess = %d\n", v);
    CK(hipDeviceGetAttribute(&v, hipDeviceAttributeManagedMemory, 0));
    printf("hipDeviceAttributeManagedMemory = %d\n", v);
    CK(hipDeviceGetAttribute(&v, hipDeviceAttributeConcurrentManagedAccess, 0));
    printf("hipDeviceAttributeConcurrentManagedAccess = %d\n", v);
    CK(hipDeviceGetAttribute(&v, hipDeviceAttributePageableMemoryAccessUsesHostPageTables, 0));
    printf("hipDeviceAttributePageableMemoryAccessUsesHostPageTables = %d\n", v);

    const int n = 1 << 18;
    const size_t bytes = n * 4;
    unsigned* a = (unsigned*)aligned_alloc(4096, bytes);
    unsigned* b = (unsigned*)aligned_alloc(4096, bytes);
    for (int i = 0; i < n; ++i) { a[i] = i; b[i] = 0; }

    hipPointerAttribute_t attr;
    report("hipPointerGetAttributes(malloc)", hipPointerGetAttributes(&attr, a));
    report("hipMemcpy(malloc, malloc, HostToHost)", hipMemcpy(b, a, bytes, hipMemcpyHostToHost));
    printf("  copied right: %s\n", memcmp(a, b, bytes) == 0 ? "yes" : "no");
    memset(b, 0, bytes);
    report("hipMemcpy(malloc, malloc, DeviceToDevice)", hipMemcpy(b, a, bytes, hipMemcpyDeviceToDevice));
    printf("  copied right: %s\n", memcmp(a, b, bytes) == 0 ? "yes" : "no");
    memset(b, 0, bytes);
    report("hipMemcpy(malloc, malloc, HostToDevice)", hipMemcpy(b, a, bytes, hipMemcpyHostToDevice));
    printf("  copied right: %s\n", memcmp(a, b, bytes) == 0 ? "yes" : "no");
    memset(b, 0, bytes);
    report("hipMemcpy(malloc, malloc, Default)", hipMemcpy(b, a, bytes, hipMemcpyDefault));
    printf("  copied right: %s\n", memcmp(a, b, bytes) == 0 ? "yes" : "no");
    // hipMemcpy3D validates the kind against pageableMemoryAccess (IsHtoHMemcpyValid) before it
    // looks at the pointers.
    hipMemcpy3DParms p3 = {};
    p3.srcPtr = make_hipPitchedPtr(a, bytes, bytes / 4, 1);
    p3.dstPtr = make_hipPitchedPtr(b, bytes, bytes / 4, 1);
    p3.extent = make_hipExtent(bytes, 1, 1);
    p3.kind = hipMemcpyDeviceToDevice;
    report("hipMemcpy3D(malloc, malloc, DeviceToDevice)", hipMemcpy3D(&p3));
    printf("  copied right: %s\n", memcmp(a, b, bytes) == 0 ? "yes" : "no");
    memset(b, 0, bytes);
    report("hipMemPrefetchAsync(malloc, device 0)", hipMemPrefetchAsync(a, bytes, 0, nullptr));
    report("hipStreamSynchronize after prefetch", hipStreamSynchronize(nullptr));
    report("hipMemAdvise(malloc, SetPreferredLocation, 0)",
           hipMemAdvise(a, bytes, hipMemAdviseSetPreferredLocation, 0));
    report("hipMemAdvise(malloc, SetAccessedBy, 0)", hipMemAdvise(a, bytes, hipMemAdviseSetAccessedBy, 0));
    report("hipMemRangeGetAttribute(malloc, LastPrefetchLocation)",
           hipMemRangeGetAttribute(&v, 4, hipMemRangeAttributeLastPrefetchLocation, a, bytes));
    report("hipDeviceSynchronize", hipDeviceSynchronize());

    if (strcmp(mode, "kernel") == 0) {
        printf("launching a kernel on a malloc pointer (expected: GPU page fault)\n");
        fflush(stdout);
        touch<<<n / 256, 256>>>(a, n);
        report("hipDeviceSynchronize after the kernel", hipDeviceSynchronize());
        printf("  a[0..3] = %u %u %u %u\n", a[0], a[1], a[2], a[3]);
    }
    printf("pageable: done\n");
    return 0;
}
