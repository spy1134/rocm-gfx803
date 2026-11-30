// Stock libraries of the base image under the rebuilt CLR.
//
// The base image keeps the device code of its math libraries in kpack archives (.kpack files)
// that CLR loads at run time; CLR is rebuilt here with kpack loading on, as AMD builds it. None
// of these libraries has gfx803 code, so they cannot compute on the card, but they must still
// load, initialise and fail cleanly where they need device code, the same way under the rebuilt
// CLR as under the stock one. Each library is opened with dlopen and one handle-creating call is
// made; the output is meant to be compared line by line between two images.
//
// Build: hipcc --offload-arch=gfx803 -O2 stockload.hip -o stockload -ldl
// Run:   ./stockload
#include "common.h"
#include <dlfcn.h>

typedef int (*create_fn)(void**);
typedef int (*destroy_fn)(void*);
typedef int (*rng_create_fn)(void**, int);

static void* open_lib(const char* name) {
    void* h = dlopen(name, RTLD_NOW | RTLD_LOCAL);
    printf("%-26s dlopen %s\n", name, h ? "ok" : dlerror());
    return h;
}

static void call_create(void* h, const char* lib, const char* create, const char* destroy) {
    if (!h) return;
    auto c = (create_fn)dlsym(h, create);
    auto d = (destroy_fn)dlsym(h, destroy);
    if (!c || !d) { printf("%-26s %s/%s not found\n", lib, create, destroy); return; }
    void* handle = nullptr;
    int st = c(&handle);
    printf("%-26s %s -> %d\n", lib, create, st);
    if (st == 0 && handle) printf("%-26s %s -> %d\n", lib, destroy, d(handle));
    hipError_t e = hipGetLastError();
    printf("%-26s hipGetLastError -> %s\n", lib, hipGetErrorName(e));
}

int main() {
    int n = 0;
    CK(hipGetDeviceCount(&n));
    printf("devices: %d\n", n);
    call_create(open_lib("librocblas.so.5"), "librocblas.so.5", "rocblas_create_handle", "rocblas_destroy_handle");
    call_create(open_lib("libhipblas.so.3"), "libhipblas.so.3", "hipblasCreate", "hipblasDestroy");
    call_create(open_lib("libhipblaslt.so.1"), "libhipblaslt.so.1", "hipblasLtCreate", "hipblasLtDestroy");
    call_create(open_lib("libMIOpen.so.1"), "libMIOpen.so.1", "miopenCreate", "miopenDestroy");
    open_lib("librocsolver.so.0");
    call_create(open_lib("librocsparse.so.1"), "librocsparse.so.1", "rocsparse_create_handle", "rocsparse_destroy_handle");
    void* rr = open_lib("librocrand.so.1");
    if (rr) {
        auto c = (rng_create_fn)dlsym(rr, "rocrand_create_generator");
        auto d = (destroy_fn)dlsym(rr, "rocrand_destroy_generator");
        void* g = nullptr;
        int st = c(&g, 400);  // ROCRAND_RNG_PSEUDO_DEFAULT
        printf("%-26s rocrand_create_generator -> %d\n", "librocrand.so.1", st);
        if (st == 0 && g) printf("%-26s rocrand_destroy_generator -> %d\n", "librocrand.so.1", d(g));
        printf("%-26s hipGetLastError -> %s\n", "librocrand.so.1", hipGetErrorName(hipGetLastError()));
    }
    void* ff = open_lib("librocfft.so.0");
    if (ff) {
        auto setup = (int (*)())dlsym(ff, "rocfft_setup");
        auto cleanup = (int (*)())dlsym(ff, "rocfft_cleanup");
        printf("%-26s rocfft_setup -> %d\n", "librocfft.so.0", setup());
        printf("%-26s rocfft_cleanup -> %d\n", "librocfft.so.0", cleanup());
    }
    CK(hipDeviceSynchronize());
    printf("stockload: done\n");
    return 0;
}
