// Adds two arrays on the GPU and checks every element on the host.
//
//   vadd               one launch over 16M elements
//   vadd LAUNCHES      LAUNCHES launches over 64K elements, each one copied
//                      back and checked before the next
//
// Each launch adds its own iteration number, so a result left over from an
// earlier launch, or a launch that never ran, fails the check instead of
// passing it. Integer arithmetic keeps the expected values exact.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(call)                                                                  \
  do {                                                                               \
    hipError_t err_ = (call);                                                        \
    if (err_ != hipSuccess) {                                                        \
      std::fprintf(stderr, "FAIL %s:%d %s: %s\n", __FILE__, __LINE__, #call,         \
                   hipGetErrorString(err_));                                         \
      std::exit(2);                                                                  \
    }                                                                                \
  } while (0)

__global__ void vadd(const uint32_t* a, const uint32_t* b, uint32_t* c, uint32_t n,
                     uint32_t iter) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i] + iter;
}

static uint32_t value_a(uint32_t i) { return i * 2654435761u; }
static uint32_t value_b(uint32_t i) { return (i ^ 0x5bd1e995u) * 40503u; }

int main(int argc, char** argv) {
  const long launches = argc > 1 ? std::atol(argv[1]) : 1;
  if (launches < 1) {
    std::fprintf(stderr, "usage: %s [LAUNCHES]\n", argv[0]);
    return 1;
  }
  const uint32_t n = launches == 1 ? (1u << 24) : (1u << 16);

  int count = 0;
  CHECK(hipGetDeviceCount(&count));
  if (count < 1) {
    std::fprintf(stderr, "FAIL no HIP device\n");
    return 2;
  }
  hipDeviceProp_t prop;
  CHECK(hipGetDeviceProperties(&prop, 0));
  std::printf("device 0: %s, %s, %d CUs, wavefront %d\n", prop.name, prop.gcnArchName,
              prop.multiProcessorCount, prop.warpSize);
  if (std::strncmp(prop.gcnArchName, "gfx803", 6) != 0) {
    std::fprintf(stderr, "FAIL device 0 is %s, not gfx803\n", prop.gcnArchName);
    return 2;
  }

  std::vector<uint32_t> a(n), b(n), c(n);
  for (uint32_t i = 0; i < n; ++i) {
    a[i] = value_a(i);
    b[i] = value_b(i);
  }

  uint32_t *da, *db, *dc;
  const size_t bytes = size_t(n) * sizeof(uint32_t);
  CHECK(hipMalloc(&da, bytes));
  CHECK(hipMalloc(&db, bytes));
  CHECK(hipMalloc(&dc, bytes));
  CHECK(hipMemcpy(da, a.data(), bytes, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(db, b.data(), bytes, hipMemcpyHostToDevice));

  const uint32_t block = 256;
  const uint32_t grid = (n + block - 1) / block;
  long bad_launches = 0;
  for (long it = 0; it < launches; ++it) {
    const uint32_t iter = uint32_t(it) + 1;
    vadd<<<grid, block>>>(da, db, dc, n, iter);
    CHECK(hipGetLastError());
    CHECK(hipMemcpy(c.data(), dc, bytes, hipMemcpyDeviceToHost));
    uint32_t bad = 0, first = 0;
    for (uint32_t i = 0; i < n; ++i) {
      if (c[i] != a[i] + b[i] + iter) {
        if (bad == 0) first = i;
        ++bad;
      }
    }
    if (bad != 0) {
      std::printf("FAIL launch %ld: %u of %u elements wrong, first at %u: got %u, want %u\n",
                  it, bad, n, first, c[first], a[first] + b[first] + iter);
      if (++bad_launches >= 10) break;
    }
  }
  CHECK(hipDeviceSynchronize());
  CHECK(hipFree(da));
  CHECK(hipFree(db));
  CHECK(hipFree(dc));

  if (bad_launches != 0) {
    std::printf("FAIL %ld launches with wrong elements\n", bad_launches);
    return 1;
  }
  std::printf("PASS %ld launch%s x %u elements, every element checked\n", launches,
              launches == 1 ? "" : "es", n);
  return 0;
}
