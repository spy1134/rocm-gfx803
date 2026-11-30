// gfx803 has no HSA image support on this runtime (see
// patches/rocr/rocr-gfx8-no-image-support-10.2.patch). This checks that the
// HIP calls that need images fail with an error status instead of crashing
// or hanging, and that the device stays usable afterwards. It prints the
// image and texture limits hipGetDeviceProperties reports.
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstring>

__global__ void touch(int* p) { p[threadIdx.x] = int(threadIdx.x); }

int main() {
  hipDeviceProp_t prop;
  hipError_t e = hipGetDeviceProperties(&prop, 0);
  if (e != hipSuccess) {
    std::printf("FAIL hipGetDeviceProperties: %s\n", hipGetErrorString(e));
    return 2;
  }
  std::printf("device 0: %s, %s\n", prop.name, prop.gcnArchName);
  std::printf("maxTexture1D %d, maxTexture1DLinear %d, maxTexture2D %d x %d, maxTexture3D %d x %d x %d\n",
              prop.maxTexture1D, prop.maxTexture1DLinear, prop.maxTexture2D[0], prop.maxTexture2D[1],
              prop.maxTexture3D[0], prop.maxTexture3D[1], prop.maxTexture3D[2]);
  std::printf("textureAlignment %zu, texturePitchAlignment %zu, surfaceAlignment %zu\n",
              prop.textureAlignment, prop.texturePitchAlignment, prop.surfaceAlignment);
  std::printf("pageableMemoryAccess %d, managedMemory %d\n", prop.pageableMemoryAccess,
              prop.managedMemory);

  int failures = 0;

  hipArray_t array = nullptr;
  hipChannelFormatDesc fmt = hipCreateChannelDesc<float>();
  e = hipMallocArray(&array, &fmt, 64, 64, hipArrayDefault);
  std::printf("hipMallocArray 64x64 float: %d %s\n", int(e), hipGetErrorName(e));
  if (e == hipSuccess) {
    ++failures;
    hipFreeArray(array);
  }
  (void)hipGetLastError();

  int* buf = nullptr;
  if (hipMalloc(&buf, 256 * sizeof(int)) != hipSuccess) {
    std::printf("FAIL hipMalloc\n");
    return 2;
  }
  hipResourceDesc res;
  std::memset(&res, 0, sizeof(res));
  res.resType = hipResourceTypeLinear;
  res.res.linear.devPtr = buf;
  res.res.linear.desc = hipCreateChannelDesc<int>();
  res.res.linear.sizeInBytes = 256 * sizeof(int);
  hipTextureDesc tex;
  std::memset(&tex, 0, sizeof(tex));
  tex.readMode = hipReadModeElementType;
  hipTextureObject_t obj = 0;
  e = hipCreateTextureObject(&obj, &res, &tex, nullptr);
  std::printf("hipCreateTextureObject (linear, 256 ints): %d %s\n", int(e), hipGetErrorName(e));
  if (e == hipSuccess) {
    ++failures;
    hipDestroyTextureObject(obj);
  }
  (void)hipGetLastError();

  // The device must still run a kernel after the refused calls.
  touch<<<1, 256>>>(buf);
  int host[256];
  e = hipMemcpy(host, buf, sizeof(host), hipMemcpyDeviceToHost);
  if (e != hipSuccess) {
    std::printf("FAIL kernel after the refused calls: %s\n", hipGetErrorString(e));
    return 2;
  }
  for (int i = 0; i < 256; ++i) {
    if (host[i] != i) {
      std::printf("FAIL kernel after the refused calls: element %d is %d\n", i, host[i]);
      return 1;
    }
  }
  hipFree(buf);

  if (failures) {
    std::printf("FAIL %d image call(s) succeeded on a device without image support\n", failures);
    return 1;
  }
  std::printf("PASS image calls refused with an error status; a kernel runs afterwards\n");
  return 0;
}
