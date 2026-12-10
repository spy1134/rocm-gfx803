"""ctypes access to the HIP runtime, rocBLAS, rocSOLVER and the SGEMM shim for the gate/blas checks.

Matrices are numpy arrays in column-major (Fortran) order, as the libraries expect. Every failed HIP call
or library status ends the program with exit code 2, so that a broken set-up never reads as a wrong result.
"""
import ctypes
import os
import sys

import numpy as np

LIB = os.environ.get("ROCM_LIB", "/opt/rocm/lib")
hip = ctypes.CDLL(f"{LIB}/libamdhip64.so.7", mode=ctypes.RTLD_GLOBAL)
rocblas = ctypes.CDLL(f"{LIB}/librocblas.so.5", mode=ctypes.RTLD_GLOBAL)

c_vp, c_i, c_f, c_d = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_double
P = ctypes.POINTER

OP = {"N": 111, "T": 112}
FILL = {"U": 121, "L": 122}
EVECT = {"original": 211, "tridiagonal": 212, "none": 213}
SVECT = {"all": 191, "singular": 192, "overwrite": 193, "none": 194}
DT = {np.float16: 150, np.float32: 151, np.float64: 152}

hip.hipMalloc.argtypes = [P(c_vp), ctypes.c_size_t]
hip.hipMemcpy.argtypes = [c_vp, c_vp, ctypes.c_size_t, c_i]
hip.hipFree.argtypes = [c_vp]
hip.hipEventElapsedTime.argtypes = [P(c_f), c_vp, c_vp]
hip.hipEventRecord.argtypes = [c_vp, c_vp]
hip.hipEventSynchronize.argtypes = [c_vp]


def die(msg):
    print(f"STOP {msg}", flush=True)
    sys.exit(2)


def check(rc, what):
    if rc != 0:
        die(f"{what}: status {rc}")


def sync(what=""):
    check(hip.hipDeviceSynchronize(), f"hipDeviceSynchronize {what}")
    check(hip.hipGetLastError(), f"hipGetLastError {what}")


class Dev:
    """A device copy of a column-major numpy array. free() is explicit so that a check can recycle
    allocations the way framework caching allocators do."""

    def __init__(self, arr):
        self.arr = np.asfortranarray(arr)
        self.p = c_vp()
        check(hip.hipMalloc(ctypes.byref(self.p), max(self.arr.nbytes, 4)), "hipMalloc")
        self.put(self.arr)

    def put(self, arr):
        a = np.asfortranarray(arr, dtype=self.arr.dtype)
        assert a.shape == self.arr.shape
        check(hip.hipMemcpy(self.p, a.ctypes.data_as(c_vp), a.nbytes, 1), "H2D")

    def get(self):
        out = np.empty_like(self.arr, order="F")
        check(hip.hipMemcpy(out.ctypes.data_as(c_vp), self.p, out.nbytes, 2), "D2H")
        return out

    def free(self):
        check(hip.hipFree(self.p), "hipFree")


def blas_handle():
    h = c_vp()
    check(rocblas.rocblas_create_handle(ctypes.byref(h)), "rocblas_create_handle")
    return h


def rng(seed):
    return np.random.Generator(np.random.PCG64(seed))


class Timer:
    def __init__(self):
        self.a, self.b = c_vp(), c_vp()
        check(hip.hipEventCreate(ctypes.byref(self.a)), "hipEventCreate")
        check(hip.hipEventCreate(ctypes.byref(self.b)), "hipEventCreate")

    def start(self):
        check(hip.hipEventRecord(self.a, None), "hipEventRecord")

    def stop_ms(self):
        check(hip.hipEventRecord(self.b, None), "hipEventRecord")
        check(hip.hipEventSynchronize(self.b), "hipEventSynchronize")
        ms = c_f()
        check(hip.hipEventElapsedTime(ctypes.byref(ms), self.a, self.b), "hipEventElapsedTime")
        return ms.value
