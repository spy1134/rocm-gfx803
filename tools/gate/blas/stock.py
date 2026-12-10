#!/usr/bin/env python3
"""One small call into rocBLAS or rocSOLVER against numpy, to learn what a library build does on this card.

  stock.py sgemm | dgemm | sscal | sgetrf

Exit 0: the result is right. 1: the call returned success and the result is wrong. 2: the call or the
runtime reported an error (no code object for the card shows up here). A missing Tensile library makes
rocBLAS abort the process, which shows as a signal exit.
"""
import ctypes
import sys

import numpy as np

from _lib import Dev, LIB, OP, blas_handle, c_d, c_f, rng, rocblas, sync

what = sys.argv[1]
r = rng(5)
h = blas_handle()


def verdict(err, tol):
    print(f"{what}: max relative error {err:.3e} (limit {tol:.0e}) -> {'right' if err <= tol else 'WRONG'}", flush=True)
    sys.exit(0 if err <= tol else 1)


if what in ("sgemm", "dgemm"):
    dt, ct, tol = (np.float32, c_f, 1e-5) if what == "sgemm" else (np.float64, c_d, 1e-12)
    m, n, k = 96, 80, 72
    a, b = r.standard_normal((m, k)).astype(dt), r.standard_normal((k, n)).astype(dt)
    A, B, C = Dev(a), Dev(b), Dev(np.zeros((m, n), dt))
    fn = getattr(rocblas, f"rocblas_{what}")
    one, zero = ct(1.0), ct(0.0)
    rc = fn(h, OP["N"], OP["N"], m, n, k, ctypes.byref(one), A.p, m, B.p, k, ctypes.byref(zero), C.p, m)
    print(f"{what}: rocblas status {rc}", flush=True)
    if rc:
        sys.exit(2)
    sync(what)
    ref = a.astype(np.float64) @ b.astype(np.float64)
    verdict(float(np.abs(C.get() - ref).max() / np.abs(ref).max()), tol)

if what == "sscal":
    x = r.standard_normal(4096).astype(np.float32)
    X = Dev(x)
    two = c_f(2.0)
    rc = rocblas.rocblas_sscal(h, 4096, ctypes.byref(two), X.p, 1)
    print(f"sscal: rocblas status {rc}", flush=True)
    if rc:
        sys.exit(2)
    sync("sscal")
    verdict(float(np.abs(X.get() - 2 * x).max() / np.abs(2 * x).max()), 1e-7)

if what == "sgetrf":
    rs = ctypes.CDLL(f"{LIB}/librocsolver.so.0")
    n = 16
    a = (r.standard_normal((n, n)) + n * np.eye(n)).astype(np.float32)
    A, piv, info = Dev(a), Dev(np.zeros(n, np.int32)), Dev(np.zeros(1, np.int32))
    rc = rs.rocsolver_sgetrf(h, n, n, A.p, n, piv.p, info.p)
    print(f"sgetrf: rocsolver status {rc}", flush=True)
    if rc:
        sys.exit(2)
    sync("sgetrf")
    lu, p, inf = A.get().astype(np.float64), piv.get(), int(info.get()[0])
    print(f"sgetrf: info {inf}, pivots {p.tolist()}, factors equal the input: {np.array_equal(lu, a)}", flush=True)
    L, U = np.tril(lu, -1) + np.eye(n), np.triu(lu)
    pa = a.astype(np.float64).copy()
    for i, j in enumerate(p - 1):
        if not 0 <= j < n:
            print("sgetrf: pivot out of range -> WRONG", flush=True)
            sys.exit(1)
        pa[[i, j]] = pa[[j, i]]
    verdict(float(np.abs(L @ U - pa).max() / np.abs(a).max()), 1e-5)

print(f"unknown check {what}")
sys.exit(2)
