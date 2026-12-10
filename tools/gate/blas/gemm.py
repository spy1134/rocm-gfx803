#!/usr/bin/env python3
"""rocBLAS GEMM entry points against a float64 CPU reference, and GEMM speed, called through ctypes.

  gemm.py check     the 46 shapes of tools/correctness-suite/pytorch/shim_equal.py
  gemm.py speed     the five shapes of tools/correctness-suite/pytorch/blas4.py

The four entry points that the SGEMM shim replaces are called by name in the process's global symbol scope,
so with the shim in LD_PRELOAD the calls reach the shim, and without it they reach rocBLAS. The operands
are laid out the way PyTorch lays out torch.mm / torch.bmm / addmm / baddbmm on row-major tensors (C^T =
op(B^T) op(A^T) in column-major terms), so the shapes, transposes and leading dimensions are those the
PyTorch checks produce.

check covers, per shape: rocblas_gemm_ex (mm, addmm) or rocblas_gemm_strided_batched_ex (bmm, baddbmm) with
fp32 operands, the same with fp16 operands and fp32 compute, and rocblas_sgemm or
rocblas_sgemm_strided_batched. Each result is judged elementwise against |alpha| |A| |B| + |beta| |C|
(the scale of the rounding error), so the limit does not depend on cancellation. Exit 1 on any wrong case.
"""
import ctypes
import statistics
import sys

import numpy as np

from _lib import DT, OP, Dev, Timer, blas_handle, c_f, check, rng, sync

g = ctypes.CDLL(None)
h = blas_handle()
F32, F16 = DT[np.float32], DT[np.float16]
TOL = {np.float32: 5e-5, np.float16: 1e-3}


def call_ex(dt, ta, tb, m, n, k, alpha, A, lda, sa, B, ldb, sb, beta, C, ldc, sc, batch):
    t = DT[dt]
    al, be = c_f(alpha), c_f(beta)
    if batch is None:
        return g.rocblas_gemm_ex(h, OP[ta], OP[tb], m, n, k, ctypes.byref(al), A, t, lda, B, t, ldb,
                                 ctypes.byref(be), C, t, ldc, C, t, ldc, F32, 0, 0, 0)
    sa, sb, sc = (ctypes.c_int64(x) for x in (sa, sb, sc))
    return g.rocblas_gemm_strided_batched_ex(h, OP[ta], OP[tb], m, n, k, ctypes.byref(al), A, t, lda, sa, B, t, ldb,
                                             sb, ctypes.byref(be), C, t, ldc, sc, C, t, ldc, sc, batch, F32, 0, 0, 0)


def call_s(ta, tb, m, n, k, alpha, A, lda, sa, B, ldb, sb, beta, C, ldc, sc, batch):
    al, be = c_f(alpha), c_f(beta)
    if batch is None:
        return g.rocblas_sgemm(h, OP[ta], OP[tb], m, n, k, ctypes.byref(al), A, lda, B, ldb, ctypes.byref(be), C, ldc)
    sa, sb, sc = (ctypes.c_int64(x) for x in (sa, sb, sc))
    return g.rocblas_sgemm_strided_batched(h, OP[ta], OP[tb], m, n, k, ctypes.byref(al), A, lda, sa, B, ldb, sb,
                                           ctypes.byref(be), C, ldc, sc, batch)


def torch_layout(r, batch, M, K, N, ta, tb):
    """Row-major torch operands a (M x K, possibly a transposed view) and b (K x N), as column-major
    rocBLAS arguments for C^T (N x M) = op(X) op(Y): X is b's storage, Y is a's storage."""
    nb = 1 if batch is None else batch
    a_store = r.standard_normal((nb, K, M) if ta else (nb, M, K))   # torch.randn(.., K, M).t() if ta
    b_store = r.standard_normal((nb, N, K) if tb else (nb, K, N))
    a = np.swapaxes(a_store, 1, 2) if ta else a_store                # logical M x K
    b = np.swapaxes(b_store, 1, 2) if tb else b_store                # logical K x N
    # A row-major R x S block is an S x R column-major matrix with leading dimension S.
    X = np.stack([s.T for s in b_store])                             # column-major view of b's storage
    Y = np.stack([s.T for s in a_store])
    opX, ldx = ("T", K) if tb else ("N", N)
    opY, ldy = ("T", M) if ta else ("N", K)
    return a, b, X, Y, opX, ldx, opY, ldy


def case(r, name, batch, M, K, N, ta, tb, alpha=1.0, beta=0.0):
    bad = 0
    a, b, X, Y, opX, ldx, opY, ldy = torch_layout(r, batch, M, K, N, ta, tb)
    nb = 1 if batch is None else batch
    c0 = r.standard_normal((nb, M, N)) if beta else np.zeros((nb, M, N))
    for entry, dt in (("ex", np.float32), ("ex", np.float16), ("s", np.float32)):
        a_ = a.astype(dt).astype(np.float64)
        b_ = b.astype(dt).astype(np.float64)
        c_ = c0.astype(dt).astype(np.float64)
        ref = alpha * (a_ @ b_) + beta * c_
        scale = abs(alpha) * (np.abs(a_) @ np.abs(b_)) + abs(beta) * np.abs(c_)
        # Column-major N x M per batch entry, stacked: the storage of the row-major M x N torch result.
        Xd = Dev(np.concatenate([x for x in X.astype(dt)], axis=1))
        Yd = Dev(np.concatenate([y for y in Y.astype(dt)], axis=1))
        Cd = Dev(np.concatenate([c.T for c in c0.astype(dt)], axis=1))
        sx, sy, sc = X.shape[1] * X.shape[2], Y.shape[1] * Y.shape[2], M * N
        args = (opX, opY, N, M, K, alpha, Xd.p, ldx, sx, Yd.p, ldy, sy, beta, Cd.p, N, sc, batch)
        rc = call_ex(dt, *args) if entry == "ex" else call_s(*args)
        check(rc, f"{name} {entry} {dt.__name__}")
        sync(name)
        got = Cd.get().astype(np.float64)
        got = np.stack([got[:, i * M:(i + 1) * M].T for i in range(nb)])
        err = float((np.abs(got - ref) / np.maximum(scale, 1e-30)).max())
        ok = err <= TOL[dt]
        fn = {"ex": "gemm_ex" if batch is None else "gemm_strided_batched_ex",
              "s": "sgemm" if batch is None else "sgemm_strided_batched"}[entry]
        print(f"{'ok   ' if ok else 'WRONG'} {name:<34} {fn:<24} {dt.__name__:<8} err={err:.2e}", flush=True)
        bad += not ok
        for d in (Xd, Yd, Cd):
            d.free()
    return bad


def check_all():
    r = rng(1234)
    bad = cases = 0
    for ta in (False, True):
        for tb in (False, True):
            for (M, K, N) in [(37, 29, 53), (1, 77, 1000), (64, 64, 64), (1000, 3, 17), (320, 2880, 4096),
                              (512, 4608, 1024), (4100, 40, 33)]:
                bad += case(r, f"mm {M}x{K}x{N} ta{int(ta)} tb{int(tb)}", None, M, K, N, ta, tb)
                cases += 3
            for (B, M, K, N) in [(8, 4096, 40, 256), (8, 77, 40, 300), (3, 17, 33, 19), (8, 256, 4096, 40)]:
                bad += case(r, f"bmm {B}x{M}x{K}x{N} ta{int(ta)} tb{int(tb)}", B, M, K, N, ta, tb)
                cases += 3
    bad += case(r, "addmm 300x150x200 beta=0.5 alpha=2", None, 300, 150, 200, False, False, 2.0, 0.5)
    bad += case(r, "baddbmm 4x90x60x70 beta=0.7 alpha=0.3", 4, 90, 60, 70, False, False, 0.3, 0.7)
    cases += 6
    print(f"gemm check: {cases - bad}/{cases} right (46 shapes x gemm_ex fp32, gemm_ex fp16, sgemm)")
    return 1 if bad else 0


def speed():
    r = rng(0)
    t = Timer()
    print(f"{'M,N,K':>20} {'fp32 ms':>9} {'fp32 TF':>8} {'fp16 ms':>9} {'fp16 TF':>8}")
    for (M, N, K) in [(2560, 8192, 320), (5120, 2048, 640), (640, 2048, 2560), (1280, 512, 5120), (10240, 512, 1280)]:
        row = []
        for dt in (np.float32, np.float16):
            # torch.mm(x, w.t()) with x N x K and w M x K: C^T (M x N) = op(w storage)=T, op(x storage)=N.
            W, Xs = Dev(r.standard_normal((K, M)).astype(dt)), Dev(r.standard_normal((K, N)).astype(dt))
            C = Dev(np.zeros((M, N), dt))

            def run():
                check(call_ex(dt, "T", "N", M, N, K, 1.0, W.p, K, 0, Xs.p, K, 0, 0.0, C.p, M, 0, None), "speed gemm")
            for _ in range(5):
                run()
            sync("warm-up")
            ts = []
            for _ in range(20):
                t.start()
                run()
                ts.append(t.stop_ms())
            ms = statistics.median(ts)
            row += [ms, 2 * M * N * K / ms / 1e9]
            for d in (W, Xs, C):
                d.free()
        print(f"{str((M, N, K)):>20} {row[0]:9.3f} {row[1]:8.2f} {row[2]:9.3f} {row[3]:8.2f}", flush=True)
    return 0


sys.exit({"check": check_all, "speed": speed}[sys.argv[1]]())
