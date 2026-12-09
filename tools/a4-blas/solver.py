#!/usr/bin/env python3
"""rocSOLVER against LAPACK (numpy/scipy, float64), at library level.

  solver.py linalg [max_n]          the factorizations of tools/correctness-suite/pytorch/linalg_check.py
  solver.py eigh N BATCH CALLS      the batched symmetric eigenvalue loop of eigh_batched_check.py
  solver.py gecon                   condition number estimates (rocsolver_[sd]gecon) against LAPACK's

linalg calls, per dtype (float32, float64), size n in 2, 3, 5, 16, 33, 64, 129, 257 and batch (none, 4), the
routines that PyTorch 2.15 reaches for the torch.linalg calls of linalg_check.py on ROCm:
  lu_factor  getrf / getrf_batched            solve  getrs / getrs_batched (after getrf)
  cholesky   potrf / potrf_batched (lower)    eigh   syevd / syevd_strided_batched (vectors, lower)
  qr         geqrf / geqrf_batched + orgqr    svd    gesvdj / gesvdj_strided_batched (n <= 129)
  lstsq      gels / gels_batched (n <= 129)   inv    rocblas trsm with the LU factors (n >= 33)
Every result is judged by a residual relative to the size of the inputs, as linalg_check.py does, with its
limits (2e-4 for float32, 1e-9 for float64). Exit 1 when any case fails.
"""
import ctypes
import sys

import numpy as np
import scipy.linalg.lapack as lapack

from _lib import EVECT, FILL, LIB, OP, SVECT, Dev, blas_handle, c_d, c_f, c_vp, check, rng, rocblas, sync

rs = ctypes.CDLL(f"{LIB}/librocsolver.so.0")
h = blas_handle()
TOL = {np.float32: 2e-4, np.float64: 1e-9}
bad = cases = 0


def fn(dt, name):
    return getattr(rs, f"rocsolver_{'s' if dt == np.float32 else 'd'}{name}")


def scal(dt, x):
    return (c_f if dt == np.float32 else c_d)(x)


class Batch:
    """batch device matrices, as one strided buffer and as an array of device pointers."""

    def __init__(self, mats):
        self.n = len(mats)
        self.shape = mats[0].shape
        self.buf = Dev(np.concatenate([np.asfortranarray(m) for m in mats], axis=1))
        self.stride = self.shape[0] * self.shape[1]
        item = mats[0].dtype.itemsize
        ptrs = np.array([self.buf.p.value + i * self.stride * item for i in range(self.n)], dtype=np.uint64)
        self.ptrs = Dev(ptrs)

    def get(self):
        a = self.buf.get()
        c = self.shape[1]
        return [a[:, i * c:(i + 1) * c] for i in range(self.n)]

    def free(self):
        self.buf.free()
        self.ptrs.free()


def record(name, n, batch, dt, err):
    global bad, cases
    cases += 1
    if not err <= TOL[dt]:
        bad += 1
        print(f"BAD {name} n={n} batch={batch} {dt.__name__}: residual {err:.3e} (limit {TOL[dt]:.0e})", flush=True)


def rel(x, scale):
    return float(np.abs(x).max() / scale)


def mats(r, count, m, n, dt, kind=""):
    out = []
    for _ in range(count):
        a = r.standard_normal((m, n))
        if kind == "spd":
            a = a @ a.T + n * np.eye(n)
        elif kind == "dominant":
            a = a + n * np.eye(n)
        out.append(a.astype(dt))
    return out


def lu_cases(r, dt, n, batch):
    nb = batch or 1
    A = mats(r, nb, n, n, dt, "dominant")
    Bm = mats(r, nb, n, 3, dt)
    scale = max(np.abs(a).max() for a in A)
    dA, dB = Batch(A), Batch(Bm)
    piv, info = Dev(np.zeros((n, nb), np.int32)), Dev(np.zeros(nb, np.int32))
    if batch:
        check(fn(dt, "getrf_batched")(h, n, n, dA.ptrs.p, n, piv.p, ctypes.c_int64(n), info.p, nb), "getrf_batched")
    else:
        check(fn(dt, "getrf")(h, n, n, dA.buf.p, n, piv.p, info.p), "getrf")
    sync("getrf")
    LU, P_, inf = dA.get(), piv.get(), info.get()
    errs = []
    for i in range(nb):
        if inf[i] != 0 or not ((P_[:, i] >= 1) & (P_[:, i] <= n)).all():
            errs.append(np.inf)
            continue
        lu = LU[i].astype(np.float64)
        L, U = np.tril(lu, -1) + np.eye(n), np.triu(lu)
        pa = A[i].astype(np.float64).copy()
        for k, j in enumerate(P_[:, i] - 1):
            pa[[k, j]] = pa[[j, k]]
        errs.append(rel(L @ U - pa, scale))
    record("lu_factor (getrf)", n, batch, dt, max(errs))
    if any(e == np.inf for e in errs):
        for d in (dA, dB, piv, info):
            d.free()
        return
    # solve: getrs with the factors on the device
    if batch:
        check(fn(dt, "getrs_batched")(h, OP["N"], n, 3, dA.ptrs.p, n, piv.p, ctypes.c_int64(n), dB.ptrs.p, n, nb),
              "getrs_batched")
    else:
        check(fn(dt, "getrs")(h, OP["N"], n, 3, dA.buf.p, n, piv.p, dB.buf.p, n), "getrs")
    sync("getrs")
    X = dB.get()
    record("solve (getrs)", n, batch, dt, max(
        rel(A[i].astype(np.float64) @ X[i] - Bm[i], scale * np.abs(X[i]).max() + np.abs(Bm[i]).max())
        for i in range(nb)))
    # inv for n >= 33 goes through two triangular solves with the LU factors (rocBLAS trsm)
    if n >= 33 and not batch:
        I = Dev(np.eye(n, dtype=dt))
        pI = np.eye(n)
        for k, j in enumerate(P_[:, 0] - 1):
            pI[[k, j]] = pI[[j, k]]
        I.put(pI.astype(dt))
        trsm = getattr(rocblas, f"rocblas_{'s' if dt == np.float32 else 'd'}trsm")
        one = scal(dt, 1.0)
        check(trsm(h, 141, FILL["L"], OP["N"], 132, n, n, ctypes.byref(one), dA.buf.p, n, I.p, n), "trsm L")
        check(trsm(h, 141, FILL["U"], OP["N"], 131, n, n, ctypes.byref(one), dA.buf.p, n, I.p, n), "trsm U")
        sync("trsm")
        Ai = I.get().astype(np.float64)
        record("inv (getrf + trsm)", n, batch, dt, rel(A[0].astype(np.float64) @ Ai - np.eye(n), n))
        I.free()
    for d in (dA, dB, piv, info):
        d.free()


def chol_eigh_cases(r, dt, n, batch):
    nb = batch or 1
    S = mats(r, nb, n, n, dt, "spd")
    scale = max(np.abs(s).max() for s in S)
    dS, info = Batch(S), Dev(np.zeros(nb, np.int32))
    if batch:
        check(fn(dt, "potrf_batched")(h, FILL["L"], n, dS.ptrs.p, n, info.p, nb), "potrf_batched")
    else:
        check(fn(dt, "potrf")(h, FILL["L"], n, dS.buf.p, n, info.p), "potrf")
    sync("potrf")
    Lc, inf = dS.get(), info.get()
    record("cholesky (potrf)", n, batch, dt, max(
        np.inf if inf[i] else rel(np.tril(Lc[i]).astype(np.float64) @ np.tril(Lc[i]).T - S[i], scale)
        for i in range(nb)))
    dS.free()
    dS = Batch(S)
    W, E = Dev(np.zeros((n, nb), dt)), Dev(np.zeros((n, nb), dt))
    if batch:
        check(fn(dt, "syevd_strided_batched")(h, EVECT["original"], FILL["L"], n, dS.buf.p, n, ctypes.c_int64(n * n),
                                              W.p, ctypes.c_int64(n), E.p, ctypes.c_int64(n), info.p, nb),
              "syevd_strided_batched")
    else:
        check(fn(dt, "syevd")(h, EVECT["original"], FILL["L"], n, dS.buf.p, n, W.p, E.p, info.p), "syevd")
    sync("syevd")
    V, w, inf = dS.get(), W.get().astype(np.float64), info.get()
    errs = []
    for i in range(nb):
        s = S[i].astype(np.float64)
        v = V[i].astype(np.float64)
        res = rel(s @ v - v * w[:, i], scale)
        errs.append(np.inf if inf[i] else max(res, rel(w[:, i] - np.linalg.eigvalsh(s), scale)))
    record("eigh (syevd)", n, batch, dt, max(errs))
    for d in (dS, W, E, info):
        d.free()


def qr_svd_lstsq_cases(r, dt, n, batch):
    nb = batch or 1
    m = n + 5
    G = mats(r, nb, m, n, dt)
    gscale = max(np.abs(g).max() for g in G)
    dG, tau = Batch(G), Dev(np.zeros((n, nb), dt))
    if batch:
        check(fn(dt, "geqrf_batched")(h, m, n, dG.ptrs.p, m, tau.p, ctypes.c_int64(n), nb), "geqrf_batched")
    else:
        check(fn(dt, "geqrf")(h, m, n, dG.buf.p, m, tau.p), "geqrf")
    sync("geqrf")
    R = [np.triu(x[:n]).astype(np.float64) for x in dG.get()]
    item = np.dtype(dt).itemsize
    for i in range(nb):
        check(fn(dt, "orgqr")(h, m, n, n, c_vp(dG.buf.p.value + i * m * n * item), m,
                              c_vp(tau.p.value + i * n * item)), "orgqr")
    sync("orgqr")
    Q = [x.astype(np.float64) for x in dG.get()]
    record("qr (geqrf + orgqr)", n, batch, dt, max(
        max(rel(Q[i] @ R[i] - G[i], gscale), rel(Q[i].T @ Q[i] - np.eye(n), 1.0)) for i in range(nb)))
    for d in (dG, tau):
        d.free()
    if n > 129:
        return
    dG = Batch(G)
    k = n
    S, U, V = Dev(np.zeros((k, nb), dt)), Dev(np.zeros((m, k * nb), dt)), Dev(np.zeros((k, n * nb), dt))
    res, sweeps, info = Dev(np.zeros(nb, dt)), Dev(np.zeros(nb, np.int32)), Dev(np.zeros(nb, np.int32))
    tol = scal(dt, 0.0)
    if batch:
        check(fn(dt, "gesvdj_strided_batched")(h, SVECT["singular"], SVECT["singular"], m, n, dG.buf.p, m,
                                               ctypes.c_int64(m * n), tol, res.p, 400, sweeps.p, S.p,
                                               ctypes.c_int64(k), U.p, m, ctypes.c_int64(m * k), V.p, k,
                                               ctypes.c_int64(k * n), info.p, nb), "gesvdj_strided_batched")
    else:
        check(fn(dt, "gesvdj")(h, SVECT["singular"], SVECT["singular"], m, n, dG.buf.p, m, tol, res.p, 400, sweeps.p,
                               S.p, U.p, m, V.p, k, info.p), "gesvdj")
    sync("gesvdj")
    s_, U_, V_, inf = S.get().astype(np.float64), U.get().astype(np.float64), V.get().astype(np.float64), info.get()
    errs = []
    for i in range(nb):
        u, vt = U_[:, i * k:(i + 1) * k], V_[:, i * n:(i + 1) * n]
        g = G[i].astype(np.float64)
        errs.append(np.inf if inf[i] else max(rel(u @ np.diag(s_[:, i]) @ vt - g, gscale),
                                              rel(s_[:, i] - np.linalg.svd(g, compute_uv=False), gscale)))
    record("svd (gesvdj)", n, batch, dt, max(errs))
    for d in (dG, S, U, V, res, sweeps, info):
        d.free()
    dG = Batch(G)
    rhs = mats(r, nb, m, 2, dt)
    dR, info = Batch(rhs), Dev(np.zeros(nb, np.int32))
    if batch:
        check(fn(dt, "gels_batched")(h, OP["N"], m, n, 2, dG.ptrs.p, m, dR.ptrs.p, m, info.p, nb), "gels_batched")
    else:
        check(fn(dt, "gels")(h, OP["N"], m, n, 2, dG.buf.p, m, dR.buf.p, m, info.p), "gels")
    sync("gels")
    X, inf = dR.get(), info.get()
    errs = []
    for i in range(nb):
        ref = np.linalg.lstsq(G[i].astype(np.float64), rhs[i].astype(np.float64), rcond=None)[0]
        errs.append(np.inf if inf[i] else rel(X[i][:n].astype(np.float64) - ref, np.abs(ref).max()))
    record("lstsq (gels)", n, batch, dt, max(errs))
    for d in (dG, dR, info):
        d.free()


def linalg(max_n):
    r = rng(0)
    for dt in (np.float32, np.float64):
        for n in (2, 3, 5, 16, 33, 64, 129, 257):
            if n > max_n:
                continue
            for batch in (None, 4):
                lu_cases(r, dt, n, batch)
                chol_eigh_cases(r, dt, n, batch)
                qr_svd_lstsq_cases(r, dt, n, batch)
    print(f"solver linalg: {cases - bad}/{cases} cases match the float64 CPU result")
    return 1 if bad else 0


def eigh_loop(n, B, calls):
    r = rng(0)
    A = [((x + x.T) / 2).astype(np.float32) for x in (r.standard_normal((n, n)) for _ in range(B))]
    dA = Batch(A)
    W, E, info = Dev(np.zeros((n, B), np.float32)), Dev(np.zeros((n, B), np.float32)), Dev(np.zeros(B, np.int32))
    nbad, worst, badidx = 0, 0.0, {}
    for _ in range(calls):
        dA.buf.put(np.concatenate(A, axis=1))
        check(rs.rocsolver_ssyevd_strided_batched(h, EVECT["original"], FILL["L"], n, dA.buf.p, n,
                                                  ctypes.c_int64(n * n), W.p, ctypes.c_int64(n), E.p,
                                                  ctypes.c_int64(n), info.p, B), "syevd_strided_batched")
        sync("syevd")
        V, w = dA.get(), W.get()
        rr = [float(np.abs(A[j] @ V[j] - V[j] * w[:, j]).max()) for j in range(B)]
        # "not <=" so that a NaN residual counts as bad
        for j, x in enumerate(rr):
            if not x <= 2e-4:
                badidx[j] = badidx.get(j, 0) + 1
        nbad += any(not x <= 2e-4 for x in rr)
        worst = max([worst] + [x if x == x else float("inf") for x in rr])
    print(f"n={n} B={B} calls={calls} bad={nbad} worst={worst:.3g} badidx={badidx}")
    return 1 if nbad else 0


def gecon():
    r = rng(3)
    nbad = 0
    for dt in (np.float32, np.float64):
        for n in (16, 32, 33, 64, 100, 257, 1000):
            a = (r.standard_normal((n, n)) + np.diag(np.linspace(0.1, 10 * n, n))).astype(dt)
            anorm_v = float(np.abs(a.astype(np.float64)).sum(axis=0).max())
            lu, piv, inf = (lapack.sgetrf if dt == np.float32 else lapack.dgetrf)(a)
            ref, _ = (lapack.sgecon if dt == np.float32 else lapack.dgecon)(lu, anorm_v, norm="1")
            dA, an, rc = Dev(lu.astype(dt)), Dev(np.array([anorm_v], dt)), Dev(np.zeros(1, dt))
            check(fn(dt, "gecon")(h, 301, n, dA.p, n, an.p, rc.p), "gecon")
            sync("gecon")
            got = float(rc.get()[0])
            d = abs(got - ref) / ref
            ok = d <= 1e-3
            nbad += not ok
            print(f"{'ok   ' if ok else 'WRONG'} gecon {dt.__name__} n={n}: rcond {got:.6e}, LAPACK {ref:.6e}, "
                  f"relative difference {d:.2e}", flush=True)
            for x in (dA, an, rc):
                x.free()
    return 1 if nbad else 0


mode = sys.argv[1]
if mode == "linalg":
    sys.exit(linalg(int(sys.argv[2]) if len(sys.argv) > 2 else 257))
if mode == "eigh":
    sys.exit(eigh_loop(*(int(x) for x in sys.argv[2:5])))
if mode == "gecon":
    sys.exit(gecon())
sys.exit(f"unknown mode {mode}")
