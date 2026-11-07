"""nnls_nb -- R15 exact speedup (plan step 2, R15A flag nnb): scipy 1.15.3's scipy.optimize.nnls (_cython_nnls._nnls, Lawson-Hanson,
the core of SG's LDP/QP contact_rigid.ldp_qp / r15fast.ldp_prune) ported statement by statement to numba. ~4.6-5x faster than scipy
(Python-level overhead per column step); bit-identical on the pinned stack.

Exactness design: every floating-point operation is either
  - the SAME LAPACK/BLAS routine scipy's Cython calls (dlarfgp, dlarf, dlartgp, dnrm2 through the scipy.linalg.cython_lapack /
    cython_blas function pointers, same arguments, same buffer layout), or
  - the SAME numpy BLAS call numpy's matmul makes for scipy's `w[inds[iz1:]] = b[nrow:] @ A[nrow:, inds[iz1:]]` (the fancy-indexed
    operand is F-ordered -> cblas_dgemv(ColMajor, Trans, k, p, 1, S, k, b, 1, 0, y, 1); p == 1 -> 0. + cblas_ddot (numpy's dot loop);
    k == 1 -> 0 + b*s (numpy's no-BLAS matmul loop)), from numpy's own bundled OpenBLAS (the same loaded library instance), or
  - scalar IEEE operations written in the same order as the Cython/C source (numba without fastmath: no FMA contraction; the scipy
    wheels' _cython_nnls has no FMA on x86-64 nor aarch64; work_cloud/r15ex/nnls/check_fma.py counts them in this module's code).
mode=1: the w-product line runs in numba objmode with scipy's identical numpy expression (reference variant for the tests).

Guards (sgfast.r15a.core.install_nnls, every start): scipy == SCIPY_PIN, then self_test() -- this module against scipy's own
scipy.optimize._nnls.nnls, bitwise (x, rnorm, inputs untouched), on embedded problems that must reach the gemv, p == 1 ddot, k == 1,
dependent-column and Givens-removal paths (PATHS_REQUIRED), plus the maxiter error -- otherwise scipy's nnls stays, reason logged.
The numba code holds ctypes function pointers, so numba cannot cache it on disk (~4 s compile per process): sgfast.server workers
compile it and run the self-test in their init (warm(); the module is in sgfast.server.KEEP_PREFIX, kept across jobs).
Tests: work_cloud/r15ex/nnls/ (check_all.sh: FMA count, recorded SG calls, synthetic problems; test_install.py: the guards).
"""
import ctypes
import glob
import os
import time

import numba as nb
import numpy as np
from numba.extending import get_cython_function_address as _gcfa

SCIPY_PIN = "1.15.3"         # the scipy release whose _cython_nnls this is a port of (core.install_nnls refuses any other)

_vp = ctypes.c_void_p
_dlarfgp = ctypes.CFUNCTYPE(None, _vp, _vp, _vp, _vp, _vp)(_gcfa("scipy.linalg.cython_lapack", "dlarfgp"))
_dlarf = ctypes.CFUNCTYPE(None, _vp, _vp, _vp, _vp, _vp, _vp, _vp, _vp, _vp)(_gcfa("scipy.linalg.cython_lapack", "dlarf"))
_dlartgp = ctypes.CFUNCTYPE(None, _vp, _vp, _vp, _vp, _vp)(_gcfa("scipy.linalg.cython_lapack", "dlartgp"))
_dnrm2 = ctypes.CFUNCTYPE(ctypes.c_double, _vp, _vp, _vp)(_gcfa("scipy.linalg.cython_blas", "dnrm2"))


def _numpy_blas():
    """(library path, dgemv address, ddot address, BLAS integer type) of the OpenBLAS numpy's matmul calls (numpy.libs; scipy_openblas64_
    ILP64 symbols in the numpy 2 wheels). ctypes.CDLL on the already loaded file returns numpy's own library instance."""
    d = os.path.join(os.path.dirname(np.__file__), os.pardir, "numpy.libs")
    libs = sorted(glob.glob(os.path.join(d, "libscipy_openblas64_*.so*"))) + sorted(glob.glob(os.path.join(d, "libopenblas*.so*")))
    for p in libs:
        lib = ctypes.CDLL(os.path.abspath(p))
        for pre in ("scipy_cblas_", "cblas_"):
            for suf in ("64_", ""):
                try:
                    gv, dt = getattr(lib, pre + "dgemv" + suf), getattr(lib, pre + "ddot" + suf)
                    return p, ctypes.cast(gv, _vp).value, ctypes.cast(dt, _vp).value, (ctypes.c_int64 if suf else ctypes.c_int)
                except AttributeError:
                    pass
    raise RuntimeError(f"numpy's BLAS (cblas_dgemv / cblas_ddot) not found in {os.path.abspath(d)}")


NP_BLAS, _gv_addr, _dot_addr, _i64 = _numpy_blas()
_cgemv = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_int, _i64, _i64, ctypes.c_double, _vp, _i64, _vp, _i64, ctypes.c_double, _vp, _i64)(_gv_addr)
_cdot = ctypes.CFUNCTYPE(ctypes.c_double, _i64, _vp, _i64, _vp, _i64)(_dot_addr)

# numba: no fastmath (no FMA contraction, IEEE order as written); cache=False: the ctypes pointers above are compiled in as constants
# ("dynamic globals"), which numba never caches on disk (it would only warn).


@nb.njit(cache=False)
def _w_direct(A, b, inds, w, nrow, iz1, S, y):
    m, n = A.shape
    k = m - nrow
    p = n - iz1
    if p == 1:
        col = inds[iz1]
        for r in range(k):
            S[r] = A[nrow + r, col]
        w[col] = 0. + _cdot(k, b[nrow:].ctypes, 1, S.ctypes, 1)
    elif k == 1:
        bb = b[nrow]
        for c in range(p):
            col = inds[iz1 + c]
            v = 0.0
            v += bb * A[nrow, col]
            w[col] = v
    else:
        for c in range(p):                 # F-order gather (numpy's fancy-index result layout)
            col = inds[iz1 + c]
            base = c * k
            for r in range(k):
                S[base + r] = A[nrow + r, col]
        _cgemv(102, 112, k, p, 1.0, S.ctypes, k, b[nrow:].ctypes, 1, 0.0, y.ctypes, 1)
        for c in range(p):
            w[inds[iz1 + c]] = y[c]


def _w_obj_py(A, b, inds, w, nrow, iz1):
    w[inds[iz1:]] = b[nrow:] @ A[nrow:, inds[iz1:]]


@nb.njit(cache=False)
def _core(A, b, maxiter, mode, w, work, x, zz, inds, S, y, ib, db, side, st):
    # st (path coverage): [0] w-gemv [1] w-ddot(p==1) [2] w-k==1 [3] ztest reject [4] dependence reject [5] accepted cols
    #                     [6] inner-loop removals (Givens path) [7] noise removals
    m, n = A.shape
    iz1 = 0
    nsetp = 0
    nrow = 0
    iteration = 0
    izmax = 0
    jj = 0
    skip = False
    # ib: [0]=tmpint [1]=one [2]=nsetp(for dnrm2) [3]=n(incx)   db: [0]=tau [1]=tmp(dlarf work) [2]=cc [3]=ss
    ib[1] = 1
    ib[3] = n
    while (iz1 < n) and (nsetp < m):
        if skip:
            skip = False
        else:
            if n - iz1 == 1:
                st[1] += 1
            elif m - nrow == 1:
                st[2] += 1
            else:
                st[0] += 1
            if mode == 0:
                _w_direct(A, b, inds, w, nrow, iz1, S, y)
            else:
                with nb.objmode():
                    _w_obj_py(A, b, inds, w, nrow, iz1)
        wmax = 0.0
        for col in range(iz1, n):
            j = inds[col]
            if w[j] > wmax:
                wmax = w[j]
                izmax = col
        iz = izmax
        j = inds[iz]
        if wmax <= 0.0:
            break
        for r in range(nrow, m):
            work[r] = A[r, j]
        ib[0] = m - nrow
        _dlarfgp(ib[0:].ctypes, work[nrow:].ctypes, work[nrow + 1:].ctypes, ib[1:].ctypes, db[0:].ctypes)
        beta = work[nrow]
        work[nrow] = 1.
        unorm = 0.0
        if nsetp > 0:
            ib[2] = nsetp
            unorm = _dnrm2(ib[2:].ctypes, A[0, j:].ctypes, ib[3:].ctypes)
        if ((unorm + abs(beta) * 0.01) - unorm) > 0.0:
            for r in range(m):
                zz[r] = b[r]
            _dlarf(side.ctypes, ib[0:].ctypes, ib[1:].ctypes, work[nrow:].ctypes, ib[1:].ctypes, db[0:].ctypes,
                   zz[nrow:].ctypes, ib[0:].ctypes, db[1:].ctypes)
            ztest = zz[nrow] / beta
            if ztest <= 0.0:
                st[3] += 1
                w[j] = 0.0
                skip = True
                continue
        else:
            st[4] += 1
            w[j] = 0.0
            skip = True
            continue
        st[5] += 1
        A[nrow, j] = beta
        for r in range(m):
            b[r] = zz[r]
        inds[iz] = inds[iz1]
        inds[iz1] = j
        iz1 += 1
        nsetp += 1
        if iz1 < n:
            for cc_ in range(iz1, n):
                col = inds[cc_]
                for r in range(nrow, m):
                    zz[r] = A[r, col]
                _dlarf(side.ctypes, ib[0:].ctypes, ib[1:].ctypes, work[nrow:].ctypes, ib[1:].ctypes, db[0:].ctypes,
                       zz[nrow:].ctypes, ib[0:].ctypes, db[1:].ctypes)
                for r in range(nrow, m):
                    A[r, col] = zz[r]
        nrow += 1
        if nsetp < m - 1:
            for r in range(nrow, m):
                A[r, j] = 0.0
        w[j] = 0.0
        # triangular solve -> zz
        for r in range(m):
            zz[r] = b[r]
        for k in range(nsetp):
            ip = nsetp - k - 1
            if k != 0:
                for ii in range(ip + 1):
                    zz[ii] -= A[ii, jj] * zz[ip + 1]
            jj = inds[ip]
            zz[ip] /= A[ip, jj]
        while True:
            iteration += 1
            if iteration == maxiter:
                return -1, nrow
            alpha = 2.0
            for ip in range(nsetp):
                k = inds[ip]
                if zz[ip] <= 0.0:
                    T = -x[k] / (zz[ip] - x[k])
                    if alpha > T:
                        alpha = T
                        jj = ip
            if alpha == 2.0:
                break
            oma = 1 - alpha
            for ip in range(nsetp):                  # x[inds[:nsetp]] *= 1 - alpha
                k = inds[ip]
                x[k] = x[k] * oma
            for ip in range(nsetp):                  # x[inds[:nsetp]] += alpha*zz[:nsetp]  (temp = alpha*zz, then add)
                t = alpha * zz[ip]
                k = inds[ip]
                x[k] = x[k] + t
            i = inds[jj]
            st[6] += 1
            while True:
                x[i] = 0.0
                if jj != nsetp:
                    jj += 1
                    for j in range(jj, nsetp):
                        ii = inds[j]
                        inds[j - 1] = ii
                        _dlartgp(A[j - 1, ii:].ctypes, A[j, ii:].ctypes, db[2:].ctypes, db[3:].ctypes, A[j - 1, ii:].ctypes)
                        cc = db[2]
                        ss = db[3]
                        A[j, ii] = 0.0
                        for col in range(n):
                            if col != ii:
                                tmp = A[j - 1, col]
                                A[j - 1, col] = cc * tmp + ss * A[j, col]
                                A[j, col] = -ss * tmp + cc * A[j, col]
                        tmp = b[j - 1]
                        b[j - 1] = cc * tmp + ss * b[j]
                        b[j] = -ss * tmp + cc * b[j]
                nrow -= 1
                nsetp -= 1
                iz1 -= 1
                inds[iz1] = i
                brk = False
                q = 0
                while q < nsetp:                    # for jj in range(nsetp): ... break / else: break
                    jj = q
                    i = inds[jj]
                    if x[i] <= 0.0:
                        st[7] += 1
                        brk = True
                        break
                    q += 1
                if not brk:
                    break
            for r in range(m):
                zz[r] = b[r]
            for k in range(nsetp):
                ip = nsetp - k - 1
                if k != 0:
                    for ii in range(ip + 1):
                        zz[ii] -= A[ii, jj] * zz[ip + 1]
                jj = inds[ip]
                zz[ip] /= A[ip, jj]
        for ip in range(nsetp):
            x[inds[ip]] = zz[ip]
    return 0, nrow


MAXITER_MSG = "Maximum number of iterations reached."           # scipy 1.15.3's RuntimeError text
STATS = np.zeros(8, np.int64)       # path coverage counters (all calls of this process), see _core
PATHS = ("gemv", "ddot_p1", "k1", "ztest_reject", "dep_reject", "accepted", "removals", "noise_removals")
# the self-test must reach these: the three w-product variants (numpy BLAS dgemv / ddot, the k == 1 loop), the dependent-column
# rejection, column acceptance (dlarfgp / dlarf / dnrm2) and the Givens removal (dlartgp). ztest_reject is reached by about half of
# the orthogonal-b problems (rounding-noise signs, so platform dependent) and noise_removals (a second coordinate hitting 0 in the
# same interpolation step) by none of 3000 synthetic, ~4500 constructed or the 99 recorded SG calls: both are reported only.
PATHS_REQUIRED = ("gemv", "ddot_p1", "k1", "dep_reject", "accepted", "removals")


def nnls(A, b, maxiter=None, *, atol=None, mode=0):
    """drop-in for scipy.optimize.nnls (scipy 1.15.3; atol ignored as in scipy 1.15.3, which does not pass it to _nnls). The inputs are
    not modified (scipy copies them too)."""
    A = np.asarray_chkfinite(A, dtype=np.float64, order='C')
    b = np.asarray_chkfinite(b, dtype=np.float64)
    if len(A.shape) != 2:
        raise ValueError("Expected a two-dimensional array (matrix)" + f", but the shape of A is {A.shape}")
    if len(b.shape) != 1:
        raise ValueError("Expected a one-dimensional array (vector)" + f", but the shape of b is {b.shape}")
    m, n = A.shape
    if m != b.shape[0]:
        raise ValueError("Incompatible dimensions. The first dimension of " + f"A is {m}, while the shape of b is {(b.shape[0], )}")
    if not maxiter:
        maxiter = 3 * n
    A = A.copy(order='C')
    b = b.copy()
    w = np.empty(n)
    work = np.empty(m + 1)
    x = np.zeros(n)
    zz = np.empty(m)
    inds = np.arange(0, n, 1, dtype=np.int32)
    S = np.empty(max(m * n, 1))
    y = np.empty(n)
    ib = np.zeros(4, np.int32)
    db = np.zeros(4)
    side = np.frombuffer(b"L\0", dtype=np.uint8).copy()
    info, nrow = _core(A, b, int(maxiter), int(mode), w, work, x, zz, inds, S, y, ib, db, side, STATS)
    if info == -1:
        raise RuntimeError(MAXITER_MSG)
    return x, np.linalg.norm(b[nrow:])


# ============================================================================= install guard: bitwise self-test against scipy
def selftest_problems():
    """the embedded self-test problems [(A, b, maxiter)], generated deterministically (legacy RandomState: the same numbers on every
    platform): the kinds of work_cloud/r15ex/nnls/test_synth.py (random; n < m -> p == 1 ddot path; duplicated / scaled columns ->
    dependent-column rejections; LDP-like [Ez.T; f], e = [0, .., 0, 1] as contact_rigid.ldp_qp builds them; nonnegative data;
    badly scaled columns), b orthogonal to range(A) (z-test rejections), b in the positive cone of a tall A (every column enters: the
    p == 1 ddot path) and three ldp_qp-sized problems (85 x 160..700: numpy's dgemv above OpenBLAS's threading threshold)."""
    rs = np.random.RandomState(20261103)
    out = []
    for trial in range(72):
        kind = trial % 6
        m = rs.randint(2, 40)
        n = rs.randint(1, 120)
        if kind == 0:
            A = rs.randn(m, n); b = rs.randn(m)
        elif kind == 1:
            n = rs.randint(1, m + 1); A = rs.randn(m, n); b = rs.randn(m)
        elif kind == 2:
            B = rs.randn(m, max(1, n // 3)); A = np.c_[B, B * 2.0, B[:, ::-1] + 1e-13 * rs.randn(m, B.shape[1])]; b = rs.randn(m)
        elif kind == 3:
            Ez = rs.randn(n, m - 1); Ez /= np.linalg.norm(Ez, axis=1)[:, None]; f = rs.randn(n)
            A = np.vstack([Ez.T, f[None, :]]); b = np.zeros(m); b[-1] = 1.0
        elif kind == 4:
            A = np.abs(rs.randn(m, n)); b = np.abs(rs.randn(m))
        else:
            A = rs.randn(m, n) * 10.0 ** rs.randint(-8, 8, size=n)[None, :]; b = rs.randn(m)
        out.append((A, b, 50 * A.shape[1] if kind == 3 else None))
    for trial in range(12):                  # b orthogonal to range(A): w = A'b is rounding noise -> z-test rejections (about half)
        m = rs.randint(8, 40); n = rs.randint(2, m - 1)
        A = rs.randn(m, n); b = rs.randn(m)
        Q, _ = np.linalg.qr(A); b = b - Q @ (Q.T @ b)
        out.append((A, b, None))
    for trial in range(6):                   # tall, b in the positive cone: every column enters -> the last one by the p == 1 ddot
        m = rs.randint(10, 40); n = rs.randint(2, m // 2)
        A = rs.randn(m, n); b = A @ (0.5 + rs.rand(n)) + 1e-3 * rs.randn(m)
        out.append((A, b, None))
    for rows in (160, 400, 700):
        nv = 84
        Ez = rs.randn(rows, nv); Ez /= np.linalg.norm(Ez, axis=1)[:, None]; f = rs.randn(rows) - 0.5
        A = np.vstack([Ez.T, f[None, :]]); b = np.zeros(nv + 1); b[-1] = 1.0
        out.append((A, b, 50 * rows))
    return out


def _bits(v):
    return np.ascontiguousarray(np.asarray(v, dtype=np.float64)).reshape(-1).view(np.int64)


_SELFTEST = None


def self_test(force=False):
    """bitwise check of this port against scipy's own nnls (scipy.optimize._nnls.nnls, never the possibly patched
    scipy.optimize.nnls) on selftest_problems(), plus the maxiter error on one problem; the first call compiles. Cached per process
    (force=True reruns it). Returns dict(ok, reason, problems, diffs, paths: {path: count}, s, blas)."""
    global _SELFTEST
    if _SELFTEST is not None and not force:
        return _SELFTEST
    from scipy.optimize._nnls import nnls as nnls_scipy
    t0 = time.perf_counter()
    res = dict(ok=False, reason="", problems=0, diffs=0, paths={}, s=0.0, blas=os.path.basename(NP_BLAS))
    try:
        P = selftest_problems()
        st0 = STATS.copy()
        first = None
        for i, (A, b, mi) in enumerate(P):
            A0, b0 = A.copy(), b.copy()
            out = []
            for f in (nnls_scipy, nnls):
                try:
                    out.append(f(A, b, maxiter=mi))
                except RuntimeError as e:                          # maxiter reached: equal only if both raise it; anything else
                    if str(e) != MAXITER_MSG:                      # aborts the self-test ('self-test raised ...')
                        raise
                    out.append(str(e))
            (s_, d_) = out
            if isinstance(s_, str) or isinstance(d_, str):
                same, why = s_ == d_, f"scipy {s_ if isinstance(s_, str) else 'ok'!r}, port {d_ if isinstance(d_, str) else 'ok'!r}"
            else:
                (xs, rs_), (xd, rd) = s_, d_
                same = xd.shape == xs.shape and np.array_equal(_bits(xs), _bits(xd)) and np.array_equal(_bits(rs_), _bits(rd))
                why = f"max |x - x_scipy| {float(np.abs(xs - xd).max()) if xs.shape == xd.shape else 'shape'}"
            same = same and np.array_equal(_bits(A), _bits(A0)) and np.array_equal(_bits(b), _bits(b0))     # inputs untouched
            if not same:
                res["diffs"] += 1
                if first is None:
                    first = f"problem {i} {A.shape}: {why}"
        res["problems"] = len(P)
        cov = STATS - st0
        res["paths"] = {k: int(v) for k, v in zip(PATHS, cov)}
        A, b, _ = P[0]                                                  # maxiter reached: both raise the same RuntimeError
        errs = []
        for f in (nnls_scipy, nnls):
            try:
                f(A, b, maxiter=1)
                errs.append(None)
            except RuntimeError as e:
                errs.append(str(e))
        if res["diffs"]:
            res["reason"] = f"self-test: {res['diffs']} of {len(P)} problems differ from scipy bitwise (first: {first})"
        elif errs[0] is None or errs[0] != errs[1]:
            res["reason"] = f"self-test: maxiter error differs (scipy {errs[0]!r}, port {errs[1]!r})"
        elif not all(res["paths"][k] for k in PATHS_REQUIRED):
            res["reason"] = f"self-test: code paths not covered {[k for k in PATHS_REQUIRED if not res['paths'][k]]}"
        else:
            res["ok"] = True
            res["reason"] = (f"self-test: {len(P)} problems bitwise == scipy, paths {res['paths']}"
                             f" (required {','.join(PATHS_REQUIRED)})")
    except Exception as e:  # noqa: BLE001                         # e.g. a numba compile error on a new platform: scipy stays
        res["reason"] = f"self-test raised {e!r}"
    res["s"] = time.perf_counter() - t0
    _SELFTEST = res
    return res


def warm():
    """sgfast.server._Worker.__init__ (flag nnb): compile the port and run the self-test once per worker (cached for its jobs'
    core.install_nnls). Returns {'nnls_nb_s': seconds, 'nnls_nb_ok': 1.0 / 0.0}."""
    t = time.perf_counter()
    r = self_test()
    return {"nnls_nb_s": time.perf_counter() - t, "nnls_nb_ok": 1.0 if r["ok"] else 0.0}
