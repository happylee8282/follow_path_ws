"""(parallel columns) Lawson-Hanson NNLS (column-major, classic LH 1974 / pre-1.12 scipy __nnls.f structure) in numba. prof_r15 copy only.

Same algorithm family as scipy <= 1.11 (Fortran) and scipy >= 1.16 (_slsqplib), i.e. what the SG Mac (scipy 1.17.1) runs.
Not bit-identical to scipy 1.15.3's Cython nnls (C-order rewrite). nnls(A, b, maxiter) -> (x, rnorm).
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(cache=True)
def _h12_construct(a, col, lpivot, l1, m):
    """mode 1: build the Householder vector in column `col` of a (rows lpivot.., l1..m-1). returns (up, ok)."""
    if lpivot < 0 or lpivot >= l1 or l1 >= m:        # H12: 0>=LPIVOT .or. LPIVOT>=L1 .or. L1>M -> no-op
        return 0.0, True
    cl = abs(a[lpivot, col])
    for j in range(l1, m):
        cl = max(abs(a[j, col]), cl)
    if cl <= 0.0:
        return 0.0, False
    clinv = 1.0 / cl
    sm = (a[lpivot, col] * clinv) ** 2
    for j in range(l1, m):
        sm += (a[j, col] * clinv) ** 2
    cl = cl * np.sqrt(sm)
    if a[lpivot, col] > 0.0:
        cl = -cl
    up = a[lpivot, col] - cl
    a[lpivot, col] = cl
    return up, True


@njit(cache=True)
def _h12_apply_col(a, ucol, lpivot, l1, m, up, c, ccol):
    """mode 2: apply I + u u^T / b to column ccol of c (u stored in column ucol of a, pivot element up)."""
    if lpivot < 0 or lpivot >= l1 or l1 >= m:
        return
    cl = abs(a[lpivot, ucol])
    if cl <= 0.0:
        return
    b = up * a[lpivot, ucol]
    if b >= 0.0:
        return
    b = 1.0 / b
    sm = c[lpivot, ccol] * up
    for i in range(l1, m):
        sm += c[i, ccol] * a[i, ucol]
    if sm != 0.0:
        sm *= b
        c[lpivot, ccol] += sm * up
        for i in range(l1, m):
            c[i, ccol] += sm * a[i, ucol]


@njit(cache=True)
def _h12_apply_vec(a, ucol, lpivot, l1, m, up, v):
    if lpivot < 0 or lpivot >= l1 or l1 >= m:
        return
    cl = abs(a[lpivot, ucol])
    if cl <= 0.0:
        return
    b = up * a[lpivot, ucol]
    if b >= 0.0:
        return
    b = 1.0 / b
    sm = v[lpivot] * up
    for i in range(l1, m):
        sm += v[i] * a[i, ucol]
    if sm != 0.0:
        sm *= b
        v[lpivot] += sm * up
        for i in range(l1, m):
            v[i] += sm * a[i, ucol]


@njit(cache=True)
def _g1(a, b):
    if abs(a) > abs(b):
        xr = b / a
        yr = np.sqrt(1.0 + xr * xr)
        cterm = (1.0 / yr) if a >= 0 else -(1.0 / yr)
        sterm = cterm * xr
        return cterm, sterm, abs(a) * yr
    if b != 0.0:
        xr = a / b
        yr = np.sqrt(1.0 + xr * xr)
        sterm = (1.0 / yr) if b >= 0 else -(1.0 / yr)
        cterm = sterm * xr
        return cterm, sterm, abs(b) * yr
    return 0.0, 1.0, 0.0


@njit(cache=True)
def _solve_tri(a, zz, index, nsetp):
    jj = 0
    for l in range(nsetp):
        ip = nsetp - 1 - l
        if l != 0:
            for ii in range(ip + 1):
                zz[ii] -= a[ii, jj] * zz[ip + 1]
        jj = index[ip]
        zz[ip] /= a[ip, jj]


@njit(cache=True, parallel=True)
def _nnls(a, b, maxiter):
    m, n = a.shape
    factor = 0.01
    x = np.zeros(n)
    w = np.zeros(n)
    zz = np.zeros(m)
    index = np.arange(n)
    iz1, iz2, nsetp, npp1 = 0, n - 1, 0, 0
    it = 0
    mode = 1
    while True:
        # main loop
        if iz1 > iz2 or nsetp >= m:
            break
        for iz in prange(iz1, iz2 + 1):
            j = index[iz]
            sm = 0.0
            for l in range(npp1, m):
                sm += a[l, j] * b[l]
            w[j] = sm
        found = False
        while True:
            wmax = 0.0
            izmax = -1
            for iz in range(iz1, iz2 + 1):
                j = index[iz]
                if w[j] > wmax:
                    wmax = w[j]
                    izmax = iz
            if wmax <= 0.0:
                break
            iz = izmax
            j = index[iz]
            asave = a[npp1, j]
            up, ok = _h12_construct(a, j, npp1, npp1 + 1, m)
            unorm = 0.0
            for l in range(nsetp):
                unorm += a[l, j] ** 2
            unorm = np.sqrt(unorm)
            if ok and ((unorm + abs(a[npp1, j]) * factor) - unorm) > 0.0:
                for l in range(m):
                    zz[l] = b[l]
                _h12_apply_vec(a, j, npp1, npp1 + 1, m, up, zz)
                ztest = zz[npp1] / a[npp1, j]
                if ztest > 0.0:
                    found = True
                    break
            a[npp1, j] = asave
            w[j] = 0.0
        if not found:
            break
        for l in range(m):
            b[l] = zz[l]
        index[iz] = index[iz1]
        index[iz1] = j
        iz1 += 1
        nsetp = npp1 + 1
        npp1 += 1
        if iz1 <= iz2:
            for jz in prange(iz1, iz2 + 1):
                jjc = index[jz]
                _h12_apply_col(a, j, nsetp - 1, npp1, m, up, a, jjc)
        if nsetp != m:
            for l in range(npp1, m):
                a[l, j] = 0.0
        w[j] = 0.0
        _solve_tri(a, zz, index, nsetp)
        # secondary loop
        while True:
            it += 1
            if it > maxiter:
                mode = 3
                break
            alpha = 2.0
            jj = -1
            for ip in range(nsetp):
                l = index[ip]
                if zz[ip] <= 0.0:
                    t = -x[l] / (zz[ip] - x[l])
                    if alpha > t:
                        alpha = t
                        jj = ip
            if alpha == 2.0:
                break
            for ip in range(nsetp):
                l = index[ip]
                x[l] = x[l] + alpha * (zz[ip] - x[l])
            i = index[jj]
            while True:
                x[i] = 0.0
                if jj != nsetp - 1:
                    for jq in range(jj + 1, nsetp):
                        ii = index[jq]
                        index[jq - 1] = ii
                        cc, ss, sig = _g1(a[jq - 1, ii], a[jq, ii])
                        a[jq - 1, ii] = sig
                        a[jq, ii] = 0.0
                        for l in prange(n):
                            if l != ii:
                                temp = a[jq - 1, l]
                                a[jq - 1, l] = cc * temp + ss * a[jq, l]
                                a[jq, l] = -ss * temp + cc * a[jq, l]
                        temp = b[jq - 1]
                        b[jq - 1] = cc * temp + ss * b[jq]
                        b[jq] = -ss * temp + cc * b[jq]
                npp1 = nsetp - 1
                nsetp -= 1
                iz1 -= 1
                index[iz1] = i
                again = False
                for jq in range(nsetp):
                    i2 = index[jq]
                    if x[i2] <= 0.0:
                        i = i2
                        jj = jq
                        again = True
                        break
                if not again:
                    break
            for l in range(m):
                zz[l] = b[l]
            _solve_tri(a, zz, index, nsetp)
        if mode == 3:
            break
        for ip in range(nsetp):
            x[index[ip]] = zz[ip]
    sm = 0.0
    for l in range(npp1, m):
        sm += b[l] ** 2
    return x, np.sqrt(sm), mode


def nnls(A, b, maxiter=None):
    A = np.array(A, dtype=np.float64, order="F", copy=True)
    b = np.array(b, dtype=np.float64, copy=True)
    x, rn, mode = _nnls(A, b, int(maxiter or 3 * A.shape[1]))
    if mode == 3:
        raise RuntimeError("Maximum number of iterations reached.")
    return x, rn
