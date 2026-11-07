"""ctie -- canonical tie-breaking for SG's R15 data term (r15a flag 'ctie').

Why: SG's data term takes, per scan point, the closest triangle of the deformed CAD body and uses that triangle's normal for the
point-to-plane residual. When the closest point lies on an edge or a vertex shared by several triangles (5.5 % of the COVER_REAR
dev points), every adjacent triangle is equally close and the normal -- hence p2pl -- depends on which one the BVH returns. Embree
picks one by traversal order, so the pick changes with the BVH (Embree version, a cropped BVH, the GPU), and SG's flat-valley SQP
amplifies it (phase2/phase1_gpu.json: 'the blocker is tie-breaking'; Mac vs Jetson R15 differ by up to 1.49 mm on path1).

What: a wrapper around any closest-point engine (Embree full mesh, r15fast 'crop', r15a GPU) that makes the result a function of
the geometry only:
  1. the engine's triangle t0 is kept as the candidate seed; when its barycentric coordinates put the hit within TIE_BARY of an
     edge or a vertex, the candidates are t0 plus all triangles incident to the 2 edge vertices / the 1 vertex the hit is near
     (over WELDED vertices: the STEP tessellation duplicates the vertices of BREP edges, and the sharp-edge ties are the ones
     that matter), else t0 alone;
  2. every candidate's exact closest point is computed in float64 (Ericson, r15a.core.closest_tri64) from the deformed vertices;
  3. the winner is the candidate with the smallest float64 distance (exactly equal values: lowest triangle id); when it differs
     from the engine's triangle, a second 1-ring search from the winner (so that the result does not depend on which adjacent
     triangle the engine returned);
  4. points, barycentric uvs and (float64, normalized) face normals are recomputed from the winner for EVERY query point, so the
     outputs do not depend on the engine's float32 arithmetic either.
The query points are the float32 points the engine receives (as in SG: CadScene.closest sends X as float32).
Result: the same (T, c) gives the same data term with any engine (up to an engine returning a non-adjacent triangle as closest,
i.e. two separate surface patches within float32 precision of each other).
This is NOT bit-identical to SG (SG's pick is Embree's arbitrary one): it is a deterministic member of SG's tie-breaking family.
"""
from __future__ import annotations

import os
import time

import numpy as np

TIE_BARY = 1e-3          # barycentric coordinate below which a hit counts as near an edge / a vertex (1-ring search)
TIE_EPS = 0.0            # mm: exact float64 argmin; equal values -> lowest triangle id (candidates are sorted by id)
STATS = {}
USE_NUMBA = True         # canonical_nb (bit-identical to canonical(), tested in work_cloud/ctie/t_nb.py); False = numpy version


def _st(k, v=1):
    STATS[k] = STATS.get(k, 0) + v


class _NA:
    """minimal stand-in for an open3d.core.Tensor result (SG only calls .numpy())."""

    __slots__ = ("a",)

    def __init__(self, a):
        self.a = a

    def numpy(self):
        return self.a


WELD_TOL = 1e-6          # mm: CAD vertices closer than this are one vertex for the adjacency (STEP meshes duplicate BREP-edge vertices)


def weld_ids(V0, tol=WELD_TOL):
    """welded vertex id per vertex (positions rounded to tol in the undeformed CAD frame; the lift field is a function of the
    position, so coincident vertices stay coincident under any c)."""
    key = np.round(V0 / tol).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    return inv.reshape(-1)


def vertex_triangles(Tri, nV, wid=None):
    """CSR (welded) vertex -> incident triangles. Returns (ptr, idx, wid); Tri indices are mapped through wid when given."""
    if wid is not None:
        Tri = wid[Tri]
        nV = int(wid.max()) + 1
    t = np.repeat(np.arange(len(Tri)), 3)
    v = Tri.reshape(-1)
    order = np.argsort(v, kind="stable")
    ptr = np.zeros(nV + 1, np.int64)
    np.add.at(ptr, v + 1, 1)
    return np.cumsum(ptr), t[order], Tri


def _ring(prim, ptr, idx, TriW):
    """per hit: sorted unique triangles incident to the 3 (welded) vertices of prim (padded with -1). Returns (n, K) int64."""
    vs = TriW[prim]                                                 # (n, 3) welded vertex ids
    cnt = ptr[vs + 1] - ptr[vs]                                     # (n, 3)
    K = int(cnt.sum(1).max()) if len(prim) else 0
    out = np.full((len(prim), K), -1, np.int64)
    pos = np.zeros(len(prim), np.int64)
    for j in range(3):
        c = cnt[:, j]
        m = int(c.max()) if len(c) else 0
        for k in range(m):
            has = k < c
            out[np.nonzero(has)[0], pos[has] + k] = idx[ptr[vs[has, j]] + k]
        pos += c
    out = np.sort(np.where(out < 0, np.iinfo(np.int64).max, out), axis=1)
    dup = np.zeros_like(out, bool)
    dup[:, 1:] = out[:, 1:] == out[:, :-1]
    out[dup] = np.iinfo(np.int64).max
    out = np.sort(out, axis=1)
    out[out == np.iinfo(np.int64).max] = -1
    return out


def vertex_rings(ptr, idx):
    """(nVw, Kv) int32: per welded vertex its incident triangles, -1 padded (topology only, once per body)."""
    deg = np.diff(ptr)
    nV, K = len(deg), int(deg.max())
    out = np.full((nV, K), -1, np.int32)
    row = np.repeat(np.arange(nV), deg)
    pos = np.arange(len(idx)) - np.repeat(ptr[:-1], deg)
    out[row, pos] = idx
    return out


def _ring_argmin(Xs, seed, bary, Vd, Tri, adj):
    """exact float64 closest triangle among the triangles incident to the seed's vertices that the hit is near (bary >= TIE_BARY:
    2 vertices = near an edge, 1 = near a vertex); exactly equal distances -> lowest triangle id. Only valid (point, triangle)
    pairs are evaluated. Returns (winner, its barycentrics (w0, w1, w2), n_rows_with_exact_ties)."""
    from sgfast.r15a.core import closest_tri64
    TriW, VR = adj[2], adj[3]
    m = len(seed)
    vsel = np.where(bary >= TIE_BARY, TriW[seed], -1)               # (m, 3) welded vertex ids or -1
    C = np.where(vsel[:, :, None] >= 0, VR[np.maximum(vsel, 0)], -1).reshape(m, -1)   # (m, 3*Kv)
    C = np.c_[seed[:, None].astype(C.dtype), C]                     # the seed itself is always a candidate
    rr, kk = np.nonzero(C >= 0)                                     # row-major -> rows ascending
    cf = C[rr, kk].astype(np.int64)
    T = Tri[cf]
    Q, w1, w2 = closest_tri64(Xs[rr], Vd[T[:, 0]], Vd[T[:, 1]], Vd[T[:, 2]])
    d = np.sqrt(((Xs[rr] - Q) ** 2).sum(1))
    starts = np.r_[0, np.nonzero(np.diff(rr))[0] + 1]
    dmin = np.minimum.reduceat(d, starts)
    isd = d <= dmin[rr] + TIE_EPS
    big = np.iinfo(np.int64).max
    win = np.minimum.reduceat(np.where(isd, cf, big), starts)
    nties = np.add.reduceat((isd & (cf != win[rr])).astype(np.int64), starts)
    sel = isd & (cf == win[rr])                                     # first entry of the winner per row
    first = np.r_[True, rr[1:] != rr[:-1]]
    j = np.nonzero(sel)[0]
    j = j[np.r_[True, rr[j][1:] != rr[j][:-1]]]
    wb = np.c_[1.0 - w1[j] - w2[j], w1[j], w2[j]]
    return win, wb, int((nties > 0).sum())


def canonical(X, Vd, Tri, prim, uv, adj):
    """canonical closest triangle + float64 closest point / uv / normal for query points X (float64 values of the float32 queries)."""
    from sgfast.r15a.core import closest_tri64
    prim = prim.astype(np.int64).copy()
    w0 = 1.0 - uv[:, 0] - uv[:, 1]
    tie = np.minimum(np.minimum(uv[:, 0], uv[:, 1]), w0) < TIE_BARY
    it = np.nonzero(tie)[0]
    _st("queries", len(X))
    _st("tie_candidates_pts", len(it))
    if len(it):
        b0 = np.c_[w0[it], uv[it, 0], uv[it, 1]]
        win, wb, nt = _ring_argmin(X[it], prim[it], b0, Vd, Tri, adj)
        # second pass from the winner (with the winner's exact barycentrics): makes the result independent of which nearby
        # triangle the engine returned (the winner contains the closest point, so its near-vertex rings hold every tie)
        again = np.nonzero(win != prim[it])[0]
        if len(again):
            w2, _, _ = _ring_argmin(X[it][again], win[again], wb[again], Vd, Tri, adj)
            _st("second_pass_moved", int((w2 != win[again]).sum()))
            win[again] = w2
        _st("changed", int((win != prim[it]).sum()))
        _st("multi_ties", nt)
        prim[it] = win
    T = Tri[prim]
    A, B, C = Vd[T[:, 0]], Vd[T[:, 1]], Vd[T[:, 2]]
    Q, w1, w2 = closest_tri64(X, A, B, C)
    N = np.cross(B - A, C - A)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    return prim, Q, np.c_[w1, w2], N


class CanonRS:
    """compute_closest_points proxy: engine query + canonical(); returns arrays wrapped like open3d tensors."""

    def __init__(self, inner, body, Vd):
        self.inner, self.body, self.Vd = inner, body, Vd

    def compute_closest_points(self, q, nthreads=0):
        t = time.perf_counter()
        r = self.inner.compute_closest_points(q)
        X = (q.numpy() if hasattr(q, "numpy") else np.asarray(q)).astype(np.float64)
        prim = r["primitive_ids"].numpy().astype(np.int64)
        uv = r["primitive_uvs"].numpy().astype(np.float64)
        b = self.body
        adj = getattr(b, "_ctie_adj", None)
        if adj is None:
            t0 = time.perf_counter()
            adj = vertex_triangles(b.Tri, len(b.V0), weld_ids(b.V0))
            adj = b._ctie_adj = adj + (vertex_rings(adj[0], adj[1]),)
            _st("ring_setup_s", time.perf_counter() - t0)
            _st("ring_K", int(adj[3].shape[1]))
            _st("welded_vertices", int(adj[2].max()) + 1)
            _st("vertices", len(b.V0))
        fn = {5: canonical_v5, 4: canonical_v4, 3: canonical_v3}.get(CTIE_VERSION) or (canonical_nb if USE_NUMBA else canonical)
        p, Q, UV, N = fn(X, self.Vd, b.Tri, prim, uv, adj)
        _st("time_s", time.perf_counter() - t)
        return dict(points=_NA(Q), primitive_normals=_NA(N), primitive_ids=_NA(p.astype(np.uint32)),
                    primitive_uvs=_NA(UV), geometry_ids=_NA(np.zeros(len(p), np.uint32)))

    def __getattr__(self, name):
        return getattr(self.inner, name)


def _cad_closest(self, X):
    """scene.CadScene.closest, routed through self.scene (so that a scene class with its own closest(), e.g. r15a's _GpuScene,
    cannot bypass the canonical results)."""
    import open3d as o3d
    r = self.scene.compute_closest_points(o3d.core.Tensor(np.asarray(X).astype(np.float32)))
    q = r["points"].numpy().astype(np.float64)
    n = r["primitive_normals"].numpy().astype(np.float64)
    prim = r["primitive_ids"].numpy().astype(np.int64)
    d = X - q
    return dict(q=q, n=n, part=np.zeros(len(X), np.int64), prim=prim, dist=np.linalg.norm(d, axis=1), p2pl=(d * n).sum(1))


def wrap_factory(factory):
    """LiftBody.scene-style factory (self, c) -> CadScene-like; returns the same object with .scene replaced by CanonRS and
    .closest routed through it."""
    import types

    def scene_ctie(self, c):
        sc = factory(self, c)
        sc.scene = CanonRS(sc.scene, self, self.deformed(c))
        sc.closest = types.MethodType(_cad_closest, sc)
        return sc
    scene_ctie._ctie = True
    scene_ctie._inner = factory
    return scene_ctie


def install(clo):
    """wrap SG's data-term scene factory (clo._ORIG['scene'], below the F1 memo) once; works over Embree, crop and GPU scenes."""
    f = clo._ORIG["scene"]
    if getattr(f, "_ctie", False):
        return False
    clo._ORIG["scene"] = wrap_factory(f)
    return True


# ----------------------------------------------------------------------------- numba kernel (same arithmetic, one pass per point)
_NB = {}


def _numba_kernel():
    if "k" in _NB:
        return _NB["k"]
    import numba as nb

    @nb.njit(cache=True, fastmath=False)
    def tri_closest(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz):
        """Ericson closest point, same expressions and region precedence as core.closest_tri64 (a > b > c > ab > ac > bc)."""
        abx, aby, abz = bx - ax, by - ay, bz - az
        acx, acy, acz = cx - ax, cy - ay, cz - az
        apx, apy, apz = px - ax, py - ay, pz - az
        d1 = abx * apx + aby * apy + abz * apz
        d2 = acx * apx + acy * apy + acz * apz
        bpx, bpy, bpz = px - bx, py - by, pz - bz
        d3 = abx * bpx + aby * bpy + abz * bpz
        d4 = acx * bpx + acy * bpy + acz * bpz
        cpx, cpy, cpz = px - cx, py - cy, pz - cz
        d5 = abx * cpx + aby * cpy + abz * cpz
        d6 = acx * cpx + acy * cpy + acz * cpz
        va = d3 * d6 - d5 * d4
        vb = d5 * d2 - d1 * d6
        vc = d1 * d4 - d3 * d2
        den = va + vb + vc
        if den == 0:
            den = 1.0
        w1 = vb / den
        w2 = vc / den
        if (d1 <= 0) and (d2 <= 0):
            w1, w2 = 0.0, 0.0
        elif (d3 >= 0) and (d4 <= d3):
            w1, w2 = 1.0, 0.0
        elif (d6 >= 0) and (d5 <= d6):
            w1, w2 = 0.0, 1.0
        elif (vc <= 0) and (d1 >= 0) and (d3 <= 0):
            q = d1 - d3
            t = d1 / (1.0 if q == 0 else q)
            w1, w2 = t, 0.0
        elif (vb <= 0) and (d2 >= 0) and (d6 <= 0):
            q = d2 - d6
            t = d2 / (1.0 if q == 0 else q)
            w1, w2 = 0.0, t
        elif (va <= 0) and (d4 - d3 >= 0) and (d5 - d6 >= 0):
            q = (d4 - d3) + (d5 - d6)
            t = (d4 - d3) / (1.0 if q == 0 else q)
            w1, w2 = 1 - t, t
        qx = ax + abx * w1 + acx * w2
        qy = ay + aby * w1 + acy * w2
        qz = az + abz * w1 + acz * w2
        ex, ey, ez = px - qx, py - qy, pz - qz
        d = np.sqrt(ex * ex + ey * ey + ez * ez)
        return d, qx, qy, qz, w1, w2

    @nb.njit(cache=True, fastmath=False)
    def best_in_rings(p, t0, b0, b1, b2, Vd, Tri, TriW, VR, tb):
        bt = t0
        a, b, c = Tri[t0, 0], Tri[t0, 1], Tri[t0, 2]
        bd, _, _, _, _, _ = tri_closest(p[0], p[1], p[2], Vd[a, 0], Vd[a, 1], Vd[a, 2], Vd[b, 0], Vd[b, 1], Vd[b, 2],
                                        Vd[c, 0], Vd[c, 1], Vd[c, 2])
        bs = (b0, b1, b2)
        for j in range(3):
            if bs[j] < tb:
                continue
            v = TriW[t0, j]
            for k in range(VR.shape[1]):
                t = VR[v, k]
                if t < 0:
                    break
                a, b, c = Tri[t, 0], Tri[t, 1], Tri[t, 2]
                d, _, _, _, _, _ = tri_closest(p[0], p[1], p[2], Vd[a, 0], Vd[a, 1], Vd[a, 2], Vd[b, 0], Vd[b, 1], Vd[b, 2],
                                               Vd[c, 0], Vd[c, 1], Vd[c, 2])
                if d < bd or (d == bd and t < bt):
                    bd, bt = d, t
        return bt

    @nb.njit(cache=True, fastmath=False, parallel=True)
    def canon(X, Vd, Tri, prim, uv, TriW, VR, tb, out_t, Q, UV, N, flags):
        for i in nb.prange(X.shape[0]):                       # independent per point -> deterministic in parallel
            t0 = prim[i]
            u, v = uv[i, 0], uv[i, 1]
            w0 = 1.0 - u - v
            t = t0
            if min(min(u, v), w0) < tb:
                flags[i] = 1
                t = best_in_rings(X[i], t0, w0, u, v, Vd, Tri, TriW, VR, tb)
                if t != t0:
                    flags[i] = 2
                    a, b, c = Tri[t, 0], Tri[t, 1], Tri[t, 2]
                    _, _, _, _, x1, x2 = tri_closest(X[i, 0], X[i, 1], X[i, 2], Vd[a, 0], Vd[a, 1], Vd[a, 2],
                                                     Vd[b, 0], Vd[b, 1], Vd[b, 2], Vd[c, 0], Vd[c, 1], Vd[c, 2])
                    t2 = best_in_rings(X[i], t, 1.0 - x1 - x2, x1, x2, Vd, Tri, TriW, VR, tb)
                    if t2 != t:
                        flags[i] = 3
                    t = t2
            a, b, c = Tri[t, 0], Tri[t, 1], Tri[t, 2]
            _, qx, qy, qz, x1, x2 = tri_closest(X[i, 0], X[i, 1], X[i, 2], Vd[a, 0], Vd[a, 1], Vd[a, 2],
                                                Vd[b, 0], Vd[b, 1], Vd[b, 2], Vd[c, 0], Vd[c, 1], Vd[c, 2])
            out_t[i] = t
            Q[i, 0], Q[i, 1], Q[i, 2] = qx, qy, qz
            UV[i, 0], UV[i, 1] = x1, x2
            e1x, e1y, e1z = Vd[b, 0] - Vd[a, 0], Vd[b, 1] - Vd[a, 1], Vd[b, 2] - Vd[a, 2]
            e2x, e2y, e2z = Vd[c, 0] - Vd[a, 0], Vd[c, 1] - Vd[a, 1], Vd[c, 2] - Vd[a, 2]
            nx = e1y * e2z - e1z * e2y
            ny = e1z * e2x - e1x * e2z
            nz = e1x * e2y - e1y * e2x
            nn = np.sqrt(nx * nx + ny * ny + nz * nz)
            N[i, 0], N[i, 1], N[i, 2] = nx / nn, ny / nn, nz / nn

    _NB["k"] = canon
    _NB["tri_closest"] = tri_closest
    return canon


def canonical_nb(X, Vd, Tri, prim, uv, adj):
    """numba version of canonical() (one pass per point, first + second ring search); returns the same tuple."""
    k = _numba_kernel()
    n = len(X)
    key = (id(Tri), id(adj))
    cv = _NB.get("conv")
    if cv is None or cv[0] != key:                     # topology arrays converted once per body (VR is ~90 MB for b1)
        cv = _NB["conv"] = (key, np.ascontiguousarray(Tri, np.int64), np.ascontiguousarray(adj[2], np.int64),
                            np.ascontiguousarray(adj[3], np.int64), Tri, adj)
    _, Tri64, TriW64, VR64 = cv[:4]
    out_t = np.empty(n, np.int64)
    Q = np.empty((n, 3))
    UV = np.empty((n, 2))
    N = np.empty((n, 3))
    flags = np.zeros(n, np.int8)
    k(np.ascontiguousarray(X, np.float64), np.ascontiguousarray(Vd, np.float64), Tri64,
      prim.astype(np.int64), np.ascontiguousarray(uv, np.float64), TriW64, VR64, TIE_BARY, out_t, Q, UV, N, flags)
    _st("queries", n)
    _st("tie_candidates_pts", int((flags >= 1).sum()))
    _st("changed", int((flags >= 2).sum()))
    _st("second_pass_moved", int((flags == 3).sum()))
    return out_t, Q, UV, N


# ----------------------------------------------------------------------------- v3: unconditional 1-ring descent to a fixed point
# Jetson finding (phase2/jetson_c8.md section 1): at creases two ADJACENT triangles can be float32-near-tied while the closest
# point is not within TIE_BARY of their shared edge, so v2 never searched and each engine kept its own pick (1-4 points per state,
# enough to split the SQP trajectory). v3 always searches the welded 1-ring of all 3 seed vertices and moves to the exact float64
# winner until the winner is its own ring's winner (a fixed point of the descent; ties -> lowest id). Any seed within one ring of the
# fixed point reaches it, so the result no longer depends on which nearby triangle an engine returned.
CTIE_VERSION = 3
V3_MAXIT = 16


def _numba_kernel_v3():
    if "k3" in _NB:
        return _NB["k3"]
    import numba as nb
    _numba_kernel()
    tri_closest = _NB["tri_closest"]

    @nb.njit(cache=True, fastmath=False)
    def ring_best(p, t0, Vd, Tri, TriW, VR):
        bt = t0
        a, b, c = Tri[t0, 0], Tri[t0, 1], Tri[t0, 2]
        bd, _, _, _, _, _ = tri_closest(p[0], p[1], p[2], Vd[a, 0], Vd[a, 1], Vd[a, 2], Vd[b, 0], Vd[b, 1], Vd[b, 2],
                                        Vd[c, 0], Vd[c, 1], Vd[c, 2])
        for j in range(3):
            v = TriW[t0, j]
            for k in range(VR.shape[1]):
                t = VR[v, k]
                if t < 0:
                    break
                if t == bt:
                    continue
                a, b, c = Tri[t, 0], Tri[t, 1], Tri[t, 2]
                d, _, _, _, _, _ = tri_closest(p[0], p[1], p[2], Vd[a, 0], Vd[a, 1], Vd[a, 2], Vd[b, 0], Vd[b, 1], Vd[b, 2],
                                               Vd[c, 0], Vd[c, 1], Vd[c, 2])
                if d < bd or (d == bd and t < bt):
                    bd, bt = d, t
        return bt

    @nb.njit(cache=True, fastmath=False, parallel=True)
    def canon3(X, Vd, Tri, prim, TriW, VR, maxit, out_t, Q, UV, N, steps):
        for i in nb.prange(X.shape[0]):
            t = prim[i]
            s = 0
            for it in range(maxit):
                tn = ring_best(X[i], t, Vd, Tri, TriW, VR)
                if tn == t:
                    break
                t = tn
                s += 1
            steps[i] = s
            a, b, c = Tri[t, 0], Tri[t, 1], Tri[t, 2]
            _, qx, qy, qz, x1, x2 = tri_closest(X[i, 0], X[i, 1], X[i, 2], Vd[a, 0], Vd[a, 1], Vd[a, 2],
                                                Vd[b, 0], Vd[b, 1], Vd[b, 2], Vd[c, 0], Vd[c, 1], Vd[c, 2])
            out_t[i] = t
            Q[i, 0], Q[i, 1], Q[i, 2] = qx, qy, qz
            UV[i, 0], UV[i, 1] = x1, x2
            e1x, e1y, e1z = Vd[b, 0] - Vd[a, 0], Vd[b, 1] - Vd[a, 1], Vd[b, 2] - Vd[a, 2]
            e2x, e2y, e2z = Vd[c, 0] - Vd[a, 0], Vd[c, 1] - Vd[a, 1], Vd[c, 2] - Vd[a, 2]
            nx = e1y * e2z - e1z * e2y
            ny = e1z * e2x - e1x * e2z
            nz = e1x * e2y - e1y * e2x
            nn = np.sqrt(nx * nx + ny * ny + nz * nz)
            N[i, 0], N[i, 1], N[i, 2] = nx / nn, ny / nn, nz / nn

    _NB["k3"] = canon3
    return canon3


def canonical_v3(X, Vd, Tri, prim, uv, adj):
    """v3 canonical result (uv of the engine is not used: the search is unconditional)."""
    k = _numba_kernel_v3()
    n = len(X)
    key = (id(Tri), id(adj))
    cv = _NB.get("conv")
    if cv is None or cv[0] != key:
        cv = _NB["conv"] = (key, np.ascontiguousarray(Tri, np.int64), np.ascontiguousarray(adj[2], np.int64),
                            np.ascontiguousarray(adj[3], np.int64), Tri, adj)
    _, Tri64, TriW64, VR64 = cv[:4]
    out_t = np.empty(n, np.int64)
    Q = np.empty((n, 3))
    UV = np.empty((n, 2))
    N = np.empty((n, 3))
    steps = np.zeros(n, np.int64)
    k(np.ascontiguousarray(X, np.float64), np.ascontiguousarray(Vd, np.float64), Tri64, prim.astype(np.int64), TriW64, VR64,
      V3_MAXIT, out_t, Q, UV, N, steps)
    _st("queries", n)
    _st("changed", int((out_t != prim).sum()))
    _st("v3_steps_ge2", int((steps >= 2).sum()))
    _st("v3_maxit_hit", int((steps >= V3_MAXIT).sum()))
    return out_t, Q, UV, N


# ----------------------------------------------------------------------------- v4: v3 descent + near-tie cluster minimum
# v3's descent can stop in a different local minimum when two engines' picks are TWO ring-hops apart inside a near-tie cluster
# (work_cloud/ctie/t_perturb.py 'near2': 3 single points in 36 states). v4 grows, from the descent's fixed point m, the connected set
# of triangles (ring adjacency over welded vertices) with float64 distance <= d(m) + CLUSTER_EPS, takes its minimum (ties -> lowest
# id) and restarts from it until the minimum is m itself. Any engine pick inside that near-tie cluster gives the same answer.
CLUSTER_EPS = 1e-3       # mm (float32 engines disagree by <= ~1e-4 mm)
CLUSTER_CAP = 512        # triangles visited per point at most (flagged in STATS when hit)


def _numba_kernel_v4():
    if "k4" in _NB:
        return _NB["k4"]
    import numba as nb
    _numba_kernel_v3()
    tri_closest = _NB["tri_closest"]

    @nb.njit(cache=True, fastmath=False)
    def tdist(p, t, Vd, Tri):
        a, b, c = Tri[t, 0], Tri[t, 1], Tri[t, 2]
        d, _, _, _, _, _ = tri_closest(p[0], p[1], p[2], Vd[a, 0], Vd[a, 1], Vd[a, 2], Vd[b, 0], Vd[b, 1], Vd[b, 2],
                                       Vd[c, 0], Vd[c, 1], Vd[c, 2])
        return d

    @nb.njit(cache=True, fastmath=False)
    def descend(p, t, Vd, Tri, TriW, VR, maxit):
        for it in range(maxit):
            bt, bd = t, tdist(p, t, Vd, Tri)
            for j in range(3):
                v = TriW[t, j]
                for k in range(VR.shape[1]):
                    u = VR[v, k]
                    if u < 0:
                        break
                    if u == bt:
                        continue
                    d = tdist(p, u, Vd, Tri)
                    if d < bd or (d == bd and u < bt):
                        bd, bt = d, u
            if bt == t:
                return t
            t = bt
        return t

    @nb.njit(cache=True, fastmath=False)
    def band_pick(n, vis, vd, bd, band):
        """lowest triangle id among the visited ones with d <= dmin + band (band 0 -> the strict argmin's lowest-id tie)."""
        best = vis[0]
        found = False
        for q in range(n):
            if vd[q] <= bd + band:
                if not found or vis[q] < best:
                    best = vis[q]
                    found = True
        return best

    @nb.njit(cache=True, fastmath=False)
    def cluster_min(p, m, Vd, Tri, TriW, VR, eps, cap, vis, vd):
        """min (d, id) over the triangles connected to m with d <= d(m) + eps; returns (tri, n_visited, capped)."""
        dm = tdist(p, m, Vd, Tri)
        n = 1
        vis[0] = m
        vd[0] = dm
        head = 0
        capped = False
        bt, bd = m, dm
        while head < n:
            t = vis[head]
            include = vd[head] <= dm + eps
            head += 1
            if not include:
                continue
            for j in range(3):
                v = TriW[t, j]
                for k in range(VR.shape[1]):
                    u = VR[v, k]
                    if u < 0:
                        break
                    seen = False
                    for q in range(n):
                        if vis[q] == u:
                            seen = True
                            break
                    if seen:
                        continue
                    if n >= cap:
                        capped = True
                        continue
                    d = tdist(p, u, Vd, Tri)
                    vis[n] = u
                    vd[n] = d
                    n += 1
                    if d < bd or (d == bd and u < bt):
                        bd, bt = d, u
        return bt, n, capped

    @nb.njit(cache=True, fastmath=False, parallel=True)
    def canon4(X, Vd, Tri, prim, TriW, VR, maxit, eps, cap, out_t, Q, UV, N, info, band):
        for i in nb.prange(X.shape[0]):
            vis = np.empty(cap, np.int64)
            vd = np.empty(cap, np.float64)
            t = descend(X[i], prim[i], Vd, Tri, TriW, VR, maxit)
            nvis, capped, restarts = 0, False, 0
            for r in range(8):
                m, nv, cp = cluster_min(X[i], t, Vd, Tri, TriW, VR, eps, cap, vis, vd)
                nvis = max(nvis, nv)
                capped = capped or cp
                if m == t:
                    break
                t = m
                restarts += 1
            if band > 0.0:
                # v5: within the final cluster (grown from the strict minimum t) take the lowest id among d <= dmin + band, so that
                # float-level near ties do not flip with sub-micron pose changes (ICP / SQP limit cycles, Jetson section 13)
                m, nv, cp = cluster_min(X[i], t, Vd, Tri, TriW, VR, eps, cap, vis, vd)
                a0, b0, c0 = Tri[t, 0], Tri[t, 1], Tri[t, 2]
                dmin = tdist(X[i], t, Vd, Tri)
                t = band_pick(nv, vis, vd, dmin, band)
            info[i, 0] = nvis
            info[i, 1] = 1 if capped else 0
            info[i, 2] = restarts
            a, b, c = Tri[t, 0], Tri[t, 1], Tri[t, 2]
            _, qx, qy, qz, x1, x2 = tri_closest(X[i, 0], X[i, 1], X[i, 2], Vd[a, 0], Vd[a, 1], Vd[a, 2],
                                                Vd[b, 0], Vd[b, 1], Vd[b, 2], Vd[c, 0], Vd[c, 1], Vd[c, 2])
            out_t[i] = t
            Q[i, 0], Q[i, 1], Q[i, 2] = qx, qy, qz
            UV[i, 0], UV[i, 1] = x1, x2
            e1x, e1y, e1z = Vd[b, 0] - Vd[a, 0], Vd[b, 1] - Vd[a, 1], Vd[b, 2] - Vd[a, 2]
            e2x, e2y, e2z = Vd[c, 0] - Vd[a, 0], Vd[c, 1] - Vd[a, 1], Vd[c, 2] - Vd[a, 2]
            nx = e1y * e2z - e1z * e2y
            ny = e1z * e2x - e1x * e2z
            nz = e1x * e2y - e1y * e2x
            nn = np.sqrt(nx * nx + ny * ny + nz * nz)
            N[i, 0], N[i, 1], N[i, 2] = nx / nn, ny / nn, nz / nn

    _NB["k4"] = canon4
    return canon4


def canonical_v4(X, Vd, Tri, prim, uv, adj):
    """v4 canonical result: v3 descent + near-tie cluster minimum (engine uv unused)."""
    k = _numba_kernel_v4()
    n = len(X)
    key = (id(Tri), id(adj))
    cv = _NB.get("conv")
    if cv is None or cv[0] != key:
        cv = _NB["conv"] = (key, np.ascontiguousarray(Tri, np.int64), np.ascontiguousarray(adj[2], np.int64),
                            np.ascontiguousarray(adj[3], np.int64), Tri, adj)
    _, Tri64, TriW64, VR64 = cv[:4]
    out_t = np.empty(n, np.int64)
    Q = np.empty((n, 3))
    UV = np.empty((n, 2))
    N = np.empty((n, 3))
    info = np.zeros((n, 3), np.int64)
    k(np.ascontiguousarray(X, np.float64), np.ascontiguousarray(Vd, np.float64), Tri64, prim.astype(np.int64), TriW64, VR64,
      V3_MAXIT, CLUSTER_EPS, CLUSTER_CAP, out_t, Q, UV, N, info, float(TIE_BAND))
    _st("queries", n)
    _st("changed", int((out_t != prim).sum()))
    _st("v4_cluster_max", int(info[:, 0].max()) if n else 0)
    _st("v4_capped", int(info[:, 1].sum()))
    _st("v4_restarts", int((info[:, 2] > 0).sum()))
    return out_t, Q, UV, N


CTIE_VERSION = 4

TIE_BAND = float(__import__("os").environ.get("SGFAST_CTIE_BAND", "0"))   # mm; 0 = v4 (strict argmin), > 0 = v5 near-tie band


# ----------------------------------------------------------------------------- v5 kernel: same answers, pruned work
# (a) per-triangle bounding spheres (centroid, radius) of the current vertices: a triangle whose lower bound |p - c| - r exceeds the
#     current best distance (+ the tie window) cannot change the result and is not evaluated exactly;
# (b) the near-tie cluster BFS runs only when the descent's fixed point has a ring neighbour within CLUSTER_EPS (+ band): otherwise the
#     cluster is the fixed point alone. Both are exact; t_ctie_fast.py checks bit-identity with canonical_v4.
SPH_GUARD = 1e-9


def tri_spheres(Vd, Tri):
    A, B, C = Vd[Tri[:, 0]], Vd[Tri[:, 1]], Vd[Tri[:, 2]]
    cen = (A + B + C) / 3.0
    rad = np.sqrt(np.maximum(np.maximum(((A - cen) ** 2).sum(1), ((B - cen) ** 2).sum(1)), ((C - cen) ** 2).sum(1)))
    return np.ascontiguousarray(cen), np.ascontiguousarray(rad)


# ----------------------------------------------------------------------------- R15A flag csph: tri_spheres by a numba kernel
# tri_spheres() is ~75 % of a canonical_v5 call on a 415k-triangle body (numpy temporaries); the kernel below computes the same
# (cen, rad) bit for bit (numpy's operation order, no fastmath: no FMA contraction, no reassociation), one triangle per prange
# iteration (independent of the thread count). Two guarantees: (1) bitwise equality, checked by SPHCHECK=1 on every call (an
# AssertionError fails the start), by work_cloud/r15ex/data/dmicro.py and jcheck.py; (2) the spheres only prune (lower bounds with
# SPH_GUARD), so any enclosing sphere gives the same canonical results.
SPH_NB = False            # canonical_v5(spheres=None) takes (cen, rad) from tri_spheres_nb; set on EVERY start by core.install_ctie()
                          # from the R15A flag csph (this module is kept across sgfast.server jobs)


def _numba_kernel_sph():
    if "sph" in _NB:
        return _NB["sph"]
    import numba as nb

    @nb.njit(cache=True, fastmath=False, parallel=True)
    def tri_spheres_k(Vd, Tri, cen, rad):
        """tri_spheres() per triangle in numpy's order: cen = ((A + B) + C) / 3.0 per coordinate; per vertex
        s = (dx*dx + dy*dy) + dz*dz (numpy's (D ** 2).sum(1) over the 3 columns: x ** 2 is x * x, the sum runs x, y, z);
        rad = sqrt(np.maximum(np.maximum(sa, sb), sc)), np.maximum as numpy's (a >= b or a is NaN) ? a : b."""
        for t in nb.prange(Tri.shape[0]):
            a, b, c = Tri[t, 0], Tri[t, 1], Tri[t, 2]
            cx = (Vd[a, 0] + Vd[b, 0] + Vd[c, 0]) / 3.0
            cy = (Vd[a, 1] + Vd[b, 1] + Vd[c, 1]) / 3.0
            cz = (Vd[a, 2] + Vd[b, 2] + Vd[c, 2]) / 3.0
            cen[t, 0] = cx
            cen[t, 1] = cy
            cen[t, 2] = cz
            dx, dy, dz = Vd[a, 0] - cx, Vd[a, 1] - cy, Vd[a, 2] - cz
            sa = (dx * dx + dy * dy) + dz * dz
            dx, dy, dz = Vd[b, 0] - cx, Vd[b, 1] - cy, Vd[b, 2] - cz
            sb = (dx * dx + dy * dy) + dz * dz
            dx, dy, dz = Vd[c, 0] - cx, Vd[c, 1] - cy, Vd[c, 2] - cz
            sc = (dx * dx + dy * dy) + dz * dz
            m = sa if (sa >= sb or sa != sa) else sb
            m = m if (m >= sc or m != m) else sc
            rad[t] = np.sqrt(m)

    _NB["sph"] = tri_spheres_k
    return tri_spheres_k


def tri_spheres_nb(Vd, Tri):
    """== tri_spheres(Vd, Tri), bit for bit (numba kernel, parallel over triangles; R15A flag csph). Returns (cen, rad)."""
    k = _numba_kernel_sph()
    Tri = np.ascontiguousarray(Tri, np.int64)
    cen = np.empty((len(Tri), 3))
    rad = np.empty(len(Tri))
    k(np.ascontiguousarray(Vd, np.float64), Tri, cen, rad)
    return cen, rad


def _bits_eq(a, b):
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _spheres_csph(Vd, Tri64):
    """flag csph: (cen, rad) by tri_spheres_nb. Env SPHCHECK=1 (read per call): also numpy's tri_spheres, asserted bitwise equal."""
    t = time.perf_counter()
    cen, rad = tri_spheres_nb(Vd, Tri64)
    _st("sph_nb")
    _st("sph_nb_s", time.perf_counter() - t)
    if os.environ.get("SPHCHECK") == "1":
        c0, r0 = tri_spheres(np.asarray(Vd, np.float64), Tri64)
        if not (_bits_eq(cen, c0) and _bits_eq(rad, r0)):
            nc = int((np.ascontiguousarray(cen).view(np.uint64) != np.ascontiguousarray(c0).view(np.uint64)).any(1).sum())
            nr = int((np.ascontiguousarray(rad).view(np.uint64) != np.ascontiguousarray(r0).view(np.uint64)).sum())
            raise AssertionError(f"csph: numba tri_spheres differs from numpy tri_spheres bitwise ({nc} cen rows, {nr} rad "
                                 f"of {len(rad)} triangles)")
        _st("sph_check")
    return cen, rad


def _numba_kernel_v5():
    if "k5" in _NB:
        return _NB["k5"]
    import numba as nb
    _numba_kernel_v4()
    tri_closest = _NB["tri_closest"]

    @nb.njit(cache=True, fastmath=False)
    def tdist(p, t, Vd, Tri):
        a, b, c = Tri[t, 0], Tri[t, 1], Tri[t, 2]
        d, _, _, _, _, _ = tri_closest(p[0], p[1], p[2], Vd[a, 0], Vd[a, 1], Vd[a, 2], Vd[b, 0], Vd[b, 1], Vd[b, 2],
                                       Vd[c, 0], Vd[c, 1], Vd[c, 2])
        return d

    @nb.njit(cache=True, fastmath=False)
    def lbound(p, t, CEN, RAD):
        dx, dy, dz = p[0] - CEN[t, 0], p[1] - CEN[t, 1], p[2] - CEN[t, 2]
        return np.sqrt(dx * dx + dy * dy + dz * dz) - RAD[t] - SPH_GUARD

    @nb.njit(cache=True, fastmath=False)
    def descend5(p, t, Vd, Tri, TriW, VR, CEN, RAD, maxit, win):
        """v3 descent with sphere pruning; returns (fixed point, its distance, min distance of the other ring triangles that are
        within `win` of the fixed point's distance (inf if none))."""
        bd = tdist(p, t, Vd, Tri)
        second = np.inf
        for it in range(maxit):
            bt = t
            second = np.inf
            for j in range(3):
                v = TriW[t, j]
                for k in range(VR.shape[1]):
                    u = VR[v, k]
                    if u < 0:
                        break
                    if u == t:
                        continue
                    if lbound(p, u, CEN, RAD) > bd + win:
                        continue
                    d = tdist(p, u, Vd, Tri)
                    if d < bd or (d == bd and u < bt):
                        second = min(second, bd)
                        bd, bt = d, u
                    else:
                        second = min(second, d)
            if bt == t:
                return t, bd, second
            t = bt
        return t, bd, second

    @nb.njit(cache=True, fastmath=False)
    def cluster5(p, m, Vd, Tri, TriW, VR, CEN, RAD, eps, cap, vis, vd):
        dm = tdist(p, m, Vd, Tri)
        n = 1
        vis[0] = m
        vd[0] = dm
        head = 0
        capped = False
        bt, bd = m, dm
        while head < n:
            t = vis[head]
            include = vd[head] <= dm + eps
            head += 1
            if not include:
                continue
            for j in range(3):
                v = TriW[t, j]
                for k in range(VR.shape[1]):
                    u = VR[v, k]
                    if u < 0:
                        break
                    seen = False
                    for q in range(n):
                        if vis[q] == u:
                            seen = True
                            break
                    if seen:
                        continue
                    if n >= cap:
                        capped = True
                        continue
                    if lbound(p, u, CEN, RAD) > dm + eps:
                        d = np.inf                     # provably outside the window: never included, never the minimum
                    else:
                        d = tdist(p, u, Vd, Tri)
                    vis[n] = u
                    vd[n] = d
                    n += 1
                    if d < bd or (d == bd and u < bt):
                        bd, bt = d, u
        return bt, n, capped

    @nb.njit(cache=True, fastmath=False)
    def band_pick5(n, vis, vd, bd, band):
        best = vis[0]
        found = False
        for q in range(n):
            if vd[q] <= bd + band:
                if not found or vis[q] < best:
                    best = vis[q]
                    found = True
        return best

    @nb.njit(cache=True, fastmath=False, parallel=True)
    def canon5(X, Vd, Tri, prim, TriW, VR, CEN, RAD, maxit, eps, cap, out_t, Q, UV, N, info, band):
        for i in nb.prange(X.shape[0]):
            t, dmin, second = descend5(X[i], prim[i], Vd, Tri, TriW, VR, CEN, RAD, maxit, eps)
            restarts = 0
            nvis = 1
            if second <= dmin + eps:
                vis = np.empty(cap, np.int64)
                vd = np.empty(cap, np.float64)
                for r in range(8):
                    m, nv, cp = cluster5(X[i], t, Vd, Tri, TriW, VR, CEN, RAD, eps, cap, vis, vd)
                    nvis = max(nvis, nv)
                    if cp:
                        info[i, 1] = 1
                    if m == t:
                        break
                    t = m
                    restarts += 1
                if band > 0.0:
                    m, nv, cp = cluster5(X[i], t, Vd, Tri, TriW, VR, CEN, RAD, eps, cap, vis, vd)
                    t = band_pick5(nv, vis, vd, tdist(X[i], t, Vd, Tri), band)
            info[i, 0] = nvis
            info[i, 2] = restarts
            a, b, c = Tri[t, 0], Tri[t, 1], Tri[t, 2]
            _, qx, qy, qz, x1, x2 = tri_closest(X[i, 0], X[i, 1], X[i, 2], Vd[a, 0], Vd[a, 1], Vd[a, 2],
                                                Vd[b, 0], Vd[b, 1], Vd[b, 2], Vd[c, 0], Vd[c, 1], Vd[c, 2])
            out_t[i] = t
            Q[i, 0], Q[i, 1], Q[i, 2] = qx, qy, qz
            UV[i, 0], UV[i, 1] = x1, x2
            e1x, e1y, e1z = Vd[b, 0] - Vd[a, 0], Vd[b, 1] - Vd[a, 1], Vd[b, 2] - Vd[a, 2]
            e2x, e2y, e2z = Vd[c, 0] - Vd[a, 0], Vd[c, 1] - Vd[a, 1], Vd[c, 2] - Vd[a, 2]
            nx = e1y * e2z - e1z * e2y
            ny = e1z * e2x - e1x * e2z
            nz = e1x * e2y - e1y * e2x
            nn = np.sqrt(nx * nx + ny * ny + nz * nz)
            N[i, 0], N[i, 1], N[i, 2] = nx / nn, ny / nn, nz / nn

    _NB["k5"] = canon5
    return canon5


def canonical_v5(X, Vd, Tri, prim, uv, adj, spheres=None, band=None):
    """== canonical_v4 (with the same tie band), pruned: pass spheres=(cen, rad) from tri_spheres(Vd, Tri) to reuse them
    (spheres=None: computed here, by tri_spheres_nb when SPH_NB (flag csph) else by numpy's tri_spheres).
    band: tie band in mm (None = module TIE_BAND)."""
    k = _numba_kernel_v5()
    n = len(X)
    key = (id(Tri), id(adj))
    cv = _NB.get("conv")
    if cv is None or cv[0] != key:
        cv = _NB["conv"] = (key, np.ascontiguousarray(Tri, np.int64), np.ascontiguousarray(adj[2], np.int64),
                            np.ascontiguousarray(adj[3], np.int64), Tri, adj)
    _, Tri64, TriW64, VR64 = cv[:4]
    if spheres is not None:
        cen, rad = spheres
    elif SPH_NB:                                                    # flag csph
        cen, rad = _spheres_csph(Vd, Tri64)
    else:
        cen, rad = tri_spheres(np.asarray(Vd, np.float64), Tri64)
    out_t = np.empty(n, np.int64)
    Q = np.empty((n, 3))
    UV = np.empty((n, 2))
    N = np.empty((n, 3))
    info = np.zeros((n, 3), np.int64)
    k(np.ascontiguousarray(X, np.float64), np.ascontiguousarray(Vd, np.float64), Tri64, prim.astype(np.int64), TriW64, VR64,
      cen, rad, V3_MAXIT, CLUSTER_EPS, CLUSTER_CAP, out_t, Q, UV, N, info, float(TIE_BAND if band is None else band))
    _st("queries", n)
    _st("changed", int((out_t != prim).sum()))
    _st("v5_cluster_pts", int((info[:, 0] > 1).sum()))
    _st("v5_capped", int(info[:, 1].sum()))
    return out_t, Q, UV, N
CTIE_VERSION = 5          # CanonRS uses canonical_v5 (bit-identical to v4 at the same band, pruned); band = TIE_BAND (default 0)


def warm(flags):
    """compile (or load from numba's on-disk cache) the ctie kernels a start with these R15A flags runs, on a tetrahedron, so that
    the first data query of a worker's first job does not pay for it. Called by sgfast.server._Worker.__init__ (the server passes
    its R15A flags; work_cloud/r15ex/run1.py runs that init). Part of the flag csph: without both ctie and csph it does nothing.
    The kernels are called with the argument types of CanonRS's calls (float64 / int64, C-contiguous, writable), through
    canonical_v5 itself; STATS, the conversion cache and SPH_NB are restored afterwards. Returns {kernel: seconds} ({}: nothing)."""
    global SPH_NB
    fl = [x for x in (flags.split(",") if isinstance(flags, str) else list(flags or ())) if x]
    if "ctie" not in fl or "csph" not in fl:
        return {}
    out = {}
    V = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    Tri = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], np.int64)
    X = np.array([[0.2, 0.2, -0.5], [0.4, 0.4, 0.4], [2.0, 2.0, 2.0], [0.0, 0.0, 0.0], [0.5, -0.5, 0.25]])
    prim = np.array([0, 3, 3, 0, 1], np.int64)
    adj = vertex_triangles(Tri, len(V), weld_ids(V))
    adj = adj + (vertex_rings(adj[0], adj[1]),)
    saved = dict(STATS), _NB.get("conv"), SPH_NB
    SPH_NB = True
    try:
        t = time.perf_counter()
        tri_spheres_nb(V, Tri)
        out["tri_spheres_nb_s"] = time.perf_counter() - t
        t = time.perf_counter()
        r = canonical_v5(X, V, Tri, prim, np.zeros((len(X), 2)), adj)                 # canon5 (and the csph path, SPHCHECK too)
        out["canon5_s"] = time.perf_counter() - t
        assert all(np.isfinite(a).all() for a in r[1:]), "ctie.warm: non-finite canonical results on the tetrahedron"
    finally:
        STATS.clear()
        STATS.update(saved[0])
        if saved[1] is None:
            _NB.pop("conv", None)
        else:
            _NB["conv"] = saved[1]
        SPH_NB = saved[2]
    return out
