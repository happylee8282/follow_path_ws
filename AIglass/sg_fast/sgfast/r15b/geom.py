"""r15b GPU geometry (NVIDIA Warp, float32 BVH like Embree): deformable-body closest points and the exact jig signed distance.

Semantics follow SG (contact_rigid.ExactSD, scene.CadScene.closest):
- GMesh.closest(X): closest point on a triangle mesh; q, n (face normal = normalize(cross(p1-p0, p2-p0))), face id, barycentric.
- GJig.query(Y, parity_max): s = +-d with the sign from the parity majority of 7 seeded rays (count_intersections % 2), query in the
  analytically unwarped frame Yq = (x, y - f(x, z), z) (float64 on the host, cast to float32 like SG), d = |Yq - q| in float64.
  g = d s / dY with the warp chain rule (same formulas as ExactSD.query).
Warp is imported here but initialised only on first use (so a parent can fork before CUDA exists).
"""
from __future__ import annotations

import os

import numpy as np
import warp as wp

wp.config.quiet = True
if os.environ.get("WARP_CACHE_PATH"):
    wp.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]

DEV = os.environ.get("R15B_DEVICE", "cuda:0")
POLY_SCALE = 100.0
_INIT = [False]


def init():
    if not _INIT[0]:
        wp.init()
        _INIT[0] = True


@wp.kernel
def k_closest(mesh: wp.uint64, X: wp.array(dtype=wp.vec3), maxd: float, F: wp.array(dtype=wp.int32),
              UV: wp.array(dtype=wp.vec2), Q: wp.array(dtype=wp.vec3), N: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    r = wp.mesh_query_point_no_sign(mesh, X[i], maxd)
    if r.result:
        F[i] = r.face
        UV[i] = wp.vec2(r.u, r.v)
        Q[i] = wp.mesh_eval_position(mesh, r.face, r.u, r.v)
        N[i] = wp.mesh_eval_face_normal(mesh, r.face)
    else:
        F[i] = -1


@wp.kernel
def k_sd(mesh: wp.uint64, X: wp.array(dtype=wp.vec3), D: wp.array(dtype=wp.vec3), maxd: float, parity_max: float,
         F: wp.array(dtype=wp.int32), Q: wp.array(dtype=wp.vec3), N: wp.array(dtype=wp.vec3), V: wp.array(dtype=wp.int32)):
    """closest point + parity votes (if the float32 distance < parity_max + margin; the host applies the exact float64 test)."""
    i = wp.tid()
    x = X[i]
    r = wp.mesh_query_point_no_sign(mesh, x, maxd)
    votes = int(0)
    if r.result:
        q = wp.mesh_eval_position(mesh, r.face, r.u, r.v)
        F[i] = r.face
        Q[i] = q
        N[i] = wp.mesh_eval_face_normal(mesh, r.face)
        if wp.length(x - q) < parity_max:
            for k in range(D.shape[0]):
                votes += wp.mesh_query_ray_count_intersections(mesh, x, D[k]) % 2
    else:
        F[i] = -1
    V[i] = votes


class _Buf:
    def __init__(self):
        self.cap = 0

    def ensure(self, n):
        if n > self.cap:
            cap = max(n, int(self.cap * 1.5), 1024)
            self.X = wp.empty(cap, dtype=wp.vec3, device=DEV)
            self.F = wp.empty(cap, dtype=wp.int32, device=DEV)
            self.UV = wp.empty(cap, dtype=wp.vec2, device=DEV)
            self.Q = wp.empty(cap, dtype=wp.vec3, device=DEV)
            self.N = wp.empty(cap, dtype=wp.vec3, device=DEV)
            self.V = wp.empty(cap, dtype=wp.int32, device=DEV)
            self.cap = cap


class GMesh:
    """triangle mesh on the GPU (LBVH). refit(V) after a deformation with the same topology."""

    def __init__(self, V, Tri):
        init()
        self.Tri = np.ascontiguousarray(Tri, np.int32)
        self.points = wp.array(np.ascontiguousarray(V, np.float32), dtype=wp.vec3, device=DEV)
        self.indices = wp.array(self.Tri.ravel(), dtype=wp.int32, device=DEV)
        self.mesh = wp.Mesh(points=self.points, indices=self.indices, bvh_constructor="lbvh")
        self.buf = _Buf()
        self.n_query = 0
        self.n_refit = 0

    def refit(self, V32):
        wp.copy(self.points, wp.array(np.ascontiguousarray(V32, np.float32), dtype=wp.vec3, device="cpu"))
        self.mesh.refit()
        self.n_refit += 1

    def raw(self, X32, maxd=1.0e6):
        n = len(X32)
        self.buf.ensure(n)
        b = self.buf
        if n:
            wp.copy(b.X, wp.array(np.ascontiguousarray(X32, np.float32), dtype=wp.vec3, device="cpu"), count=n)
            wp.launch(k_closest, dim=n, inputs=[self.mesh.id, b.X, float(maxd)], outputs=[b.F, b.UV, b.Q, b.N], device=DEV)
        self.n_query += n
        return b.F.numpy()[:n], b.UV.numpy()[:n], b.Q.numpy()[:n], b.N.numpy()[:n]

    def closest(self, X, maxd=1.0e6):
        """CadScene.closest equivalent (float64 outputs). Points without a hit within maxd get dist = inf, p2pl = 0, face = -1."""
        X = np.asarray(X, np.float64)
        f, uv, q32, n32 = self.raw(X.astype(np.float32), maxd)
        q, nn = q32.astype(np.float64), n32.astype(np.float64)
        miss = f < 0
        d = X - q
        dist = np.linalg.norm(d, axis=1)
        p2pl = (d * nn).sum(1)
        if miss.any():
            dist[miss] = np.inf
            p2pl[miss] = 0.0
            q[miss] = X[miss]
            nn[miss] = 0.0
        return dict(q=q, n=nn, face=f.astype(np.int64), uv=uv.astype(np.float64), dist=dist, p2pl=p2pl)


def poly_terms(x, z, deg):
    u, v = x / POLY_SCALE, z / POLY_SCALE
    return np.stack([u ** i * v ** j for i in range(deg + 1) for j in range(deg + 1 - i)], 1)


def poly_grad(x, z, deg):
    u, v = x / POLY_SCALE, z / POLY_SCALE
    gx, gz = [], []
    for i in range(deg + 1):
        for j in range(deg + 1 - i):
            gx.append(i * u ** max(i - 1, 0) * v ** j / POLY_SCALE if i > 0 else np.zeros_like(u))
            gz.append(j * u ** i * v ** max(j - 1, 0) / POLY_SCALE if j > 0 else np.zeros_like(u))
    return np.stack(gx, 1), np.stack(gz, 1)


class GJig:
    """GPU twin of contact_rigid.ExactSD over already welded closed meshes (list of (V, T)), optional analytic warp."""

    def __init__(self, welded, D, coef=None, deg=0, mesh=None):
        init()
        if mesh is None:
            Vs, Ts, off = [], [], 0
            for V, T in welded:
                Vs.append(np.asarray(V, np.float64))
                Ts.append(np.asarray(T, np.int64) + off)
                off += len(V)
            mesh = GMesh(np.vstack(Vs), np.vstack(Ts))
        self.g = mesh
        self.D = np.asarray(D, np.float64)
        self.D32 = wp.array(self.D.astype(np.float32), dtype=wp.vec3, device=DEV)
        self.coef = None if coef is None else np.asarray(coef, np.float64)
        self.deg = int(deg)
        self.n_query = 0
        self.n_par = 0

    def unwarp(self, Y):
        if self.coef is None:
            return Y
        Yq = Y.copy()
        Yq[:, 1] -= poly_terms(Y[:, 0], Y[:, 2], self.deg) @ self.coef
        return Yq

    def query(self, Y, parity_max=None, need_g=True, maxd=1.0e6):
        """(s, g, info) like ExactSD.query. parity_max=None: parity everywhere; 0.0: unsigned distance only."""
        Y = np.asarray(Y, np.float64)
        n = len(Y)
        if n == 0:
            z = np.zeros(0)
            return z, np.zeros((0, 3)), dict(d=z, votes=np.zeros(0, int), q=np.zeros((0, 3)))
        Yq = self.unwarp(Y)
        Y32 = Yq.astype(np.float32)
        g = self.g
        g.buf.ensure(n)
        b = g.buf
        pm = 3.0e38 if parity_max is None else (float(parity_max) + 1e-3 if parity_max > 0 else -1.0)
        wp.copy(b.X, wp.array(Y32, dtype=wp.vec3, device="cpu"), count=n)
        wp.launch(k_sd, dim=n, inputs=[g.mesh.id, b.X, self.D32, float(maxd), pm], outputs=[b.F, b.Q, b.N, b.V], device=DEV)
        f = b.F.numpy()[:n]
        q = b.Q.numpy()[:n].astype(np.float64)
        vt = b.V.numpy()[:n].astype(np.int64)
        miss = f < 0
        if miss.any():
            q[miss] = Yq[miss] + maxd
        d = np.linalg.norm(Yq - q, axis=1)
        if parity_max is not None:
            vt = np.where(d < parity_max, vt, 0)
        self.n_query += n
        inside = vt * 2 > len(self.D)
        s = np.where(inside, -d, d)
        info = dict(d=d, votes=vt, split=(vt > 0) & (vt < len(self.D)))
        if not need_g:
            return s, None, info
        nn = b.N.numpy()[:n].astype(np.float64)
        gr = nn.copy()
        ok = d > 1e-9
        gr[ok] = (Yq[ok] - q[ok]) / d[ok, None]
        gr[ok & inside] *= -1.0
        if self.coef is not None:
            bx, bz = poly_grad(Y[:, 0], Y[:, 2], self.deg)
            fx, fz = bx @ self.coef, bz @ self.coef
            gr = np.c_[gr[:, 0] - fx * gr[:, 1], gr[:, 1], gr[:, 2] - fz * gr[:, 1]]
        return s, gr, info
