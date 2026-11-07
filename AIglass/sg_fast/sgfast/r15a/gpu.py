"""r15a GPU geometry (NVIDIA Warp 1.18.0+cu12, LBVH, float32) - stand-ins for the Open3D/Embree queries R15 uses.

GpuBodyMesh   deformed-body mesh: set_vertices(V) uploads new vertex positions and REFITS the BVH (no rebuild);
              closest(X) returns Open3D-like arrays (points, primitive_normals, primitive_ids, primitive_uvs).
GpuRS         RaycastingScene stand-in for ExactSD (welded jig): compute_closest_points + count_intersections, plus a fused
              closest_votes(Y32, D, parity_max) kernel (closest point + 7-ray parity in one launch).
Conventions follow Open3D: primitive_uvs = (w1, w2), p = (1-w1-w2) v0 + w1 v1 + w2 v2; normal = normalize(cross(v1-v0, v2-v0)).
Tie-breaking at shared edges/vertices differs from Embree (prof_gpu Phase 1) -> results are approximate, not bit-identical.
"""
from __future__ import annotations

import os
import time

import numpy as np

_wp = None
_K = {}
STATS = dict(refit=0, refit_s=0.0, closest=0, closest_pts=0, closest_s=0.0, sd=0, sd_pts=0, sd_s=0.0, count=0, count_s=0.0,
             build=0, build_s=0.0)


def wp():
    global _wp
    if _wp is None:
        os.environ.setdefault("WARP_CACHE_PATH", "/home/jet/aiglass_ws/sg_fast/work_r15a/warpcache")
        import sys
        if os.path.isdir("/home/jet/aiglass_ws/sg_fast/work_r15a/pylib") and "/home/jet/aiglass_ws/sg_fast/work_r15a/pylib" not in sys.path:
            sys.path.append("/home/jet/aiglass_ws/sg_fast/work_r15a/pylib")       # the Jetson's warp (venv_gpu) lives there
        import warp as w
        w.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]
        w.config.quiet = True
        w.init()

        @w.kernel
        def k_closest(mesh: w.uint64, X: w.array(dtype=w.vec3), maxd: float, Q: w.array(dtype=w.vec3),
                      N: w.array(dtype=w.vec3), F: w.array(dtype=w.int32), UV: w.array(dtype=w.vec2)):
            i = w.tid()
            r = w.mesh_query_point_no_sign(mesh, X[i], maxd)
            if r.result:
                Q[i] = w.mesh_eval_position(mesh, r.face, r.u, r.v)
                N[i] = w.mesh_eval_face_normal(mesh, r.face)
                F[i] = r.face
                UV[i] = w.vec2(r.v, 1.0 - r.u - r.v)
            else:
                F[i] = -1

        @w.kernel
        def k_count(mesh: w.uint64, O: w.array(dtype=w.vec3), D: w.array(dtype=w.vec3), C: w.array(dtype=w.int32)):
            i = w.tid()
            C[i] = w.mesh_query_ray_count_intersections(mesh, O[i], D[i])

        @w.kernel
        def k_sd(mesh: w.uint64, X: w.array(dtype=w.vec3), D: w.array(dtype=w.vec3), maxd: float, pmax: float,
                 Q: w.array(dtype=w.vec3), N: w.array(dtype=w.vec3), F: w.array(dtype=w.int32), V: w.array(dtype=w.int32)):
            i = w.tid()
            x = X[i]
            r = w.mesh_query_point_no_sign(mesh, x, maxd)
            votes = int(0)
            if r.result:
                q = w.mesh_eval_position(mesh, r.face, r.u, r.v)
                Q[i] = q
                N[i] = w.mesh_eval_face_normal(mesh, r.face)
                F[i] = r.face
                if w.length(x - q) < pmax:
                    for k in range(D.shape[0]):
                        votes += w.mesh_query_ray_count_intersections(mesh, x, D[k]) % 2
            else:
                F[i] = -1
            V[i] = votes

        @w.func
        def ipow(x: w.float64, n: int):
            r = w.float64(1.0)
            for t in range(n):
                r = r * x
            return r

        @w.kernel
        def k_cons(mesh: w.uint64, P0: w.array(dtype=w.vec3d), Bptr: w.array(dtype=w.int32), Bcol: w.array(dtype=w.int32),
                   Bval: w.array(dtype=w.float64), cvec: w.array(dtype=w.float64), G: w.array(dtype=w.float64),
                   coef: w.array(dtype=w.float64), deg: int, scale: w.float64, D: w.array(dtype=w.vec3),
                   S: w.array(dtype=w.float64), Gout: w.array(dtype=w.vec3d), Pc: w.array(dtype=w.vec3d)):
            """fused jig constraint row (gcons): lift (CSR row of B_all . c), G(T), jig unwarp polynomial + its gradient (float64),
            closest point + ray parity on the welded flat jig (float32 mesh), signed distance s and gradient g in the warped frame
            (same formulas as r15fast._cons_query / contact_rigid.ExactSD.query)."""
            i = w.tid()
            lift = w.float64(0.0)
            for k in range(Bptr[i], Bptr[i + 1]):
                lift = lift + Bval[k] * cvec[Bcol[k]]
            p = P0[i]
            p = w.vec3d(p[0], p[1] + lift, p[2])
            Pc[i] = p
            yx = G[0] * p[0] + G[1] * p[1] + G[2] * p[2] + G[3]
            yy = G[4] * p[0] + G[5] * p[1] + G[6] * p[2] + G[7]
            yz = G[8] * p[0] + G[9] * p[1] + G[10] * p[2] + G[11]
            u = yx / scale
            v = yz / scale
            wv = w.float64(0.0)
            fx = w.float64(0.0)
            fz = w.float64(0.0)
            k = int(0)
            for a in range(deg + 1):
                for b in range(deg + 1 - a):
                    wv = wv + coef[k] * ipow(u, a) * ipow(v, b)
                    if a > 0:
                        fx = fx + coef[k] * (w.float64(a) * ipow(u, a - 1) * ipow(v, b) / scale)
                    if b > 0:
                        fz = fz + coef[k] * (w.float64(b) * ipow(u, a) * ipow(v, b - 1) / scale)
                    k = k + 1
            qx = yx
            qy = yy - wv
            qz = yz
            x32 = w.vec3(w.float32(qx), w.float32(qy), w.float32(qz))
            r = w.mesh_query_point_no_sign(mesh, x32, 1.0e6)
            sres = w.float64(1.0e30)
            gres = w.vec3d(0.0, 0.0, 0.0)
            if r.result:
                q = w.mesh_eval_position(mesh, r.face, r.u, r.v)
                nrm = w.mesh_eval_face_normal(mesh, r.face)
                dx = qx - w.float64(q[0])
                dy = qy - w.float64(q[1])
                dz = qz - w.float64(q[2])
                d = w.sqrt(dx * dx + dy * dy + dz * dz)
                votes = int(0)
                for kk in range(D.shape[0]):
                    votes += w.mesh_query_ray_count_intersections(mesh, x32, D[kk]) % 2
                inside = votes * 2 > D.shape[0]
                gx = w.float64(nrm[0])
                gy = w.float64(nrm[1])
                gz = w.float64(nrm[2])
                if d > 1.0e-9:
                    gx = dx / d
                    gy = dy / d
                    gz = dz / d
                    if inside:
                        gx = -gx
                        gy = -gy
                        gz = -gz
                sres = d
                if inside:
                    sres = -d
                gres = w.vec3d(gx - fx * gy, gy, gz - fz * gy)
            S[i] = sres
            Gout[i] = gres

        _K.update(closest=k_closest, count=k_count, sd=k_sd, cons=k_cons)
        _wp = w
    return _wp


DEV = os.environ.get("SGFAST_WARP_DEVICE", "cuda:0")      # "cpu" = Warp CPU backend (cloud tests of the GPU code path)
MAXD = 1.0e6


class _Buf:
    """grow-only device buffers"""

    def __init__(self):
        self.cap = 0

    def get(self, n):
        w = wp()
        if n > self.cap:
            self.cap = max(n, int(self.cap * 1.5))
            c = self.cap
            self.X = w.empty(c, dtype=w.vec3, device=DEV)
            self.Q = w.empty(c, dtype=w.vec3, device=DEV)
            self.N = w.empty(c, dtype=w.vec3, device=DEV)
            self.F = w.empty(c, dtype=w.int32, device=DEV)
            self.UV = w.empty(c, dtype=w.vec2, device=DEV)
            self.V = w.empty(c, dtype=w.int32, device=DEV)
            self.D = w.empty(c, dtype=w.vec3, device=DEV)
            self.C = w.empty(c, dtype=w.int32, device=DEV)
        return self


class _A:
    __slots__ = ("a",)

    def __init__(self, a):
        self.a = a

    def numpy(self):
        return self.a


def _f32(X):
    if hasattr(X, "numpy"):
        X = X.numpy()
    return np.ascontiguousarray(X, dtype=np.float32).reshape(-1, 3)


class GpuMesh:
    def __init__(self, V, T, constructor="lbvh"):
        w = wp()
        t = time.perf_counter()
        self.nv, self.nt = len(V), len(T)
        self.points = w.array(np.ascontiguousarray(V, np.float32), dtype=w.vec3, device=DEV)
        self.indices = w.array(np.ascontiguousarray(T, np.int32).ravel(), dtype=w.int32, device=DEV)
        self.mesh = w.Mesh(points=self.points, indices=self.indices, bvh_constructor=constructor)
        self.buf = _Buf()
        w.synchronize()
        STATS["build"] += 1
        STATS["build_s"] += time.perf_counter() - t

    def set_vertices(self, V):
        w = wp()
        t = time.perf_counter()
        self.points.assign(np.ascontiguousarray(V, np.float32))
        self.mesh.refit()
        STATS["refit"] += 1
        STATS["refit_s"] += time.perf_counter() - t

    def closest(self, X):
        """X (n,3) -> dict of numpy arrays like Open3D compute_closest_points (float32 points/normals/uvs, uint32 ids)."""
        w = wp()
        t = time.perf_counter()
        X = _f32(X)
        n = len(X)
        b = self.buf.get(max(n, 1))
        if n:
            b.X[:n].assign(X)
            w.launch(_K["closest"], dim=n, inputs=[self.mesh.id, b.X[:n], MAXD], outputs=[b.Q[:n], b.N[:n], b.F[:n], b.UV[:n]],
                     device=DEV)
        f = b.F[:n].numpy()
        if n and (f < 0).any():
            raise RuntimeError("GPU closest point query returned no hit")
        out = dict(points=b.Q[:n].numpy().copy(), primitive_normals=b.N[:n].numpy().copy(), primitive_ids=f.astype(np.uint32),
                   primitive_uvs=b.UV[:n].numpy().copy(), geometry_ids=np.zeros(n, np.uint32))
        STATS["closest"] += 1
        STATS["closest_pts"] += n
        STATS["closest_s"] += time.perf_counter() - t
        return out

    def count(self, rays):
        w = wp()
        t = time.perf_counter()
        R = rays.numpy() if hasattr(rays, "numpy") else rays
        R = np.ascontiguousarray(R, np.float32).reshape(-1, 6)
        n = len(R)
        b = self.buf.get(max(n, 1))
        if n:
            b.X[:n].assign(np.ascontiguousarray(R[:, :3]))
            b.D[:n].assign(np.ascontiguousarray(R[:, 3:]))
            w.launch(_K["count"], dim=n, inputs=[self.mesh.id, b.X[:n], b.D[:n]], outputs=[b.C[:n]], device=DEV)
        c = b.C[:n].numpy().copy()
        STATS["count"] += 1
        STATS["count_s"] += time.perf_counter() - t
        return c

    def closest_votes(self, Y32, D, pmax):
        """fused closest + parity votes over directions D (votes only where dist < pmax). returns q(float32), n, votes(int)."""
        w = wp()
        t = time.perf_counter()
        Y32 = _f32(Y32)
        n = len(Y32)
        b = self.buf.get(max(n, 1))
        if not hasattr(self, "_D") or self._Dkey != D.tobytes():
            self._D = w.array(np.ascontiguousarray(D, np.float32), dtype=w.vec3, device=DEV)
            self._Dkey = D.tobytes()
        if n:
            b.X[:n].assign(Y32)
            w.launch(_K["sd"], dim=n, inputs=[self.mesh.id, b.X[:n], self._D, MAXD, float(min(pmax, 3.0e38))],
                     outputs=[b.Q[:n], b.N[:n], b.F[:n], b.V[:n]], device=DEV)
        q, nn, f, v = b.Q[:n].numpy().copy(), b.N[:n].numpy().copy(), b.F[:n].numpy(), b.V[:n].numpy().copy()
        if n and (f < 0).any():
            raise RuntimeError("GPU SD query returned no hit")
        STATS["sd"] += 1
        STATS["sd_pts"] += n
        STATS["sd_s"] += time.perf_counter() - t
        return q, nn, v


class GpuRS:
    """open3d RaycastingScene stand-in over one GpuMesh (closest points + ray counts on the GPU)."""

    def __init__(self, gm):
        self.gm = gm

    def compute_closest_points(self, q, nthreads=0):
        r = self.gm.closest(q)
        return {k: _A(v) for k, v in r.items()}

    def count_intersections(self, rays, nthreads=0):
        return _A(self.gm.count(rays))


class GpuCons:
    """gcons: device-resident constraint rows of one LiftBody (P_all[cand], B_all[cand] CSR) over the GPU jig mesh `gm`.
    upload(P0, Bc) once per candidate refresh; run(c, Gm, coef, deg, scale, D) -> s, g, Pc (numpy float64)."""

    def __init__(self, gm):
        self.gm = gm
        self.n = 0

    def upload(self, P0, Bc):
        w = wp()
        Bc = Bc.tocsr()
        self.n = len(P0)
        self.P0 = w.array(np.ascontiguousarray(P0, np.float64), dtype=w.vec3d, device=DEV)
        self.Bptr = w.array(Bc.indptr.astype(np.int32), dtype=w.int32, device=DEV)
        self.Bcol = w.array(Bc.indices.astype(np.int32), dtype=w.int32, device=DEV)
        self.Bval = w.array(Bc.data.astype(np.float64), dtype=w.float64, device=DEV)
        self.S = w.empty(self.n, dtype=w.float64, device=DEV)
        self.G = w.empty(self.n, dtype=w.vec3d, device=DEV)
        self.Pc = w.empty(self.n, dtype=w.vec3d, device=DEV)
        self._Dkey = None

    def run(self, c, Gm, coef, deg, scale, D):
        w = wp()
        t = time.perf_counter()
        if self._Dkey != D.tobytes():
            self.D = w.array(np.ascontiguousarray(D, np.float32), dtype=w.vec3, device=DEV)
            self._Dkey = D.tobytes()
        cv = w.array(np.ascontiguousarray(c, np.float64), dtype=w.float64, device=DEV)
        G = w.array(np.ascontiguousarray(np.asarray(Gm, np.float64)[:3, :4]).ravel(), dtype=w.float64, device=DEV)
        cf = w.array(np.ascontiguousarray(coef, np.float64) if coef is not None else np.zeros(1), dtype=w.float64, device=DEV)
        if self.n:
            w.launch(_K["cons"], dim=self.n, inputs=[self.gm.mesh.id, self.P0, self.Bptr, self.Bcol, self.Bval, cv, G, cf,
                                                       int(deg) if coef is not None else -1, float(scale), self.D],
                     outputs=[self.S, self.G, self.Pc], device=DEV)
        s, g, pc = self.S.numpy().copy(), self.G.numpy().copy(), self.Pc.numpy().copy()
        STATS["cons"] = STATS.get("cons", 0) + 1
        STATS["cons_rows"] = STATS.get("cons_rows", 0) + self.n
        STATS["cons_s"] = STATS.get("cons_s", 0.0) + time.perf_counter() - t
        return s, g, pc
