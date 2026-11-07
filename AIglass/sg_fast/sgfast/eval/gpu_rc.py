"""(copied from prof_gpu/src/gpu_backend.py, unchanged API) EXPERIMENT (prof_gpu): NVIDIA Warp stand-in for open3d.t.geometry.RaycastingScene, enabled with SG_GPU=1.

Only compute_closest_points and count_intersections run on the GPU; every other RaycastingScene method
(cast_rays, compute_signed_distance, ...) falls back to a lazily built Embree scene with the same triangles.
Outputs mimic Open3D: points/primitive_uvs/primitive_normals float32, geometry_ids/primitive_ids uint32,
count_intersections int32. primitive_uvs = (w1, w2) with p = (1-w1-w2) v0 + w1 v1 + w2 v2.
Run with the SG venv plus PYTHONPATH=/home/jet/aiglass_ws/sg_fast/prof_gpu/pylib (warp only).
"""
from __future__ import annotations

import os
import time

import numpy as np

ENABLED = os.environ.get("SG_GPU", "") == "1"
STATS = dict(closest_calls=0, closest_pts=0, closest_s=0.0, count_calls=0, count_rays=0, count_s=0.0, builds=0, build_s=0.0)
_wp = None
_K = {}


def _warp():
    global _wp
    if _wp is None:
        os.environ.setdefault("WARP_CACHE_PATH", "/home/jet/aiglass_ws/sg_fast/warpcache")
        import warp as wp
        wp.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]
        wp.config.quiet = True
        wp.init()

        @wp.kernel
        def k_closest(mesh: wp.uint64, X: wp.array(dtype=wp.vec3), maxd: float, Q: wp.array(dtype=wp.vec3),
                      N: wp.array(dtype=wp.vec3), F: wp.array(dtype=wp.int32), UV: wp.array(dtype=wp.vec2)):
            i = wp.tid()
            r = wp.mesh_query_point_no_sign(mesh, X[i], maxd)
            if r.result:
                Q[i] = wp.mesh_eval_position(mesh, r.face, r.u, r.v)
                N[i] = wp.mesh_eval_face_normal(mesh, r.face)
                F[i] = r.face
                UV[i] = wp.vec2(r.v, 1.0 - r.u - r.v)
            else:
                F[i] = -1

        @wp.kernel
        def k_count(mesh: wp.uint64, O: wp.array(dtype=wp.vec3), D: wp.array(dtype=wp.vec3), C: wp.array(dtype=wp.int32)):
            i = wp.tid()
            C[i] = wp.mesh_query_ray_count_intersections(mesh, O[i], D[i])

        _K.update(closest=k_closest, count=k_count)
        _wp = wp
    return _wp


class _A:
    __slots__ = ("a",)

    def __init__(self, a):
        self.a = a

    def numpy(self):
        return self.a


def _np(t, cols):
    a = t.numpy() if hasattr(t, "numpy") else np.asarray(t)
    return np.ascontiguousarray(a.reshape(-1, cols), dtype=np.float32), a.shape[:-1]


class GpuRaycastingScene:
    """Subset of open3d.t.geometry.RaycastingScene used by SG, on the GPU (Warp LBVH, float32)."""

    def __init__(self, nthreads=0, device=None):
        self._V, self._T = [], []
        self._mesh = None
        self._emb = None
        self.device = "cuda:0"

    def add_triangles(self, mesh, *args):
        if args or not hasattr(mesh, "triangle"):
            raise NotImplementedError("GpuRaycastingScene.add_triangles(TriangleMesh) only")
        self._V.append(np.asarray(mesh.vertex.positions.numpy(), np.float32))
        self._T.append(np.asarray(mesh.triangle.indices.numpy(), np.int64))
        self._mesh, self._emb = None, None
        return len(self._V) - 1

    def _build(self):
        wp = _warp()
        t = time.perf_counter()
        voff = np.cumsum([0] + [len(v) for v in self._V])
        self._toff = np.cumsum([0] + [len(t_) for t_ in self._T])
        V = np.vstack(self._V)
        T = np.vstack([t_ + o for t_, o in zip(self._T, voff[:-1])]).astype(np.int32)
        self._points = wp.array(V, dtype=wp.vec3, device=self.device)
        self._indices = wp.array(T.ravel(), dtype=wp.int32, device=self.device)
        self._mesh = wp.Mesh(points=self._points, indices=self._indices, bvh_constructor=os.environ.get("SG_GPU_BVH", "lbvh"))
        wp.synchronize()
        STATS["builds"] += 1
        STATS["build_s"] += time.perf_counter() - t

    def compute_closest_points(self, query_points, nthreads=0):
        wp = _warp()
        if self._mesh is None:
            self._build()
        t = time.perf_counter()
        X, shp = _np(query_points, 3)
        n = len(X)
        Xd = wp.array(X, dtype=wp.vec3, device=self.device)
        Q = wp.empty(n, dtype=wp.vec3, device=self.device)
        N = wp.empty(n, dtype=wp.vec3, device=self.device)
        F = wp.empty(n, dtype=wp.int32, device=self.device)
        UV = wp.empty(n, dtype=wp.vec2, device=self.device)
        if n:
            wp.launch(_K["closest"], dim=n, inputs=[self._mesh.id, Xd, 1.0e6], outputs=[Q, N, F, UV], device=self.device)
        f = F.numpy()
        if n and (f < 0).any():
            raise RuntimeError("GPU closest point query returned no hit")
        g = np.searchsorted(self._toff, f, side="right") - 1
        out = {"points": _A(Q.numpy().reshape(shp + (3,))), "primitive_normals": _A(N.numpy().reshape(shp + (3,))),
               "geometry_ids": _A(g.astype(np.uint32).reshape(shp)), "primitive_ids": _A((f - self._toff[g]).astype(np.uint32).reshape(shp)),
               "primitive_uvs": _A(UV.numpy().reshape(shp + (2,)))}
        STATS["closest_calls"] += 1
        STATS["closest_pts"] += n
        STATS["closest_s"] += time.perf_counter() - t
        return out

    def count_intersections(self, rays, nthreads=0):
        wp = _warp()
        if self._mesh is None:
            self._build()
        t = time.perf_counter()
        R, shp = _np(rays, 6)
        n = len(R)
        O = wp.array(np.ascontiguousarray(R[:, :3]), dtype=wp.vec3, device=self.device)
        D = wp.array(np.ascontiguousarray(R[:, 3:]), dtype=wp.vec3, device=self.device)
        C = wp.empty(n, dtype=wp.int32, device=self.device)
        if n:
            wp.launch(_K["count"], dim=n, inputs=[self._mesh.id, O, D], outputs=[C], device=self.device)
        c = C.numpy().reshape(shp)
        STATS["count_calls"] += 1
        STATS["count_rays"] += n
        STATS["count_s"] += time.perf_counter() - t
        return _A(c)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if self._emb is None:                          # Embree fallback for other methods
            import open3d as o3d
            self._emb = o3d.t.geometry.RaycastingScene()
            for V, T in zip(self._V, self._T):
                m = o3d.t.geometry.TriangleMesh()
                m.vertex.positions = o3d.core.Tensor(V)
                m.triangle.indices = o3d.core.Tensor(T.astype(np.int32))
                self._emb.add_triangles(m)
        return getattr(self._emb, name)


class RotEmbreeScene:
    """Embree with every triangle's vertex order rotated (v1, v2, v0): same geometry and orientation, so only tie-breaking
    and float rounding can change. primitive_uvs are mapped back to the original vertex order. (SG_GPU=rot)"""

    def __init__(self, nthreads=0, device=None):
        import open3d as o3d
        self._o3d = o3d
        self._s = o3d.t.geometry.RaycastingScene()

    def add_triangles(self, mesh, *args):
        o3d = self._o3d
        m = o3d.t.geometry.TriangleMesh()
        m.vertex.positions = mesh.vertex.positions
        m.triangle.indices = o3d.core.Tensor(np.ascontiguousarray(mesh.triangle.indices.numpy()[:, [1, 2, 0]]))
        return self._s.add_triangles(m)

    def compute_closest_points(self, q, nthreads=0):
        r = self._s.compute_closest_points(q, nthreads=nthreads)
        uv = r["primitive_uvs"].numpy()
        out = {k: _A(r[k].numpy()) for k in ("points", "primitive_normals", "geometry_ids", "primitive_ids")}
        out["primitive_uvs"] = _A(np.stack([1.0 - uv[..., 0] - uv[..., 1], uv[..., 0]], -1).astype(np.float32))
        return out

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._s, name)


ROT = os.environ.get("SG_GPU", "") == "rot"


def new_scene():
    if ENABLED:
        return GpuRaycastingScene()
    if ROT:
        return RotEmbreeScene()
    import open3d as o3d
    return o3d.t.geometry.RaycastingScene()


def report(tag=""):  # noqa: E302
    if ENABLED:
        s = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in STATS.items()}
        print(f"[gpu_backend]{tag} pid={os.getpid()} {s}", flush=True)


if ENABLED:
    import atexit
    atexit.register(report, " exit")
