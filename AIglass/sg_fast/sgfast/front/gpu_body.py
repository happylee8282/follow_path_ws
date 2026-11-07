"""GpuBodyScene -- drop-in for scene.CadScene.closest() of one SG body on the GPU (Warp), with canonical tie-breaking (r15a.ctie v4).

Used by the R12 multistart (sgfast.front.pool.r12_start, engine 'gpu'): SG's icp() is unchanged, only its MeshTarget's scene is this
object. The Warp mesh holds the merged triangles of the body's CAD parts (float32, LBVH); the engine's closest triangle is replaced by
ctie's canonical one (exact float64 closest point / normal, ties by lowest triangle id over welded vertices), so the result does not
depend on the engine (Embree / Warp CUDA / Warp CPU) -- except two separate patches within float32 resolution of each other
(cloud.progress.md section 16). Returns the same dict as CadScene.closest: q, n, part, prim (part-local), dist, p2pl.
Device: env SGFAST_WARP_DEVICE (default cuda:0; 'cpu' = Warp CPU backend for cloud tests). engine='embree': the same canonical
result from an Open3D/Embree query of the merged mesh (CPU; isolates the effect of the tie rule from the GPU). Zero-area triangles are
dropped (they made Warp miss on b3, Jetson section 13).
"""
from __future__ import annotations

import numpy as np


class GpuBodyScene:
    def __init__(self, parts, engine="warp"):
        from sgfast.r15a import ctie, gpu
        Vs, Ts, offs, pid = [], [], [0], []
        for k, p in enumerate(parts):
            V = np.asarray(p["vertices"], np.float64)
            T = np.asarray(p["triangles"], np.int64)
            Vs.append(V)
            Ts.append(T + offs[-1])
            pid.append(np.full(len(T), k, np.int64))
            offs.append(offs[-1] + len(V))
        self.V = np.vstack(Vs)
        T_all = np.vstack(Ts)
        part_all = np.concatenate(pid)
        tri_off = np.cumsum([0] + [len(t) for t in Ts])
        local_all = np.arange(len(T_all)) - tri_off[part_all]
        # zero-area triangles (b3 has some) never carry a usable normal and made Warp's query miss (Jetson section 13): drop them
        A, B, C = self.V[T_all[:, 0]], self.V[T_all[:, 1]], self.V[T_all[:, 2]]
        keep = np.linalg.norm(np.cross(B - A, C - A), axis=1) > 1e-12
        self.n_degenerate = int((~keep).sum())
        self.T = T_all[keep]
        self.part_of_tri = part_all[keep]
        self.local_prim = local_all[keep]
        self.names = [p["name"] for p in parts]
        import os
        # static body mesh: a SAH tree once (default since J-5: faster than LBVH on the Orin, same picks; SGFAST_R12_BVH=lbvh for the old one)
        self.gm = gpu.GpuMesh(self.V.astype(np.float32), self.T, constructor=os.environ.get("SGFAST_R12_BVH", "sah")) \
            if engine == "warp" else None
        self.engine = engine
        if engine == "embree":
            import open3d as o3d
            m = o3d.t.geometry.TriangleMesh()
            m.vertex.positions = o3d.core.Tensor(self.V.astype(np.float32))
            m.triangle.indices = o3d.core.Tensor(self.T.astype(np.int32))
            self.rs = o3d.t.geometry.RaycastingScene()
            self.rs.add_triangles(m)
            self._o3d = o3d
        adj = ctie.vertex_triangles(self.T, len(self.V), ctie.weld_ids(self.V))
        self.adj = adj + (ctie.vertex_rings(adj[0], adj[1]),)
        self._ctie = ctie
        self.spheres = ctie.tri_spheres(self.V, self.T)          # static body mesh: once
        import os
        self.band = float(os.environ.get("SGFAST_R12_TIE_BAND", "1e-4"))   # v5 tie band for R12 (cloud.progress.md section 25)

    def closest(self, X):
        X = np.asarray(X, np.float64)
        X32 = X.astype(np.float32)
        if self.gm is not None:
            prim = self.gm.closest(X32)["primitive_ids"].astype(np.int64)
        else:
            prim = self.rs.compute_closest_points(self._o3d.core.Tensor(X32))["primitive_ids"].numpy().astype(np.int64)
        p, Q, _, N = self._ctie.canonical_v5(X32.astype(np.float64), self.V, self.T, prim, None, self.adj, self.spheres, self.band)
        d = X - Q
        return dict(q=Q, n=N, part=self.part_of_tri[p], prim=self.local_prim[p], dist=np.linalg.norm(d, axis=1), p2pl=(d * N).sum(1))
