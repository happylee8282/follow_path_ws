"""CAD 메쉬 장면: 정확한 point-to-mesh 최근접점 / 법선 / 부품 id 질의 및 렌더.

CAD 샘플링 점이 아니라 정밀 테셀레이션 메쉬(chord 오차 RMS<=0.003mm)에 대한 최근접점을 사용하므로
CAD 샘플링 밀도에 의한 평가 오차가 없다.
"""
from __future__ import annotations

import numpy as np
import open3d as o3d

from cad_io import load_cached
from common import RESULTS, rdir

CAD_CACHE = rdir("f001")
PRODUCT_HOUSINGS = ("AG_COVER_REAR:1", "AG_TEMPLE_LOWER_LEFT:1", "AG_TEMPLE_LOWER_RIGHT:1")


def _tmesh(V, T):
    m = o3d.t.geometry.TriangleMesh()
    m.vertex.positions = o3d.core.Tensor(V.astype(np.float32))
    m.triangle.indices = o3d.core.Tensor(T.astype(np.int32))
    return m


class CadScene:
    def __init__(self, parts=None, groups=("jig", "product", "magnet"), names=None, vertices_override=None):
        parts = parts if parts is not None else load_cached(CAD_CACHE)
        self.parts = [p for p in parts if p["group"] in groups and (names is None or p["name"] in names)]
        self.scene = o3d.t.geometry.RaycastingScene()
        self.gid2part = {}
        for k, p in enumerate(self.parts):
            V = p["vertices"] if vertices_override is None else vertices_override[k]
            gid = self.scene.add_triangles(_tmesh(V, p["triangles"]))
            self.gid2part[gid] = k
        self.names = [p["name"] for p in self.parts]
        self.groups = np.array([p["group"] for p in self.parts])
        self._lut = np.full(max(self.gid2part) + 2, -1)
        for g, k in self.gid2part.items():
            self._lut[g] = k

    def closest(self, X: np.ndarray) -> dict:
        r = self.scene.compute_closest_points(o3d.core.Tensor(X.astype(np.float32)))
        q = r["points"].numpy().astype(np.float64)
        n = r["primitive_normals"].numpy().astype(np.float64)
        gid = r["geometry_ids"].numpy().astype(np.int64)
        part = self._lut[np.clip(gid, 0, len(self._lut) - 1)]
        prim = r["primitive_ids"].numpy().astype(np.int64)
        d = X - q
        return dict(q=q, n=n, part=part, prim=prim, dist=np.linalg.norm(d, axis=1), p2pl=(d * n).sum(1))

    def raycast(self, origins: np.ndarray, dirs: np.ndarray) -> dict:
        rays = o3d.core.Tensor(np.c_[origins, dirs].astype(np.float32))
        r = self.scene.cast_rays(rays)
        t = r["t_hit"].numpy().astype(np.float64)
        gid = r["geometry_ids"].numpy().astype(np.int64)
        hit = np.isfinite(t)
        part = np.full(len(t), -1)
        part[hit] = self._lut[gid[hit]]
        return dict(t=t, hit=hit, part=part, n=r["primitive_normals"].numpy().astype(np.float64),
                    prim=r["primitive_ids"].numpy().astype(np.int64))

    def topview(self, xr, zr, res=0.2, y0=100.0):
        """+Y 위에서 -Y 방향 직교 투영 높이맵 (W 좌표계)."""
        xs = np.arange(xr[0], xr[1], res)
        zs = np.arange(zr[0], zr[1], res)
        X, Z = np.meshgrid(xs, zs, indexing="ij")
        o = np.c_[X.ravel(), np.full(X.size, y0), Z.ravel()]
        d = np.tile([0, -1.0, 0], (X.size, 1))
        r = self.raycast(o, d)
        Hm = np.where(r["hit"], y0 - r["t"], np.nan).reshape(X.shape)
        Pm = r["part"].reshape(X.shape)
        return xs, zs, Hm, Pm, r["n"].reshape(X.shape + (3,))


def transform(T, X):
    return X @ T[:3, :3].T + T[:3, 3]


def inv(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti
