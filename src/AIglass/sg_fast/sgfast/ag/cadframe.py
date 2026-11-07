"""How AG's CAD (BONDING_FIXING_JIG_1015, Z-up, brep_mesh_jig1015_lin025.npz) relates to SG's CAD (1028_1 STEP, Y-up W frame,
results/f001_v4 cache).

SG documents the axis change C_W2Z ((x, y, z)_Z = (x, -z, y)_W, path_from_registration.py:46) and checked nominal bead points against
the W mesh (max 0.03 mm). Here the relation is measured per part:
  1. AG mesh vertices of a part -> W with C^T, exact closest distance to SG's mesh of the same part (Open3D RaycastingScene).
  2. Rigid point-to-plane ICP (AG vertices -> SG mesh, Tukey) to find any residual design offset between the two CAD versions.
usage: python -m sgfast.ag.cadframe [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

AG_ROOT = Path("/home/jet/aiglass_ws/src/AIglass")
AG_MESH = AG_ROOT / "path_generator/work/brep_mesh_jig1015_lin025.npz"
AG_META = AG_ROOT / "path_generator/work/brep_meta_jig1015_lin025.json"
SG_CACHE = Path("/home/jet/aiglass_ws/sg_fast/ref_base/results/f001_v4")
C_W2Z = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)      # p_Z = C p_W  (SG path_from_registration.py:46)

# SG body -> CAD part names (SG segment.BODIES), AG part names (brep_meta 'part')
PAIRS = {
    "JIG_PLATE": (("BONDING_FIXING_JIG_PLATE:1",), ("BONDING_FIXING_JIG_PLATE",)),
    "COVER_REAR": (("AG_COVER_REAR:1",), ("AG_COVER_REAR",)),
    "TEMPLE_L": (("AG_TEMPLE_LOWER_LEFT:1",), ("AG_TEMPLE_LOWER_LEFT",)),
    "TEMPLE_R": (("AG_TEMPLE_LOWER_RIGHT:1",), ("AG_TEMPLE_LOWER_RIGHT",)),
}


def load_sg_parts(cache=SG_CACHE):
    meta = json.loads((cache / "cad_parts.json").read_text())
    d = np.load(cache / "cad_parts.npz")
    return [dict(name=m["name"], group=m["group"], V=d[f"v{m['idx']}"].astype(np.float64), T=d[f"t{m['idx']}"]) for m in meta["parts"]]


def load_ag_mesh():
    z = np.load(AG_MESH)
    m = json.loads(AG_META.read_text())
    part_of_face = np.array([m[str(i)]["part"] for i in range(len(m))], object)
    return z["VP"].astype(np.float64), z["VN"].astype(np.float64), z["VF"], z["TRI"], part_of_face


def scene_of(V, T):
    import open3d as o3d
    sc = o3d.t.geometry.RaycastingScene()
    m = o3d.t.geometry.TriangleMesh()
    m.vertex.positions = o3d.core.Tensor(V.astype(np.float32))
    m.triangle.indices = o3d.core.Tensor(np.asarray(T).astype(np.int32))
    sc.add_triangles(m)
    return sc


def closest(sc, X):
    import open3d as o3d
    r = sc.compute_closest_points(o3d.core.Tensor(X.astype(np.float32)))
    q = r["points"].numpy().astype(np.float64)
    n = r["primitive_normals"].numpy().astype(np.float64)
    d = X - q
    return np.linalg.norm(d, axis=1), (d * n).sum(1), q, n


def rigid_icp(X, sc, iters=60, c=0.1):
    """Tukey p2pl ICP of points X onto mesh scene; returns 4x4 T (X -> mesh frame), residual stats."""
    from scipy.spatial.transform import Rotation as Rot
    T = np.eye(4)
    for _ in range(iters):
        Y = X @ T[:3, :3].T + T[:3, 3]
        d, r, q, n = closest(sc, Y)
        ok = (d < 1.0) & np.isfinite(r) & np.isfinite(n).all(1)
        w = np.where(np.abs(r[ok]) < c, (1 - (r[ok] / c) ** 2) ** 2, 0.0)
        cen = Y[ok].mean(0)
        A = np.c_[np.cross(Y[ok] - cen, n[ok]), n[ok]]
        H = (A * w[:, None]).T @ A + 1e-9 * np.eye(6)
        x = np.linalg.solve(H, -(A * w[:, None]).T @ r[ok])
        D = np.eye(4)
        D[:3, :3] = Rot.from_rotvec(x[:3]).as_matrix()
        D[:3, 3] = cen - D[:3, :3] @ cen + x[3:]
        T = D @ T
        if np.linalg.norm(x[:3]) < 1e-9 and np.linalg.norm(x[3:]) < 1e-7:
            break
    Y = X @ T[:3, :3].T + T[:3, 3]
    d, r, _, _ = closest(sc, Y)
    return T, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    sg = load_sg_parts()
    VP, VN, VF, TRI, pof = load_ag_mesh()
    vpart = pof[VF]
    out = dict(C_W2Z=C_W2Z.tolist(), ag_mesh=str(AG_MESH), sg_cache=str(SG_CACHE), parts={})
    for key, (sg_names, ag_names) in PAIRS.items():
        Vs = [p for p in sg if p["name"] in sg_names]
        off, Vl, Tl = 0, [], []
        for p in Vs:
            Vl.append(p["V"]); Tl.append(p["T"] + off); off += len(p["V"])
        sc = scene_of(np.vstack(Vl), np.vstack(Tl))
        Pz = VP[np.isin(vpart, ag_names)]
        Pw = Pz @ C_W2Z                     # p_W = C^T p_Z (row vectors: p_Z @ C)
        d, r, _, _ = closest(sc, Pw)
        T, d2 = rigid_icp(Pw, sc)
        ang = float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1))))
        disp = np.linalg.norm(Pw @ T[:3, :3].T + T[:3, 3] - Pw, axis=1)
        out["parts"][key] = dict(
            n_ag_vertices=int(len(Pz)), n_sg_vertices=int(off),
            dist_axis_change_only_mm=dict(median=float(np.median(d)), p95=float(np.percentile(d, 95)), p99=float(np.percentile(d, 99)),
                                          max=float(d.max()), frac_gt_0p05=float((d > 0.05).mean())),
            icp_T_ag_to_sg_W=T.tolist(), icp_rot_deg=ang, icp_trans_mm=T[:3, 3].tolist(),
            icp_max_vertex_disp_mm=float(disp.max()),
            dist_after_icp_mm=dict(median=float(np.median(d2)), p95=float(np.percentile(d2, 95)), max=float(d2.max())))
        print(key, json.dumps(out["parts"][key]["dist_axis_change_only_mm"]), "icp rot %.5f deg, trans %s, max disp %.4f mm"
              % (ang, np.round(T[:3, 3], 4).tolist(), disp.max()), flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    sys.exit(main() and 0)
