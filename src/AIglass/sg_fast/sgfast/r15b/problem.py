"""r15b: SG R15 problem definition (objective, constraints, starts) rebuilt without SG's heavy imports.

Everything here reproduces SG's definitions (contact_lift.LiftBody, contact_rigid.*, nonrigid.FFD2D) with the same arithmetic;
only the geometric engine differs (GPU closest / signed distance from geom.py).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

# ----------------------------------------------------------------------------- SG constants (contact_rigid.py, contact_lift.py)
TOL, FEAS, REPORT_EXCESS = 0.1, 0.005, 0.02
C_T, TAU, NU = 0.3, 0.3, 1.0
CAP_R, CAP_T, CAP_C = np.radians(0.1), 0.1, 0.1
CAND_R, NEAR_LIN = 2.5, 0.6
FACE_NEAR, FACE_COARSE, FACE_FINE, FEAS_FACE = 1.0, 0.1, 0.02, 0.01
CUT_ROUNDS, CUT_ADD = 6, 400
PRED_STAT = 1e-3
N_RAYS, SEED = 7, 20261029
POLY_SCALE = 100.0
SCHED_NEAR = ((0.75, 25), (0.5, 80))
SCHED_FAR = ((1.5, 20), (0.75, 25), (0.5, 80))
FACE_MAX_HOT = 3000
H_LIFT, LAM_B, LAM_0, LAM_AFF = 15.0, 1.0, 1e-6, 1e3
STARTS = ("R12", "design", "R12_pert1")
BODIES = {1: ("COVER_REAR", ("AG_COVER_REAR:1",)), 2: ("TEMPLE_L", ("AG_TEMPLE_LOWER_LEFT:1",)),
          3: ("TEMPLE_R", ("AG_TEMPLE_LOWER_RIGHT:1",))}
CACHE = Path(os.environ.get("R15B_CACHE", "/home/jet/aiglass_ws/sg_fast/work_r15b/cache"))


def tukey_rho(r):
    a = np.minimum(np.abs(r) / C_T, 1.0)
    return C_T * C_T / 6.0 * (1 - (1 - a * a) ** 3)


def tukey_w(r):
    a = np.abs(r)
    return np.where(a <= C_T, (1 - (a / C_T) ** 2) ** 2, 0.0)


def se3(xi):
    from scipy.spatial.transform import Rotation as Rot
    T = np.eye(4)
    T[:3, :3] = Rot.from_rotvec(xi[:3]).as_matrix()
    T[:3, 3] = xi[3:]
    return T


def transform(T, X):
    return X @ T[:3, :3].T + T[:3, 3]


def rot_deg(T1, T2):
    D = np.linalg.inv(T1) @ T2
    return float(np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1))))


# ----------------------------------------------------------------------------- nonrigid.FFD2D (same code)
def _bspline_w(t):
    t2, t3 = t * t, t * t * t
    return np.stack([(1 - t) ** 3 / 6, (3 * t3 - 6 * t2 + 4) / 6, (-3 * t3 + 3 * t2 + 3 * t + 1) / 6, t3 / 6], -1)


class FFD2D:
    def __init__(self, xr, zr, h):
        self.h = h
        self.x0, self.z0 = xr[0] - h, zr[0] - h
        self.nx = int(np.ceil((xr[1] - xr[0]) / h)) + 3
        self.nz = int(np.ceil((zr[1] - zr[0]) / h)) + 3
        self.n = self.nx * self.nz

    def basis(self, X):
        gx = (X[:, 0] - self.x0) / self.h
        gz = (X[:, 2] - self.z0) / self.h
        ix, iz = np.floor(gx).astype(int), np.floor(gz).astype(int)
        wx, wz = _bspline_w(gx - ix), _bspline_w(gz - iz)
        rows, cols, vals = [], [], []
        r = np.arange(len(X))
        for a in range(4):
            for b in range(4):
                cx = np.clip(ix - 1 + a, 0, self.nx - 1)
                cz = np.clip(iz - 1 + b, 0, self.nz - 1)
                rows.append(r); cols.append(cx * self.nz + cz); vals.append(wx[:, a] * wz[:, b])
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(X), self.n))

    def bending_operator(self):
        idx = np.arange(self.n).reshape(self.nx, self.nz)
        rows, cols, vals = [], [], []
        k = 0
        for (sx, sz) in [((0, 1, 2), (0, 0, 0)), ((0, 0, 0), (0, 1, 2))]:
            for i in range(self.nx - sx[2]):
                for j in range(self.nz - sz[2]):
                    for c, w in zip(range(3), (1, -2, 1)):
                        rows.append(k); cols.append(idx[i + sx[c], j + sz[c]]); vals.append(w)
                    k += 1
        for i in range(self.nx - 1):
            for j in range(self.nz - 1):
                for (a, b, w) in [(0, 0, 1), (1, 1, 1), (1, 0, -1), (0, 1, -1)]:
                    rows.append(k); cols.append(idx[i + a, j + b]); vals.append(w * np.sqrt(2))
                k += 1
        return sp.csr_matrix((vals, (rows, cols)), shape=(k, self.n)) / self.h ** 2


# ----------------------------------------------------------------------------- loading (no OCP / open3d needed)
def sg_paths(root, series):
    root = Path(root)
    os.environ["SG_SERIES"] = series
    if str(root / "src") not in sys.path:
        sys.path.insert(0, str(root / "src"))
    return root


def load_parts(root):
    cache_dir = Path(root) / "results" / "f001_v4"
    meta = json.loads((cache_dir / "cad_parts.json").read_text())
    d = np.load(cache_dir / "cad_parts.npz")
    return [dict(name=m["name"], path=m["path"], group=m["group"], vertices=d[f"v{m['idx']}"], triangles=d[f"t{m['idx']}"])
            for m in meta["parts"] if m["group"] in ("jig", "product")]


def weld(V, T, tol=1e-6):
    key = np.round(V / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    Tw = inv.ravel()[T]
    Tw = Tw[(Tw[:, 0] != Tw[:, 1]) & (Tw[:, 1] != Tw[:, 2]) & (Tw[:, 0] != Tw[:, 2])]
    return V[first], Tw


def closed_manifold_check(V, T):
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    _, cnt = np.unique(np.sort(e, 1), axis=0, return_counts=True)
    _, dcnt = np.unique(e, axis=0, return_counts=True)
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    vol = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)
    info = dict(n_vertices=int(len(V)), n_triangles=int(len(T)), open_edges=int((cnt == 1).sum()),
                nonmanifold_edges=int((cnt > 2).sum()), dup_directed_edges=int((dcnt > 1).sum()), volume_mm3=vol)
    ok = info["open_edges"] == 0 and info["nonmanifold_edges"] == 0 and info["dup_directed_edges"] == 0 and vol > 0
    return ok, info


def _sha(*arrs):
    h = hashlib.sha1()
    for a in arrs:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()[:20]


def welded_jig(parts):
    """welded jig meshes + closed-manifold check, cached on disk (CAD only, per session)."""
    jig = [(np.asarray(p["vertices"], np.float64), np.asarray(p["triangles"])) for p in parts if p["group"] == "jig"]
    key = _sha(*[x for V, T in jig for x in (V, T)])
    f = CACHE / f"weld_{key}.npz"
    if f.exists():
        Z = np.load(f)
        return [(Z[f"V{i}"], Z[f"T{i}"]) for i in range(int(Z["k"]))], json.loads(str(Z["checks"]))
    out, checks = [], []
    for V, T in jig:
        Vw, Tw = weld(V, T)
        ok, info = closed_manifold_check(Vw, Tw)
        if not ok:
            raise RuntimeError(f"jig is not a closed oriented 2-manifold {info}")
        out.append((Vw, Tw))
        checks.append(info)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(f, k=len(out), checks=json.dumps(checks), **{f"V{i}": v for i, (v, _) in enumerate(out)},
             **{f"T{i}": t for i, (_, t) in enumerate(out)})
    return out, checks


def ray_dirs(n_rays=N_RAYS, seed=SEED):
    D = np.random.default_rng(seed).normal(size=(n_rays, 3))
    D = D / np.linalg.norm(D, axis=1, keepdims=True)
    assert np.abs(D).max() < 0.99
    return D


def load_series(root, series, base_exp="R12_piecewise_tukey_multistart"):
    """per-capture inputs in SG layout: PCD points, eval sets, jig warp, R12 poses."""
    root = sg_paths(root, series)
    t0 = time.time()
    import common  # SG: series -> PCD path (light module)
    P = common.load_pcd()
    E = np.load(root / "results" / f"f002_{series}" / "eval_sets.npz")
    SETS = {k: E[k] for k in E.files}
    LAB, VALID, SPLIT = SETS["label"], SETS["valid"], SETS["split"]
    DEV = np.nonzero((LAB >= 1) & VALID & (SPLIT == 0))[0]
    wz = np.load(root / "results" / f"f002_{series}" / "jig_warp.npz")
    assert abs(float(wz["scale"]) - POLY_SCALE) < 1e-9
    Tz = dict(np.load(root / "results" / f"experiments_{series}" / base_exp / "transforms.npz"))
    return dict(root=root, series=series, P=P, SETS=SETS, LAB=LAB, DEV=DEV, T_jig=SETS["T_jig"], coef=np.asarray(wz["coef"], np.float64),
                deg=int(wz["degree"]), Tz=Tz, t_load=time.time() - t0)


# ----------------------------------------------------------------------------- per-body static (CAD-only) data, cacheable per session
class BodyCAD:
    def __init__(self, parts, b):
        self.b, self.nm = b, BODIES[b][0]
        ps = [p for p in parts if p["name"] in BODIES[b][1]]
        self.V0 = np.vstack([p["vertices"] for p in ps]).astype(np.float64)
        tris, off = [], 0
        for p in ps:
            tris.append(np.asarray(p["triangles"]) + off)
            off += len(p["vertices"])
        self.Tri = np.vstack(tris)
        e = [np.linalg.norm(self.V0[self.Tri[:, (k + 1) % 3]] - self.V0[self.Tri[:, k]], axis=1) for k in range(3)]
        self.emax = np.max(np.stack(e, 1), 1)
        lo, hi = self.V0.min(0), self.V0.max(0)
        self.ffd = FFD2D((lo[0], hi[0]), (lo[2], hi[2]), H_LIFT)
        self.n = self.ffd.n
        self.Bv = self.ffd.basis(self.V0).tocsr()
        self.L = self.ffd.bending_operator()
        xc, zc = self.V0[:, 0] - self.V0[:, 0].mean(), self.V0[:, 2] - self.V0[:, 2].mean()
        Aff = np.c_[np.ones(len(self.V0)), xc / max(np.abs(xc).max(), 1e-9), zc / max(np.abs(zc).max(), 1e-9)]
        self.Q = (sp.csr_matrix(Aff.T) @ self.Bv).toarray() / len(self.V0)
        self.a_v = None
        self.design_overlap = None

    def R_for(self, N):
        L = self.L
        return (LAM_B * N / max(L.shape[0], 1) * (L.T @ L) + LAM_0 * N / self.n * sp.eye(self.n)).toarray() + LAM_AFF * N * (self.Q.T @ self.Q)


def design_allowance_embree(V, sf):
    """contact_rigid.design_allowance with SG's own ExactSD (Embree) instance sf."""
    s, _, _ = sf.query(V, parity_max=CAND_R)
    return np.maximum(TOL, np.maximum(0.0, -s)), float(max(0.0, -s.min()))


def vertex_allowance(cad, parts, root):
    """a_v for the CAD vertices (CAD only): Embree ExactSD flat jig, cached on disk."""
    key = _sha(cad.V0, *[np.asarray(p["vertices"]) for p in parts if p["group"] == "jig"])
    f = CACHE / f"av_{key}.npz"
    if f.exists():
        Z = np.load(f)
        cad.a_v, cad.design_overlap = Z["a"], float(Z["ov"])
        return
    sys.path.insert(0, str(Path(root) / "src"))
    import contact_rigid as cr
    jig = [(p["vertices"], p["triangles"]) for p in parts if p["group"] == "jig"]
    sf = cr.ExactSD(jig, None, 0, name="flat")
    cad.a_v, cad.design_overlap = design_allowance_embree(cad.V0, sf)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(f, a=cad.a_v, ov=cad.design_overlap)


def starts_for(b, T12, T_jig, src):
    """contact_rigid.starts_for for the first three starts (same rng consumption order)."""
    from scipy.spatial.transform import Rotation as Rot
    rng = np.random.default_rng(SEED + b)
    cen = transform(T12, src).mean(0)

    def perturb(T, rdeg=0.2, tmm=0.2):
        ax = rng.normal(size=3)
        ax /= np.linalg.norm(ax)
        D = np.eye(4)
        D[:3, :3] = Rot.from_rotvec(ax * np.radians(rdeg)).as_matrix()
        dv = rng.normal(size=3)
        D[:3, 3] = cen - D[:3, :3] @ cen + dv / np.linalg.norm(dv) * tmm
        return D @ T
    return {"R12": (T12, SCHED_NEAR), "design": (T_jig.copy(), SCHED_FAR), "R12_pert1": (perturb(T12), SCHED_NEAR)}
