"""AG (AIglass error_compensator) registration as a library, and its conversion to SG (smartglass) conventions.

AG pipeline (scanreg.py, called by scan_correct.py): register_jig (plate RANSAC -> top-view FFT -> similarity ICP, scale from the
plate plane) -> register_zones (per-part rigid ICP, COVER_REAR in-plane locked) -> residual_field -> correct_path (rigid + bend).
Frames:
  AG: Z-up CAD frame of BONDING_FIXING_JIG_1015 (Z).  X = T_AG(x_cam) = s R x_cam + t (similarity).  M_k = design -> actual (Z).
  SG: W = Y-up frame of BONDING_FIXING_JIG_1028_1.  p_Z = C p_W, C = C_W2Z (path_from_registration.py:46).
      T_jig, T_WC_b: rigid camera -> W.  G_b = T_jig inv(T_WC_b) = design -> actual (W).
Measured (sgfast.ag.cadframe, /home/jet/aiglass_ws/sg_fast/work_ag/cadframe.json): bodies 1-3 of 1015 and 1028_1 coincide after C (max vertex-mesh
distance 0.010-0.016 mm, ICP offset <= 0.0005 mm); the jig plate differs by a translation D_PLATE ~ (-0.003, +0.020, -0.033) mm (W).
Conversions (to_sg):
  A_b      = C^T M_k^-1 T_AG                  exact AG camera -> W map of body b (similarity, scale s)
  T_WC_b   = rigid Kabsch fit of A_b over the scan points AG assigned to body b       ('camera' convention, SG-like, scale dropped)
  T_jig    = rigid Kabsch fit of C^T T_AG over the plate scan points [then D_PLATE]  ('camera' convention)
  G_exact  = [D_PLATE] C^T M_k C              AG's own design -> actual (keeps AG's scale correction)
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor"))
import ag_scanreg as sr  # noqa: E402  (pinned copy, see vendor/SOURCE.txt)

AG_ROOT = Path("/home/jet/aiglass_ws/src/AIglass")
AG_LIVE_SCANREG = AG_ROOT / "error_compensator/scanreg.py"
VENDOR_SHA = "09972690de37f8897377e58f4eaa6f359906d6f7b7f8099d6aad38e6ceaf718b"
DEF_CAD = AG_ROOT / "path_generator/pcd/BONDING_FIXING_JIG_1015_mesh_0.1mm_no_magnet.pcd"
DEF_LABELS = AG_ROOT / "path_generator/work/assign_jig1015_01_nomag.npz"
DEF_META = AG_ROOT / "path_generator/work/brep_meta_jig1015_lin025.json"
C_W2Z = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
C4 = np.eye(4)
C4[:3, :3] = C_W2Z                       # p_Z = C4 p_W
CT4 = C4.T.copy()                        # p_W = CT4 p_Z
D_PLATE_W = np.array([-0.0034, 0.0195, -0.0326])   # 1015 plate -> 1028_1 plate, W (cadframe.json JIG_PLATE icp_trans_mm, rot 1e-5 deg)
# SG body b -> AG zone name
SG2AG = {1: "AG_COVER_REAR", 2: "AG_TEMPLE_LOWER_LEFT", 3: "AG_TEMPLE_LOWER_RIGHT", 4: "SPEAKER_R", 5: "SPEAKER_L"}
SG_NAMES = {1: "COVER_REAR", 2: "TEMPLE_L", 3: "TEMPLE_R", 4: "SPK_R", 5: "SPK_L"}


def live_code_check():
    live = hashlib.sha256(AG_LIVE_SCANREG.read_bytes()).hexdigest()
    return dict(vendor_sha256=VENDOR_SHA, live_sha256=live, same=live == VENDOR_SHA)


def sim4(T):
    return sr.to_mat(T)


def kabsch(X, Y, w=None):
    """Rigid R, t minimizing sum w |R x + t - y|^2. Returns 4x4."""
    w = np.ones(len(X)) if w is None else w
    cx, cy = (w[:, None] * X).sum(0) / w.sum(), (w[:, None] * Y).sum(0) / w.sum()
    H = ((X - cx) * w[:, None]).T @ (Y - cy)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, cy - R @ cx
    return T


def tf(T, X):
    return X @ T[:3, :3].T + T[:3, 3]


class AGSession:
    """Warm AG state: CAD PCD loaded and subsampled (2.1 M points), full-CAD KD-tree built."""

    def __init__(self, cad=DEF_CAD, labels=DEF_LABELS, meta=DEF_META, max_points=2_500_000, build_tree=True):
        t0 = time.time()
        self.cad = sr.load_cad(str(cad), str(labels), str(meta), max_points, "auto")
        self.t_load_cad = time.time() - t0
        t1 = time.time()
        if build_tree:
            sr.cad_tree(self.cad)
        self.t_tree = time.time() - t1
        self.zones = self.cad["zones"]
        self.zk = {b: self.zones.index(n) for b, n in SG2AG.items() if n in self.zones}
        self.code = live_code_check()

    def register(self, pcd, bodies=(1, 2, 3), per_zone=False, lock=sr.INPLANE_LOCK, residual=True, scale=True, voxel=0.5):
        """AG production registration of one capture. per_zone=True runs register_zones once per body with only=[k]
        (exactly what scan_correct does for a path touching body k); False registers all requested bodies in one call."""
        tm = {}
        t0 = time.time()
        S, s0, vp, _ = sr.load_scan(str(pcd))
        tm["load_scan"] = time.time() - t0
        t = time.time()
        jig = sr.register_jig(self.cad, S, s0, vp, scale=scale, voxel=voxel)
        tm["register_jig"] = time.time() - t
        X = sr.apply(jig["T"], S)
        t = time.time()
        ks = [self.zk[b] for b in bodies if b in self.zk]
        M, zres = None, None
        if per_zone:
            M = [sr.IDENT] * len(self.zones)
            zres = [dict(name=z, status="reference" if k == 0 else "skip", n=0) for k, z in enumerate(self.zones)]
            for k in ks:
                Mk, zr = sr.register_zones(self.cad, X, jig["front"], only=[k], lock=lock)
                M[k], zres[k] = Mk[k], zr[k]
        else:
            M, zres = sr.register_zones(self.cad, X, jig["front"], only=ks, lock=lock)
        tm["register_zones"] = time.time() - t
        res = None
        if residual:
            t = time.time()
            res = sr.residual_field(self.cad, X, jig["front"], M)
            tm["residual_field"] = time.time() - t
        return dict(pcd=str(pcd), S=S, X=X, jig=jig, M=M, zres=zres, res=res, bodies=tuple(bodies), per_zone=per_zone, timings=tm)

    # ------------------------------------------------------------------ conversion to SG
    def to_sg(self, r, plate_fix=True, sg_parts=None, bend=False, bend_opts=None):
        """AG registration -> SG conventions (see module docstring). Returns dict of 4x4 arrays (+ deformed vertices if bend)."""
        T_AG = sim4(r["jig"]["T"])
        D = np.eye(4)
        if plate_fix:
            D[:3, 3] = D_PLATE_W
        res, S = r["res"], r["S"]
        out = dict(T_AG=T_AG, scale=float(r["jig"]["scale"]), A={}, T_WC={}, G_exact={}, M_Z={}, status={})
        # rigid jig: Kabsch of C^T T_AG over plate scan points (AG residual zone 0, |r| < 1 mm)
        mj = res["ok"] & (res["zone"] == 0) & (np.abs(res["r"]) < 1.0)
        idx = np.flatnonzero(mj)[:: max(1, int(mj.sum()) // 200000)]
        Ajig = CT4 @ T_AG
        out["T_jig_rigid"] = D @ kabsch(S[idx], tf(Ajig, S[idx]))
        out["n_plate_pts"] = int(mj.sum())
        for b in range(1, 6):
            k = self.zk.get(b)
            Mk = r["M"][k] if k is not None else sr.IDENT
            status = r["zres"][k]["status"] if k is not None else "missing"
            M4 = sim4(Mk)
            out["M_Z"][b] = M4
            out["status"][b] = status
            Ab = CT4 @ np.linalg.inv(M4) @ T_AG
            out["A"][b] = Ab
            out["G_exact"][b] = D @ CT4 @ M4 @ C4
            mb = res["ok"] & (res["zone"] == k) & (np.abs(res["r"]) < 1.0) if k is not None else np.zeros(len(S), bool)
            if mb.sum() >= 100:
                ii = np.flatnonzero(mb)
                out["T_WC"][b] = kabsch(S[ii], tf(Ab, S[ii]))
            else:                                  # no data: body at the jig pose (design placement)
                out["T_WC"][b] = np.linalg.inv(out["G_exact"][b]) @ out["T_jig_rigid"]
        if bend:
            out["deformed"], out["bend_fit"] = self.bend_vertices(r, sg_parts, bend_opts or {})
        return out

    def bend_vertices(self, r, sg_parts, opts):
        """AG bend field D (scanreg.fit_bend, production options) of bodies 1-3 -> SG deformed design vertices (W).
        AG adds D(p) at the actual position p = M_k(C v); in SG terms the design vertex moves by d = R_G^T C^T D(M_k C v)."""
        cad, X, res = self.cad, r["X"], r["res"]
        bo = dict(spacing=sr.BEND_SPACING_MM, smooth=sr.BEND_SMOOTH, comps=sr.BEND_COMPS)
        bo.update(opts)
        deformed, fits = {}, {}
        names = {1: ("AG_COVER_REAR:1",), 2: ("AG_TEMPLE_LOWER_LEFT:1",), 3: ("AG_TEMPLE_LOWER_RIGHT:1",)}
        for b in (1, 2, 3):
            k = self.zk[b]
            if r["M"][k] is sr.IDENT and r["zres"][k]["status"] != "ok":
                continue
            mk = cad["zone"] == k
            Pk = sr.apply(r["M"][k], cad["P"][mk][:: max(1, int(mk.sum()) // 40000)])   # as correct_path does
            f = sr.fit_bend(cad, X, res, int(k), Pk, bo["spacing"], bo["smooth"], bo["comps"])
            if f is None:
                continue
            fits[b] = {kk: vv for kk, vv in f.items() if kk != "D"}
            M4 = sim4(r["M"][k])
            Vs = []
            for p in [p for p in sg_parts if p["name"] in names[b]]:
                V = np.asarray(p["vertices"], np.float64)
                Pact = tf(M4, V @ C_W2Z.T)                 # actual position, Z frame
                dZ = f["D"](Pact)                          # displacement, Z frame
                dW = dZ @ C_W2Z                            # -> W (row vectors: C^T d)
                RG = (CT4 @ M4 @ C4)[:3, :3]
                Vs.append(V + dW @ RG)                     # design-frame displacement R_G^T dW
            deformed[b] = Vs
        return deformed, fits
