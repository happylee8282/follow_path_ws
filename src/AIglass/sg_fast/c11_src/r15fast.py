"""R15 exactness-preserving speedups (prof_r15 profiling copy only; NOT the production pipeline).

Applied on top of contact_lift_opt (F1-F4). Select with R15_FAST=<comma list> (or 'all'):
  init   light cr._init: no rigid_experiments import (no FULL/PROD/BSC scenes; BSC built lazily for record), jig weld +
         closed-manifold check cached on disk, SW and SF share one RaycastingScene of the welded flat jig      [bit-identical]
  avc    LiftBody design allowance of the CAD vertices cached on disk                                         [bit-identical]
  sdq    ExactSD.query: float32 ray array built once; callers that discard g skip it                           [bit-identical]
  da     design_allowance: 7-ray parity only for 0.1 < d < 2.5 (a = 0.1 for d <= 0.1 whatever the sign)       [bit-identical a]
  fs     face_scan: parity only where the sign can change an output (d > 0.03), Lipschitz certificates from
         signed vertex distances skip samples that cannot be hot/bad, vectorized hot ranking, argsort over
         the bad samples only                                                         [bit-identical up to argsort ties]
  cons   LiftBody.cons: Lipschitz skip of candidates that can be neither near nor violating, sign reuse when
         |s_ref| > displacement, B_all[cand] cached                                      [bit-identical up to 7-ray errors]
  crop   data term: BVH of the triangles within dmax_max + margin of the dev points (rebuilt when the
         dev-point + lift motion since the crop exceeds the margin)                         [exact in theory, ties]
  prune  LDP/NNLS: rows with normalized slack f_j < -R (R >= ||z*||) are never selected by Lawson-Hanson
         (every iterate has ||z_k|| <= ||z*||) -> solve on the kept rows only, verify, else fall back  [path-identical]
  lp0    skip HiGHS when the QP with tau = 0 is feasible (uses tau = 0.0)       [bit-identical iff HiGHS returns 0.0]
  polyfast  contact_rigid.poly_terms / poly_grad: each power u**i, v**j computed once and the products written into a preallocated
         C-contiguous (n, n_terms) array instead of a list + np.stack (same expressions, same values, same shape -> the same
         dgemv)                                                                      [bit-identical; cloud 2026-11-02]
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

import contact_lift as cl
import contact_lift_opt as clo
import contact_rigid as cr

FAST = set(x for x in os.environ.get("R15_FAST", "").split(",") if x)
if "all" in FAST:
    FAST = {"init", "avc", "sdq", "da", "fs", "cons", "crop", "prune", "lp0"}
CACHE = Path(os.environ.get("R15_CACHE", str(Path(__file__).absolute().parents[1] / "cache")))  # 2026-11-06 링크를 따라가지 않게 (common.ROOT 와 같은 이유)
CROP_MARGIN = float(os.environ.get("R15_CROP_MARGIN", "0.5"))
CROP_DMAX = 1.5                 # largest dmax of any R15 schedule (SCHED_FAR); data_metrics uses 0.5
EPS_LIP = 1e-3                  # mm: float32 query rounding allowance in Lipschitz bounds
STATS = dict()


def _st(k, v=1):
    STATS[k] = STATS.get(k, 0) + v


# ----------------------------------------------------------------------------- init
def _sha(*arrs):
    h = hashlib.sha1()
    for a in arrs:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()[:20]


def _welded(meshes, require_closed=True, name=""):
    CACHE.mkdir(parents=True, exist_ok=True)
    key = _sha(*[x for V, T in meshes for x in (np.asarray(V, np.float64), np.asarray(T))])
    f = CACHE / f"weld_{key}.npz"
    if f.exists():
        Z = np.load(f, allow_pickle=False)
        k = int(Z["k"])
        out = [(Z[f"V{i}"], Z[f"T{i}"]) for i in range(k)]
        checks = json.loads(str(Z["checks"]))
        oks = list(Z["oks"])
    else:
        out, checks, oks = [], [], []
        for V, T in meshes:
            Vw, Tw = cr.weld(np.asarray(V, np.float64), np.asarray(T))
            ok, info = cr.closed_manifold_check(Vw, Tw)
            out.append((Vw, Tw))
            checks.append(info)
            oks.append(bool(ok))
        np.savez(f, k=len(out), checks=json.dumps(checks), oks=np.array(oks), **{f"V{i}": v for i, (v, _) in enumerate(out)},
                 **{f"T{i}": t for i, (_, t) in enumerate(out)})
    for info, ok in zip(checks, oks):
        if require_closed and not ok:
            raise RuntimeError(f"{name}: 닫힌 방향성 2-다양체가 아니다 {info}")
    return out, checks


def make_sd(meshes, coef, deg, name="", scene=None, n_rays=cr.N_RAYS, seed=cr.SEED):
    """ExactSD instance identical to ExactSD(meshes, coef, deg) (same welded arrays, same rays) without re-welding."""
    import open3d as o3d
    sd = object.__new__(cr.ExactSD)
    sd.o3c = o3d.core
    welded, checks = _welded(meshes, name=name)
    if scene is None:
        scene = o3d.t.geometry.RaycastingScene()
        for Vw, Tw in welded:
            m = o3d.t.geometry.TriangleMesh()
            m.vertex.positions = o3d.core.Tensor(Vw.astype(np.float32))
            m.triangle.indices = o3d.core.Tensor(Tw.astype(np.int32))
            scene.add_triangles(m)
    sd.scene, sd.name, sd.checks = scene, name, checks
    D = np.random.default_rng(seed).normal(size=(n_rays, 3))
    sd.D = D / np.linalg.norm(D, axis=1, keepdims=True)
    assert np.abs(sd.D).max() < 0.99
    sd.coef = None if coef is None else np.asarray(coef, np.float64)
    sd.deg = int(deg)
    import sys as _sys
    ri = _sys.modules.get("r15_instr")
    if ri is not None and getattr(ri, "_INSTALLED", None):
        ri.wrap_sd(sd)
    return sd


class _LazyBSC(dict):
    def __init__(self, parts):
        super().__init__()
        self._parts = parts

    def __missing__(self, b):
        from scene import CadScene
        from segment import BODIES
        self[b] = CadScene(self._parts, groups=("product",), names=BODIES[b][1])
        return self[b]


def fast_init():
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    from cad_io import load_cached
    from common import load_points, rdir
    from evaluate import load_sets
    from expt import EXP_DIR
    from scene import CAD_CACHE
    P = load_points()
    SETS = load_sets()
    PARTS = load_cached(CAD_CACHE)
    T_JIG = SETS["T_jig"]
    LAB, VALID, SPLIT = SETS["label"], SETS["valid"], SETS["split"]
    DEV = np.nonzero((LAB >= 1) & VALID & (SPLIT == 0))[0]
    wz = np.load(rdir("f002") / "jig_warp.npz")
    assert abs(float(wz["scale"]) - cr.POLY_SCALE) < 1e-9, "jig_warp.npz 의 다항식 정규화가 다르다"
    jig = [(p["vertices"], p["triangles"]) for p in PARTS if p["group"] == "jig"]
    SW = make_sd(jig, wz["coef"], int(wz["degree"]), name="지그(휜, 해석적)")
    SF = make_sd(jig, None, 0, name="지그(평판 CAD)", scene=SW.scene if os.environ.get("R15_SHARE_SD", "1") == "1" else None)
    cr._W.update(P=P, SETS=SETS, PARTS=PARTS, BSC=_LazyBSC(PARTS), DEV=DEV, LAB=LAB, T_jig=T_JIG, EXP_DIR=EXP_DIR,
                 coef=wz["coef"], deg=int(wz["degree"]), SW=SW, SF=SF,
                 Tz=dict(np.load(EXP_DIR / cr.RIGID_INIT / "transforms.npz")))


# ----------------------------------------------------------------------------- ExactSD helpers
def _votes32(sd, Y32):
    """same as ExactSD.votes(Yq) with Y32 = Yq.astype(float32): ray origins/directions cast exactly as np.c_[...].astype(float32)."""
    v = np.zeros(len(Y32), int)
    if not len(Y32):
        return v
    rays = np.empty((len(Y32), 6), np.float32)
    rays[:, :3] = Y32
    for dv in sd.D:
        rays[:, 3:] = dv
        v += sd.scene.count_intersections(sd.o3c.Tensor(rays)).numpy() % 2
    return v


def sd_query(sd, Y, parity_max=None, need_g=True):
    """ExactSD.query with identical s (and g when need_g)."""
    Y = np.asarray(Y, np.float64)
    Yq = sd.unwarp(Y)
    Y32 = Yq.astype(np.float32)
    r = sd.scene.compute_closest_points(sd.o3c.Tensor(Y32))
    q = r["points"].numpy().astype(np.float64)
    d = np.linalg.norm(Yq - q, axis=1)
    vt = np.zeros(len(Y), int)
    idx = np.arange(len(Y)) if parity_max is None else np.nonzero(d < parity_max)[0]
    if len(idx):
        vt[idx] = _votes32(sd, Y32[idx])
    inside = vt * 2 > len(sd.D)
    s = np.where(inside, -d, d)
    if not need_g:
        return s, None, dict(d=d, votes=vt, split=(vt > 0) & (vt < len(sd.D)))
    n = r["primitive_normals"].numpy().astype(np.float64)
    g = n.copy()
    ok = d > 1e-9
    g[ok] = (Yq[ok] - q[ok]) / d[ok, None]
    g[ok & inside] *= -1.0
    if sd.coef is not None:
        bx, bz = cr.poly_grad(Y[:, 0], Y[:, 2], sd.deg)
        fx, fz = bx @ sd.coef, bz @ sd.coef
        g = np.c_[g[:, 0] - fx * g[:, 1], g[:, 1], g[:, 2] - fz * g[:, 1]]
    return s, g, dict(d=d, votes=vt, split=(vt > 0) & (vt < len(sd.D)))


def sd_dist(sd, Y):
    """unsigned distance only (= query(parity_max=0.0) info['d'])."""
    Y = np.asarray(Y, np.float64)
    Yq = sd.unwarp(Y)
    r = sd.scene.compute_closest_points(sd.o3c.Tensor(Yq.astype(np.float32)))
    return np.linalg.norm(Yq - r["points"].numpy().astype(np.float64), axis=1)


def sd_signed_where(sd, Y, sign_mask_fn, parity_max):
    """s with the 7-ray sign evaluated only where sign_mask_fn(d) & (d < parity_max); elsewhere s = +d.
    returns s, d, evaluated-sign mask."""
    Y = np.asarray(Y, np.float64)
    Yq = sd.unwarp(Y)
    Y32 = Yq.astype(np.float32)
    r = sd.scene.compute_closest_points(sd.o3c.Tensor(Y32))
    d = np.linalg.norm(Yq - r["points"].numpy().astype(np.float64), axis=1)
    m = sign_mask_fn(d) & (d < parity_max)
    idx = np.nonzero(m)[0]
    vt = np.zeros(len(Y), int)
    if len(idx):
        vt[idx] = _votes32(sd, Y32[idx])
    inside = vt * 2 > len(sd.D)
    return np.where(inside, -d, d), d, m, Yq, Y32


# ----------------------------------------------------------------------------- design allowance
def da_fast(V):
    """a identical to cr.design_allowance (original); ov is a lower bound (R15 never uses it)."""
    _st("da_calls")
    SF = cr._W["SF"]
    s, d, m, _, _ = sd_signed_where(SF, V, lambda d: d > cr.TOL, cr.CAND_R)
    _st("da_pts", len(d))
    _st("da_par", int(m.sum()))
    return np.maximum(cr.TOL, np.maximum(0.0, -s)), float(max(0.0, -s.min())) if len(s) else 0.0


_AVC = {}


def da_cached(V):
    V = np.asarray(V)
    if len(V) > 20000:                      # only the CAD vertex arrays of LiftBody.__init__ are this large here
        key = _sha(np.asarray(V, np.float64))
        if key in _AVC:
            return _AVC[key][0].copy(), _AVC[key][1]
        f = CACHE / f"avc_{key}.npz"
        if f.exists():
            Z = np.load(f)
            _AVC[key] = (Z["a"], float(Z["ov"]))
            return Z["a"].copy(), float(Z["ov"])
        a, ov = _DA_INNER(V)
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(f, a=a, ov=ov)
        _AVC[key] = (a, ov)
        return a.copy(), ov
    return _DA_INNER(V)


# ----------------------------------------------------------------------------- face_scan
D_SIGN_SW = 0.03     # mm: an inside sample with d <= 0.03 can be neither hot (needs d > a - 0.06 >= 0.04), bad (d > 0.105) nor over tol (d > 0.12)


def _pad2(X):
    """numpy matmul takes a different BLAS path for a 1-row operand; keep >= 2 rows so row results equal the full-array ones."""
    return np.vstack([X, X]) if len(X) == 1 else X


def _tf_rows(G, X):
    from scene import transform
    return transform(G, _pad2(X))[:len(X)] if len(X) else np.zeros((0, 3))


def _signed_all(sd, Y):
    """true signed distance (7-ray parity for every point, no parity_max) - only used for Lipschitz certificates."""
    Yq = sd.unwarp(_pad2(Y))[:len(Y)]
    Y32 = Yq.astype(np.float32)
    r = sd.scene.compute_closest_points(sd.o3c.Tensor(Y32))
    d = np.linalg.norm(Yq - r["points"].numpy().astype(np.float64), axis=1)
    vt = _votes32(sd, Y32)
    return np.where(vt * 2 > len(sd.D), -d, d)


def _signed_rows(sd, Y, lo, pm):
    """s exactly as ExactSD.query(Y, parity_max=pm) for rows with lo < d < pm; s = +d elsewhere. returns s, d, signed-mask."""
    if not len(Y):
        return np.zeros(0), np.zeros(0), np.zeros(0, bool)
    Yq = sd.unwarp(_pad2(Y))[:len(Y)]
    Y32 = Yq.astype(np.float32)
    r = sd.scene.compute_closest_points(sd.o3c.Tensor(Y32))
    d = np.linalg.norm(Yq - r["points"].numpy().astype(np.float64), axis=1)
    m = (d > lo) & (d < pm)
    idx = np.nonzero(m)[0]
    vt = np.zeros(len(Y), int)
    if len(idx):
        vt[idx] = _votes32(sd, Y32[idx])
    return np.where(vt * 2 > len(sd.D), -d, d), d, m


def _lip_lower(P, V, tri3, s_v, L):
    """lower bound of a 1-Lipschitz (constant L) signed distance at P from its triangle's vertex values: max_k s(v_k) - L|p - v_k|."""
    lb = np.full(len(P), -np.inf)
    for k in range(3):
        vk = tri3[:, k]
        lb = np.maximum(lb, s_v[vk] - L * np.linalg.norm(P - V[vk], axis=1))
    return lb - EPS_LIP


def _shear_lip(sd, Y):
    """Lipschitz constant of the analytic unwarp (x, y - f(x,z), z) near Y: 1 + max|grad f| (with headroom)."""
    if sd.coef is None or not len(Y):
        return 1.0
    bx, bz = cr.poly_grad(Y[:, 0], Y[:, 2], sd.deg)
    gm = float(np.sqrt((bx @ sd.coef) ** 2 + (bz @ sd.coef) ** 2).max())
    return 1.0 + 1.5 * gm + 1e-3


def _da_rows(S, lb_f):
    """design allowance of S: exactly 0.1 where the flat-jig signed distance is certified > -TOL, else the original rule."""
    a = np.full(len(S), cr.TOL)
    ie = np.nonzero(lb_f < -cr.TOL)[0]
    _st("fs_da_eval", len(ie))
    if len(ie):
        s, _, _ = _signed_rows(cr._W["SF"], S[ie], cr.TOL, cr.CAND_R)
        a[ie] = np.maximum(cr.TOL, np.maximum(0.0, -s))
    return a


def _da_where(S, need):
    """design allowance: original value where need, 0.1 elsewhere (callers only read it where need)."""
    a = np.full(len(S), cr.TOL)
    ie = np.nonzero(need)[0]
    _st("fs_da_eval", len(ie))
    if len(ie):
        s, _, _ = _signed_rows(cr._W["SF"], S[ie], cr.TOL, cr.CAND_R)
        a[ie] = np.maximum(cr.TOL, np.maximum(0.0, -s))
    return a


def face_scan_fast(V, Tri, emax, G, max_hot=cr.FACE_MAX_HOT):
    """outputs identical to cr.face_scan except the order of exactly tied 'worst' rows.
    Only samples that can be inside the warped jig deeper than D_SIGN_SW matter (hot needs depth > a - 0.06 >= 0.04, bad > 0.105,
    over-tol > 0.12; max_depth handled by the fallback). A sample is skipped when the Lipschitz bound from the signed distances of its
    triangle's vertices certifies s > -D_SIGN_SW; its allowance is only needed where s < -D_SIGN_SW."""
    from scene import transform
    _st("fs_calls")
    SW = cr._W["SW"]
    YV = transform(G, V)
    d_v = sd_dist(SW, YV)                                  # == original query(parity_max=0.0) d (full array)
    dmin = d_v[Tri].min(1)
    near = np.nonzero(dmin < cr.FACE_NEAR + emax / 2)[0]
    S, ti = cr.tri_samples(V, Tri[near], cr.FACE_COARSE)
    if not len(S):
        return dict(max_depth=0.0, max_excess=0.0, n_samples=0, n_over_tol=0, worst=np.zeros((0, 3)), worst_a=np.zeros(0))
    pm = cr.FACE_NEAR + 0.5
    Tn = Tri[near]
    uv = np.unique(Tn)
    sw_v = np.full(len(V), np.nan)
    sw_v[uv] = _signed_all(SW, YV[uv])
    Lw = _shear_lip(SW, YV[uv])
    lb_w = _lip_lower(S, V, Tn[ti], sw_v, Lw)
    _st("fs_S", len(S))
    s = np.empty(len(S))
    ev = lb_w <= -D_SIGN_SW                                # may be inside deeper than D_SIGN_SW
    ie = np.nonzero(ev)[0]
    _st("fs_S_eval", len(ie))
    s_e, d_e, m_e = _signed_rows(SW, _tf_rows(G, S[ie]), D_SIGN_SW, pm)
    s[ie] = s_e
    s[~ev] = np.maximum(lb_w[~ev], -D_SIGN_SW)            # certified s > -D_SIGN_SW: never hot / bad / over tol; deepest only via fallback
    exact = np.zeros(len(S), bool)
    exact[ie[m_e]] = True                                  # exact original value (sign evaluated); d <= D_SIGN_SW rows are +d
    _st("fs_S_par", int(m_e.sum()))
    a_coarse = _da_where(S, s < -D_SIGN_SW)
    hot_mask = (-s - a_coarse) > -0.06
    hm = np.nonzero(hot_mask)[0]
    hot_n = 0
    hot = np.zeros(0, int)
    if len(hm):
        tt = near[ti[hm]]
        dd = -s[hm]
        uniq, first, inv = np.unique(tt, return_index=True, return_inverse=True)
        mx = np.full(len(uniq), -1.0)
        np.maximum.at(mx, inv.ravel(), dd)
        hot = uniq[np.lexsort((first, -mx))].astype(int)   # == sorted(dict in first-occurrence order, key=-depth) (stable)
        hot_n = len(uniq)
    capped = len(hot) > max_hot
    hot = hot[:max_hot]
    S_all, s_all, aS, maybe_in = S, s, a_coarse, ~exact
    if len(hot):
        S2, _ = cr.tri_samples(V, Tri[hot], cr.FACE_FINE)
        s2, _, m2 = _signed_rows(SW, _tf_rows(G, S2), D_SIGN_SW, pm)
        a2 = _da_where(S2, s2 < -D_SIGN_SW)
        _st("fs_S2", len(S2))
        S_all, s_all, aS = np.vstack([S, S2]), np.r_[s, s2], np.r_[a_coarse, a2]
        maybe_in = np.r_[maybe_in, ~m2]
    if not (s_all < -D_SIGN_SW).any():                     # the deepest sample may be a shallow / skipped one: original rule for them
        _st("fs_fallback")
        iu = np.nonzero(maybe_in)[0]
        if len(iu):
            su, _, _ = sd_query(SW, _tf_rows(G, S_all[iu]), parity_max=pm, need_g=False)
            s_all = s_all.copy()
            s_all[iu] = su
    ex = -s_all - aS
    bi = np.nonzero(ex > cr.FEAS)[0]
    bad = bi[np.argsort(-ex[bi], kind="stable")]
    return dict(max_depth=float(max(0.0, -s_all.min())), max_excess=float(max(0.0, ex.max())), n_samples=int(len(S_all)),
                n_over_tol=int((-s_all - cr.TOL > cr.REPORT_EXCESS).sum()), worst=S_all[bad], worst_a=aS[bad], hot_capped=bool(capped),
                n_hot=int(hot_n))


# ----------------------------------------------------------------------------- polyfast
def poly_terms_fast(x, z, deg):
    """== contact_rigid.poly_terms bit for bit: np.stack([u ** i * v ** j ...], 1) with each power computed once."""
    u, v = x / cr.POLY_SCALE, z / cr.POLY_SCALE
    up = [u ** i for i in range(deg + 1)]
    vp = [v ** j for j in range(deg + 1)]
    nt = (deg + 1) * (deg + 2) // 2
    B = np.empty((len(u), nt))
    k = 0
    for i in range(deg + 1):
        for j in range(deg + 1 - i):
            np.multiply(up[i], vp[j], out=B[:, k])
            k += 1
    return B


def poly_grad_fast(x, z, deg):
    """== contact_rigid.poly_grad bit for bit (same expression order: ((i * u**(i-1)) * v**j) / POLY_SCALE)."""
    u, v = x / cr.POLY_SCALE, z / cr.POLY_SCALE
    up = [u ** i for i in range(deg + 1)]
    vp = [v ** j for j in range(deg + 1)]
    nt = (deg + 1) * (deg + 2) // 2
    GX = np.zeros((len(u), nt))
    GZ = np.zeros((len(u), nt))
    k = 0
    for i in range(deg + 1):
        for j in range(deg + 1 - i):
            if i > 0:
                GX[:, k] = i * up[max(i - 1, 0)] * vp[j] / cr.POLY_SCALE
            if j > 0:
                GZ[:, k] = j * up[i] * vp[max(j - 1, 0)] / cr.POLY_SCALE
            k += 1
    return GX, GZ


# ----------------------------------------------------------------------------- cons
def cons_fast(self, T, c):
    _st("cons_calls")
    Pd = self.P_all.copy()
    Pd[:, 1] += self.B_all @ c
    Gm = self.G(T)
    key = (T, c)
    SW = cr._W["SW"]
    if self.cand is None or np.abs(self.tf(Gm, Pd[::50]) - self.tf(self.G(self.key_cand[0]), self._pd_ref[::50])).max() > 1.0:
        _st("cons_refresh")
        d_all = sd_dist(SW, self.tf(Gm, Pd))
        self.cand = np.nonzero(d_all < cr.CAND_R)[0]
        self.key_cand, self._pd_ref = key, Pd.copy()
        self._lip = None
        self._Bc = None
    Pc = Pd[self.cand]
    Y = self.tf(Gm, Pc)
    a = self.a_all[self.cand]
    s, g = _cons_query(self, SW, Y, a)
    if getattr(self, "_Bc", None) is None:
        self._Bc = self.B_all[self.cand]
    return s, g, Pc, Gm, a, self._Bc


def _cons_query(self, SW, Y, a):
    """s, g of ExactSD.query(Y) on the rows that can matter; rows that provably cannot be near (s + a >= NEAR_LIN) nor violating
    get s = +inf.  Signs of rows with |s_ref| > |ΔYq| + eps are reused (no rays)."""
    n = len(Y)
    Yq = SW.unwarp(Y)
    lip = self._lip
    if lip is None:
        need = np.ones(n, bool)
        sure = np.zeros(n, int)                         # 0 unknown, +1 outside, -1 inside
    else:
        delta = np.linalg.norm(Yq - lip["Yq"], axis=1) + EPS_LIP
        need = ~(lip["valid"] & (lip["s"] - delta >= cr.NEAR_LIN - a))
        sure = np.where(lip["valid"] & (lip["s"] - delta > 0), 1, np.where(lip["valid"] & (lip["s"] + delta < 0), -1, 0))
    idx = np.nonzero(need)[0]
    _st("cons_rows", n)
    _st("cons_eval", len(idx))
    if not len(idx):
        return np.full(n, np.inf), np.zeros((n, 3))
    Y32 = Yq[idx].astype(np.float32)
    r = SW.scene.compute_closest_points(SW.o3c.Tensor(Y32))
    q = r["points"].numpy().astype(np.float64)
    nrm = r["primitive_normals"].numpy().astype(np.float64)
    d = np.linalg.norm(Yq[idx] - q, axis=1)
    vt = np.where(sure[idx] == -1, len(SW.D), 0)
    ir = np.nonzero(sure[idx] == 0)[0]
    _st("cons_rays", len(ir))
    if len(ir):
        vt[ir] = _votes32(SW, Y32[ir])
    inside = vt * 2 > len(SW.D)
    s_i = np.where(inside, -d, d)
    gi = nrm.copy()
    ok = d > 1e-9
    gi[ok] = (Yq[idx][ok] - q[ok]) / d[ok, None]
    gi[ok & inside] *= -1.0
    s = np.full(n, np.inf)
    s[idx] = s_i
    g = np.zeros((n, 3))
    if SW.coef is not None:
        bx, bz = cr.poly_grad(Y[:, 0], Y[:, 2], SW.deg)        # full rows: same dgemv shapes as the original
        fx, fz = bx @ SW.coef, bz @ SW.coef
        g[idx] = np.c_[gi[:, 0] - fx[idx] * gi[:, 1], gi[:, 1], gi[:, 2] - fz[idx] * gi[:, 1]]
    else:
        g[idx] = gi
    if lip is None:
        lip = dict(Yq=Yq.copy(), s=np.zeros(n), valid=np.zeros(n, bool))
        self._lip = lip
    lip["Yq"][idx] = Yq[idx]
    lip["s"][idx] = s_i
    lip["valid"][idx] = True
    return s, g


# ----------------------------------------------------------------------------- data-term crop
class _CropRS:
    """RaycastingScene of a triangle subset; compute_closest_points returns primitive ids of the full mesh."""

    def __init__(self, Vd, Tri, idx):
        import open3d as o3d
        self.o3d = o3d
        self.idx = idx.astype(np.int64)
        m = o3d.t.geometry.TriangleMesh()
        m.vertex.positions = o3d.core.Tensor(Vd.astype(np.float32))
        m.triangle.indices = o3d.core.Tensor(Tri[idx].astype(np.int32))
        self.s = o3d.t.geometry.RaycastingScene()
        self.s.add_triangles(m)

    def compute_closest_points(self, q):
        r = self.s.compute_closest_points(q)
        out = dict(r.items())
        pid = r["primitive_ids"].numpy()
        out["primitive_ids"] = self.o3d.core.Tensor(self.idx[pid].astype(pid.dtype))
        return out


def crop_index(Vd, Tri, X, R):
    from scipy.spatial import cKDTree
    A, B, C = Vd[Tri[:, 0]], Vd[Tri[:, 1]], Vd[Tri[:, 2]]
    cen = (A + B + C) / 3.0
    rad = np.sqrt(np.max(np.stack([((A - cen) ** 2).sum(1), ((B - cen) ** 2).sum(1), ((C - cen) ** 2).sum(1)], 1), 1))
    dn, _ = cKDTree(X).query(cen, k=1, workers=-1)
    return np.nonzero(dn < R + rad)[0]


def scene_crop(self, c):
    """replacement for the original LiftBody.scene (inside the F1 memo): CadScene-like object over the cropped triangles.
    The crop is valid for queries X with max|X - X_ref| + max|w - w_ref| <= margin (checked in _CropCheck)."""
    from scene import CadScene
    Vd = self.deformed(c)
    w = Vd[:, 1] - self.V0[:, 1]
    sc = object.__new__(CadScene)
    sc.parts = [dict(name="body", group="product")]
    sc.names, sc.groups = ["body"], np.array(["product"])
    sc.gid2part = {0: 0}
    sc._lut = np.array([0, -1])
    sc.scene = _CropCheck(self, Vd, w)
    return sc


class _CropCheck:
    """builds the cropped scene lazily at the first query (needs X); rebuilds the crop when the motion bound exceeds the margin."""

    def __init__(self, body, Vd, w):
        self.body, self.Vd, self.w, self.rs, self.idx = body, Vd, w, None, None

    def compute_closest_points(self, q):
        X = q.numpy().astype(np.float64)
        b = self.body
        st = getattr(b, "_crop", None)
        if st is not None:
            mot = np.sqrt(((X - st["X"]) ** 2).sum(1)).max() + np.abs(self.w - st["w"]).max()
            if mot > CROP_MARGIN:
                st = None
        if st is None:
            _st("crop_rebuild")
            idx = crop_index(self.Vd, b.Tri, X, CROP_DMAX + CROP_MARGIN)
            st = dict(X=X.copy(), w=self.w.copy(), idx=idx)
            b._crop = st
            _st("crop_tris", len(idx))
        if self.rs is None or self.idx is not st["idx"]:
            self.rs = _CropRS(self.Vd, b.Tri, st["idx"])
            self.idx = st["idx"]
            _st("crop_builds")
        return self.rs.compute_closest_points(q)

    def __getattr__(self, name):
        raise AttributeError(name)


# ----------------------------------------------------------------------------- LDP with path-identical pruning
_R_PREV = {}


def ldp_prune(H, g, C, d):
    """prune: == cr.ldp_qp bit for bit when the certificate holds, else the original full solve.
    f5qp (approximate): NNLS on the rows that can be violated somewhere in the trust-region box (SG review 'F5')."""
    from scipy.optimize import nnls
    n = len(g)
    L = np.linalg.cholesky(H)
    xi0 = np.linalg.solve(H, g)
    Linv_T = np.linalg.inv(L).T
    Ez = C @ Linv_T
    f = d - C @ xi0
    nr = np.linalg.norm(Ez, axis=1)
    nr = np.where(nr > 0, nr, 1.0)
    Ez, f = Ez / nr[:, None], f / nr
    if (f <= 0).all():
        return xi0, True
    M = np.vstack([Ez.T, f[None, :]])
    e = np.zeros(n + 1)
    e[-1] = 1.0
    m = M.shape[1]
    _st("ldp_calls")
    _st("ldp_rows", m)

    def solve_on(keep):
        u_k, _ = nnls(M[:, keep], e, maxiter=50 * m)
        u = np.zeros(m)
        u[keep] = u_k
        return u

    def finish(u):
        res = M @ u - e
        if np.linalg.norm(res) < 1e-10 or abs(res[-1]) < 1e-12:
            return None, False, None
        z = -res[:n] / res[-1]
        return xi0 + Linv_T @ z, True, z

    nl = len(C) - 2 * n
    cap = -d[nl:nl + n]
    f5 = np.r_[~(-(np.abs(C[:nl]) @ cap) >= d[:nl]), np.ones(2 * n, bool)]
    if "f5qp" in FAST:
        x, feas, z = finish(solve_on(f5))
        if feas and float((d - C @ x).max()) <= 1e-6:
            _st("ldp_f5", int(f5.sum()))
            return x, True
        _st("ldp_fallback")
        return _LDP_ORIG(H, g, C, d)
    Rg = _R_PREV.get(n)
    for attempt in range(2):
        keep = f5 if Rg is None else (f >= -Rg)
        if Rg is not None and keep.sum() > 0.6 * m:          # certificate would keep most rows: no gain, run the original
            break
        x, feas, z = finish(solve_on(keep))
        if not feas:
            break
        Rz = float(np.linalg.norm(z))
        viol = float((d - C @ x).max())
        # certificate: x feasible for every row (solver precision ~1e-8 in the degenerate phase) -> z = z*; pruned rows have
        # f_j < -Rg <= -1.01 ||z*|| -> dual w_j < 0 at every Lawson-Hanson iterate (||z_k|| <= ||z*||) -> same path as the full solve
        if viol <= 1e-6 and Rg is not None and Rz * 1.01 <= Rg:
            _R_PREV[n] = Rz * 1.05
            _st("ldp_kept", int(keep.sum()))
            _st("ldp_ok")
            return x, True
        Rg = Rz * 1.05 if viol <= 1e-6 else None
        if Rg is None:
            break
    _st("ldp_fallback")
    if Rg is not None:
        _R_PREV[n] = Rg
    return _LDP_ORIG(H, g, C, d)


# ----------------------------------------------------------------------------- _model_step with lp0
_LAST_TAU = dict(t=1.0)
def _model_step_fast(body, T, c, dmax, cap):
    """contact_lift._model_step with the LP skipped when the QP with tau = 0 is feasible (lp0). Otherwise identical text."""
    from scipy.optimize import linprog
    import open3d as o3d
    from nonrigid import surface_points_from_hits
    X = body.tf(T, body.src)
    sc = body.scene(c)
    r_ = sc.scene.compute_closest_points(o3d.core.Tensor(X.astype(np.float32)))
    prim = r_["primitive_ids"].numpy().astype(np.int64)
    uv = r_["primitive_uvs"].numpy().astype(np.float64)
    qd = r_["points"].numpy().astype(np.float64)
    nd = r_["primitive_normals"].numpy().astype(np.float64)
    q0 = surface_points_from_hits(body.V0, body.Tri, prim, uv)
    dist = np.linalg.norm(X - qd, axis=1)
    rr = ((X - qd) * nd).sum(1)
    ok = dist < dmax
    w = cr.tukey_w(rr[ok])
    Ar = np.c_[np.cross(X[ok], nd[ok]), nd[ok]]
    Ac = -(body.basis(q0[ok]).multiply(nd[ok, 1][:, None])).toarray()
    A = np.c_[Ar, Ac]
    nv = 6 + body.n
    H = (A * w[:, None]).T @ A
    H[6:, 6:] += body.R
    H += 1e-9 * np.trace(H) / nv * np.eye(nv)
    g = (A * w[:, None]).T @ (-rr[ok])
    g[6:] -= body.R @ c
    rho = np.where(dist < dmax, cr.tukey_rho(rr), cr.C_T ** 2 / 6)
    F_old = float((rho.sum() + 0.5 * c @ body.R @ c) / len(body.src))
    s, gs, Pc, Gm, a, Bc = body.cons(T, c)
    v_old = float(max(0.0, (-s - a).max())) if len(s) else 0.0
    near = (s + a) < cr.NEAR_LIN
    m = gs[near] @ Gm[:3, :3]
    Jr = np.c_[np.cross(m, Pc[near]), -m]
    Jc = Bc[near].multiply(m[:, 1][:, None]).toarray()
    Jc_all = np.c_[Jr, Jc]
    dc = -a[near] - s[near]
    capv = np.r_[cap[:6], np.full(body.n, cap[6])]
    tau, lp, used_lp = 0.0, None, False
    Cm = np.vstack([Jc_all, np.eye(nv), -np.eye(nv)]) if len(Jc_all) else np.vstack([np.eye(nv), -np.eye(nv)])
    if len(dc) and dc.max() > 0:
        used_lp = True
        x = None
        if "lp0" in FAST and _LAST_TAU["t"] == 0.0:     # only when the previous LP gave tau = 0 (else the tau=0 QP is a wasted solve)
            dm0 = np.r_[dc - 0.0 - 1e-7, -capv, -capv]
            x, feas = cr.ldp_qp(H, g, Cm, dm0)
            if feas:
                _st("lp0_skip")
            else:
                x = None
        if x is None:
            if "lpf5" in FAST:                          # rows that hold for every x in the box (t >= 0) cannot bind: same optimum
                act = ~(-(np.abs(Jc_all) @ capv) >= dc)
                _st("lpf5_rows", int(act.sum()))
                lp = linprog(np.r_[np.zeros(nv), 1.0], A_ub=-np.c_[Jc_all[act], np.ones(int(act.sum()))], b_ub=-dc[act],
                             bounds=[(-capv[k], capv[k]) for k in range(nv)] + [(0, None)], method="highs")
            else:
                lp = linprog(np.r_[np.zeros(nv), 1.0], A_ub=-np.c_[Jc_all, np.ones(len(Jc_all))], b_ub=-dc,
                             bounds=[(-capv[k], capv[k]) for k in range(nv)] + [(0, None)], method="highs")
            tau = float(lp.x[-1]) if lp.status == 0 else float(dc.max())
            _LAST_TAU["t"] = tau
            dm = np.r_[dc - tau - 1e-7, -capv, -capv]
            x, feas = cr.ldp_qp(H, g, Cm, dm)
            if not feas:
                x = lp.x[:nv] if (lp is not None and lp.status == 0) else np.zeros(nv)
    else:
        dm = np.r_[dc - tau - 1e-7, -capv, -capv] if len(Jc_all) else np.r_[-capv, -capv]
        x, feas = cr.ldp_qp(H, g, Cm, dm)
        if not feas:
            x = np.zeros(nv)
    pred = float((-g @ x + 0.5 * x @ H @ x) / len(body.src))
    return dict(x=x, pred=pred, F=F_old, v=v_old, tau=tau, feas=bool(feas), lp=used_lp, X=X)


# ----------------------------------------------------------------------------- solve with dead-work elimination
def solve_fast(body, T0, c0, sched):
    """contact_lift.solve with two pieces of work that cannot change any decision removed (bit-identical):
    skipfull: the full-cap re-solve after a rejected step is only read through `-pred < PRED_STAT*F and v <= FEAS`; its v equals
              st['v'] (same T, c), so when st['v'] > FEAS the test fails whatever pred is -> do not compute it.
    lsskip  : a trial with NU*v_new >= phi_old - 1e-10 + 1e-9 is rejected whatever F_new >= 0 is -> do not compute the objective."""
    T, c = T0.copy(), c0.copy()
    hist, n_lp, reason = [], 0, "maxiter"
    cap0 = np.r_[[cr.CAP_R] * 3, [cr.CAP_T] * 3, cl.CAP_C]
    for dmax, iters in sched:
        small, scale, reason = 0, 1.0, "maxiter"
        for it in range(iters):
            st = cl._model_step(body, T, c, dmax, cap0 * scale)
            n_lp += st["lp"]
            x = st["x"]
            phi_old = st["F"] + cr.NU * st["v"]
            acc, alpha, F_new, v_new = False, 0.0, st["F"], st["v"]
            for alpha in (1.0, 0.5, 0.25, 0.125):
                Tn = cr.se3(alpha * x[:6]) @ T
                cn = c + alpha * x[6:]
                v_new = body.viol(Tn, cn)
                if "lsskip" in FAST and cr.NU * v_new >= phi_old - 1e-10 + 1e-9:
                    _st("lsskip")
                    continue
                F_new = body.objective(Tn, cn, dmax)
                if F_new + cr.NU * v_new < phi_old - 1e-10:
                    acc = True
                    break
            disp = 0.0
            if acc:
                Xn = body.tf(Tn, body.src[::10])
                disp = float(np.sqrt(np.mean(np.sum((Xn - st["X"][::10]) ** 2, 1)))) + float(np.abs(alpha * x[6:]).max())
                T, c = Tn, cn
                scale = min(1.0, scale * 2.0)
            hist.append(dict(dmax=dmax, it=it, F=F_new if acc else st["F"], viol=v_new if acc else st["v"], alpha=alpha if acc else 0.0,
                             tau=st["tau"], qp_feasible=st["feas"], disp=disp, pred=st["pred"], scale=scale))
            small = small + 1 if (acc and disp < 1e-4) else 0
            if small >= 4:
                reason = "small_steps"
                break
            if not acc:
                if scale == 1.0:
                    full = st
                elif "skipfull" in FAST and st["v"] > cr.FEAS:
                    _st("skipfull")
                    full = None
                else:
                    full = cl._model_step(body, T, c, dmax, cap0)
                if full is not None and -full["pred"] < cr.PRED_STAT * full["F"] and full["v"] <= cr.FEAS:
                    reason = "stationary"
                    break
                scale *= 0.25
                if scale < 1.0 / 256:
                    reason = "stalled"
                    break
    return T, c, hist, n_lp, reason


# ----------------------------------------------------------------------------- install
_LDP_ORIG = cr.ldp_qp
_DA_INNER = None


def apply():
    global _DA_INNER, _LDP_ORIG
    if getattr(cl, "_R15FAST", False) or not FAST:
        return
    cl._R15FAST = True
    if "polyfast" in FAST:
        cr.poly_terms = poly_terms_fast
        cr.poly_grad = poly_grad_fast
    if "sdq" in FAST:
        cr.ExactSD.query = lambda self, Y, parity_max=None: sd_query(self, Y, parity_max, need_g=True)
    if "init" in FAST:
        clo._ORIG["_init"] = fast_init               # contact_lift_opt._init -> fast_init (pool initializer path unchanged)
    inner = clo._ORIG["design_allowance"]
    if "da" in FAST:
        inner = da_fast
    _DA_INNER = inner
    clo._ORIG["design_allowance"] = da_cached if "avc" in FAST else inner
    if "fs" in FAST:
        cr.face_scan = face_scan_fast
    if "cons" in FAST:
        clo._ORIG["cons"] = cons_fast
    if "crop" in FAST:
        clo._ORIG["scene"] = scene_crop
    if "prune" in FAST or "f5qp" in FAST:
        _LDP_ORIG = cr.ldp_qp
        cr.ldp_qp = ldp_prune
    if "lp0" in FAST or "lpf5" in FAST:
        cl._model_step = _model_step_fast
    if "skipfull" in FAST or "lsskip" in FAST:
        cl.solve = solve_fast
    if "lhnnls" in FAST:                               # approximate: column-major Lawson-Hanson (scipy<=1.11 / >=1.16 family)
        import scipy.optimize as so
        import nnls_lh
        so.nnls = nnls_lh.nnls
    print(f"[r15fast] {sorted(FAST)}", flush=True)


def dump_stats(path):
    with open(path, "w") as f:
        json.dump(STATS, f)
