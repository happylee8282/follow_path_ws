"""r15a core: SG R15 (contact_lift.py via contact_lift_opt F1-F4 + Phase 1 exact flags in r15fast.py) with approximate
accelerations that can be switched on one at a time (env R15A=<comma list>). With R15A empty the arithmetic is the SG/r15fast
one (solve == r15fast.solve_fast, model step == r15fast._model_step_fast / contact_lift._model_step).

Must be imported in a process whose env already holds SG_SERIES, SG_LIFT_BODY, SG_LIFT_BASE (SG modules read them at import).

Flags (R15A):
  gdata     data term on the GPU: one Warp LBVH of the body, refit per lift vector c (instead of an Embree rebuild)
  gjig      jig ExactSD (SW, SF share one scene) on the GPU: closest point + 7-ray parity (same rays)
  gsd       fused GPU kernel for the ExactSD queries (closest + parity in one launch; needs gjig)
  qpcg      LDP/QP by constraint generation: NNLS on a working set of rows, add violated rows until all rows hold
            (same QP optimum up to 1e-9 mm feasibility tolerance; no dense 43k x 84 constraint matrix)
  lpcg      LP (min max violation, HiGHS) by constraint generation (same optimal tau)
  trK       trust-region scale may grow to K (SG: 1) by the same x2 on acceptance / x0.25 on rejection
  traK      adaptive: grow x2 (up to K) only when the step hit the box and the merit agreed (rho >= 0.5), else as SG (max 1)
  stopE     extra stop: 3 consecutive accepted steps that move the surface (max over vertices, jig frame) < E mm
            and decrease the merit by < 1e-4 relative ('small_surf')
  emb_sel   final data_metrics (selection) with SG's Embree scene even when gdata is on
  csph      (with ctie) ctie's per-triangle bounding spheres by a numba kernel, bit-identical to numpy's tri_spheres (env SPHCHECK=1
            asserts it on every call); sgfast.server workers compile the ctie kernels in their init (ctie.warm)
  nnb       scipy.optimize.nnls (SG's LDP/QP) by sgfast/r15a/nnls_nb.py, a numba port of scipy 1.15.3's NNLS, bit-identical; installed
            by install_nnls() only when scipy is 1.15.3 and the port's bitwise self-test against scipy passes on this machine (else
            scipy stays, reason logged); sgfast.server workers compile it and run the self-test in their init (nnls_nb.warm)
  mslast    model_step reuses its data half (_data_half: closest points, A, H, g, F_old) when (T, c, dmax) equals the previous model
            step's in the same solve call (after a rejected iteration, and SG's 'full' step); one-entry cache body._r15a_dh keyed by
            the bytes, cleared on solve entry and exit; counter CNT['ms_last_hit']. Not in effect with 'tie' or r15fast 'crop' (their
            data queries keep history state)
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

SRC = os.environ.get("R15A_SRC", "/home/jet/aiglass_ws/sg_fast/work_r15a/root/src")
if "contact_lift" not in sys.modules and SRC not in sys.path:      # an r15c process already holds SG from its own root
    sys.path.insert(0, SRC)
if "/home/jet/aiglass_ws/sg_fast/work_r15a/pylib" not in sys.path:                # warp (venv_gpu) + yaml shims
    sys.path.append("/home/jet/aiglass_ws/sg_fast/work_r15a/pylib")
os.environ.setdefault("R15_CACHE", "/home/jet/aiglass_ws/sg_fast/work_r15a/cache")
P1_EXACT = "init,avc,sdq,da,fs,cons,lp0,prune,skipfull,lsskip"
os.environ.setdefault("R15_FAST", P1_EXACT)

T_IMP0 = time.time()
import contact_lift_opt as clo  # noqa: E402,F401  (F1-F4 memo patches, EXP_ID R15opt_...)
import contact_lift as cl  # noqa: E402
import contact_rigid as cr  # noqa: E402
import r15fast  # noqa: E402

r15fast.apply()
T_IMP1 = time.time()

FLAGS = [x for x in os.environ.get("R15A", "").split(",") if x]


def _flag(prefix):
    for f in FLAGS:
        if f.startswith(prefix) and f[len(prefix):].replace(".", "", 1).isdigit():
            return float(f[len(prefix):])
    return None




def configure(flags=None):
    """(re)set the r15a flags at runtime (default: env R15A). flags: comma string or list."""
    global FLAGS, F_GDATA, F_GJIG, F_GSD, F_QPCG, F_LPCG, TR_MAX, TRA_MAX, STOP_E, F_EMBSEL, F_STOPQ, SCREEN
    if flags is not None:
        FLAGS = [x for x in (flags.split(",") if isinstance(flags, str) else list(flags)) if x]
    F_GDATA = "gdata" in FLAGS
    F_GJIG = "gjig" in FLAGS or "gsd" in FLAGS
    F_GSD = "gsd" in FLAGS
    F_QPCG = "qpcg" in FLAGS
    F_LPCG = "lpcg" in FLAGS
    TR_MAX = _flag("tr") or 1.0
    TRA_MAX = _flag("tra")
    STOP_E = _flag("stop")
    F_STOPQ = _flag("stopq")
    global TRF_MAX
    TRF_MAX = _flag("traf")          # adaptive TR growth (as tra) only in the last schedule stage
    F_EMBSEL = "emb_sel" in FLAGS
    global F_GCONS
    F_GCONS = "gcons" in FLAGS        # fused GPU constraint rows (gpu.GpuCons) instead of r15fast.cons_fast's CPU row work; needs gjig
    global F_TIE, F_CTIE
    F_TIE = "tie" in FLAGS
    F_CTIE = "ctie" in FLAGS          # canonical tie-breaking of the data term (sgfast/r15a/ctie.py); install_ctie() after GPU installs
    global F_CSPH
    F_CSPH = "csph" in FLAGS          # R15 exact speedup (plan step 1): ctie tri_spheres by numba, bit-identical (ctie.tri_spheres_nb)
    global F_NNB
    F_NNB = "nnb" in FLAGS            # R15 exact speedup (plan step 2): numba NNLS port (nnls_nb), guarded by install_nnls()
    global F_MSLAST
    F_MSLAST = "mslast" in FLAGS      # R15 exact speedup (plan step 3): model_step reuses the previous call's data half (_mslast_on)
    SCREEN = _flag("scr")
    return FLAGS


configure()
QP_TOL = 1e-9
TIM = {}
CNT = {}


def _t(k, dt):
    TIM[k] = TIM.get(k, 0.0) + dt


def _c(k, v=1):
    CNT[k] = CNT.get(k, 0) + v


# ----------------------------------------------------------------------------- GPU installs
_GJIG = {}


def install_gpu_jig():
    """swap the Embree scene of SW/SF (shared in r15fast fast_init) for a Warp twin of the same welded jig triangles."""
    from sgfast.r15a import gpu
    SW, SF = cr._W["SW"], cr._W["SF"]
    if _GJIG.get("SW") is SW and SW.scene is _GJIG.get("rs"):      # already installed for this world
        return
    jig = [(p["vertices"], p["triangles"]) for p in cr._W["PARTS"] if p["group"] == "jig"]
    welded, _ = r15fast._welded(jig)
    Vs, Ts, off = [], [], 0
    for Vw, Tw in welded:
        Vs.append(Vw)
        Ts.append(np.asarray(Tw) + off)
        off += len(Vw)
    gm = gpu.GpuMesh(np.vstack(Vs).astype(np.float32), np.vstack(Ts))
    rs = gpu.GpuRS(gm)
    _GJIG.update(gm=gm, rs=rs, SW=SW, emb=SW.scene)
    SW.scene = rs
    SF.scene = rs
    if F_GSD:
        _install_fused_sd(gm)


def _install_fused_sd(gm):
    """route r15fast's ExactSD helpers through one fused closest+parity launch (votes only where needed)."""
    def votes32(sd, Y32):
        v = np.zeros(len(Y32), int)
        if not len(Y32):
            return v
        _, _, vt = gm.closest_votes(Y32, sd.D, np.inf)
        return vt.astype(int)
    r15fast._votes32 = votes32


class _GpuScene:
    """CadScene-like object for LiftBody.scene(c) on the GPU: one Warp mesh per body, refit to deformed(c) lazily."""

    def __init__(self, body, c):
        self.body, self.c = body, c.copy()
        self.parts = [dict(name="body", group="product")]
        self.names, self.groups = ["body"], np.array(["product"])
        self._lut = np.array([0, -1])
        self.scene = self

    def _ensure(self):
        gb = self.body._gpu
        if gb["key"] != self.c.tobytes():
            t = time.perf_counter()
            gb["gm"].set_vertices(self.body.deformed(self.c))
            gb["key"] = self.c.tobytes()
            _t("gdata_refit", time.perf_counter() - t)

    def compute_closest_points(self, q, nthreads=0):
        from sgfast.r15a import gpu
        self._ensure()
        t = time.perf_counter()
        X = q.numpy() if hasattr(q, "numpy") else np.asarray(q)
        r = self.body._gpu["gm"].closest(X)
        _t("gdata_query", time.perf_counter() - t)
        if F_TIE and len(X) == len(self.body.src):
            tt = time.perf_counter()
            if getattr(self.body, "_tie", None) is None:
                self.body._tie = TieOracle(self.body)
            r = {k: (v.astype(np.float64) if k in ("points", "primitive_normals", "primitive_uvs") else v) for k, v in r.items()}
            self.body._tie.apply(np.asarray(X, np.float64), self.c, self.body.deformed(self.c), r)
            _t("tie_apply", time.perf_counter() - tt)
        return {k: gpu._A(v) for k, v in r.items()}

    def closest(self, X):
        r = self.compute_closest_points(X)
        q = r["points"].numpy().astype(np.float64)
        n = r["primitive_normals"].numpy().astype(np.float64)
        prim = r["primitive_ids"].numpy().astype(np.int64)
        d = X - q
        return dict(q=q, n=n, part=np.zeros(len(X), np.int64), prim=prim, dist=np.linalg.norm(d, axis=1), p2pl=(d * n).sum(1))


def closest_tri64(P, A, B, C):
    """exact float64 closest point on triangles (Ericson); returns (Q, w1, w2) with Q = (1-w1-w2) A + w1 B + w2 C."""
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = P - B
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = P - C
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    den = va + vb + vc
    den = np.where(den == 0, 1.0, den)
    w1, w2 = vb / den, vc / den
    sel = [((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), "bc"), ((vb <= 0) & (d2 >= 0) & (d6 <= 0), "ac"),
           ((vc <= 0) & (d1 >= 0) & (d3 <= 0), "ab"), ((d6 >= 0) & (d5 <= d6), "c"), ((d3 >= 0) & (d4 <= d3), "b"),
           ((d1 <= 0) & (d2 <= 0), "a")]
    for m, k in sel:                                   # later rules take precedence (same order as Ericson's early returns)
        if not m.any():
            continue
        if k == "bc":
            t = (d4 - d3) / np.where((d4 - d3) + (d5 - d6) == 0, 1, (d4 - d3) + (d5 - d6))
            w1, w2 = np.where(m, 1 - t, w1), np.where(m, t, w2)
        elif k == "ac":
            t = d2 / np.where(d2 - d6 == 0, 1, d2 - d6)
            w1, w2 = np.where(m, 0.0, w1), np.where(m, t, w2)
        elif k == "ab":
            t = d1 / np.where(d1 - d3 == 0, 1, d1 - d3)
            w1, w2 = np.where(m, t, w1), np.where(m, 0.0, w2)
        elif k == "c":
            w1, w2 = np.where(m, 0.0, w1), np.where(m, 1.0, w2)
        elif k == "b":
            w1, w2 = np.where(m, 1.0, w1), np.where(m, 0.0, w2)
        else:
            w1, w2 = np.where(m, 0.0, w1), np.where(m, 0.0, w2)
    Q = A + ab * w1[:, None] + ac * w2[:, None]
    return Q, w1, w2


TIE_TOL = 1e-5          # mm: the oracle's face is used when it is within TIE_TOL of the GPU closest distance
TIE_MOVE = 0.3          # mm: refresh the Embree tie oracle when the data points / lift moved more than this since the last refresh


class TieOracle:
    """Embree's face choice per data point (SG's tie-breaking), refreshed rarely; applied to GPU closest-point results where
    the oracle face is (within TIE_TOL) as close as the GPU face, i.e. at edge/vertex ties between CAD faces."""

    def __init__(self, body):
        self.body, self.face, self.X0, self.w0 = body, None, None, None

    def need(self, X, w):
        return (self.face is None or len(X) != len(self.face) or np.abs(X - self.X0).max() > TIE_MOVE
                or np.abs(w - self.w0).max() > TIE_MOVE)

    def refresh(self, X, c):
        import open3d as o3d
        t = time.perf_counter()
        sc = _ORIG_SCENE(self.body, c)
        r = sc.scene.compute_closest_points(o3d.core.Tensor(X.astype(np.float32)))
        self.face = r["primitive_ids"].numpy().astype(np.int64)
        self.X0, self.w0 = X.copy(), self.body.Bv @ c
        _t("tie_refresh", time.perf_counter() - t)
        _c("tie_refreshes")

    def apply(self, X, c, Vd, out):
        """out: Open3D-like dict of numpy arrays from the GPU (points, primitive_normals, primitive_ids, primitive_uvs); in place."""
        b = self.body
        if self.need(X, b.Bv @ c):
            self.refresh(X, c)
        f = out["primitive_ids"].astype(np.int64)
        i = np.nonzero(f != self.face)[0]
        if not len(i):
            return out
        cand = self.face[i]
        tri = b.Tri[cand]
        A, B, C = Vd[tri[:, 0]], Vd[tri[:, 1]], Vd[tri[:, 2]]
        Q, w1, w2 = closest_tri64(X[i], A, B, C)
        dc = np.linalg.norm(X[i] - Q, axis=1)
        dg = np.linalg.norm(X[i] - out["points"][i].astype(np.float64), axis=1)
        ok = dc <= dg + TIE_TOL
        _c("tie_diff", len(i))
        _c("tie_used", int(ok.sum()))
        if ok.any():
            j = i[ok]
            n = np.cross(B[ok] - A[ok], C[ok] - A[ok])
            n /= np.linalg.norm(n, axis=1)[:, None]
            out["points"][j] = Q[ok]
            out["primitive_normals"][j] = n
            out["primitive_ids"][j] = cand[ok]
            out["primitive_uvs"][j] = np.c_[w1[ok], w2[ok]]
        return out


F_TIE = False


def _scene_gpu(self, c):
    if getattr(self, "_gpu", None) is None:
        from sgfast.r15a import gpu
        self._gpu = dict(gm=gpu.GpuMesh(self.V0.astype(np.float32), self.Tri), key=np.zeros(self.n).tobytes())
    return _GpuScene(self, c)


_ORIG_SCENE = None


def cons_gpu(self, T, c):
    """LiftBody.cons on the GPU (flag gcons): the candidate refresh as r15fast.cons_fast (rare, CPU + GPU distances); per call one
    fused kernel for all candidate rows (lift, G(T), jig unwarp + gradient, closest + parity, s, g). Rows the CPU path would skip
    (provably neither near nor violating, s = +inf there) get their finite s here: the near set, the violation and the linearized rows
    are the same. Returns (s, g, Pc, Gm, a, Bc) like LiftBody.cons."""
    from sgfast.r15a import gpu
    t0 = time.perf_counter()
    SW = cr._W["SW"]
    Gm = self.G(T)
    key = (T, c)
    sub = slice(None, None, 50)
    Pd50 = self.P_all[sub].copy()
    Pd50[:, 1] += self.B_all[sub] @ c
    if self.cand is None or np.abs(self.tf(Gm, Pd50) - self.tf(self.G(self.key_cand[0]), self._pd_ref[sub])).max() > 1.0:
        _c("gcons_refresh")
        Pd = self.P_all.copy()
        Pd[:, 1] += self.B_all @ c
        d_all = r15fast.sd_dist(SW, self.tf(Gm, Pd))
        self.cand = np.nonzero(d_all < cr.CAND_R)[0]
        self.key_cand, self._pd_ref = key, Pd.copy()
        self._Bc = self.B_all[self.cand]
        if getattr(self, "_gcons", None) is None:
            self._gcons = gpu.GpuCons(_GJIG["gm"])
        self._gcons.upload(self.P_all[self.cand], self._Bc)
    s, g, Pc = self._gcons.run(c, Gm, SW.coef, SW.deg, cr.POLY_SCALE, SW.D)
    _t("gcons", time.perf_counter() - t0)
    _c("gcons_calls")
    return s, g, Pc, Gm, self.a_all[self.cand], self._Bc


def install_gpu_cons():
    """flag gcons: route LiftBody.cons (below contact_lift_opt's F2 memo) to cons_gpu. Requires install_gpu_jig() first."""
    if not _GJIG:
        raise RuntimeError("gcons needs gjig (the jig mesh on the GPU)")
    clo._ORIG["cons"] = cons_gpu


def install_ctie():
    """canonical tie-breaking over whatever data-term scene factory is installed (Embree, r15fast crop, GPU)."""
    from sgfast.r15a import ctie
    ctie.SPH_NB = bool(F_CSPH)        # flag csph, set on every start (ctie is kept across sgfast.server jobs)
    return ctie.install(clo)


NNB = {}                              # install_nnls() outcome of this start (flag nnb): installed, reason, self-test summary


def _log(msg):
    print(msg, flush=True)


def install_nnls(log=_log):
    """flag nnb: scipy.optimize.nnls -> sgfast.r15a.nnls_nb.nnls (SG's ldp_qp / r15fast.ldp_prune import it from scipy.optimize at call
    time). Guards, in order: scipy.__version__ == nnls_nb.SCIPY_PIN; nnls_nb imports (numba, numpy's BLAS symbols); scipy.optimize.nnls
    is scipy's own (not replaced by anything else, e.g. R15_FAST lhnnls); nnls_nb.self_test() (bitwise against scipy's own nnls on
    this machine, cached per process). Any failure: scipy.optimize.nnls is left as it was (never the port) and the reason is logged.
    Call it on EVERY start, flag or not: scipy.optimize is kept across sgfast.server jobs, so a port installed by an earlier job is
    first replaced by scipy's own nnls again (without the flag nothing else is touched or imported). Returns NNB (empty: flag off)."""
    import scipy
    import scipy.optimize as so
    from scipy.optimize import _nnls as sp_nnls
    NNB.clear()
    if getattr(so.nnls, "__module__", None) == "sgfast.r15a.nnls_nb":  # an earlier job's port: scipy's again (decided below)
        so.nnls = sp_nnls.nnls
    if not F_NNB:
        return NNB
    t = time.perf_counter()
    reason, st, nnls_nb = None, None, None
    try:
        from sgfast.r15a import nnls_nb
    except Exception as e:  # noqa: BLE001
        reason = f"import sgfast.r15a.nnls_nb failed: {e!r}"
    pin = getattr(nnls_nb, "SCIPY_PIN", "1.15.3")
    if scipy.__version__ != pin:                                       # checked first: a refused version never runs the self-test
        reason = f"scipy {scipy.__version__} != {pin} (the port is of scipy {pin}'s _cython_nnls)"
    elif reason is None and so.nnls is not sp_nnls.nnls:
        reason = (f"scipy.optimize.nnls is already replaced by {getattr(so.nnls, '__module__', '?')}."
                  f"{getattr(so.nnls, '__name__', '?')}")
    elif reason is None:
        st = nnls_nb.self_test()
        if not st["ok"]:
            reason = st["reason"]
    if reason is None:
        so.nnls = nnls_nb.nnls
    NNB.update(installed=reason is None, reason=reason or st["reason"], scipy=scipy.__version__, install_s=time.perf_counter() - t)
    if st is not None:
        NNB.update(selftest_s=st["s"], selftest_problems=st["problems"], selftest_paths=st["paths"], blas=st["blas"])
    log(f"[r15a] nnb: numba NNLS port {'INSTALLED' if reason is None else 'NOT installed, scipy.optimize.nnls unchanged'}: "
        f"{NNB['reason']}")
    return NNB


def install_scene_timer():
    """time SG's data-term scene builds (clo._ORIG['scene']) as phase 'scene_build'."""
    f = clo._ORIG["scene"]
    if getattr(f, "_r15a_timed", False):
        return

    def timed(self, c):
        t = time.perf_counter()
        r = f(self, c)
        _t("scene_build", time.perf_counter() - t)
        _c("scene_builds")
        return r
    timed._r15a_timed = True
    clo._ORIG["scene"] = timed


def install_gpu_data():
    global _ORIG_SCENE
    if clo._ORIG["scene"] is _scene_gpu:
        return
    _ORIG_SCENE = clo._ORIG["scene"]
    clo._ORIG["scene"] = _scene_gpu


def uninstall_gpu():
    """restore SG's Embree scenes (jig SW/SF and the body data scene); returns what was installed (for reinstall)."""
    was = dict(jig=bool(_GJIG) and cr._W.get("SW") is _GJIG.get("SW") and cr._W["SW"].scene is _GJIG.get("rs"),
               data=clo._ORIG["scene"] is _scene_gpu)
    if was["jig"]:
        cr._W["SW"].scene = _GJIG["emb"]
        cr._W["SF"].scene = _GJIG["emb"]
    if was["data"]:
        clo._ORIG["scene"] = _ORIG_SCENE
    return was


def reinstall_gpu(was):
    if was.get("jig"):
        cr._W["SW"].scene = _GJIG["rs"]
        cr._W["SF"].scene = _GJIG["rs"]
    if was.get("data"):
        install_gpu_data()


def embree_data_metrics(body, T, c):
    """SG's data_metrics with a fresh Embree CadScene (reference arithmetic, for reporting / emb_sel)."""
    sc = (_ORIG_SCENE or cl.LiftBody.scene)(body, c) if _ORIG_SCENE else None
    if sc is None:
        from scene import CadScene
        sc = CadScene([dict(name="body", group="product", vertices=body.deformed(c), triangles=body.Tri, face_id=None, surf_type=None)],
                      groups=("product",))
    cc = sc.closest(body.tf(T, body.src))
    r, d = cc["p2pl"], cc["dist"]
    return dict(tukey=float(np.mean(np.where(d < 0.5, cr.tukey_rho(r), cr.C_T ** 2 / 6))),
                trunc_l2=float(np.mean(np.where(d <= cr.TAU, r ** 2, cr.TAU ** 2))), ratio=float((d <= cr.TAU).mean()))


# ----------------------------------------------------------------------------- QP / LP by constraint generation
class Rows:
    """linearized jig rows C_j x >= d_j without the dense matrix: C_j = [Jr_j, my_j * B_j]."""

    def __init__(self, Jr, my, Bn):
        self.Jr, self.my, self.Bn = Jr, my, Bn
        self.k = len(Jr)

    def dot(self, x):
        return self.Jr @ x[:6] + self.my * (self.Bn @ x[6:])

    def dense(self, W):
        if not len(W):
            return np.zeros((0, 6 + self.Bn.shape[1]))
        return np.c_[self.Jr[W], self.Bn[W].multiply(self.my[W][:, None]).toarray()]


def _box(nv, capv):
    return np.vstack([np.eye(nv), -np.eye(nv)]), np.r_[-capv, -capv]


def qp_cg(H, g, rows, dvec, capv, W0, max_rounds=40, add=400):
    """min 1/2 x'Hx - g'x s.t. rows.dot(x) >= dvec, |x| <= capv, by constraint generation with SG's LDP (cr.ldp_qp) on the
    working set. returns x, feas, working set, rounds."""
    nv = len(g)
    Ib, db = _box(nv, capv)
    W = np.unique(np.asarray(W0, int))
    for rnd in range(1, max_rounds + 1):
        Cw = rows.dense(W)
        x, feas = cr.ldp_qp(H, g, np.vstack([Cw, Ib]), np.r_[dvec[W], db])
        if not feas:
            return None, False, W, rnd
        r = rows.dot(x) - dvec
        bad = np.nonzero(r < -QP_TOL)[0]
        if len(bad):
            bad = np.setdiff1d(bad, W, assume_unique=False)
        if not len(bad):
            return x, True, W, rnd
        bad = bad[np.argsort(r[bad])[:add]]
        W = np.union1d(W, bad)
    _c("qpcg_maxrounds")
    Cw = rows.dense(np.arange(rows.k))
    x, feas = cr.ldp_qp(H, g, np.vstack([Cw, Ib]), np.r_[dvec, db])
    return x, feas, np.arange(rows.k), max_rounds + 1


def lp_cg(rows, dc, capv, W0, max_rounds=40, add=400):
    """min tau s.t. rows.dot(x) + tau >= dc, |x| <= capv, tau >= 0 (HiGHS) by constraint generation. returns (x_full, tau, ok, rounds)."""
    from scipy.optimize import linprog
    nv = 6 + rows.Bn.shape[1]
    W = np.unique(np.asarray(W0, int))
    bounds = [(-capv[k], capv[k]) for k in range(nv)] + [(0, None)]
    lp = None
    for rnd in range(1, max_rounds + 1):
        Cw = rows.dense(W)
        lp = linprog(np.r_[np.zeros(nv), 1.0], A_ub=-np.c_[Cw, np.ones(len(W))], b_ub=-dc[W], bounds=bounds, method="highs")
        if lp.status != 0:
            return lp, False, rnd, W
        x, tau = lp.x[:nv], lp.x[-1]
        r = rows.dot(x) + tau - dc
        bad = np.setdiff1d(np.nonzero(r < -QP_TOL)[0], W)
        if not len(bad):
            return lp, True, rnd, W
        bad = bad[np.argsort(r[bad])[:add]]
        W = np.union1d(W, bad)
    _c("lpcg_maxrounds")
    Cw = rows.dense(np.arange(rows.k))
    lp = linprog(np.r_[np.zeros(nv), 1.0], A_ub=-np.c_[Cw, np.ones(rows.k)], b_ub=-dc, bounds=bounds, method="highs")
    return lp, lp.status == 0, max_rounds + 1, np.arange(rows.k)


# ----------------------------------------------------------------------------- model step
_LAST_TAU = dict(t=1.0)
_ACT = dict(qp=None, lp=None)        # global row ids (index into body.P_all) of the last working sets


def _mslast_on():
    """flag mslast is in effect: not with 'tie' (TieOracle) or r15fast 'crop' (cropped BVH rebuilt by motion since the last query):
    their data queries keep history state, so the data half would not be a function of (T, c, dmax) alone."""
    return F_MSLAST and not F_TIE and "crop" not in r15fast.FAST


def _dh_key(T, c, dmax):
    """mslast cache key: the exact bytes (with dtype and shape) of T and c, and dmax."""
    return T.dtype.str, T.shape, T.tobytes(), c.dtype.str, c.shape, c.tobytes(), float(dmax)


def _data_half(body, T, c, dmax):
    """The data half of model_step: the statements from X = body.tf(...) through F_old, unchanged. Returns (X, H, g, F_old, n_ok).

    CONTRACT (flag mslast caches the result by (T, c, dmax)): it may depend ONLY on T, c, dmax and body constants (src, V0, Tri,
    basis, R, n, tf; body.scene(c) is the F1-memo scene of c, a pure function of c, below it Embree / GPU refit + ctie). Nothing that
    changes during a solve may enter here (constraint samples / candidates, cons, _LAST_TAU, _ACT, the trust-region scale or cap),
    and the caller must not modify X, H or g in place (mslast makes the cached arrays read-only)."""
    import open3d as o3d
    from nonrigid import surface_points_from_hits
    t0 = time.perf_counter()
    X = body.tf(T, body.src)
    sc = body.scene(c)
    r_ = sc.scene.compute_closest_points(o3d.core.Tensor(X.astype(np.float32)))
    prim = r_["primitive_ids"].numpy().astype(np.int64)
    uv = r_["primitive_uvs"].numpy().astype(np.float64)
    qd = r_["points"].numpy().astype(np.float64)
    nd = r_["primitive_normals"].numpy().astype(np.float64)
    t1 = time.perf_counter()
    _t("ms_data_closest", t1 - t0)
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
    t2 = time.perf_counter()
    _t("ms_data_model", t2 - t1)
    return X, H, g, F_old, int(ok.sum())


def model_step(body, T, c, dmax, cap):
    """contact_lift._model_step (+ r15fast lp0) with optional constraint generation for the LP and the QP."""
    from scipy.optimize import linprog
    t0 = time.perf_counter()
    if _mslast_on():
        key = _dh_key(T, c, dmax)
        hit = getattr(body, "_r15a_dh", None)
        if hit is not None and hit[0] == key:
            dh = hit[1]
            _c("ms_last_hit")
        else:
            dh = _data_half(body, T, c, dmax)
            for arr in dh[:3]:
                arr.setflags(write=False)
            body._r15a_dh = (key, dh)
    else:
        dh = _data_half(body, T, c, dmax)
    X, H, g, F_old, n_ok = dh
    nv = 6 + body.n
    t2 = time.perf_counter()
    s, gs, Pc, Gm, a, Bc = body.cons(T, c)
    t3 = time.perf_counter()
    _t("ms_cons", t3 - t2)
    v_old = float(max(0.0, (-s - a).max())) if len(s) else 0.0
    near = (s + a) < cr.NEAR_LIN
    m = gs[near] @ Gm[:3, :3]
    Jr = np.c_[np.cross(m, Pc[near]), -m]
    dc = -a[near] - s[near]
    capv = np.r_[cap[:6], np.full(body.n, cap[6])]
    tau, lp, used_lp = 0.0, None, False
    info = dict(n_rows=int(near.sum()))
    if not (F_QPCG or F_LPCG):
        Jc = Bc[near].multiply(m[:, 1][:, None]).toarray()
        Jc_all = np.c_[Jr, Jc]
        Cm = np.vstack([Jc_all, np.eye(nv), -np.eye(nv)]) if len(Jc_all) else np.vstack([np.eye(nv), -np.eye(nv)])
        t4 = time.perf_counter()
        _t("ms_rows", t4 - t3)
        if len(dc) and dc.max() > 0:
            used_lp = True
            x = None
            if "lp0" in r15fast.FAST and _LAST_TAU["t"] == 0.0:
                x, feas = cr.ldp_qp(H, g, Cm, np.r_[dc - 0.0 - 1e-7, -capv, -capv])
                if not feas:
                    x = None
            if x is None:
                tl = time.perf_counter()
                lp = linprog(np.r_[np.zeros(nv), 1.0], A_ub=-np.c_[Jc_all, np.ones(len(Jc_all))], b_ub=-dc,
                             bounds=[(-capv[k], capv[k]) for k in range(nv)] + [(0, None)], method="highs")
                _t("ms_lp", time.perf_counter() - tl)
                tau = float(lp.x[-1]) if lp.status == 0 else float(dc.max())
                if "lp0" in r15fast.FAST:
                    _LAST_TAU["t"] = tau
                tq = time.perf_counter()
                x, feas = cr.ldp_qp(H, g, Cm, np.r_[dc - tau - 1e-7, -capv, -capv])
                _t("ms_qp", time.perf_counter() - tq)
                if not feas:
                    x = lp.x[:nv] if (lp is not None and lp.status == 0) else np.zeros(nv)
        else:
            tq = time.perf_counter()
            dm = np.r_[dc - tau - 1e-7, -capv, -capv] if len(Jc_all) else np.r_[-capv, -capv]
            x, feas = cr.ldp_qp(H, g, Cm, dm)
            _t("ms_qp", time.perf_counter() - tq)
            if not feas:
                x = np.zeros(nv)
    else:
        rows = Rows(Jr, m[:, 1], Bc[near])
        gid = body.cand[np.nonzero(near)[0]] if getattr(body, "cand", None) is not None else np.zeros(0, int)
        t4 = time.perf_counter()
        _t("ms_rows", t4 - t3)

        def prev(kind):
            p = _ACT[kind]
            if p is None or not len(gid):
                return np.zeros(0, int)
            return np.nonzero(np.isin(gid, p))[0]

        def qp(dvec):
            xi0 = np.linalg.solve(H, g)
            r0 = rows.dot(xi0) - dvec
            W0 = np.union1d(prev("qp"), np.nonzero(r0 < 0)[0][np.argsort(r0[r0 < 0])[:400]])
            tq = time.perf_counter()
            x, feas, W, rnd = qp_cg(H, g, rows, dvec, capv, W0)
            _t("ms_qp", time.perf_counter() - tq)
            _c("qp_calls")
            _c("qp_rounds", rnd)
            _c("qp_rows_ws", len(W))
            if feas and len(gid):
                rr_ = rows.dot(x) - dvec
                _ACT["qp"] = gid[W[rr_[W] < 1e-6]]
            return x, feas

        if len(dc) and dc.max() > 0:
            used_lp = True
            x = None
            if "lp0" in r15fast.FAST and _LAST_TAU["t"] == 0.0:
                x, feas = qp(dc - 0.0 - 1e-7)
                if not feas:
                    x = None
            if x is None:
                tl = time.perf_counter()
                if F_LPCG:
                    W0 = np.union1d(prev("lp"), np.argsort(-dc)[:400])
                    lp, lok, rnd, Wl = lp_cg(rows, dc, capv, W0)
                    _c("lp_rounds", rnd)
                    _c("lp_rows_ws", len(Wl))
                    if lok and len(gid):
                        rl = rows.dot(lp.x[:nv]) + lp.x[-1] - dc
                        _ACT["lp"] = gid[Wl[rl[Wl] < 1e-6]]
                else:
                    Jc_all = rows.dense(np.arange(rows.k))
                    lp = linprog(np.r_[np.zeros(nv), 1.0], A_ub=-np.c_[Jc_all, np.ones(len(Jc_all))], b_ub=-dc,
                                 bounds=[(-capv[k], capv[k]) for k in range(nv)] + [(0, None)], method="highs")
                _t("ms_lp", time.perf_counter() - tl)
                _c("lp_calls")
                tau = float(lp.x[-1]) if lp.status == 0 else float(dc.max())
                if "lp0" in r15fast.FAST:
                    _LAST_TAU["t"] = tau
                x, feas = qp(dc - tau - 1e-7)
                if not feas:
                    x = lp.x[:nv] if (lp is not None and lp.status == 0) else np.zeros(nv)
        else:
            x, feas = qp(dc - tau - 1e-7)
            if not feas:
                x = np.zeros(nv)
    pred = float((-g @ x + 0.5 * x @ H @ x) / len(body.src))
    _t("ms_total", time.perf_counter() - t0)
    _c("model_steps")
    info.update(n_ok=n_ok)
    return dict(x=x, pred=pred, F=F_old, v=v_old, tau=tau, feas=bool(feas), lp=used_lp, X=X, info=info)


# ----------------------------------------------------------------------------- solve
_SURF = {}


def surf_disp(body, T1, c1, T2, c2):
    """max |Y2 - Y1| over every 16th body vertex in the jig frame (rigid + lift change)."""
    if "idx" not in _SURF:
        _SURF["idx"] = np.arange(0, len(body.V0), 16)
        _SURF["B"] = body.Bv[_SURF["idx"]]
        _SURF["V"] = body.V0[_SURF["idx"]]
    idx, B, V = _SURF["idx"], _SURF["B"], _SURF["V"]
    V1 = V.copy()
    V1[:, 1] += B @ c1
    V2 = V.copy()
    V2[:, 1] += B @ c2
    Y1 = body.tf(body.G(T1), V1)
    Y2 = body.tf(body.G(T2), V2)
    return float(np.sqrt(((Y2 - Y1) ** 2).sum(1)).max())


def solve(body, T0, c0, sched):
    """contact_lift.solve == r15fast.solve_fast (skipfull, lsskip) when no r15a trust-region/stop flag is set."""
    if F_MSLAST:
        body._r15a_dh = None                # mslast: the one-entry data-half cache never crosses a solve call
    T, c = T0.copy(), c0.copy()
    hist, n_lp, reason = [], 0, "maxiter"
    cap0 = np.r_[[cr.CAP_R] * 3, [cr.CAP_T] * 3, cl.CAP_C]
    FAST = r15fast.FAST
    prog = os.environ.get("R15A_PROGRESS")
    stop = os.environ.get("R15A_STOP")
    pf = open(prog, "a") if prog else None
    for si, (dmax, iters) in enumerate(sched):
        if stop and os.path.exists(stop):
            reason = "abandoned"
            break
        tra = TRA_MAX or (TRF_MAX if si == len(sched) - 1 else None)
        smax = tra if tra else TR_MAX
        small, scale, reason = 0, 1.0, "maxiter"
        ss_small = 0
        for it in range(iters):
            ts = time.perf_counter()
            sc_step = scale
            st = model_step(body, T, c, dmax, cap0 * scale)
            n_lp += st["lp"]
            x = st["x"]
            phi_old = st["F"] + cr.NU * st["v"]
            acc, alpha, F_new, v_new = False, 0.0, st["F"], st["v"]
            n_trial = 0
            tl = time.perf_counter()
            for alpha in (1.0, 0.5, 0.25, 0.125):
                Tn = cr.se3(alpha * x[:6]) @ T
                cn = c + alpha * x[6:]
                n_trial += 1
                tv = time.perf_counter()
                v_new = body.viol(Tn, cn)
                tv2 = time.perf_counter()
                _t("ls_viol", tv2 - tv)
                if "lsskip" in FAST and cr.NU * v_new >= phi_old - 1e-10 + 1e-9:
                    continue
                F_new = body.objective(Tn, cn, dmax)
                _t("ls_obj", time.perf_counter() - tv2)
                if F_new + cr.NU * v_new < phi_old - 1e-10:
                    acc = True
                    break
            _t("ls", time.perf_counter() - tl)
            disp, dsurf = 0.0, 0.0
            if acc:
                Xn = body.tf(Tn, body.src[::10])
                disp = float(np.sqrt(np.mean(np.sum((Xn - st["X"][::10]) ** 2, 1)))) + float(np.abs(alpha * x[6:]).max())
                dsurf = surf_disp(body, T, c, Tn, cn)
                # trust-region growth (SG: min(1, 2 scale))
                if tra:
                    on_box = bool(np.any(np.abs(x) >= 0.999 * np.r_[cap0[:6], np.full(body.n, cap0[6])] * scale))
                    pm = -st["pred"] + (st["v"] - st["tau"])            # predicted merit decrease (model F + linearized max violation)
                    rho = (phi_old - (F_new + cr.NU * v_new)) / pm if pm > 0 else 0.0
                    if alpha == 1.0 and on_box and rho >= 0.5:
                        scale = min(smax, scale * 2.0)
                    else:
                        scale = min(1.0, scale * 2.0) if scale < 1.0 else scale
                else:
                    scale = min(smax, scale * 2.0)
                T, c = Tn, cn
            hist.append(dict(dmax=dmax, it=it, F=F_new if acc else st["F"], viol=v_new if acc else st["v"], alpha=alpha if acc else 0.0,
                             tau=st["tau"], qp_feasible=st["feas"], disp=disp, pred=st["pred"], scale=scale, dsurf=dsurf,
                             n_rows=st["info"]["n_rows"], trials=n_trial, t=time.perf_counter() - ts))
            if pf is not None:
                pf.write(json.dumps(dict(si=si, dmax=dmax, it=it, F=float(hist[-1]["F"]), viol=float(hist[-1]["viol"]))) + "\n")
                pf.flush()
            if stop and os.path.exists(stop):
                reason = "abandoned"
                break
            small = small + 1 if (acc and disp < 1e-4) else 0
            if small >= 4:
                reason = "small_steps"
                break
            if STOP_E is not None:
                rel = (phi_old - (F_new + cr.NU * v_new)) / max(phi_old, 1e-12) if acc else 1.0
                ss_small = ss_small + 1 if (acc and dsurf < STOP_E and rel < 1e-4 and v_new <= cr.FEAS) else 0
                if ss_small >= 3:
                    reason = "small_surf"
                    break
            if (F_STOPQ is not None and acc and sc_step >= 1.0 and -st["pred"] < F_STOPQ * st["F"] and v_new <= cr.FEAS
                    and st["v"] <= cr.FEAS):
                reason = "stationary_q"          # SG's own stationarity test (full-TR model decrease < q F), at an accepted step
                break
            if not acc:
                if scale == 1.0:
                    full = st
                elif "skipfull" in FAST and st["v"] > cr.FEAS:
                    full = None
                else:
                    full = model_step(body, T, c, dmax, cap0)
                if full is not None and -full["pred"] < cr.PRED_STAT * full["F"] and full["v"] <= cr.FEAS:
                    reason = "stationary"
                    break
                scale = min(scale, 1.0) * 0.25
                if scale < 1.0 / 256:
                    reason = "stalled"
                    break
        if reason == "abandoned":
            break
    if pf is not None:
        pf.close()
    if F_MSLAST:
        body._r15a_dh = None
    return T, c, hist, n_lp, reason


# ----------------------------------------------------------------------------- one start (= contact_lift.fit_start)
def fit_start(tag, body=None):
    tb = time.perf_counter()
    if body is None:
        body = cl.LiftBody()
    _t("liftbody_init", time.perf_counter() - tb)
    starts = cr.starts_for(body)
    T0, sched = starts[tag]
    return run_from(body, tag, T0, np.zeros(body.n), sched)


def run_from(body, tag, T0, c0, sched, cut_rounds=None):
    """SG contact_lift.fit_start body from (T0, c0): solve(sched) + cut rounds (face_check, SG's last-stage re-solve) + SG's
    per-start evaluation dict. cut_rounds: None = SG's CUT_ROUNDS."""
    t0 = time.time()
    ts = time.perf_counter()
    T, c, hist, n_lp, reason = solve(body, T0, c0, sched)
    _t("solve", time.perf_counter() - ts)
    rounds = 0
    for rounds in range(1, (cr.CUT_ROUNDS if cut_rounds is None else cut_rounds) + 1):
        if reason == "abandoned":                  # cannot be selected (sgfast/r15a/abandon.py): no cut rounds
            rounds = 0
            break
        tf = time.perf_counter()
        fc = body.face_check(T, c)
        _t("face_check", time.perf_counter() - tf)
        if fc["max_excess"] <= cr.FEAS_FACE or not len(fc["worst0"]):
            break
        body.add_samples(fc["worst0"][:cr.CUT_ADD], fc["worst_a"][:cr.CUT_ADD])
        ts = time.perf_counter()
        T, c, h2, n2, reason = solve(body, T, c, ((sched[-1][0], sched[-1][1]),))
        _t("solve", time.perf_counter() - ts)
        hist += h2
        n_lp += n2
    tf = time.perf_counter()
    fc = body.face_check(T, c) if reason != "abandoned" else dict(max_depth=None, max_excess=float("inf"), n_over_tol=None,
                                                                   hot_capped=None)
    V = body.deformed(c)
    sv, _, _ = cr._W["SW"].query(body.tf(body.G(T), V))
    ex_v = -sv - body.a_v
    dm = body.data_metrics(T, c)
    if F_EMBSEL and F_GDATA:
        dm_gpu = dm
        dm = embree_data_metrics(body, T, c)
        dm["gpu"] = dm_gpu
    _t("final_checks", time.perf_counter() - tf)
    ev = dict(start=tag, stop_reason=reason, converged=bool(reason in ("small_steps", "stationary", "small_surf", "stationary_q")), iterations=len(hist),
              n_lp=n_lp, cut_rounds=rounds, face_constraints_added=body.n_face_added,
              max_depth=float(max(0.0, -sv.min())), max_excess=float(max(0.0, ex_v.max())),
              n_over_tol=int((-sv - cr.TOL > cr.REPORT_EXCESS).sum()),
              face_max_depth=fc["max_depth"], face_max_excess=fc["max_excess"], face_n_over_tol=fc["n_over_tol"],
              face_hot_capped=fc.get("hot_capped"),
              feasible=bool(ex_v.max() <= cr.FEAS and fc["max_excess"] <= cr.FEAS_FACE), lift_max=float((body.Bv @ c).max()),
              lift_min=float((body.Bv @ c).min()), lift_affine_moments=(body.Q @ c).round(5).tolist(), rot_vs_R12_deg=cr.rot_deg(body.T12, T),
              time_s=time.time() - t0, abandoned=reason == "abandoned", **{k: v for k, v in dm.items()})
    return tag, T, c, ev, hist


def flags_str():
    return ",".join(FLAGS) or "none"
