"""Low-overhead instrumentation for R15 (contact_lift.py + contact_lift_opt.py F1-F4). Profiling copy only.

install() wraps (results unchanged, only timing/counting):
  - Open3D RaycastingScene of every CadScene / ExactSD in a TimedRS proxy: compute_closest_points / count_intersections
    events with point/ray counts, triangle count, and 'first' (= first query after build, includes the lazy BVH commit)
  - CadScene.__init__ (geometry upload), ExactSD.__init__ (weld + manifold check + upload), ExactSD.query / votes
  - phases: LiftBody.__init__, _model_step (+ 'full' stationary re-check), viol/objective (line-search trials), cons, scene,
    face_check / face_scan / tri_samples / design_allowance, data_metrics, shape_metrics, solve, fit_start, cr._init, record
  - scipy.optimize.linprog / nnls, cr.ldp_qp, LiftBody.basis
Events go to EV (list of dicts). fit_start's wrapper dumps EV + T, c, hist to $R15_OUT.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

pc = time.perf_counter
EV = []
ST = dict(stack=["top"], it=-1, t_import=time.time())
OUT = os.environ.get("R15_OUT", ".")
HIST = []
TRAJ = []          # (kind, T, c, dmax) at every model step and line-search trial


def ev(kind, dt, **kw):
    EV.append(dict(k=kind, dt=dt, te=time.time(), pt=time.process_time(), ph="/".join(ST["stack"][1:]) or "top", it=ST["it"], **kw))


DUMP = os.environ.get("R15_DUMP", "")
PERTURB = float(os.environ.get("R15_PERTURB", "0"))
DUMP_EVERY = int(os.environ.get("R15_DUMP_EVERY", "4"))
_NDUMP = dict(lp=0, qp=0)


def _dump(kind, **arrs):
    """save solver inputs/outputs for offline benchmarks (every DUMP_EVERY-th call)."""
    if not DUMP:
        return
    k = _NDUMP[kind]
    _NDUMP[kind] += 1
    if k % DUMP_EVERY:
        return
    os.makedirs(DUMP, exist_ok=True)
    np.savez(os.path.join(DUMP, f"{kind}_{os.getpid()}_{k:04d}.npz"), **arrs)


class TimedRS:
    def __init__(self, s, tag, ntri):
        self._s, self.tag, self.ntri, self.first = s, tag, ntri, True

    def compute_closest_points(self, q, *a, **k):
        t = pc()
        out = self._s.compute_closest_points(q, *a, **k)
        ev("closest", pc() - t, n=int(q.shape[0]), sc=self.tag, ntri=self.ntri, first=self.first)
        self.first = False
        return out

    def count_intersections(self, rays, *a, **k):
        t = pc()
        out = self._s.count_intersections(rays, *a, **k)
        ev("rays", pc() - t, n=int(rays.shape[0]), sc=self.tag, ntri=self.ntri, first=self.first)
        self.first = False
        return out

    def __getattr__(self, name):
        return getattr(self._s, name)


def phase(name, fn, after=None):
    def w(*a, **k):
        ST["stack"].append(name)
        t = pc()
        c0 = time.process_time()
        try:
            out = fn(*a, **k)
        finally:
            dt = pc() - t
            ST["stack"].pop()
        ev("ph:" + name, dt, cpu=time.process_time() - c0, **(after(a, k, out) if after else {}))
        return out
    w.__name__ = getattr(fn, "__name__", name)
    w.__qualname__ = getattr(fn, "__qualname__", name)
    w.__module__ = getattr(fn, "__module__", __name__)
    w._r15_orig = fn
    return w


_INSTALLED = []


def wrap_sd(sd):
    """timing proxy for ExactSD objects built without ExactSD.__init__ (r15fast init)."""
    if isinstance(sd.scene, TimedRS):
        return
    ntri = int(sum(c["n_triangles"] for c in sd.checks))
    sd.scene = TimedRS(sd.scene, "SD" + ("w" if sd.coef is not None else "f") + str(ntri), ntri)


def install():
    if _INSTALLED or os.environ.get("R15_INSTR", "1") == "0":
        return
    _INSTALLED.append(1)
    import scipy.optimize as so
    import contact_lift as cl
    import contact_rigid as cr
    import scene as scmod
    import nonrigid

    # ---- scenes
    o_init = scmod.CadScene.__init__

    def cad_init(self, *a, **k):
        t = pc()
        o_init(self, *a, **k)
        ntri = int(sum(len(p["triangles"]) for p in self.parts))
        ev("cad_scene_add", pc() - t, ntri=ntri)
        self.scene = TimedRS(self.scene, f"cad{ntri}", ntri)
    scmod.CadScene.__init__ = cad_init

    o_sdi = cr.ExactSD.__init__

    def sd_init(self, *a, **k):
        t = pc()
        o_sdi(self, *a, **k)
        ntri = int(sum(c["n_triangles"] for c in self.checks))
        ev("sd_init", pc() - t, ntri=ntri)
        self.scene = TimedRS(self.scene, "SD" + ("w" if self.coef is not None else "f") + str(ntri), ntri)
    cr.ExactSD.__init__ = sd_init

    o_q = cr.ExactSD.query

    def sd_query(self, Y, parity_max=None):
        tag = "SW" if self is cr._W.get("SW") else ("SF" if self is cr._W.get("SF") else "SDx")
        ST["stack"].append(f"{tag}q[pm={parity_max}]")
        t = pc()
        try:
            out = o_q(self, Y, parity_max)
        finally:
            ST["stack"].pop()
        ev("sdq", pc() - t, sd=tag, n=int(len(Y)), pm=parity_max, npar=int(len(Y)) if parity_max is None else int((out[2]["d"] < parity_max).sum()))
        return out
    cr.ExactSD.query = sd_query

    # ---- solvers
    o_lp = so.linprog

    def lp(c, A_ub=None, b_ub=None, *a, **k):
        t = pc()
        out = o_lp(c, A_ub, b_ub, *a, **k)
        dt = pc() - t
        ev("linprog", dt, rows=int(A_ub.shape[0]) if A_ub is not None else 0, cols=int(len(c)), status=int(out.status),
           tau=float(out.x[-1]) if out.status == 0 else None, nit=int(getattr(out, "nit", -1)))
        _dump("lp", c=c, A_ub=A_ub, b_ub=b_ub, bounds=np.array(k.get("bounds")), x=out.x if out.status == 0 else np.zeros(0),
              status=out.status, dt=dt, it=ST["it"])
        return out
    so.linprog = lp

    o_nnls = so.nnls

    def nnls(A, b, *a, **k):
        t = pc()
        out = o_nnls(A, b, *a, **k)
        ev("nnls", pc() - t, m=int(A.shape[0]), n=int(A.shape[1]))
        return out
    so.nnls = nnls

    o_ldp = cr.ldp_qp

    def ldp(H, g, C, d):
        t = pc()
        out = o_ldp(H, g, C, d)
        dt = pc() - t
        ev("ldp_qp", dt, rows=int(C.shape[0]), nv=int(len(g)), feas=bool(out[1]))
        _dump("qp", H=H, g=g, C=C, d=d, x=out[0] if out[0] is not None else np.zeros(0), feas=out[1], dt=dt, it=ST["it"])
        return out
    cr.ldp_qp = ldp

    cr.tri_samples = phase("tri_samples", cr.tri_samples, after=lambda a, k, o: dict(ntri=int(len(a[1])), nS=int(len(o[0])), sp=float(a[2])))
    cr.face_scan = phase("face_scan", cr.face_scan, after=lambda a, k, o: dict(nS=int(o["n_samples"]), n_hot=int(o.get("n_hot", 0)),
                                                                           capped=bool(o.get("hot_capped", False)), nbad=int(len(o["worst"]))))
    cr.design_allowance = phase("design_allowance", cr.design_allowance, after=lambda a, k, o: dict(n=int(len(a[0]))))
    nonrigid.shape_metrics = phase("shape_metrics", nonrigid.shape_metrics)

    # ---- LiftBody
    LB = cl.LiftBody
    LB.__init__ = phase("liftbody_init", LB.__init__)
    LB.basis = phase("basis", LB.basis, after=lambda a, k, o: dict(n=int(len(a[1]))))

    o_scene = LB.scene                      # opt memo version (F1)

    def scene_w(self, c):
        hit = getattr(self, "_opt_scene", None)
        hit = hit is not None and hit[0] == c.tobytes()
        ST["stack"].append("scene")
        t = pc()
        try:
            out = o_scene(self, c)
        finally:
            ST["stack"].pop()
        ev("ph:scene", pc() - t, hit=bool(hit))
        return out
    LB.scene = scene_w

    o_cons = LB.cons                        # opt memo version (F2)

    def cons_w(self, T, c):
        h = getattr(self, "_opt_cons", None)
        hit = h is not None and h[0] == (T.tobytes(), c.tobytes(), len(self.P_all))
        ST["stack"].append("cons")
        t = pc()
        try:
            out = o_cons(self, T, c)
        finally:
            ST["stack"].pop()
        ev("ph:cons", pc() - t, hit=bool(hit), ncand=int(len(self.cand)) if self.cand is not None else -1,
           nnear=int(((out[0] + out[4]) < cr.NEAR_LIN).sum()), nP=int(len(self.P_all)))
        return out
    LB.cons = cons_w

    o_fc = LB.face_check                    # opt memo version (F3)

    def fc_w(self, T, c):
        h = getattr(self, "_opt_fc", None)
        hit = h is not None and h[0] == (T.tobytes(), c.tobytes(), len(self.P_all))
        ST["stack"].append("face_check")
        t = pc()
        try:
            out = o_fc(self, T, c)
        finally:
            ST["stack"].pop()
        ev("ph:face_check", pc() - t, hit=bool(hit), max_excess=float(out["max_excess"]), nS=int(out["n_samples"]))
        return out
    LB.face_check = fc_w

    def ls(name, fn):
        def w(self, T, c, *a, **k):
            TRAJ.append((name, T.copy(), c.copy(), float(a[0]) if a else -1.0))
            ST["stack"].append(name)
            t = pc()
            try:
                out = fn(self, T, c, *a, **k)
            finally:
                ST["stack"].pop()
            ev("ph:" + name, pc() - t)
            return out
        return w
    LB.viol = ls("ls_viol", LB.viol)
    LB.objective = ls("ls_obj", LB.objective)
    LB.data_metrics = phase("data_metrics", LB.data_metrics)

    o_ms = cl._model_step

    import linecache
    import sys as _sys

    def ms(body, T, c, dmax, cap):
        fr = _sys._getframe(1)
        full = "full" in linecache.getline(fr.f_code.co_filename, fr.f_lineno)   # solve: `full = st if ... else _model_step(...)`
        if not full:
            ST["it"] += 1
        name = "model_full" if full else "model"
        TRAJ.append((name, T.copy(), c.copy(), float(dmax)))
        ST["stack"].append(name)
        t = pc()
        try:
            out = o_ms(body, T, c, dmax, cap)
        finally:
            ST["stack"].pop()
        if PERTURB:                                   # sensitivity experiment: relative perturbation of the step
            out["x"] = out["x"] * (1.0 + PERTURB)
        ev("ph:" + name, pc() - t, dmax=float(dmax), scale=float(cap[0] / cr.CAP_R), lp=bool(out["lp"]), feas=bool(out["feas"]))
        return out
    cl._model_step = ms

    o_solve = cl.solve

    def solve_w(body, T0, c0, sched):
        ST["stack"].append("solve")
        t = pc()
        try:
            out = o_solve(body, T0, c0, sched)
        finally:
            ST["stack"].pop()
        HIST.extend(out[2])
        ev("ph:solve", pc() - t, iters=len(out[2]), reason=out[4], sched=[list(s) for s in sched])
        return out
    cl.solve = solve_w

    o_fit = cl.fit_start

    def fit_w(tag):
        HIST.clear()
        TRAJ.clear()
        ST["stack"].append("fit")
        t = pc()
        t_wall0 = time.time()
        try:
            out = o_fit(tag)
        finally:
            ST["stack"].pop()
        ev("ph:fit_start", pc() - t, tag=tag, t_wall0=t_wall0)
        import sys as _sys
        rf = _sys.modules.get("r15fast")
        dump(f"fit_{tag}", extra=dict(tag=tag, pid=os.getpid(), t_wall0=t_wall0, t_wall1=time.time(), t_import=ST["t_import"],
                                      fast=sorted(rf.FAST) if rf else [], fast_stats=dict(rf.STATS) if rf else {}))
        _, T, c, evd = out
        np.savez(os.path.join(OUT, f"res_{tag}.npz"), T=T, c=c)
        if TRAJ:
            np.savez(os.path.join(OUT, f"traj_{tag}.npz"), kind=np.array([t[0] for t in TRAJ]), T=np.array([t[1] for t in TRAJ]),
                     c=np.array([t[2] for t in TRAJ]), dmax=np.array([t[3] for t in TRAJ]))
            TRAJ.clear()
        with open(os.path.join(OUT, f"res_{tag}.json"), "w") as f:
            json.dump(dict(ev={k: v for k, v in evd.items()}, hist=HIST), f, default=float, ensure_ascii=False)
        return out
    fit_w.__module__, fit_w.__qualname__, fit_w.__name__ = "contact_lift", "fit_start", "fit_start"
    cl.fit_start = fit_w

    o_ci = cr._init                          # opt _init (pool initializer)

    def cinit():
        t = pc()
        t_wall0 = time.time()
        ST["stack"].append("cr_init")
        try:
            o_ci()
        finally:
            ST["stack"].pop()
        ev("ph:cr_init", pc() - t, pid=os.getpid(), t_wall0=t_wall0)
        # wrap ExactSD scenes created inside _init (sd_init already did) - nothing else
    cinit.__module__, cinit.__qualname__, cinit.__name__ = __name__, "cinit", "cinit"
    cr._init = cinit
    globals()["cinit"] = cinit

    import expt
    o_rec = expt.record
    expt.record = phase("record", o_rec)


def dump(name, extra=None):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"events_{name}_{os.getpid()}.json"), "w") as f:
        json.dump(dict(extra=extra or {}, events=EV), f, default=float)
