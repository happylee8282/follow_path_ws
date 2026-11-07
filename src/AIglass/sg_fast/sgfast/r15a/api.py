"""sgfast.r15a.api - the R15 polish engine (SG's own SQP, accelerated) and the SG-layout writer.

In a process where SG R15 is already imported for (series, body) and contact_rigid._init() has run (e.g. after
sgfast.r15c.sgenv.setup):

    from sgfast.r15a import api
    res = api.polish(dict(body=body, T=T, c=c, tag="R12"), n_iter_max=80)          # GPU geometry on by default
    # res = dict(tag, T, c, ev, hist, timing); ev = SG's per-start evaluation dict (contact_lift.fit_start keys:
    # trunc_l2, tukey, ratio, feasible, converged, stop_reason, iterations, max_excess, face_max_excess, lift_min/max ...)
    api.write_sg({"R12": res, "design": res2}, exp="R15c_lift_CR_h15_lb1_b2", record=True)
    # -> results/experiments_<series>/<exp>/{record.json, transforms.npz, deformed_vertices.npz, residuals.npz},
    #    results/experiments_<series>/<exp>_lift_coef.npz  (SG selection rule, SG's own expt.record())

In a fresh process:  st = api.setup("t191648", 2)  then  api.polish(dict(st, T=T, c=c), ...)  (or api.fit(st, "R12")).

polish() runs contact_lift.solve semantics from (T, c) on the schedule ((dmax, n_iter_max),) (SG's last stage is
(0.5, 80)), then SG's cut rounds (face_check -> add samples -> re-solve on the last stage) and SG's final evaluation.
Default flags = DEFAULT_FLAGS (GPU closest point for the data term and the jig, Embree for the final selection metric).
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

DEFAULT_FLAGS = "gjig,qpcg,lpcg"        # gdata (GPU data term) is biased vs Embree tie-breaking -> off
_PY = "/home/jet/aiglass_ws/sg_fast/venv/bin/python"


def setup(series, body, root="/home/jet/aiglass_ws/sg_fast/work_r15a/root", flags=None, base="R12_piecewise_tukey_multistart"):
    """Import SG R15 for (series, body) from an SG-layout root and initialise the capture world (cr._init) + GPU.
    Must run before any SG module is imported in this process. Returns state dict(core, cl, cr, body, series, b)."""
    if "contact_lift" in sys.modules:
        cl = sys.modules["contact_lift"]
        if os.environ.get("SG_SERIES") != series or str(cl.B_CR) != str(body):
            raise RuntimeError(f"SG already imported for {os.environ.get('SG_SERIES')} b{cl.B_CR}; use a fresh process")
    os.environ.update(SG_SERIES=series, SG_LIFT_BODY=str(body), SG_LIFT_BASE=base, MPLBACKEND="Agg",
                      R15A_SRC=str(root) + "/src")
    os.environ.setdefault("WARP_CACHE_PATH", "/home/jet/aiglass_ws/sg_fast/work_r15a/warpcache")
    from sgfast.r15a import core
    core.configure(DEFAULT_FLAGS if flags is None else flags)
    t0 = time.perf_counter()
    core.cr._init()
    t1 = time.perf_counter()
    _gpu_on(core)
    body_ = core.cl.LiftBody()
    if core.F_GDATA:
        body_.scene(np.zeros(body_.n)).closest(body_.src[:2])          # build the body GPU mesh now (setup cost)
    return dict(core=core, cl=core.cl, cr=core.cr, body=body_, series=series, b=int(body),
                timing=dict(cr_init_s=t1 - t0, gpu_body_s=time.perf_counter() - t1))


def _gpu_on(core):
    if core.F_GJIG:
        core.install_gpu_jig()
    if core.F_GDATA:
        core.install_gpu_data()


def polish(state, n_iter_max=80, gpu=True, flags=None, dmax=0.5, sched=None, cut_rounds=None, tag=None):
    """SG R15 SQP from state['T'], state['c'] (defaults: body.T12, zeros) on `sched` (default ((dmax, n_iter_max),)),
    SG cut rounds (cut_rounds=None -> SG's 6) and SG's per-start evaluation. gpu=False -> SG's Embree arithmetic
    (Phase 1 exact flags). flags: r15a flag string (overrides gpu), e.g. 'gjig,gdata,emb_sel,qpcg,lpcg,tra4'.
    Returns dict(tag, T, c, ev, hist, timing)."""
    from sgfast.r15a import core
    t0, p0 = time.time(), time.process_time()
    core.configure(flags if flags is not None else (DEFAULT_FLAGS if gpu else ""))
    if core.F_GJIG or core.F_GDATA:
        _gpu_on(core)
    else:
        core.uninstall_gpu()
    body = state.get("body")
    if body is None:
        body = core.cl.LiftBody()
    T = np.asarray(state.get("T", body.T12), float)
    c = np.asarray(state.get("c", np.zeros(body.n)), float)
    tag = tag or state.get("tag", "polish")
    sched = sched or ((dmax, int(n_iter_max)),)
    for k in list(core.TIM):
        core.TIM.pop(k)
    for k in list(core.CNT):
        core.CNT.pop(k)
    core._LAST_TAU["t"] = 1.0
    _, T1, c1, ev, hist = core.run_from(body, tag, T, c, sched, cut_rounds=cut_rounds)
    ev["r15a_flags"] = core.flags_str()
    return dict(tag=tag, T=T1, c=c1, ev=ev, hist=hist,
                timing=dict(wall_s=time.time() - t0, cpu_s=time.process_time() - p0, phases=dict(core.TIM), counts=dict(core.CNT)))


def fit(state, tag, **kw):
    """SG start `tag` (R12 | design | R12_pert1 ...) with SG's own start pose and schedule, through polish()."""
    from sgfast.r15a import core
    T0, sched = core.cr.starts_for(state["body"])[tag]
    return polish(dict(state, T=T0, c=np.zeros(state["body"].n), tag=tag), sched=sched, **kw)


def select(runs):
    """SG's rule: feasible and converged -> min dev truncated L2; fallback feasible."""
    feas = [t for t in runs if runs[t]["feasible"]]
    pool = [t for t in feas if runs[t]["converged"]] or feas
    return (min(pool, key=lambda t: runs[t]["trunc_l2"]) if pool else None), feas


def write_sg(results, exp=None, record=True, body=None, notes="r15a polish engine", solver=None):
    """SG-layout outputs of one body from per-start results {tag: dict(T, c, ev[, timing])} (as polish() returns).
    Same structure as contact_lift.run(): selection by SG's rule, other bodies' poses from SG_LIFT_BASE (R12), SG's
    expt.record() (metrics block = evaluate.metrics on the fixed eval sets) with Embree scenes. Returns the EXP dir."""
    from sgfast.r15a import core
    cl, cr = core.cl, core.cr
    from expt import record
    from nonrigid import DeformableBody, shape_metrics
    from scene import CadScene
    from segment import BODIES
    was = core.uninstall_gpu()                       # record / metrics with SG's Embree code
    try:
        body = body or cl.LiftBody()
        exp = exp or cl.EXP_ID
        base = body.data_metrics(body.T12, np.zeros(body.n))
        runs, poses, tim = {}, {}, {}
        for tag, r in results.items():
            ev = dict(r["ev"])
            db = DeformableBody(body.parts)
            db.V = body.deformed(r["c"])
            ev["shape"] = shape_metrics(db)
            ev["lift_profile"] = cl.lift_profile(body, r["c"])
            ev.update(trunc_l2_rel=ev["trunc_l2"] / base["trunc_l2"] - 1, tukey_rel=ev["tukey"] / base["tukey"] - 1)
            runs[tag], poses[tag], tim[tag] = ev, (np.asarray(r["T"]), np.asarray(r["c"])), r.get("timing", {})
        best, feas = select(runs)
        Tb = np.load(cr._W["EXP_DIR"] / cl.BASE_EXP / "transforms.npz")
        body_T = {b: Tb[f"T_WC_body{b}"] for b in BODIES}
        scenes = {b: cr._W["BSC"][b] for b in BODIES}
        deformed = None
        if best:
            T, c = poses[best]
            body_T[cl.B_CR] = T
            V = body.deformed(c)
            scenes[cl.B_CR] = CadScene(body.parts, groups=("product",), names=BODIES[cl.B_CR][1], vertices_override=[V])
            deformed = {cl.B_CR: [V]}
            np.savez(cr._W["EXP_DIR"] / f"{exp}_lift_coef.npz", c=c, h=cl.H_LIFT, x0=body.ffd.x0, z0=body.ffd.z0,
                     nx=body.ffd.nx, nz=body.ffd.nz)
        fl = solver or ("r15a: SG SQP + " + str(next(iter(runs.values())).get("r15a_flags", core.flags_str())))
        fit_ = dict(converged=bool(best and runs[best]["converged"]), best_start=best, n_feasible=len(feas), base_R12=base,
                    runs=runs, time_s=max([t.get("wall_s", t.get("wall_total", 0.0)) for t in tim.values()] + [0.0]),
                    templates_spk_from=cl.BASE_EXP, r15a=dict(solver=fl, per_start_timing=tim))
        params = dict(body=BODIES[cl.B_CR][0], model="rigid 6 + vertical lift field w(x,z) (FFD2D), as contact_lift.py R15",
                      h_mm=cl.H_LIFT, lam_b=cl.LAM_B, lam_0=cl.LAM_0, lam_affine=cl.LAM_AFF, cap_coef_mm=cl.CAP_C,
                      starts=list(results), base_for_other_bodies=cl.BASE_EXP, solver=fl,
                      selection="feasible ∧ converged → min dev truncated L2; fallback feasible (SG rule)")
        e = cr._W["EXP_DIR"] / exp
        if record:
            record(exp, "F008/F007", f"[{fl}] {BODIES[cl.B_CR][0]} rigid + lift bending + jig non-penetration",
                   params, cr._W["P"], cr._W["SETS"], body_T, scenes, fit_, notes=notes, deformed=deformed, plot=False)
        else:
            e.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(e / "transforms.npz", **{f"T_WC_body{b}": T for b, T in body_T.items()})
            if deformed is not None:
                np.savez_compressed(e / "deformed_vertices.npz",
                                    **{f"V_body{b}_part{k}": v for b, vs in deformed.items() for k, v in enumerate(vs)})
        return e
    finally:
        core.reinstall_gpu(was)
