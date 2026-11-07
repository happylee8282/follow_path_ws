"""Write r15c per-start results of one body in SG's on-disk layout, with SG's own selection rule and SG's own record().

  python -m sgfast.r15c.export --series t191648 --body 1 --runs <dir with res_<tag>.npz/json> [--runs <dir2> ...] --exp R15c_lift_CR_h15_lb1
Outputs (as contact_lift.run() writes them):
  results/experiments_<series>/<EXP>/{record.json, transforms.npz (T_WC_body1..5; other bodies = SG_LIFT_BASE), residuals.npz,
                                        deformed_vertices.npz}
  results/experiments_<series>/<EXP>_lift_coef.npz
record() is SG's original expt.record (metrics block = evaluate.metrics on the fixed eval sets); the residual plot, top view
and metrics table (reporting only) are skipped.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True)
    ap.add_argument("--body", type=int, required=True)
    ap.add_argument("--runs", action="append", required=True, help="directory with res_<tag>.npz/json (repeatable)")
    ap.add_argument("--tags", default=None, help="restrict to these starts (comma list)")
    ap.add_argument("--exp", required=True)
    ap.add_argument("--root", default="/home/jet/aiglass_ws/sg_fast/work_r15c/root")
    ap.add_argument("--note", default="")
    a = ap.parse_args(argv)
    from . import sgenv
    st = sgenv.setup(a.series, a.body, root=a.root)
    cl, cr, clo = st["cl"], st["cr"], st["clo"]
    # reporting-only side outputs of expt.record are skipped (top view render, metrics table)
    sys.modules["viz_topview"] = types.SimpleNamespace(save_topview=lambda *x, **k: None)
    sys.modules["metrics_table"] = types.SimpleNamespace(write_table=lambda *x, **k: None)
    record = clo._ORIG["record"]                       # SG's original expt.record
    from scene import CadScene
    from segment import BODIES
    want = None if not a.tags else set(a.tags.split(","))
    results, metas = {}, {}
    for d in a.runs:
        for f in sorted(Path(d).glob("res_*.json")):
            tag = f.stem[4:]
            if want and tag not in want:
                continue
            J = json.loads(f.read_text())
            z = np.load(f.with_suffix(".npz"))
            results[tag] = (z["T"], z["c"], J["ev"])
            metas[tag] = J["meta"]
    if not results:
        raise SystemExit("no results")
    body = cl.LiftBody()
    base = body.data_metrics(body.T12, np.zeros(body.n))
    runs = {}
    for tag, (_, _, ev) in results.items():
        ev = {k: v for k, v in ev.items() if k not in ("r15c_polish_hist",)}
        ev.update(trunc_l2_rel=ev["trunc_l2"] / base["trunc_l2"] - 1, tukey_rel=ev["tukey"] / base["tukey"] - 1)
        runs[tag] = ev
    feas = [t for t in runs if runs[t]["feasible"]]
    pool_ = [t for t in feas if runs[t]["converged"]] or feas
    best = min(pool_, key=lambda t: runs[t]["trunc_l2"]) if pool_ else None
    Tb = np.load(cr._W["EXP_DIR"] / cl.BASE_EXP / "transforms.npz")
    body_T = {b: Tb[f"T_WC_body{b}"] for b in BODIES}
    scenes = {b: cr._W["BSC"][b] for b in BODIES}
    deformed = None
    if best:
        T, c, _ = results[best]
        body_T[cl.B_CR] = T
        V = body.deformed(c)
        scenes[cl.B_CR] = CadScene(body.parts, groups=("product",), names=BODIES[cl.B_CR][1], vertices_override=[V])
        deformed = {cl.B_CR: [V]}
        np.savez(cr._W["EXP_DIR"] / f"{a.exp}_lift_coef.npz", c=c, h=cl.H_LIFT, x0=body.ffd.x0, z0=body.ffd.z0, nx=body.ffd.nx,
                 nz=body.ffd.nz)
    t_fit = max(float(r.get("time_s", 0.0)) for r in runs.values())
    fit_info = dict(converged=bool(best and runs[best]["converged"]), best_start=best, n_feasible=len(feas), base_R12=base, runs=runs,
                    time_s=t_fit, templates_spk_from=cl.BASE_EXP)
    m0 = metas[best or next(iter(metas))]
    params = dict(body=BODIES[cl.B_CR][0], model=f"{BODIES[cl.B_CR][0]} rigid 6 + vertical lift field w(x,z) (FFD2D uniform cubic B-spline), thickness-preserving, affine part penalized",
                  h_mm=cl.H_LIFT, lam_b=cl.LAM_B, lam_0=cl.LAM_0, lam_affine=cl.LAM_AFF, cap_coef_mm=cl.CAP_C, starts=sorted(runs),
                  base_for_other_bodies=cl.BASE_EXP,
                  constraint="exact signed distance of deformed CAD vertices + face samples to warped jig >= -max(0.1, flat design overlap)",
                  solver="r15c: AG-style init (joint rigid+lift Tukey-IRLS LSQ, SG regulariser, linearised jig rows, no trust region) "
                         "then SG re-linearized SQP (contact_lift.solve, Phase 1 exact flags) from the init",
                  selection="feasible & converged -> min dev truncated L2; fallback feasible (SG rule)",
                  implementation="sgfast.r15c (fit.py, qpcg.py) on contact_lift_opt + r15fast", r15c=dict(m0, note=a.note))
    algo = f"[r15c AG-init + SG polish] {BODIES[cl.B_CR][0]} rigid + thickness-preserving lift bending + jig non-penetration (other bodies = {cl.BASE_EXP})"
    t0 = time.time()
    rec, _ = record(a.exp, "F008/F007", algo, params, cr._W["P"], cr._W["SETS"], body_T, scenes, fit_info,
                    hypothesis="AG-style init + SG polish reaches an SG-stationary R15 solution with SG's fit quality in fewer SG iterations.",
                    notes=f"r15c export {time.strftime('%F %T')} {a.note}", deformed=deformed, plot=False)
    m = rec["metrics"]
    nm = BODIES[cl.B_CR][0]
    out = dict(exp=a.exp, best=best, runs={t: dict(trunc_l2=r["trunc_l2"], tukey=r["tukey"], feasible=r["feasible"], converged=r["converged"],
                                                   stop=r["stop_reason"]) for t, r in runs.items()},
               metrics={k: m[k] for k in ("product_val", "rim_val", f"body_{nm}", f"body_{nm}_rim")}, t_record=time.time() - t0)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
