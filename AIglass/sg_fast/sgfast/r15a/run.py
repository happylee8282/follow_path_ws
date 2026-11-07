"""r15a driver.

  python -m sgfast.r15a.run start --series S --body B --tag TAG --out DIR          one start in this process (cold)
  python -m sgfast.r15a.run bodies --series S --bodies 1,2,3 --out DIR [--exp-prefix R15a] [--record] [--starts R12,design,R12_pert1]
        every (body, start) in its own fresh process, all in parallel; then selection (SG rule) and SG-layout outputs per body
        (transforms.npz, deformed_vertices.npz, <EXP>_lift_coef.npz; with --record SG's expt.record() writes record.json + metrics).
Env: R15A (r15a flags, see core.py), R15_FAST (Phase 1 flags, default exact set), R15A_ROOT (SG root, default work_r15a/root).
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

PY = "/home/jet/aiglass_ws/sg_fast/venv/bin/python"
ROOT = Path(os.environ.get("R15A_ROOT", "/home/jet/aiglass_ws/sg_fast/work_r15a/root"))
STARTS = ("R12", "design", "R12_pert1")


def body_env(series, b):
    env = dict(os.environ)
    env.update(SG_SERIES=series, SG_LIFT_BODY=str(b), SG_LIFT_BASE="R12_piecewise_tukey_multistart", MPLBACKEND="Agg",
               PYTHONDONTWRITEBYTECODE="1", R15A_SRC=str(ROOT / "src"),
               OPENBLAS_NUM_THREADS=env.get("OPENBLAS_NUM_THREADS", "2"), OMP_NUM_THREADS=env.get("OMP_NUM_THREADS", "2"),
               PYTHONPATH="/home/jet/aiglass_ws/sg_fast:/home/jet/aiglass_ws/sg_fast/work_r15a/pylib",
               WARP_CACHE_PATH="/home/jet/aiglass_ws/sg_fast/work_r15a/warpcache")
    return env


def cmd_start(a):
    import numpy as np
    t0 = time.time()
    c0 = time.process_time()
    from sgfast.r15a import core
    t_imp = time.time()
    tr = time.perf_counter()
    core.cr._init()
    t_init = time.perf_counter() - tr
    tg = time.perf_counter()
    if core.F_GJIG:
        core.install_gpu_jig()
    if core.F_GDATA:
        core.install_gpu_data()
    else:
        core.install_scene_timer()
    t_gpu = time.perf_counter() - tg
    tb = time.perf_counter()
    body = core.cl.LiftBody()
    t_body = time.perf_counter() - tb
    if core.F_GDATA:                                   # build the body GPU mesh before the fit (part of setup)
        tg2 = time.perf_counter()
        body.scene(np.zeros(body.n)).closest(body.src[:2])
        t_gpu += time.perf_counter() - tg2
    tf = time.perf_counter()
    tag, T, c, ev, hist = core.fit_start(a.tag, body)
    t_fit = time.perf_counter() - tf
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ru = resource.getrusage(resource.RUSAGE_SELF)
    tim = dict(wall_total=time.time() - t0, import_s=t_imp - t0, cr_init_s=t_init, gpu_setup_s=t_gpu, liftbody_s=t_body, fit_s=t_fit,
               cpu_user=ru.ru_utime, cpu_sys=ru.ru_stime, maxrss_mb=ru.ru_maxrss / 1024, phases=core.TIM, counts=core.CNT,
               r15fast=core.r15fast.STATS, load=os.getloadavg())
    try:
        from sgfast.r15a import gpu
        tim["gpu"] = gpu.STATS
    except Exception:
        pass
    np.savez(out / f"start_{a.tag}.npz", T=T, c=c)
    (out / f"start_{a.tag}.json").write_text(json.dumps(dict(ev=ev, hist=hist, timing=tim, flags=core.flags_str(),
                                                              r15_fast=sorted(core.r15fast.FAST), body=int(core.cl.B_CR),
                                                              series=os.environ.get("SG_SERIES")), default=float))
    print(f"[r15a] b{core.cl.B_CR} {tag}: L2 {ev['trunc_l2']:.6f} tukey {ev['tukey']:.6f} feas {ev['feasible']} {ev['stop_reason']} "
          f"it {ev['iterations']} fit {t_fit:.1f}s total {tim['wall_total']:.1f}s cpu {ru.ru_utime + ru.ru_stime:.1f}s", flush=True)


def select(runs):
    feas = [t for t in runs if runs[t]["feasible"]]
    pool_ = [t for t in feas if runs[t]["converged"]] or feas
    return (min(pool_, key=lambda t: runs[t]["trunc_l2"]) if pool_ else None), feas


def cmd_bodies(a):
    bodies = [int(x) for x in a.bodies.split(",")]
    starts = a.starts.split(",")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    procs = []
    for b in bodies:
        for tag in starts:
            env = body_env(a.series, b)
            d = out / f"b{b}"
            d.mkdir(exist_ok=True)
            log = open(d / f"start_{tag}.log", "w")
            p = subprocess.Popen([PY, "-m", "sgfast.r15a.run", "start", "--series", a.series, "--body", str(b), "--tag", tag,
                                  "--out", str(d)], env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT / "src"))
            procs.append((b, tag, p, time.time()))
    done = {}
    for b, tag, p, ts in procs:
        rc = p.wait()
        done[(b, tag)] = dict(rc=rc, wall=time.time() - ts, end=time.time() - t0)
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    t_fit_all = time.time() - t0
    summary = dict(series=a.series, flags=os.environ.get("R15A", ""), r15_fast=os.environ.get("R15_FAST", ""),
                   wall_fit_all=t_fit_all, cpu_children=ru.ru_utime + ru.ru_stime, load_end=os.getloadavg(),
                   procs={f"b{b}_{t}": v for (b, t), v in done.items()}, bodies={})
    for b in bodies:
        d = out / f"b{b}"
        runs, poses = {}, {}
        for tag in starts:
            f = d / f"start_{tag}.json"
            if not f.exists():
                continue
            j = json.loads(f.read_text())
            runs[tag] = j["ev"]
            import numpy as np
            z = np.load(d / f"start_{tag}.npz")
            poses[tag] = (z["T"], z["c"])
        best, feas = select(runs)
        summary["bodies"][b] = dict(best=best, n_feasible=len(feas),
                                    runs={t: {k: runs[t][k] for k in ("trunc_l2", "tukey", "ratio", "feasible", "converged", "stop_reason",
                                                                        "iterations", "time_s", "lift_min", "lift_max")} for t in runs})
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({b: (v["best"], {t: round(r["trunc_l2"], 6) for t, r in v["runs"].items()}) for b, v in summary["bodies"].items()}),
          f"wall {t_fit_all:.1f}s cpu {summary['cpu_children']:.1f}s", flush=True)
    if a.write:
        for b in bodies:
            env = body_env(a.series, b)
            r = subprocess.run([PY, "-m", "sgfast.r15a.run", "write", "--series", a.series, "--body", str(b), "--dir", str(out / f"b{b}"),
                                "--exp-prefix", a.exp_prefix, "--starts", a.starts] + (["--record"] if a.record else []),
                               env=env, cwd=str(ROOT / "src"))
            if r.returncode:
                print(f"write b{b} failed rc={r.returncode}", flush=True)


def exp_id(prefix, b):
    return f"{prefix}_lift_CR_h15_lb1" + ("" if b == 1 else f"_b{b}")


def cmd_write(a):
    """selection + SG-layout outputs for one body from the start_<tag> files (same structure as contact_lift.run())."""
    import numpy as np
    t0 = time.time()
    os.environ["R15A"] = ""                     # record/metrics with SG's Embree code
    from sgfast.r15a import core
    cl, cr = core.cl, core.cr
    from expt import record
    from nonrigid import DeformableBody, shape_metrics
    from scene import CadScene
    from segment import BODIES
    cr._init()
    d = Path(a.dir)
    starts = a.starts.split(",")
    body = cl.LiftBody()
    base = body.data_metrics(body.T12, np.zeros(body.n))
    runs, poses, meta = {}, {}, {}
    for tag in starts:
        j = json.loads((d / f"start_{tag}.json").read_text())
        z = np.load(d / f"start_{tag}.npz")
        ev = j["ev"]
        T, c = z["T"], z["c"]
        db = DeformableBody(body.parts)
        db.V = body.deformed(c)
        ev["shape"] = shape_metrics(db)
        ev["lift_profile"] = cl.lift_profile(body, c)
        ev.update(trunc_l2_rel=ev["trunc_l2"] / base["trunc_l2"] - 1, tukey_rel=ev["tukey"] / base["tukey"] - 1)
        runs[tag], poses[tag] = ev, (T, c)
        meta[tag] = dict(flags=j["flags"], timing=j["timing"])
    best, feas = select(runs)
    EXP = exp_id(a.exp_prefix, cl.B_CR)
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
        np.savez(cr._W["EXP_DIR"] / f"{EXP}_lift_coef.npz", c=c, h=cl.H_LIFT, x0=body.ffd.x0, z0=body.ffd.z0, nx=body.ffd.nx, nz=body.ffd.nz)
    t_sel = time.time() - t0
    fit = dict(converged=bool(best and runs[best]["converged"]), best_start=best, n_feasible=len(feas), base_R12=base, runs=runs,
               time_s=max(m["timing"]["wall_total"] for m in meta.values()), templates_spk_from=cl.BASE_EXP,
               r15a=dict(flags=meta[starts[0]]["flags"], per_start_timing={t: m["timing"] for t, m in meta.items()}))
    params = dict(body=BODIES[cl.B_CR][0], model="rigid 6 + vertical lift field w(x,z) (FFD2D), as contact_lift.py R15",
                  h_mm=cl.H_LIFT, lam_b=cl.LAM_B, lam_0=cl.LAM_0, lam_affine=cl.LAM_AFF, cap_coef_mm=cl.CAP_C, starts=starts,
                  base_for_other_bodies=cl.BASE_EXP, solver="r15a: SG SQP + approximate accelerations " + meta[starts[0]]["flags"],
                  selection="feasible ∧ converged → min dev truncated L2; fallback feasible (SG rule)")
    if a.record:
        rec, _ = record(EXP, "F008/F007", f"[r15a {meta[starts[0]]['flags']}] {BODIES[cl.B_CR][0]} rigid + lift bending + jig non-penetration",
                        params, cr._W["P"], cr._W["SETS"], body_T, scenes, fit, notes="r15a Phase 2 candidate", deformed=deformed, plot=False)
    else:
        e = cr._W["EXP_DIR"] / EXP
        e.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(e / "transforms.npz", **{f"T_WC_body{b}": T for b, T in body_T.items()})
        if deformed is not None:
            np.savez_compressed(e / "deformed_vertices.npz", **{f"V_body{b}_part{k}": v for b, vs in deformed.items() for k, v in enumerate(vs)})
    print(f"[r15a write] {EXP} best {best} sel+write {t_sel:.1f}s total {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("start")
    s.add_argument("--series", required=True)
    s.add_argument("--body", type=int, required=True)
    s.add_argument("--tag", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("bodies")
    s.add_argument("--series", required=True)
    s.add_argument("--bodies", default="1,2,3")
    s.add_argument("--starts", default=",".join(STARTS))
    s.add_argument("--out", required=True)
    s.add_argument("--write", action="store_true")
    s.add_argument("--record", action="store_true")
    s.add_argument("--exp-prefix", default="R15a")
    s = sub.add_parser("write")
    s.add_argument("--series", required=True)
    s.add_argument("--body", type=int, required=True)
    s.add_argument("--dir", required=True)
    s.add_argument("--starts", default=",".join(STARTS))
    s.add_argument("--exp-prefix", default="R15a")
    s.add_argument("--record", action="store_true")
    a = ap.parse_args()
    if a.mode in ("start", "write"):
        if os.environ.get("SG_SERIES") != a.series or os.environ.get("SG_LIFT_BODY") != str(a.body):
            os.execve(PY, [PY, "-m", "sgfast.r15a.run"] + sys.argv[1:], body_env(a.series, a.body))
    {"start": cmd_start, "bodies": cmd_bodies, "write": cmd_write}[a.mode](a)


if __name__ == "__main__":
    main()
