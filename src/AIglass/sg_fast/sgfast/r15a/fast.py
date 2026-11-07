"""sgfast.r15a.fast - fast R15 for all bodies: one fork-server process, every (body, start) in a forked child.

    run_r15(series, in_root, out_root=None, bodies=(1, 2, 3), opts=None) -> summary dict
    python -m sgfast.r15a.fast --series S --in-root ROOT [--out-root ROOT2] [--bodies 1,2,3] [--starts R12,design,R12_pert1]
                               [--flags gjig,gdata,emb_sel] [--exp-prefix R15a] [--no-record] [--json OUT]

The parent imports the heavy third-party modules once (OpenCascade, Open3D, SciPy, Matplotlib; no SG module, no CUDA),
then forks one child per (body, start): the child sets SG_SERIES / SG_LIFT_BODY, imports SG R15 (contact_lift_opt F1-F4 +
Phase 1 exact flags + r15a flags), runs contact_rigid._init(), starts Warp and runs that start (r15a core.fit_start).
Then one forked writer per body applies SG's selection rule and writes the SG layout with SG's own expt.record():
  <out_root>/results/experiments_<series>/<EXP>/{record.json, transforms.npz, deformed_vertices.npz, residuals.npz}
  <out_root>/results/experiments_<series>/<EXP>_lift_coef.npz,     EXP = <prefix>_lift_CR_h15_lb1[_b2|_b3]
Per-start files: <out_root>/r15a_runs/<series>/b<k>/start_<tag>.{npz,json,log}.
in_root must be an SG root (src/ + results/ with f001_v4, f002_<series>, experiments_<series>/R12_piecewise_tukey_multistart).
out_root (default in_root) gets a copy of in_root/src and links to the input results when it differs.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import sys
import time
from pathlib import Path

T_PROC0 = time.time()
STARTS = ("R12", "design", "R12_pert1")
DEFAULT = dict(flags="gjig,qpcg,lpcg", starts=STARTS, exp_prefix="R15a", record=True, blas_threads=2, sched_scale=None, abandon=False)
BASE = "R12_piecewise_tukey_multistart"


def _preimport():
    t = time.time()
    os.environ.setdefault("MPLBACKEND", "Agg")
    import numpy  # noqa: F401
    import scipy.linalg, scipy.optimize, scipy.sparse, scipy.spatial, scipy.signal, scipy.stats  # noqa: F401,E401
    import open3d  # noqa: F401
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot  # noqa: F401
    try:
        import OCP.BRep  # noqa: F401  (cad_io)
    except Exception:
        pass
    return time.time() - t


def _prep_out(in_root, out_root, series):
    in_root, out_root = Path(in_root), Path(out_root)
    if out_root.resolve() == in_root.resolve():
        return
    if not (out_root / "src").exists():
        shutil.copytree(in_root / "src", out_root / "src", ignore=shutil.ignore_patterns("__pycache__"))
    (out_root / "results").mkdir(parents=True, exist_ok=True)
    if not (out_root / "data").exists() and (in_root / "data").exists():
        os.symlink(os.path.realpath(in_root / "data"), out_root / "data")
    for d in ("f001_v4", f"f002_{series}", f"experiments_{series}/{BASE}"):
        src, dst = in_root / "results" / d, out_root / "results" / d
        if src.exists() and not dst.exists():
            dst.mkdir(parents=True, exist_ok=True)
            for f in src.iterdir():
                if f.is_file():
                    os.symlink(f.resolve(), dst / f.name)


def _child_env(series, b, root, opts):
    os.environ.update(SG_SERIES=series, SG_LIFT_BODY=str(b), SG_LIFT_BASE=BASE, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1",
                      R15A_SRC=str(Path(root) / "src"), R15A=opts["flags"])
    os.environ.setdefault("WARP_CACHE_PATH", "/home/jet/aiglass_ws/sg_fast/work_r15a/warpcache")
    sys.path.insert(0, str(Path(root) / "src"))


def _redirect(log):
    fd = os.open(str(log), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(fd, 1)
    os.dup2(fd, 2)


def _start_child(series, b, tag, root, d, opts):
    import numpy as np
    t0, c0 = time.time(), time.process_time()
    _child_env(series, b, root, opts)
    os.environ["R15A_PROGRESS"] = str(d / f"start_{tag}.progress")
    os.environ["R15A_STOP"] = str(d / f"start_{tag}.stop")
    from sgfast.r15a import core
    core.configure(opts["flags"])
    t1 = time.time()
    core.cr._init()
    t2 = time.time()
    if core.F_GJIG:
        core.install_gpu_jig()
    if getattr(core, "F_GCONS", False):
        core.install_gpu_cons()
    if core.F_GDATA:
        core.install_gpu_data()
    else:
        core.install_scene_timer()
    if getattr(core, "F_CTIE", False):
        core.install_ctie()
    if getattr(core, "F_NNB", False):                    # flag nnb: the guarded numba NNLS port (one fresh fork per start: no restore)
        core.install_nnls()
    body = core.cl.LiftBody()
    if core.F_GDATA:
        body.scene(np.zeros(body.n)).closest(body.src[:2])
    t3 = time.time()
    tag_, T, c, ev, hist = core.fit_start(tag, body)
    t4 = time.time()
    ru = resource.getrusage(resource.RUSAGE_SELF)
    if getattr(core, "F_CTIE", False):
        from sgfast.r15a import ctie
        ev["ctie_stats"] = dict(ctie.STATS)
    tim = dict(wall_total=t4 - t0, import_s=t1 - t0, cr_init_s=t2 - t1, gpu_body_setup_s=t3 - t2, fit_s=t4 - t3,
               cpu_s=time.process_time() - c0, cpu_user=ru.ru_utime, cpu_sys=ru.ru_stime, maxrss_mb=ru.ru_maxrss / 1024,
               phases=core.TIM, counts=core.CNT, r15fast=core.r15fast.STATS, load=os.getloadavg(), t_end_since_proc=t4 - T_PROC0)
    if core.NNB:
        tim["nnb"] = dict(core.NNB)
    np.savez(d / f"start_{tag}.npz", T=T, c=c)
    (d / f"start_{tag}.json").write_text(json.dumps(dict(ev=ev, hist=hist, timing=tim, flags=core.flags_str(),
                                                          r15_fast=sorted(core.r15fast.FAST), body=b, series=series), default=float))
    print(f"[r15a] b{b} {tag}: L2 {ev['trunc_l2']:.6f} feas {ev['feasible']} {ev['stop_reason']} it {ev['iterations']} "
          f"fit {t4 - t3:.1f}s total {t4 - t0:.1f}s cpu {tim['cpu_s']:.1f}s", flush=True)


def _write_child(series, b, root, d, opts, starts):
    import numpy as np
    t0 = time.time()
    _child_env(series, b, root, dict(opts, flags=""))
    from sgfast.r15a import core, api
    core.configure("")
    core.cr._init()
    res = {}
    for tag in starts:
        f = d / f"start_{tag}.json"
        if not f.exists():
            continue
        j = json.loads(f.read_text())
        z = np.load(d / f"start_{tag}.npz")
        ev = j["ev"]
        ev["r15a_flags"] = j["flags"]
        res[tag] = dict(T=z["T"], c=z["c"], ev=ev, timing=j["timing"])
    exp = f"{opts['exp_prefix']}_lift_CR_h15_lb1" + ("" if b == 1 else f"_b{b}")
    e = api.write_sg(res, exp=exp, record=opts["record"], solver=f"r15a fast ({opts['flags']})")
    (d / "write.json").write_text(json.dumps(dict(exp=exp, dir=str(e), wall_s=time.time() - t0, cpu_s=time.process_time())))
    print(f"[r15a write] b{b} {exp} {time.time() - t0:.1f}s", flush=True)


def _fork(fn, log, *args):
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            _redirect(log)
            fn(*args)
            code = 0
        except BaseException:
            import traceback
            traceback.print_exc()
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(code)
    return pid


def _waitall(pids):
    out = {}
    for key, (pid, ts) in pids.items():
        _, st = os.waitpid(pid, 0)
        out[key] = dict(rc=os.waitstatus_to_exitcode(st), end_s=time.time() - ts)
    return out


def _monitor(pids, run_dir, starts, poll=0.2):
    """wait for the (body, start) children; abandon a body's last running start when sgfast.r15a.abandon.decide says it cannot
    be selected (touches start_<tag>.stop; the child stops at its next iteration with stop_reason 'abandoned')."""
    from sgfast.r15a import abandon
    out, pending, decided = {}, dict(pids), {}
    bodies = sorted({b for b, _ in pids})
    while pending:
        for key, (pid, ts) in list(pending.items()):
            r, st = os.waitpid(pid, os.WNOHANG)
            if r:
                out[key] = dict(rc=os.waitstatus_to_exitcode(st), end_s=time.time() - ts)
                del pending[key]
        for b in bodies:
            running = [(bb, t) for (bb, t) in pending if bb == b]
            if len(running) != 1 or running[0] in decided:
                continue
            d = run_dir / f"b{b}"
            done = {}
            for t in starts:
                f = d / f"start_{t}.json"
                if (b, t) not in pending and f.exists():
                    j = json.loads(f.read_text())
                    done[t] = dict(ev=j["ev"], hist=j["hist"])
            tag = running[0][1]
            ab, why = abandon.decide(done, abandon.read_progress(d / f"start_{tag}.progress"))
            if ab:
                (d / f"start_{tag}.stop").write_text(why)
                decided[running[0]] = dict(t=time.time(), why=why)
                print(f"[r15a abandon] b{b} {tag}: {why}", flush=True)
        if pending:
            time.sleep(poll)
    for key, v in decided.items():
        out.setdefault(key, {})["abandoned"] = v["why"]
    return out


def run_r15(series, in_root, out_root=None, bodies=(1, 2, 3), opts=None):
    """fast R15 (see module doc). Returns summary dict(times, per body best/runs, files)."""
    if "contact_lift" in sys.modules:
        raise RuntimeError("run_r15 forks SG per body: call it from a process without SG imported")
    o = dict(DEFAULT, **(opts or {}))
    out_root = Path(out_root or in_root)
    t0 = time.time()
    _prep_out(in_root, out_root, series)
    t_imp = _preimport()
    run_dir = out_root / "r15a_runs" / series
    pids = {}
    tf = time.time()
    for b in bodies:
        d = run_dir / f"b{b}"
        d.mkdir(parents=True, exist_ok=True)
        for tag in o["starts"]:
            for f in d.glob(f"start_{tag}.*"):
                f.unlink()
            pids[(b, tag)] = (_fork(_start_child, d / f"start_{tag}.log", series, b, tag, out_root, d, o), time.time())
    fits = _monitor(pids, run_dir, o["starts"]) if o.get("abandon") else _waitall(pids)
    t_fit = time.time() - tf
    tw = time.time()
    wp = {b: (_fork(_write_child, run_dir / f"b{b}" / "write.log", series, b, out_root, run_dir / f"b{b}", o, o["starts"]),
              time.time()) for b in bodies}
    writes = _waitall(wp)
    t_write = time.time() - tw
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    summ = dict(series=series, in_root=str(in_root), out_root=str(out_root), opts={k: (list(v) if isinstance(v, tuple) else v)
                                                                                  for k, v in o.items()},
                wall_total_s=time.time() - t0, preimport_s=t_imp, fit_wall_s=t_fit, write_wall_s=t_write,
                cpu_children_s=ru.ru_utime + ru.ru_stime, load_end=os.getloadavg(),
                procs={f"b{b}_{t}": v for (b, t), v in fits.items()}, writes={f"b{b}": v for b, v in writes.items()}, bodies={})
    for b in bodies:
        d = run_dir / f"b{b}"
        runs = {}
        for tag in o["starts"]:
            f = d / f"start_{tag}.json"
            if f.exists():
                j = json.loads(f.read_text())
                runs[tag] = {k: j["ev"].get(k) for k in ("trunc_l2", "tukey", "ratio", "feasible", "converged", "stop_reason",
                                                         "iterations", "max_excess", "face_max_excess")}
                runs[tag]["fit_s"] = j["timing"]["fit_s"]
                runs[tag]["wall_s"] = j["timing"]["wall_total"]
                runs[tag]["cpu_s"] = j["timing"]["cpu_s"]
        feas = [t for t in runs if runs[t]["feasible"]]
        pool = [t for t in feas if runs[t]["converged"]] or feas
        summ["bodies"][b] = dict(best=(min(pool, key=lambda t: runs[t]["trunc_l2"]) if pool else None), runs=runs,
                                 exp=f"{o['exp_prefix']}_lift_CR_h15_lb1" + ("" if b == 1 else f"_b{b}"))
    (run_dir / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True)
    ap.add_argument("--in-root", required=True)
    ap.add_argument("--out-root")
    ap.add_argument("--bodies", default="1,2,3")
    ap.add_argument("--starts", default=",".join(STARTS))
    ap.add_argument("--flags", default=DEFAULT["flags"])
    ap.add_argument("--exp-prefix", default=DEFAULT["exp_prefix"])
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--abandon", action="store_true", help="stop a start that can no longer be selected (sgfast.r15a.abandon)")
    ap.add_argument("--json")
    a = ap.parse_args()
    s = run_r15(a.series, a.in_root, a.out_root, tuple(int(x) for x in a.bodies.split(",")),
                dict(flags=a.flags, starts=tuple(a.starts.split(",")), exp_prefix=a.exp_prefix, record=not a.no_record,
                     abandon=a.abandon))
    line = {b: (v["best"], {t: (round(r["trunc_l2"], 6), r["iterations"], round(r["fit_s"], 1)) for t, r in v["runs"].items()})
            for b, v in s["bodies"].items()}
    print(json.dumps(line), f"wall {s['wall_total_s']:.1f}s (preimport {s['preimport_s']:.1f}, fit {s['fit_wall_s']:.1f}, "
          f"write {s['write_wall_s']:.1f}) cpu {s['cpu_children_s']:.1f}s load {[round(x, 1) for x in s['load_end']]}", flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(s, indent=1, default=float))


if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    main()
