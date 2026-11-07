"""sgfast.r15c.run -- fast R15 for one capture: AG-style init + SG polish per start, SG's selection and SG's record(), SG layout.

API
  from sgfast.r15c.run import run_r15
  res = run_r15("t191648", in_root, out_root, bodies=(1, 2, 3), opts=None)
CLI
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m sgfast.r15c.run --series t191648 --in-root IN --out-root OUT \
      [--bodies 1,2,3] [--starts R12,design,R12_pert1] [--exp R15c_lift_CR_h15_lb1] [--recipe v2] [--paths] [--json OUT.json]

in_root : an SG root (or its results/ dir) holding the front outputs of the capture:
          results/f002_<series>/{eval_sets.npz, jig_warp.npz, ...}, results/experiments_<series>/R12_piecewise_tukey_multistart
out_root: an SG-layout root that receives results/experiments_<series>/<EXP>[_b2|_b3] (+ _lift_coef.npz) and, with --paths,
          results/path_from_reg/<series>_<EXP...>/aiglass_ws_bonding_path1030/path{1,4,5}.csv (SG's own path_from_registration.py).
          src/ is a copy of SG's unchanged src (SG resolves ROOT from src/), data/ links SG's data.
One process per body (in parallel); inside it one forked child per start after the shared import + world set-up.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

SG_SRC = Path("/home/jet/aiglass_ws/smartglass/src")
SG_DATA = Path("/home/jet/aiglass_ws/smartglass/data")
F001 = Path("/home/jet/aiglass_ws/sg_fast/work_r15c/root/results/f001_v4")
PY = "/home/jet/aiglass_ws/sg_fast/venv/bin/python"
PKG_ROOT = "/home/jet/aiglass_ws/sg_fast"
EXP_DEFAULT = "R15c_lift_CR_h15_lb1"
PATH_OF_BODY = {1: 1, 2: 4, 3: 5}
SRCSET = "aiglass_ws_bonding_path1030"

RECIPES = {
    # v1: composite-step init, lift box 2 mm (fast but the lift can leave SG's envelope on b1)
    "v1": "--mode init+polish --qpcg --band 1.0 --band-feas 0.6 --theta 0.3 --margin 0 --vfree 0.004 --shrink 1 --fail-pred 5e-3 "
          "--stop-rel 1e-3 --conv-pred 1e-3 --conv 1e9 --irls 3 --irls-feas 2 --box 0.5,0.5,2.0 --stages-near 0.5:15",
    # v2: lift box 0.5 mm, tight init stop, Anderson acceleration in the feasible valley
    "v2": "--mode init+polish --qpcg --band 1.0 --band-feas 0.6 --theta 0.3 --margin 0 --vfree 0.004 --shrink 1 --fail-pred 5e-3 "
          "--irls 3 --irls-feas 2 --box 0.5,0.5,0.5 --stop-rel 2e-4 --conv-pred 2e-4 --conv 1e9 --stages-near 0.5:30 "
          "--stages-far 1.5:3,0.75:3,0.5:30 --aa 3",
    # sg: SG's own solve from SG's starts (same flags/qpcg) -- reference behaviour
    "sg": "--mode sg --qpcg",
}
RECIPES["v2g"] = RECIPES["v2"] + " --gpu gjig,gdata --lazy-fc"     # v2 + r15a Warp queries (data + jig) + lazy face check
# cloud (CPU only) variants, 2026-11-02 cloud session (phase2/cloud.progress.md sections 5, 7):
RECIPES["v2c"] = RECIPES["v2"] + " --lazy-fc"                       # v2 (free init, AA3) + lazy face check, CPU
_V2_NOAA = RECIPES["v2"].replace(" --aa 3", "")
RECIPES["r01c"] = _V2_NOAA.replace("--box 0.5,0.5,0.5", "--box 0.1,0.1,0.5") + " --lazy-fc"   # SG-like rigid TR per init step (Jetson rig01)
RECIPES["r02c"] = _V2_NOAA.replace("--box 0.5,0.5,0.5", "--box 0.2,0.2,0.5") + " --lazy-fc"
RECIPES["anc"] = RECIPES["v2c"]                                     # pipeline default 'fast' R15 (see cloud.progress.md)
RECIPES["sgg"] = RECIPES["sg"] + " --gpu gjig,gdata --lazy-fc"     # SG dynamics + Warp queries + lazy face check
RECIPES["v3g"] = ("--mode init+polish --qpcg --band 0.6 --band-feas 0.6 --theta 0.3 --margin 0 --vfree 0 --shrink 1 --fail-pred 1e-3 "
                  "--stop-rel 0 --conv-pred 1e-3 --conv 1e9 --irls 1 --irls-feas 1 --stages-near 0.75:25,0.5:80 "
                  "--stages-far 1.5:20,0.75:25,0.5:80 --box 0.2,0.2,0.2 --gpu gjig,gdata --lazy-fc")   # SG-like init (box 2x SG TR)


def _results_dir(root):
    root = Path(root)
    return root if root.name == "results" else root / "results"


def prepare_root(series, in_root, out_root):
    """SG-layout out_root: src (copy of SG src), data (link), results/{f001_v4, f002_<series>, experiments_<series>/R12...} (links)."""
    out_root = Path(out_root)
    (out_root / "results" / f"experiments_{series}").mkdir(parents=True, exist_ok=True)
    if not (out_root / "src" / "contact_lift.py").exists():
        shutil.copytree(SG_SRC, out_root / "src", ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True)
    if not (out_root / "data").exists():
        os.symlink(SG_DATA, out_root / "data")
    rin, rout = _results_dir(in_root), out_root / "results"
    links = [(F001, rout / "f001_v4"), (rin / f"f002_{series}", rout / f"f002_{series}"),
             (rin / f"experiments_{series}" / "R12_piecewise_tukey_multistart",
              rout / f"experiments_{series}" / "R12_piecewise_tukey_multistart")]
    for src, dst in links:
        if dst.exists() or dst.is_symlink():
            continue
        if not src.exists():
            raise FileNotFoundError(src)
        os.symlink(src.resolve(), dst)
    return out_root


def exp_name(exp, b):
    return exp if b == 1 else f"{exp}_b{b}"


def _env():
    env = dict(os.environ)
    env.setdefault("OPENBLAS_NUM_THREADS", "2")
    env.setdefault("OMP_NUM_THREADS", "2")
    env["MPLBACKEND"] = "Agg"
    env["PYTHONPATH"] = PKG_ROOT + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def body_main(argv=None):
    """one body: fits of all starts (forked children) + SG selection/record in this process."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True)
    ap.add_argument("--body", type=int, required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--starts", default="R12,design,R12_pert1")
    ap.add_argument("--recipe", default="v2")
    ap.add_argument("--extra", default="", help="extra run_start arguments")
    ap.add_argument("--no-fork", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()
    from . import run_start, export
    runs_dir = Path(a.root) / "r15c_runs" / f"{a.series}_b{a.body}"
    runs_dir.mkdir(parents=True, exist_ok=True)
    for f in runs_dir.glob("res_*"):
        f.unlink()
    rs = ["--series", a.series, "--body", str(a.body), "--starts", a.starts, "--root", str(a.root), "--out", str(runs_dir)]
    rs += RECIPES[a.recipe].split() + a.extra.split() + ([] if a.no_fork else ["--fork"])
    rc = run_start.main(rs)
    t1 = time.time()
    if rc:
        print(f"[r15c.run] body {a.body}: a start failed (rc {rc})", flush=True)
    export.main(["--series", a.series, "--body", str(a.body), "--runs", str(runs_dir), "--exp", exp_name(a.exp, a.body), "--root", str(a.root),
                 "--note", f"recipe {a.recipe} {a.extra}".strip()])
    t2 = time.time()
    (runs_dir / "body_timing.json").write_text(json.dumps(dict(fits_s=t1 - t0, export_s=t2 - t1, total_s=t2 - t0, rc=rc)))
    print(f"[r15c.run] body {a.body} fits {t1 - t0:.1f}s export {t2 - t1:.1f}s", flush=True)
    return rc


def run_paths(series, out_root, exp, bodies, env=None):
    """SG's own path step (unchanged path_from_registration.py) per body, in parallel. Returns {body: (rc, wall_s)}."""
    env = dict(env or _env())
    env["SG_SERIES"] = series
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    procs = {}
    t0 = time.time()
    for b in bodies:
        cmd = [PY, "path_from_registration.py", "--exp", exp_name(exp, b), "--paths", str(PATH_OF_BODY[b]), "--src", f"../data/bonding_path/{SRCSET}"]
        lf = open(Path(out_root) / "r15c_runs" / f"paths_{series}_b{b}.log", "w")
        procs[b] = (subprocess.Popen(cmd, cwd=Path(out_root) / "src", env=env, stdout=lf, stderr=subprocess.STDOUT), lf, time.time())
    out = {}
    for b, (p, lf, ts) in procs.items():
        rc = p.wait()
        lf.close()
        out[b] = dict(rc=rc, wall_s=time.time() - ts)
    out["wall_s"] = time.time() - t0
    return out


def run_r15(series, in_root, out_root, bodies=(1, 2, 3), opts=None):
    """Fast R15 for `bodies` of capture `series`; returns a summary dict (per body: best start, timings; paths if requested).
    opts: dict(exp=EXP_DEFAULT, starts='R12,design,R12_pert1', recipe='v2', extra='', paths=False, fork=True)."""
    o = dict(exp=EXP_DEFAULT, starts="R12,design,R12_pert1", recipe="v2", extra="", paths=False, fork=True, serial_bodies=False)
    o.update(opts or {})
    t0 = time.time()
    root = prepare_root(series, in_root, out_root)
    (root / "r15c_runs").mkdir(exist_ok=True)
    env = _env()
    procs = {}
    for b in bodies:
        rcp = o["recipe"].split(":")
        rcp = rcp[min(b - 1, len(rcp) - 1)] if len(rcp) > 1 else rcp[0]
        cmd = [PY, "-m", "sgfast.r15c.run", "body", "--series", series, "--body", str(b), "--root", str(root), "--exp", o["exp"],
               "--starts", o["starts"], "--recipe", rcp, "--extra", o["extra"]] + ([] if o["fork"] else ["--no-fork"])
        lf = open(root / "r15c_runs" / f"body_{series}_b{b}.log", "w")
        procs[b] = (subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=PKG_ROOT), lf, time.time())
        if o["serial_bodies"]:
            procs[b] = (procs[b][0].wait(), lf, procs[b][2], time.time())
    res = dict(series=series, out_root=str(root), opts=o, bodies={})
    for b, pr in procs.items():
        p, lf, ts = pr[:3]
        rc = p if isinstance(p, int) else p.wait()
        lf.close()
        rec = root / "results" / f"experiments_{series}" / exp_name(o["exp"], b) / "record.json"
        r = dict(rc=rc, wall_s=(pr[3] if len(pr) > 3 else time.time()) - ts)
        if rec.exists():
            fit = json.loads(rec.read_text())["fit"]
            r.update(best=fit["best_start"], converged=fit["converged"], n_feasible=fit["n_feasible"],
                     runs={t: dict(trunc_l2=v["trunc_l2"], feasible=v["feasible"], converged=v["converged"], stop=v["stop_reason"],
                                   it_init=v.get("r15c_init_iters"), it_sg=v.get("iterations"), time_s=v.get("time_s"))
                           for t, v in fit["runs"].items()})
        bt = root / "r15c_runs" / f"{series}_b{b}" / "body_timing.json"
        if bt.exists():
            r["timing"] = json.loads(bt.read_text())
        res["bodies"][b] = r
    res["r15_wall_s"] = time.time() - t0
    if o["paths"]:
        res["paths"] = run_paths(series, root, o["exp"], bodies, env)
    res["total_wall_s"] = time.time() - t0
    res["load_end"] = open("/proc/loadavg").read().split()[:3]
    return res


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "body":
        return body_main(argv[1:])
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True)
    ap.add_argument("--in-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--bodies", default="1,2,3")
    ap.add_argument("--starts", default="R12,design,R12_pert1")
    ap.add_argument("--exp", default=EXP_DEFAULT)
    ap.add_argument("--recipe", default="v2", help="one recipe, or per body b1:b2:b3 e.g. sgg:v2g:v2g")
    ap.add_argument("--extra", default="")
    ap.add_argument("--paths", action="store_true")
    ap.add_argument("--no-fork", action="store_true")
    ap.add_argument("--serial-bodies", action="store_true", help="one body at a time (validation under load)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    load0 = open("/proc/loadavg").read().split()[:3]
    res = run_r15(a.series, a.in_root, a.out_root, bodies=tuple(int(b) for b in a.bodies.split(",")),
                  opts=dict(exp=a.exp, starts=a.starts, recipe=a.recipe, extra=a.extra, paths=a.paths, fork=not a.no_fork,
                            serial_bodies=a.serial_bodies))
    res["load_start"] = load0
    js = json.dumps(res, indent=1, default=float)
    if a.json:
        Path(a.json).write_text(js)
    print(js[:3000])
    return 0 if all(r["rc"] == 0 for r in res["bodies"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
