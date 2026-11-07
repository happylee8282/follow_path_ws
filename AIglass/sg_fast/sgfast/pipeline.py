"""sgfast.pipeline -- the whole SG chain for one capture, composed from the sgfast stage options (one 'combo').

    from sgfast.pipeline import run, COMBOS
    summary = run(pcd, series, "C3", out_root)
CLI: python -m sgfast.run --pcd P --series S --combo C --out ROOT [--warm] [--front-from ROOT] [--r15-recipe R] [--json F]

Stages (each in its own child process, so every stage starts from a clean interpreter exactly as in production):
  front : python -m sgfast.front  (segment + jig ICP + labeling + magnets, jig_warp, R12)  -> ROOT/results/f002_<S>, experiments_<S>/R12...
  r15   : 'exact' = python -m sgfast.r15a.fast  (SG's R15 SQP, r15a CPU flags qpcg,lpcg = exact-in-theory LP/QP; GPU flags optional)
          'fast'  = python -m sgfast.r15c.run   (r15c init + SG polish, recipe RECIPE; rigid pose anchored per start)
          -> ROOT/results/experiments_<S>/<EXP>[_b2|_b3] (SG layout: record.json, transforms.npz, deformed_vertices.npz, lift coef)
  paths : python -m sgfast.front.paths (in-process core of SG's path_from_registration.py, identical CSVs)
          -> ROOT/results/path_from_reg/<S>_<EXP...>/aiglass_ws_bonding_path1030/path{1,4,5}.csv
ROOT is a runnable SG root (src copy incl. the r15a extras, data link, results/f001_v4), so SG's own scripts can re-run any stage.
No per-capture caching: every stage recomputes from the PCD (CAD-only caches are allowed, as in SG).
Per-stage wall and CPU seconds (children rusage) go to ROOT/pipeline_<S>_<combo>.json.

--front-from ROOT0: skip the front and link f002 + R12 of an existing SG root (to isolate the R15 option on a fixed front).
GPU hooks are opt-in (r15 flags gjig / gdata via --r15-flags); the cloud has no GPU, so the defaults are CPU-only.
"""
from __future__ import annotations

import json
import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]                  # .../sg_fast
PY = sys.executable
SG_SSD = Path("/home/jet/aiglass_ws/smartglass")
R15A_EXTRAS = ("nnls_lh.py", "nnls_lh_par.py", "r15_instr.py", "r15drv.py", "r15fast.py")
R15A_EXTRAS_DIR = PKG_ROOT / "work_r15a" / "root" / "src"
R12_EXP = "R12_piecewise_tukey_multistart"
BODY_PATH = {1: 1, 2: 4, 3: 5}

# R15 'fast' recipe used by C3 / C6 (r15c.run RECIPES key); see phase2/cloud.progress.md for the choice.
FAST_RECIPE = "anc"

COMBOS = {
    # C1 SG exact-fast: SG front (bit-identical to SG given the same RANSAC plane), R12 sg_par (= SG), R15 = SG's SQP (exact flags)
    "C1": dict(front=dict(init="sg", jig_icp="sg", r12="sg_par", jig_warp="exact"), r15="exact"),
    # C2 AG init + exact rest: AG heading/plane init + deterministic jig ICP, then SG R12 / R15
    "C2": dict(front=dict(init="ag", jig_icp="det", r12="sg_par", jig_warp="exact"), r15="exact"),
    # C3 AG init + R12 lite3 + fast R15: the fast candidate
    "C3": dict(front=dict(init="ag", jig_icp="det", r12="lite3", jig_warp="exact"), r15="fast"),
    # C6 SG exact front + fast R15: isolates the R15 change
    "C6": dict(front=dict(init="sg", jig_icp="sg", r12="sg_par", jig_warp="exact"), r15="fast"),
    # C3n: C3 with the normal-equation jig warp (2.2 s instead of 8.4 s on the Jetson; coef equal to 1e-14)
    "C3n": dict(front=dict(init="ag", jig_icp="det", r12="lite3", jig_warp="ne"), r15="fast"),
    # C1t: C1 with canonical tie-breaking in the R15 data term (engine-independent: same result with Embree, crop or GPU)
    "C1t": dict(front=dict(init="sg", jig_icp="sg", r12="sg_par", jig_warp="exact"), r15="exact", r15_flags="qpcg,lpcg,ctie"),
    # C8: fast front (AG init + det jig ICP + R12 lite3) + SG's R15 dynamics with ctie (the accuracy-preserving fast candidate;
    #     on the Jetson add GPU flags: --r15-flags gjig,gdata,qpcg,lpcg,ctie)
    "C8": dict(front=dict(init="ag", jig_icp="det", r12="lite3", jig_warp="exact"), r15="exact", r15_flags="qpcg,lpcg,ctie"),
    # C9: C8 with the R12 'screen then refine' front (all 19 SG starts screened on every 8th dev point, SG's exact R12 for the top 2)
    "C9": dict(front=dict(init="ag", jig_icp="det", r12="screen8", jig_warp="exact"), r15="exact", r15_flags="qpcg,lpcg,ctie"),
    # C10: C8's front with SG's full R12 multistart (all 19 starts, every dev point) on the GPU with canonical ties
    "C10": dict(front=dict(init="ag", jig_icp="det", r12="sg_par", jig_warp="exact", r12_engine="gpu"), r15="exact",
                r15_flags="qpcg,lpcg,ctie"),
    # C11: C10 with the batched lockstep GPU R12 (all starts of a body per launch, GPU canonical ties; cloud.progress.md section 26)
    # (csph, nnb, mslast: exact R15 speedups, bit-identical per start on the Jetson CUDA server, Jetson J-9)
    "C11": dict(front=dict(init="ag", jig_icp="det", r12="sg_par", jig_warp="exact", r12_engine="gpu_batch"), r15="exact",
                r15_flags="qpcg,lpcg,ctie,csph,nnb,mslast"),
    # C4 / C7 need AG body poses (AG CAD PCD, Jetson only); C5 is AG production (Jetson only)
}


def default_pcd(series):
    """data/PCD/zivid_<date>_<time>.pcd of an SG series (t191648 -> 20261030_191648, s1101_170235 -> 20261101_170235)."""
    hits = sorted((SG_SSD / "data" / "PCD").glob(f"zivid_*_{series.split('_')[-1].lstrip('t')}.pcd"))
    if len(hits) != 1:
        raise FileNotFoundError(f"no unique PCD for series {series}: {hits}")
    return hits[0]


def _cpu_children():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def _env():
    env = dict(os.environ)
    env.setdefault("OPENBLAS_NUM_THREADS", "2")
    env.setdefault("OMP_NUM_THREADS", "2")
    env["MPLBACKEND"] = "Agg"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(PKG_ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


class Stages:
    def __init__(self, logdir):
        self.rows = []
        self.logdir = Path(logdir)
        self.logdir.mkdir(parents=True, exist_ok=True)

    def run(self, name, cmd, cwd=None, env=None):
        t0, c0 = time.time(), _cpu_children()
        with open(self.logdir / f"{name}.log", "w") as lf:
            rc = subprocess.run([str(x) for x in cmd], cwd=cwd or PKG_ROOT, env=env or _env(), stdout=lf, stderr=subprocess.STDOUT).returncode
        row = dict(stage=name, wall_s=round(time.time() - t0, 3), cpu_s=round(_cpu_children() - c0, 2), rc=rc,
                   load1=round(os.getloadavg()[0], 2), log=str(self.logdir / f"{name}.log"))
        self.rows.append(row)
        print(f"[sgfast.run] {name:<8s} wall {row['wall_s']:8.2f} s  cpu {row['cpu_s']:8.1f} s  rc {rc}  load {row['load1']}", flush=True)
        if rc:
            raise RuntimeError(f"stage {name} failed (rc {rc}), log {row['log']}")
        return row


def make_root(out_root):
    """runnable SG root: src (SG src + r15a extras), data link, results/f001_v4 (CAD-only cache)."""
    from sgfast.front import sgenv as fs                         # noqa: F401  (light: no SG import at module level? see below)
    out_root = Path(out_root)
    fs.make_sg_root(out_root)
    for f in R15A_EXTRAS:
        if not (out_root / "src" / f).exists():
            shutil.copy2(R15A_EXTRAS_DIR / f, out_root / "src" / f)
    return out_root


def link_front(src_root, out_root, series):
    """--front-from: link f002_<series> and R12 of an existing SG root into out_root/results."""
    rin = Path(src_root)
    rin = rin if rin.name == "results" else rin / "results"
    rout = Path(out_root) / "results"
    for d in (f"f002_{series}", f"experiments_{series}/{R12_EXP}"):
        dst = rout / d
        if dst.exists():
            continue
        dst.mkdir(parents=True)
        for f in (rin / d).iterdir():
            if f.is_file():
                os.symlink(f.resolve(), dst / f.name)


def run(pcd, series, combo, out_root, warm=False, front_from=None, r15_recipe=None, r15_flags=None, exp=None,
        workers=None, json_out=None, abandon=False):
    c = COMBOS[combo]
    r15_flags = r15_flags or c.get("r15_flags", "qpcg,lpcg")
    out_root = Path(out_root)
    exp = exp or f"R15{combo}"
    t0, c0 = time.time(), _cpu_children()
    st = Stages(out_root / "pipeline_logs" / f"{series}_{combo}")
    # SG root (src copy + f001_v4) -- a fixed per-machine set-up, not part of the per-capture time
    tr = time.time()
    subprocess.run([PY, "-c", f"import sys; sys.path.insert(0, {str(PKG_ROOT)!r}); from sgfast.pipeline import make_root; "
                    f"make_root({str(out_root)!r})"], check=True, env=_env(), cwd=PKG_ROOT,
                   stdout=subprocess.DEVNULL)
    t_root = time.time() - tr
    t_run0, c_run0 = time.time(), _cpu_children()
    if front_from:
        link_front(front_from, out_root, series)
    else:
        f = c["front"]
        cmd = [PY, "-m", "sgfast.front", "--pcd", pcd, "--series", series, "--out", out_root, "--init", f["init"],
               "--jig-icp", f["jig_icp"], "--r12", f["r12"], "--jig-warp", f["jig_warp"], "--r12-engine", f.get("r12_engine", "embree"),
               "--json", st.logdir / "front.json"]
        if workers:
            cmd += ["--workers", str(workers)]
        if warm:
            cmd += ["--repeat", "2"]
        st.run("front", cmd)
    if c["r15"] == "exact":
        st.run("r15", [PY, "-m", "sgfast.r15a.fast", "--series", series, "--in-root", out_root, "--out-root", out_root,
                       "--flags", r15_flags, "--exp-prefix", exp, "--json", st.logdir / "r15.json"] + (["--abandon"] if abandon else []))
        exps = [f"{exp}_lift_CR_h15_lb1" + ("" if b == 1 else f"_b{b}") for b in (1, 2, 3)]
    else:
        e1 = f"{exp}_lift_CR_h15_lb1"
        st.run("r15", [PY, "-m", "sgfast.r15c.run", "--series", series, "--in-root", out_root, "--out-root", out_root,
                       "--recipe", r15_recipe or FAST_RECIPE, "--exp", e1, "--json", st.logdir / "r15.json"])
        exps = [e1 if b == 1 else f"{e1}_b{b}" for b in (1, 2, 3)]
    st.run("paths", [PY, "-m", "sgfast.front.paths", "--results", out_root, "--series", series, "--exps", ",".join(exps),
                     "--json", st.logdir / "paths.json"])
    summ = dict(series=series, combo=combo, combo_def=c, pcd=str(pcd), out_root=str(out_root), exps=exps, front_from=front_from,
                r15_recipe=(r15_recipe or FAST_RECIPE) if c["r15"] == "fast" else None, r15_flags=r15_flags if c["r15"] == "exact" else None,
                warm=warm, stages=st.rows, root_setup_s=round(t_root, 2),
                total_wall_s=round(time.time() - t_run0, 2), total_cpu_s=round(_cpu_children() - c_run0, 1),
                wall_incl_setup_s=round(time.time() - t0, 2), machine=dict(cpus=os.cpu_count(), node=os.uname().nodename,
                                                                       arch=os.uname().machine),
                created=time.strftime("%Y-%m-%d %H:%M:%S"),
                paths_dir=str(out_root / "results" / "path_from_reg"))
    fr = st.logdir / "front.json"
    if fr.exists():
        fj = json.loads(fr.read_text())
        summ["front_detail"] = dict(imports_since_exec_s=fj.get("imports_since_exec_s"), preload_call_s=fj.get("preload_call_s"),
                                    runs=[dict(wall_s=r["timings"]["wall_s"],
                                               stages={s["stage"]: s["wall_s"] for s in r["timings"]["stages"]}) for r in fj["runs"]])
    rj = st.logdir / "r15.json"
    if rj.exists():
        summ["r15_detail"] = json.loads(rj.read_text())
    js = json.dumps(summ, indent=1, default=str, ensure_ascii=False)
    (out_root / f"pipeline_{series}_{combo}.json").write_text(js)
    if json_out:
        Path(json_out).write_text(js)
    parts = ", ".join("%s %s" % (r["stage"], r["wall_s"]) for r in st.rows)
    print(f"[sgfast.run] {series} {combo}: total wall {summ['total_wall_s']} s, cpu {summ['total_cpu_s']} s ({parts})", flush=True)
    return summ
