"""CLI: one body, one or more starts, one mode -> per-start result files (T, c, ev) in --out.

  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python -m sgfast.r15c.run_start --series t191648 --body 2 --starts R12 \
      --mode init+polish --n-polish 80 --out /home/jet/aiglass_ws/sg_fast/work_r15c/runs/<name> [--qpcg] [--flags exact|none|<list>]
Starts run sequentially in this process unless --fork (one forked child per start, after the shared setup).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

T_PROC0 = time.time()


def _jsonable(o):
    import numpy as np
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True)
    ap.add_argument("--body", type=int, required=True)
    ap.add_argument("--starts", default="R12,design,R12_pert1")
    ap.add_argument("--mode", default="init+polish", choices=("sg", "init", "init+polish"))
    ap.add_argument("--n-polish", type=int, default=80)
    ap.add_argument("--flags", default="exact")
    ap.add_argument("--qpcg", action="store_true", help="constraint-generation QP/LP (exact in theory)")
    ap.add_argument("--irls", type=int, default=3)
    ap.add_argument("--box", default="0.5,0.5,1.0")
    ap.add_argument("--stages-near", default=None, help="e.g. 0.75:2,0.5:4")
    ap.add_argument("--stages-far", default=None, help="e.g. 1.5:2,0.75:2,0.5:4")
    ap.add_argument("--band", type=float, default=None, help="init: linearised jig rows with s + a < band (SG NEAR_LIN 0.6)")
    ap.add_argument("--theta", type=float, default=None, help="init: composite-step fraction (None = SG's tau-forced rows)")
    ap.add_argument("--margin", type=float, default=0.0, help="init: mm margin on linearised rows (composite step only)")
    ap.add_argument("--vfree", type=float, default=0.0, help="init: merit ignores violations below this (mm)")
    ap.add_argument("--alphas", default="1,0.5,0.25")
    ap.add_argument("--band-feas", type=float, default=None, help="init: band once feasible (e.g. 0.6 = SG NEAR_LIN)")
    ap.add_argument("--irls-feas", type=int, default=None)
    ap.add_argument("--conv-pred", type=float, default=1e-4)
    ap.add_argument("--conv", type=float, default=2e-3)
    ap.add_argument("--aa", type=int, default=0, help="init: Anderson acceleration depth in the feasible valley (0 = off)")
    ap.add_argument("--aa-cap", type=float, default=4.0)
    ap.add_argument("--stop-rel", type=float, default=0.0, help="init: stop the last stage when the accepted F decrease < stop_rel*F")
    ap.add_argument("--fail-pred", type=float, default=0.0, help="init: on a failed full step stop when -pred < fail_pred*F")
    ap.add_argument("--anchor", type=float, default=0.0, help="init: rigid twist penalty per data point (1/mm^2) relative to the start pose")
    ap.add_argument("--anchor-lever", type=float, default=50.0, help="init: lever arm (mm) pricing rotations in the anchor penalty")
    ap.add_argument("--rigid-cap", default=None, help="init: cumulative rigid box 'deg,mm' relative to the start pose (0,0 = lift-only init)")
    ap.add_argument("--shrink", type=int, default=0, help="init: box shrinks (x0.3, QP re-solve only) after all alphas fail")
    ap.add_argument("--root", default="/home/jet/aiglass_ws/sg_fast/work_r15c/root")
    ap.add_argument("--fork", action="store_true")
    ap.add_argument("--lazy-fc", action="store_true", help="children skip the face scan; the parent face-checks the leading starts")
    ap.add_argument("--gpu", default="", help="r15a GPU flags installed in each start process, e.g. gjig,gdata (Warp; after fork)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from . import sgenv
    flags = sgenv.EXACT_FLAGS if a.flags == "exact" else (() if a.flags == "none" else tuple(x for x in a.flags.split(",") if x))
    t0 = time.time()
    st = sgenv.setup(a.series, a.body, root=a.root, flags=flags)
    if a.qpcg:
        from . import qpcg
        qpcg.install()
    from . import fit
    import numpy as np
    t1 = time.time()

    def stg(s):
        return None if not s else tuple((float(p.split(":")[0]), int(p.split(":")[1])) for p in s.split(","))
    box = tuple(float(v) for v in a.box.split(","))
    meta = dict(series=a.series, body=a.body, mode=a.mode, n_polish=a.n_polish, flags=list(flags), qpcg=a.qpcg, irls=a.irls,
                box=box, stages_near=a.stages_near, stages_far=a.stages_far, root=a.root, pid=os.getpid(),
                t_proc_start_to_setup=t0 - T_PROC0, t_setup_import=st["t_import"], t_setup_world=st["t_init"],
                load_start=open("/proc/loadavg").read().split()[:3], vendor_sha1=st["vendor_sha1"],
                env={k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")})

    def gpu_install():
        if not a.gpu:
            return None
        tg = time.time()
        sys.path.append("/home/jet/aiglass_ws/sg_fast/work_r15a/pylib")
        from sgfast.r15a import core as rc
        rc.configure(a.gpu)
        if rc.F_GJIG:
            rc.install_gpu_jig()
        if rc.F_GDATA:
            rc.install_gpu_data()
        return time.time() - tg

    def one(tag):
        def log(s):
            print(f"[{tag}] {s}", flush=True)
        t_gpu = gpu_install()
        stages = None
        if tag == "design" and a.stages_far:
            stages = stg(a.stages_far)
        elif tag != "design" and a.stages_near:
            stages = stg(a.stages_near)
        init_opts = dict(band=a.band, theta=a.theta, margin=a.margin, vfree=a.vfree,
                         alphas=tuple(float(v) for v in a.alphas.split(",")), shrink=a.shrink, stop_rel=a.stop_rel,
                         fail_pred=a.fail_pred, band_feas=a.band_feas, irls_feas=a.irls_feas, conv_pred=a.conv_pred, conv=a.conv,
                         aa=a.aa, aa_cap=a.aa_cap, anchor=a.anchor, anchor_lever=a.anchor_lever,
                         rigid_cap=None if a.rigid_cap is None else tuple(float(v) for v in a.rigid_cap.split(",")))
        tag, T, c, ev = fit.fit_from(tag, mode=a.mode, n_polish=a.n_polish, stages=stages, box=box, irls=a.irls, log=log,
                                     init_opts=init_opts, cut=not a.lazy_fc)
        ev["load_end"] = open("/proc/loadavg").read().split()[:3]
        if a.qpcg:
            from . import qpcg
            ev["qpcg_stats"] = dict(qpcg.STATS)
        ev["r15fast_stats"] = dict(st["r15fast"].STATS)
        if a.gpu:
            from sgfast.r15a import core as rc
            ev["gpu"] = dict(flags=a.gpu, t_install=t_gpu, tim={k: round(v, 3) for k, v in rc.TIM.items()}, cnt=dict(rc.CNT))
        np.savez(out / f"res_{tag}.npz", T=T, c=c)
        (out / f"res_{tag}.json").write_text(json.dumps(_jsonable(dict(meta=meta, ev=ev)), indent=1, default=float))
        return ev

    tags = [t for t in a.starts.split(",") if t]
    if a.fork and len(tags) > 1:
        pids = {}
        for tag in tags:
            pid = os.fork()
            if pid == 0:
                try:
                    one(tag)
                    os._exit(0)
                except BaseException as e:  # noqa: BLE001
                    import traceback
                    traceback.print_exc()
                    os._exit(1)
            pids[pid] = tag
        rc = 0
        for pid, tag in pids.items():
            _, s = os.waitpid(pid, 0)
            rc |= (s != 0)
        t2 = time.time()
        print(f"[run_start] forked {len(tags)} starts: setup {t1 - t0:.1f}s, fits {t2 - t1:.1f}s", flush=True)
        if a.lazy_fc:
            from . import lazy
            gpu_install()                                   # parent: own CUDA context only after all forks
            info = lazy.lazy_select(out, n_polish=a.n_polish)
            print(f"[run_start] lazy face check: {info['checked']} {info['face_s']:.1f}s cpu {info['cpu_s']:.1f}s", flush=True)
        return rc
    for tag in tags:
        one(tag)
    if a.lazy_fc:
        from . import lazy
        info = lazy.lazy_select(out, n_polish=a.n_polish)
        print(f"[run_start] lazy face check: {info['checked']} {info['face_s']:.1f}s cpu {info['cpu_s']:.1f}s", flush=True)
    print(f"[run_start] setup {t1 - t0:.1f}s, total {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
