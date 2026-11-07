"""CLI: python -m sgfast.front --pcd P --series S --out ROOT [--init sg|ag] [--jig-icp sg|det|all2] [--r12 sg_par|lite|lite3|none]
       [--jig-warp exact|ne] [--workers N] [--r12-spk] [--plane-from f002_report.json] [--paths 1,4,5 --r15 EXP_b1,EXP_b2,EXP_b3]"""
import argparse
import json
import sys
import time

T_START = time.perf_counter()


def since_exec():
    """Seconds since this process was exec'd (/proc), i.e. including interpreter start and package imports."""
    import os
    with open("/proc/self/stat") as f:
        st = int(f.read().rsplit(")", 1)[1].split()[19])
    with open("/proc/uptime") as f:
        up = float(f.read().split()[0])
    return up - st / os.sysconf("SC_CLK_TCK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcd", required=True)
    ap.add_argument("--series", required=True)
    ap.add_argument("--out", required=True, help="SG root (outputs in <out>/results) or a results dir")
    ap.add_argument("--init", default="sg", choices=["sg", "ag"])
    ap.add_argument("--jig-icp", default="sg", choices=["sg", "det", "all2"])
    ap.add_argument("--r12", default="sg_par", help="sg_par | lite | lite3 | none | screen<F>[x<N>] (e.g. screen8, screen4x3)")
    ap.add_argument("--r12-spk", action="store_true")
    ap.add_argument("--r12-engine", default="embree", choices=["embree", "gpu", "ctie", "gpu_batch"])
    ap.add_argument("--jig-warp", default="exact", choices=["exact", "ne"])
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--heading-threads", type=int, default=4)
    ap.add_argument("--plane-from", default=None, help="f002_report.json whose init.plane_normal/plane_d is injected (A/B)")
    ap.add_argument("--make-root", action="store_true", help="make --out a runnable SG root (src copy, data link, f001_v4)")
    ap.add_argument("--json", default=None, help="write timings + info JSON here")
    ap.add_argument("--repeat", type=int, default=1, help="run N times in this process (warm timing)")
    a = ap.parse_args()
    import numpy as np
    from . import Options, make_sg_root, preload, run_front
    if a.make_root:
        make_sg_root(a.out)
    plane = None
    if a.plane_from:
        r = json.load(open(a.plane_from))["init"]
        plane = (np.array(r["plane_normal"], float), float(r["plane_d"]))
    t_imports = since_exec()
    t0 = time.perf_counter()
    S = preload(workers=a.workers)
    t_pre = time.perf_counter() - t0
    runs = []
    for i in range(a.repeat):
        o = Options(init=a.init, jig_icp=a.jig_icp, r12=a.r12, r12_spk=a.r12_spk, jig_warp=a.jig_warp, r12_engine=a.r12_engine,
                    heading_threads=a.heading_threads, plane=plane)
        res = run_front(a.pcd, a.series, a.out, o, session=S)
        runs.append(dict(timings=res["timings"], flags=res["outputs"]["flags"], files=res["outputs"]["files"],
                         plane=res["outputs"]["plane"], since_exec_s=round(since_exec(), 3)))
        print(f"[sgfast.front] run {i}: wall {res['timings']['wall_s']:.2f} s, cpu {res['timings']['total']['cpu_s']:.1f} s", flush=True)
        for r in res["timings"]["stages"]:
            print(f"   {r['stage']:<26s} wall {r['wall_s']:8.3f}  cpu {r['cpu_s']:8.2f}  load {r['load1']}", flush=True)
    out = dict(imports_since_exec_s=round(t_imports, 3), preload_call_s=round(t_pre, 3), preload=S.preload,
               cold_total_s=runs[0]["since_exec_s"] if runs else None, runs=runs, argv=sys.argv,
               load1_end=round(__import__("os").getloadavg()[0], 2))
    print(f"[sgfast.front] imports {t_imports:.2f} s, preload {t_pre:.2f} s, cold total (exec -> run 0 done) {out['cold_total_s']} s", flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1, default=str)
    S.close()


if __name__ == "__main__":
    main()
