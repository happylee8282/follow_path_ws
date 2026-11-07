"""python -m sgfast.eval --series S --ref ROOT --cand ROOT [--exps E1,E2,E3] [--ref-exps ...] [--paths-ref DIR] [--paths-cand DIR]
                        [--noise FILE] --json OUT [--md OUT]
Exit code: 0 PASS / PASS*, 1 FAIL, 3 INCOMPLETE (an item could not be judged), 2 usage/error."""
import argparse
import json
import sys
import time
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m sgfast.eval", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--series", required=True, help="SG series, e.g. t191648, s1101_170235, s1101_154957")
    ap.add_argument("--ref", required=True, help="reference SG root or results dir (e.g. /home/jet/aiglass_ws/sg_fast/ref_base/results)")
    ap.add_argument("--cand", required=True, help="candidate SG root or results dir")
    ap.add_argument("--exps", help="candidate EXP ids for bodies 1,2,3 (comma list; '-' = not provided). Default R15opt_lift_CR_h15_lb1[,_b2,_b3]")
    ap.add_argument("--ref-exps", help="reference EXP ids (default R15opt_*, else R15_*)")
    ap.add_argument("--paths-ref", help="dir (searched recursively) or file holding the reference path{1,4,5}.csv")
    ap.add_argument("--paths-cand", help="dir (searched recursively) holding the candidate path{1,4,5}.csv")
    ap.add_argument("--ref-f002", help="reference f002 dir (default <ref>/f002_<series>)")
    ap.add_argument("--cand-f002", help="candidate's own f002 dir (default <cand>/f002_<series> if present)")
    ap.add_argument("--src", help="nominal path set under SG data/bonding_path (default from the CSV folder name, else aiglass_ws_bonding_path1030)")
    ap.add_argument("--noise", help="noise-floor JSON (default /home/jet/aiglass_ws/sg_fast/phase2/noise_<series>.json, else noise_t191648.json "
                    "marked 'transferred')")
    ap.add_argument("--no-noise", action="store_true", help="judge with the floors only (no SG spread)")
    ap.add_argument("--repeat", help="second candidate run of the same PCD (root) for the determinism check")
    ap.add_argument("--repeat-exps")
    ap.add_argument("--repeat-paths")
    ap.add_argument("--path-floor-mm", type=float, default=0.0)
    ap.add_argument("--path-floor-deg", type=float, default=0.0)
    ap.add_argument("--no-per-exp", action="store_true", help="skip per-EXP SG metrics (record reproduction); faster")
    ap.add_argument("--no-own-set", action="store_true", help="skip the candidate's metrics on its own eval set")
    ap.add_argument("--no-gates", action="store_true")
    ap.add_argument("--no-nearpath", action="store_true")
    ap.add_argument("--no-feas", action="store_true")
    ap.add_argument("--feas-engine", default="auto", choices=("auto", "cpu", "gpu"),
                    help="ray engine of SG's feasibility check for the candidate (auto = gpu if warp importable; the reference "
                         "side is always cpu = exact SG, cached)")
    ap.add_argument("--no-ref-jig-faces", action="store_true", help="vertex-only check against the reference jig (faster)")
    ap.add_argument("--no-cache", action="store_true", help="recompute the reference side")
    ap.add_argument("--json", required=True)
    ap.add_argument("--md")
    a = ap.parse_args(argv)
    t0 = time.time()
    from .core import evaluate
    from .runs import make_run
    from .verdict import markdown, verdict
    ref = make_run(a.ref, a.series, a.ref_exps, a.paths_ref, label="ref", f002=a.ref_f002)
    cand = make_run(a.cand, a.series, a.exps, a.paths_cand, label="cand", f002=a.cand_f002)
    opts = dict(per_exp=not a.no_per_exp, own_set=not a.no_own_set, gates=not a.no_gates, nearpath=not a.no_nearpath, feas=not a.no_feas,
                cache=not a.no_cache, src_set=a.src, feas_engine=a.feas_engine, feas_ref_jig_faces=not a.no_ref_jig_faces)
    if a.repeat:
        opts["repeat_run"] = make_run(a.repeat, a.series, a.repeat_exps or a.exps, a.repeat_paths, label="repeat")
    res = evaluate(ref, cand, opts)
    from .noise import load_noise
    noise = None if a.no_noise else load_noise(a.series, a.noise)
    v = verdict(res, noise, a.path_floor_mm, a.path_floor_deg)
    res["verdict"] = v
    res["timing_s"]["cli_total"] = round(time.time() - t0, 2)
    Path(a.json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
    md = markdown(res, v)
    if a.md:
        Path(a.md).write_text(md)
    print(f"[sgfast.eval] {a.series}: {v['overall']}  sections {v['sections']}  ({res['timing_s']['cli_total']} s) -> {a.json}")
    return {"PASS": 0, "PASS*": 0, "FAIL": 1, "INCOMPLETE": 3}.get(v["overall"], 2)


if __name__ == "__main__":
    sys.exit(main())
