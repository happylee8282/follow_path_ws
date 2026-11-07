"""Item 5: noise floor = SG's own run-to-run spread on one capture, aggregated over N >= 2 SG runs.

python -m sgfast.eval.noise --series S --ref ROOT [--ref-exps E1,E2,E3] --run NAME=ROOT [--run NAME=ROOT ...]
                            [--run-exps NAME=E1,E2,E3] [--run-paths NAME=DIR] [--run-f002 NAME=DIR] --out FILE

Every run is scored exactly as a candidate is scored by sgfast.eval, so the spreads are directly comparable:
  fit       : SG evaluate.metrics of each run on the REFERENCE eval set (--ref, e.g. ref_base) -> per body and metric
              spread = max - min over the runs.
  paths     : every pair of runs, per path and per CSV label: max |dxyz|, max normal angle, p95/mean |dxyz|
              (paths.compare_csv) -> spread = max over pairs.
  lift      : per body (V_deformed - V0)_y min / max of each run -> envelope [min lo, max hi] and range of lo / hi.
  nearpath  : per path, label, split, radius: near-path stats on the fixed reference selection -> max - min.
The reference itself is usually one of the runs (Mac vs Jetson for t191648: spread = |Mac - Jetson|).

load_noise(series, path=None): the file for the series, else (no file) the t191648 file marked transferred_from, with
the series-specific lift envelope dropped (the verdict then bounds the lift by ref +- the transferred lift ranges).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

PHASE2 = Path("/home/jet/aiglass_ws/sg_fast/phase2")
TRANSFER_SOURCE = "t191648"
PATH_KEYS = ("max_dxyz_mm", "max_normal_deg", "p95_dxyz_mm", "mean_dxyz_mm")
NP_KEYS = ("rmse_p2pl", "p95_abs_p2pl", "ratio", "mean_signed_p2pl")


def noise_file(series: str) -> Path:
    return PHASE2 / f"noise_{series}.json"


def load_noise(series: str, path=None):
    """Noise dict (with 'file' and maybe 'transferred_from') or None."""
    if path:
        f = Path(path)
        nz = json.loads(f.read_text())
        nz["file"] = str(f)
        return nz
    f = noise_file(series)
    if f.exists():
        nz = json.loads(f.read_text())
        nz["file"] = str(f)
        return nz
    f = noise_file(TRANSFER_SOURCE)
    if not f.exists():
        return None
    nz = json.loads(f.read_text())
    nz["file"] = str(f)
    nz["transferred_from"] = nz.get("series", TRANSFER_SOURCE)
    nz.setdefault("spread", {}).pop("lift_envelope", None)       # capture-specific; ref +- spread.lift is used instead
    return nz


def _rng(vals):
    v = [x for x in vals if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return float(max(v) - min(v)) if len(v) >= 2 else None


def _kv(s, what):
    if "=" not in s:
        raise SystemExit(f"{what} needs NAME=VALUE: {s!r}")
    k, v = s.split("=", 1)
    return k.strip(), v.strip()


def lift_range(ctx, data) -> dict:
    out = {}
    for b in (1, 2, 3):
        e = data["exps"].get(b)
        if e is None:
            continue
        Vd = e["deformed"].get(b)
        if Vd is None:
            out[f"b{b}"] = [0.0, 0.0]
            continue
        dy = (np.vstack(Vd).astype(np.float64) - ctx.body_V0(b))[:, 1]
        out[f"b{b}"] = [float(dy.min()), float(dy.max())]
    return out


def build(series, ref_root, runs: list, ref_exps=None, with_nearpath=True, with_feas=False) -> dict:
    from . import fit as fitm
    from . import nearpath as npm
    from . import paths as pathm
    from .core import Timer, _json_clean, get_ctx, load_run_data
    from .runs import make_run
    t0 = time.time()
    tm = Timer()
    ref = make_run(ref_root, series, ref_exps, label="ref")
    with tm("setup"):
        ctx = get_ctx(series)
        ref_data = load_run_data(ctx, ref)
        datas = [load_run_data(ctx, r) for r in runs]
    sets, sha = ref_data["sets"], ref_data["sets_sha"]
    per_run = {}
    with tm("fit"):
        for r, d in zip(runs, datas):
            f = fitm.evaluate_fit(ctx, dict(exps=d["exps"]), sets, sha, per_exp=False)
            per_run[r["label"]] = dict(fit={f"b{b}": v["crit"] for b, v in f["per_body"].items() if int(b) in (1, 2, 3)},
                                       lift=lift_range(ctx, d), exps=r["exps"], root=r["root"], paths=r["paths"], f002=r.get("f002"),
                                       eval_sets_sha256=d["sets_sha"])
    if with_feas:
        from . import feas as feasm
        with tm("feas"):
            for r, d in zip(runs, datas):
                per_run[r["label"]]["feas"] = feasm.run_feas(ctx, d, ref_data, which=("own_jig",))
    if with_nearpath:
        with tm("nearpath"):
            geom = pathm.PathGeom(ctx)
            nominal = {n: pathm.nominal_csv_for(n, None, ref["paths"].get(n)) for n in (1, 4, 5)}
            sel = npm.selection(ctx, geom, nominal, ref_data, sets)
            for r, d in zip(runs, datas):
                per_run[r["label"]]["nearpath"] = npm.run_values(ctx, geom, nominal, sel, d, sets, own=False)
    pairs = {}
    with tm("paths"):
        for ra, rb in itertools.combinations(runs, 2):
            pairs[f"{ra['label']}|{rb['label']}"] = pair_paths(ra["paths"], rb["paths"])
    names = [r["label"] for r in runs]
    sp = spread(per_run, pairs, names, with_nearpath)
    out = dict(kind="sgfast.eval noise floor", series=series, created=time.strftime("%Y-%m-%d %H:%M:%S"), n_runs=len(runs), runs=names,
               reference=dict(root=ref["root"], exps=ref["exps"], f002=ref.get("f002"), eval_sets_sha256=sha),
               method=METHOD, spread=sp, per_run=per_run, pairs=pairs, timing_s=dict(tm.t, total=round(time.time() - t0, 2)))
    return _json_clean(out)


METHOD = ("fit: SG evaluate.metrics of each run on the reference eval set, spread = max-min over runs; paths: max over run "
          "pairs of the per-path / per-label deviation (paths.compare_csv); lift: (V_def - V0)_y envelope and range of the "
          "extremes; nearpath: max-min of the near-path stats on the fixed reference selection.")


def pair_paths(pa, pb):
    """per path n: deviation of run b's CSV from run a's (paths.compare_csv), all rows + per label."""
    from . import paths as pathm
    P = {}
    for n in (1, 4, 5):
        a, b = pa.get(n) or pa.get(str(n)), pb.get(n) or pb.get(str(n))
        if not (a and b):
            continue
        c = pathm.compare_csv(a, b)
        if "per_label" not in c:
            P[str(n)] = dict(error=c.get("why") or "not comparable")
            continue
        P[str(n)] = dict(all={k: c["all_rows"].get(k) for k in PATH_KEYS},
                         labels={str(L): {k: v["rows"].get(k) for k in PATH_KEYS} for L, v in c["per_label"].items()},
                         structure_identical=c.get("structure", {}).get("identical"))
    return P


def spread(per_run, pairs, names, with_nearpath=True):
    sp = dict(fit={}, paths={}, lift={}, lift_envelope={}, nearpath={})
    for b in (1, 2, 3):
        mets = [per_run[nm]["fit"].get(f"b{b}") for nm in names]
        mets = [m for m in mets if m]
        if len(mets) >= 2:
            sp["fit"][f"b{b}"] = {k: _rng([m.get(k) for m in mets]) for k in mets[0]}
        lifts = [per_run[nm]["lift"].get(f"b{b}") for nm in names]
        lifts = [x for x in lifts if x]
        if lifts:
            sp["lift_envelope"][f"b{b}"] = [min(x[0] for x in lifts), max(x[1] for x in lifts)]
            sp["lift"][f"b{b}"] = dict(lo=_rng([x[0] for x in lifts]), hi=_rng([x[1] for x in lifts]))
    for P in pairs.values():
        for n, d in P.items():
            if "all" not in d:
                continue
            S = sp["paths"].setdefault(n, dict(all={}, labels={}))
            for k in PATH_KEYS:
                if d["all"].get(k) is not None:
                    S["all"][k] = max(S["all"].get(k, 0.0), d["all"][k])
            for L, v in d["labels"].items():
                SL = S["labels"].setdefault(L, {})
                for k in PATH_KEYS:
                    if v.get(k) is not None:
                        SL[k] = max(SL.get(k, 0.0), v[k])
    if with_nearpath:
        for n in ("1", "4", "5"):
            vals = [per_run[nm]["nearpath"].get(n) for nm in names]
            vals = [v for v in vals if v]
            if len(vals) < 2:
                continue
            for L in vals[0]["labels"]:
                for split in ("val", "dev"):
                    for rad in ("r1.0", "r2.0"):
                        st = [(v["labels"].get(L) or {}).get(split, {}).get(rad) for v in vals]
                        if any(s is None for s in st):
                            continue
                        sp["nearpath"].setdefault(n, {}).setdefault(L, {})[f"{split}_{rad}"] = {k: _rng([s.get(k) for s in st])
                                                                                             for k in NP_KEYS}
    return sp


def extend(base, series, ref_root, new_runs, ref_exps=None, with_nearpath=True):
    """add new SG runs to an existing noise dict (whose runs' binaries may be gone): per-run values of the new runs are computed
    exactly as in build(); path pairs new x old use the old runs' recorded CSV paths; the spread is recomputed over all runs.
    Old runs without nearpath values are skipped in the nearpath spread (as in build)."""
    from .core import _json_clean
    t0 = time.time()
    new = build(series, ref_root, new_runs, ref_exps, with_nearpath=with_nearpath)    # per-run values (+ pairs among the new runs)
    if new["reference"]["eval_sets_sha256"] != base["reference"]["eval_sets_sha256"]:
        raise SystemExit("reference eval set differs from the base noise file")
    per_run = dict(base["per_run"])
    pairs = dict(base["pairs"])
    for nm, v in new["per_run"].items():
        if nm in per_run:
            raise SystemExit(f"run name {nm} already in the base file")
        per_run[nm] = v
    pairs.update(new["pairs"])
    for r in new_runs:
        for old in base["runs"]:
            pairs[f"{old}|{r['label']}"] = pair_paths(per_run[old]["paths"], r["paths"])
    names = list(base["runs"]) + [r["label"] for r in new_runs]
    sp = spread(per_run, pairs, names, with_nearpath)
    out = dict(base, created=time.strftime("%Y-%m-%d %H:%M:%S"), n_runs=len(names), runs=names, spread=sp, per_run=per_run, pairs=pairs,
               extended_from=dict(runs=base["runs"], created=base.get("created")),
               timing_s=dict(base.get("timing_s", {}), extend_total=round(time.time() - t0, 2)))
    return _json_clean(out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m sgfast.eval.noise", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--series", required=True)
    ap.add_argument("--ref", required=True, help="reference root: its eval set scores every run (e.g. /home/jet/aiglass_ws/sg_fast/ref_base/results)")
    ap.add_argument("--ref-exps")
    ap.add_argument("--run", action="append", required=True, help="NAME=ROOT (repeat; >= 2 runs)")
    ap.add_argument("--run-exps", action="append", default=[], help="NAME=E1,E2,E3")
    ap.add_argument("--run-paths", action="append", default=[], help="NAME=DIR")
    ap.add_argument("--run-f002", action="append", default=[], help="NAME=DIR")
    ap.add_argument("--no-nearpath", action="store_true")
    ap.add_argument("--feas", action="store_true", help="also SG feasibility per run (info)")
    ap.add_argument("--extend", help="existing noise JSON: add the --run runs to it (pairs vs its runs' recorded CSVs)")
    ap.add_argument("--out", help="default /home/jet/aiglass_ws/sg_fast/phase2/noise_<series>.json")
    a = ap.parse_args(argv)
    from .runs import make_run
    ex = dict(_kv(s, "--run-exps") for s in a.run_exps)
    pa = dict(_kv(s, "--run-paths") for s in a.run_paths)
    fd = dict(_kv(s, "--run-f002") for s in a.run_f002)
    runs = []
    for s in a.run:
        nm, root = _kv(s, "--run")
        runs.append(make_run(root, a.series, ex.get(nm), pa.get(nm), label=nm, f002=fd.get(nm)))
    if a.extend:
        out = extend(json.loads(Path(a.extend).read_text()), a.series, a.ref, runs, a.ref_exps, with_nearpath=not a.no_nearpath)
    else:
        if len(runs) < 2:
            raise SystemExit("need >= 2 runs")
        out = build(a.series, a.ref, runs, a.ref_exps, with_nearpath=not a.no_nearpath, with_feas=a.feas)
    f = Path(a.out) if a.out else noise_file(a.series)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    sp = out["spread"]
    print(f"[sgfast.eval.noise] {a.series}: {out['n_runs']} runs -> {f}  ({out['timing_s']['total']} s)")
    for b, d in sp["fit"].items():
        print("  fit", b, {k: round(v, 5) for k, v in d.items() if v is not None})
    for n, d in sp["paths"].items():
        print("  path", n, "all", {k: round(v, 4) for k, v in d["all"].items()})
    print("  lift_envelope", sp["lift_envelope"], "lift ranges", sp["lift"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
