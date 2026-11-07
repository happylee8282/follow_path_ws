"""Orchestration: evaluate a candidate run against a reference run (same series / same PCD)."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from . import fit as fitm
from . import paths as pathm
from .runs import eval_sets_sha, run_fingerprint
from .sg import BODY_OF_PATH, PATH_OF_BODY, Ctx, load_exp, load_jig_warp, load_sets

VERSION = "eval-v2.1"
CACHE_DIR = Path("/home/jet/aiglass_ws/sg_fast/work_eval/cache")
_CTX = {}


def get_ctx(series: str) -> Ctx:
    if series not in _CTX:
        _CTX[series] = Ctx(series)
    return _CTX[series]


class Timer:
    def __init__(self):
        self.t = {}

    def __call__(self, name):
        tm = self

        class _T:
            def __enter__(self):
                self.t0 = time.time()

            def __exit__(self, *a):
                tm.t[name] = round(tm.t.get(name, 0.0) + time.time() - self.t0, 2)
        return _T()


def load_run_data(ctx: Ctx, run: dict) -> dict:
    nparts = {b: len(ctx.body_parts(b)) for b in ctx.m.BODIES}
    exps = {b: (load_exp(Path(run["root"]), run["series"], e, nparts) if e else None) for b, e in run["exps"].items()}
    f002 = Path(run["f002"]) if run.get("f002") else None
    sets = load_sets(f002) if f002 else None
    return dict(exps=exps, sets=sets, sets_sha=eval_sets_sha(f002) if f002 else None,
                jig=load_jig_warp(f002) if f002 else None, T_jig=np.asarray(sets["T_jig"], np.float64) if sets else None)


def _json_clean(o):
    if isinstance(o, dict):
        return {str(k): _json_clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return o


def registration_of(data: dict, b: int, fallback_T_jig=None):
    """(T_jig, T_b, Vd_parts) of body b from the run's EXP_b, or None if the run lacks EXP_b."""
    e = data["exps"].get(b)
    if e is None:
        return None
    T_jig = data["T_jig"] if data["T_jig"] is not None else fallback_T_jig
    return dict(T_jig=T_jig, T_b=e["T"][b], Vd_parts=e["deformed"].get(b), T_jig_from_own_front=data["T_jig"] is not None)


def evaluate_run_side(ctx: Ctx, run: dict, data: dict, ref_sets: dict, ref_sets_sha: str, ref_data: dict, opts: dict, tm: Timer,
                      geom=None, own=True) -> dict:
    """Everything that depends only on one run (+ the common reference eval set): fit, own-set fit, gates."""
    out = dict(run=run)
    with tm("fit_common"):
        out["fit"] = fitm.evaluate_fit(ctx, dict(exps=data["exps"]), ref_sets, ref_sets_sha, per_exp=opts.get("per_exp", True))
    if own and data["sets"] is not None and data["sets_sha"] != ref_sets_sha and opts.get("own_set", True):
        with tm("fit_own_set"):
            out["fit_own_set"] = fitm.evaluate_fit(ctx, dict(exps=data["exps"]), data["sets"], data["sets_sha"],
                                                   per_exp=opts.get("per_exp", True))
    out["front"] = dict(own_f002=run.get("f002"), eval_sets_sha256=data["sets_sha"], same_eval_sets_as_ref=data["sets_sha"] == ref_sets_sha)
    if data["T_jig"] is not None and ref_data["T_jig"] is not None:
        out["front"]["T_jig_vs_ref"] = t_jig_shift(ctx, data["T_jig"], ref_data["T_jig"])
    if data["jig"] is not None and ref_data["jig"] is not None:
        out["front"]["jig_warp_vs_ref"] = jig_warp_diff(ctx, data["jig"], ref_data["jig"])
    if geom is not None and opts.get("gates", True):
        with tm("gates"):
            g = {}
            for n, csvp in run["paths"].items():
                if not csvp:
                    continue
                nom = pathm.nominal_csv_for(n, opts.get("src_set"), csvp)
                reg = registration_of(data, BODY_OF_PATH[n], ref_data["T_jig"])
                g[str(n)] = pathm.sg_gates(geom, nom, csvp, reg)
                g[str(n)]["registration_T_jig_from_own_front"] = None if reg is None else reg["T_jig_from_own_front"]
            out["gates"] = g
    return out


def t_jig_shift(ctx: Ctx, Ta, Tb) -> dict:
    """Max displacement of the jig CAD vertices between two T_jig (camera frame), as tools/compare_stages.py."""
    jigV = np.vstack([p["vertices"] for p in ctx.parts if p["group"] == "jig"]).astype(np.float64)

    def to_cam(T, V):
        Ti = np.linalg.inv(T)
        return V @ Ti[:3, :3].T + Ti[:3, 3]
    d = np.linalg.norm(to_cam(Ta, jigV) - to_cam(Tb, jigV), axis=1)
    R = np.linalg.inv(Ta)[:3, :3] @ Tb[:3, :3]
    ang = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    return dict(max_mm=float(d.max()), rot_deg=ang)


def jig_warp_diff(ctx: Ctx, A, B) -> dict:
    jigV = np.vstack([p["vertices"] for p in ctx.parts if p["group"] == "jig"]).astype(np.float64)
    if A["degree"] != B["degree"] or A["scale"] != B["scale"]:
        return dict(comparable=False)
    P = ctx.m.cr.poly_terms(jigV[:, 0], jigV[:, 2], A["degree"])
    return dict(comparable=True, max_coef_diff=float(np.abs(A["coef"] - B["coef"]).max()),
                max_field_diff_mm=float(np.abs(P @ (A["coef"] - B["coef"])).max()))


def compare_paths_pair(ref_run: dict, cand_run: dict) -> dict:
    out = {}
    for n in (1, 4, 5):
        a, b = ref_run["paths"].get(n), cand_run["paths"].get(n)
        if a and b:
            r = pathm.compare_csv(a, b)
            r.pop("per_row", None)
            out[str(n)] = r
        else:
            out[str(n)] = dict(missing=[k for k, v in (("ref", a), ("cand", b)) if not v])
    return out


def _cache_key(kind: str, run: dict, ref_sets_sha: str, opts: dict) -> str:
    h = hashlib.sha1(json.dumps([VERSION, kind, run["series"], run["root"], run["exps"], run["paths"], run.get("f002"), run_fingerprint(run),
                                 ref_sets_sha, {k: opts.get(k) for k in sorted(opts) if k in ("per_exp", "own_set", "gates", "nearpath",
                                                                                                   "feas", "src_set", "feas_engine")}],
                                default=str).encode()).hexdigest()
    return h


def evaluate(ref_run: dict, cand_run: dict, opts: dict | None = None) -> dict:
    """Full evaluation of cand_run against ref_run (both dicts from runs.make_run). Returns a JSON-able dict."""
    opts = dict(opts or {})
    t0 = time.time()
    tm = Timer()
    series = ref_run["series"]
    assert cand_run["series"] == series, "reference and candidate must be the same series (same PCD)"
    with tm("setup"):
        ctx = get_ctx(series)
        ref_data = load_run_data(ctx, ref_run)
        cand_data = load_run_data(ctx, cand_run)
    if ref_data["sets"] is None:
        raise FileNotFoundError(f"reference {ref_run['root']} has no f002_{series}/eval_sets.npz")
    ref_sets, ref_sha = ref_data["sets"], ref_data["sets_sha"]
    geom = pathm.PathGeom(ctx) if opts.get("gates", True) else None
    # reference side (cached on disk: same files -> same numbers)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = _cache_key("ref", ref_run, ref_sha, opts)
    cf = CACHE_DIR / f"ref_{key}.json"
    if cf.exists() and opts.get("cache", True):
        ref_side = json.loads(cf.read_text())
        ref_side["cached"] = str(cf)
    else:
        ref_side = _json_clean(evaluate_run_side(ctx, ref_run, ref_data, ref_sets, ref_sha, ref_data, opts, tm, geom, own=False))
        cf.write_text(json.dumps(ref_side))
    cand_side = _json_clean(evaluate_run_side(ctx, cand_run, cand_data, ref_sets, ref_sha, ref_data, opts, tm, geom, own=True))
    with tm("paths_compare"):
        cmp_paths = compare_paths_pair(ref_run, cand_run)
    res = dict(version=VERSION, series=series, created=time.strftime("%Y-%m-%d %H:%M:%S"),
               pcd=str(ctx.pcd_file), pcd_sha256_expected=ctx.pcd_sha_expected, cad_cache_sha256=ctx.cad_sha,
               ref=ref_side, cand=cand_side, paths=cmp_paths, opts=opts)
    # extended items (near-path accuracy, feasibility) when available
    try:
        from . import nearpath
    except ImportError:
        nearpath = None
    if nearpath is not None and opts.get("nearpath", True):
        with tm("nearpath"):
            res["nearpath"] = _json_clean(nearpath.evaluate_nearpath(ctx, ref_run, ref_data, cand_run, cand_data, ref_sets, opts))
    try:
        from . import feas
    except ImportError:
        feas = None
    if feas is not None and opts.get("feas", True):
        with tm("feasibility"):
            res["feasibility"] = _json_clean(feas.evaluate_feas(ctx, ref_data, cand_data, opts))
    if opts.get("repeat_run"):
        with tm("determinism"):
            res["determinism"] = determinism(cand_run, opts["repeat_run"])
    res["timing_s"] = dict(tm.t, total=round(time.time() - t0, 2))
    return _json_clean(res)


def determinism(run_a: dict, run_b: dict) -> dict:
    """Same PCD twice: identical CSV data rows per path?"""
    out = {}
    for n in (1, 4, 5):
        a, b = run_a["paths"].get(n), run_b["paths"].get(n)
        if not (a and b):
            continue
        A, B = pathm.read_csv(a), pathm.read_csv(b)
        same = A["header"] == B["header"] and A["rows"] == B["rows"]
        r = dict(identical_rows=bool(same))
        if not same:
            c = pathm.compare_csv(a, b)
            r.update(max_dxyz_mm=c.get("max_dxyz_mm"), max_normal_deg=c.get("max_normal_deg"))
        out[str(n)] = r
    out["all_identical"] = bool(out) and all(v["identical_rows"] for v in out.values() if isinstance(v, dict))
    return out
