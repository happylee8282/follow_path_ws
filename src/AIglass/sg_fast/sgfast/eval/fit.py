"""Item 1: fit quality with SG's own metric code (evaluate.metrics / evaluate._stats, unchanged).

A run is evaluated on a GIVEN eval set (normally the reference capture's f002 eval_sets.npz):
  - per experiment folder: SG metrics() exactly as expt.record() computed them (body_T = the folder's transforms.npz,
    scenes = rigid SG body scenes except the bodies whose deformed vertices the folder holds) -> reproduces record.json;
  - combined: body b (1..3) from EXP_b (its pose + deformed mesh), SPK bodies from the first available EXP;
    SG metrics() on that configuration + per-body stats (SG _stats on SG residuals, masks body==b & region & split).
"""
from __future__ import annotations

import numpy as np

from .sg import BODY_NAME, Ctx

CRIT_KEYS = (("product_val", "rmse_p2pl"), ("product_val", "p95_abs_p2pl"), ("product_val", "ratio"), ("rim_val", "rmse_p2pl"))


def crit_name(region_split, key):
    return f"{'val' if region_split == 'product_val' else 'rim_val'}_{key}"


def exp_config(ctx: Ctx, e: dict):
    body_T = {b: e["T"][b] for b in sorted(e["T"])}
    scenes = {b: ctx.scene(b, e["deformed"].get(b)) for b in body_T}
    return body_T, scenes


def combined_config(ctx: Ctx, exps: dict):
    """exps: {1: exp dict or None, 2: ..., 3: ...}. Body b from EXP_b; others from the first available EXP."""
    first = next(e for b in (1, 2, 3) for e in [exps.get(b)] if e is not None)
    body_T, scenes, src = {}, {}, {}
    for b in sorted(first["T"]):
        e = exps.get(b) if b in (1, 2, 3) and exps.get(b) is not None else first
        body_T[b] = e["T"][b]
        scenes[b] = ctx.scene(b, e["deformed"].get(b))
        src[b] = dict(exp=e["exp"], deformed=b in e["deformed"])
    return body_T, scenes, src


def body_stats(ctx: Ctx, R: dict, sets: dict, b: int) -> dict:
    """Same loop as SG evaluate.metrics() (regions product/rim x splits all/dev/val), restricted to body b."""
    st = ctx.m.evaluate._stats
    rim = sets["rim"][R["idx"]]
    split = sets["split"][R["idx"]]
    mb = R["body"] == b
    out = {}
    for rn, rm in (("product", np.ones(len(R["idx"]), bool)), ("rim", rim)):
        for sn, sm in (("all", np.ones(len(R["idx"]), bool)), ("dev", split == 0), ("val", split == 1)):
            m = mb & rm & sm
            out[f"{rn}_{sn}"] = st(R["p2pl"][m], R["p2s"][m], m.sum())
    return out


def compare_metric_dicts(a: dict, b: dict) -> dict:
    """Exact comparison of two SG metrics dicts (record.json vs recomputed). Returns n_values, n_diff, max_abs_diff."""
    n = nd = 0
    mx = 0.0
    worst = None

    def walk(x, y, path):
        nonlocal n, nd, mx, worst
        if isinstance(x, dict):
            for k in x:
                if k not in y:
                    nd += 1
                    worst = worst or f"{path}/{k} missing"
                    continue
                walk(x[k], y[k], f"{path}/{k}")
        elif isinstance(x, (list, tuple)):
            for i, (u, v) in enumerate(zip(x, y)):
                walk(u, v, f"{path}[{i}]")
        else:
            n += 1
            xf, yf = float(x), float(y)
            same = (xf == yf) or (np.isnan(xf) and np.isnan(yf))
            if not same:
                nd += 1
                d = abs(xf - yf)
                if d > mx:
                    mx, worst = d, path
    walk(a, b, "")
    return dict(n_values=n, n_diff=nd, max_abs_diff=mx, worst=worst, exact=nd == 0)


def evaluate_fit(ctx: Ctx, run: dict, sets: dict, sets_sha: str, per_exp: bool = True) -> dict:
    """run: dict(exps={1: e, 2: e, 3: e} (e = sg.load_exp dict or None)). Returns metrics on the given eval set."""
    out = dict(eval_sets_sha256=sets_sha, per_exp={}, per_body={}, combined=None)
    exps = run["exps"]
    if per_exp:
        seen = set()
        for b in (1, 2, 3):
            e = exps.get(b)
            if e is None or e["exp"] in seen:
                continue
            seen.add(e["exp"])
            body_T, scenes = exp_config(ctx, e)
            m, _ = ctx.m.evaluate.metrics(ctx.P, sets, body_T, scenes, ctx.m.BODY_NAMES)
            r = dict(metrics=m, deformed_bodies=sorted(e["deformed"]))
            rec = e.get("record")
            if rec is not None:
                same_set = rec.get("eval_sets_sha256") == sets_sha
                r["record_eval_sets_same"] = bool(same_set)
                if same_set:
                    r["record_check"] = compare_metric_dicts(rec["metrics"], m)
            out["per_exp"][e["exp"]] = r
    body_T, scenes, src = combined_config(ctx, exps)
    m, R = ctx.m.evaluate.metrics(ctx.P, sets, body_T, scenes, ctx.m.BODY_NAMES)
    out["combined"] = dict(source=src, metrics={k: v for k, v in m.items() if not k.startswith("body_")})
    for b in (1, 2, 3):
        if exps.get(b) is None:
            continue
        bs = body_stats(ctx, R, sets, b)
        # consistency with SG's own per-body keys (body_<NAME> = product_all of that body, body_<NAME>_rim = rim_all)
        chk = [compare_metric_dicts(bs["product_all"], m[f"body_{BODY_NAME[b]}"]), compare_metric_dicts(bs["rim_all"], m[f"body_{BODY_NAME[b]}_rim"])]
        if not all(c["exact"] for c in chk):
            raise AssertionError(f"per-body stats disagree with SG body_{BODY_NAME[b]} keys: {chk}")
        out["per_body"][b] = dict(exp=exps[b]["exp"], deformed=b in exps[b]["deformed"], stats=bs,
                                  crit={crit_name(rs, k): bs[rs].get(k, float("nan")) for rs, k in CRIT_KEYS})
    return out
