"""Item 2: near-path accuracy.

For each corrected path n (body b) and each segment (CSV label), the REFERENCE eval-set points of body b
(valid & label==b, VAL split==1 and DEV split==0 separately) within r = 1.0 / 2.0 mm of the path's dispense rows.
'Near' is measured in the CAD frame (W) on the registered geometry: scan point X = T_b p, path location = the
dispense row's surface point carried onto the deformed body exactly as SG's path step does (same triangle and
barycentric coordinates on the deformed mesh, plus the rotated nominal residual r), joined per label as a polyline.

Two selections are reported:
  sel 'ref'  : chosen with the REFERENCE registration -> one fixed point set per (path, label, split, r); every run is
               scored on the same points (primary; comparable between methods). Coverage = its size.
  sel 'own'  : chosen with the run's own registration (count + stats), for information.
Score of a run: SG evaluate._stats(p2pl, p2s) of those points against the run's own deformed body surface
(X = T_b(run) p, closest point on the run's body scene) -> n_corr, ratio, rmse_p2pl, p95_abs_p2pl, mean_signed_p2pl, ...
Segments with < 50 VAL points within 2 mm (reference selection) are flagged low_coverage.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from . import paths as pathm
from .sg import BODY_OF_PATH, Ctx

RADII = (1.0, 2.0)
SPLITS = (("val", 1), ("dev", 0))
LOW_COV = 50
STEP = 0.05     # mm, polyline densification


def path_locations(geom: pathm.PathGeom, nominal_csv, Vd_parts):
    """Dispense-row surface points on the (deformed) body in the CAD frame W, as SG's path step places them before G:
    s_W = bary(Vd, pid, uv) + R_loc r (R_loc = minimal rotation design normal -> deformed normal)."""
    pfr = geom.pfr
    N = geom.nominal(nominal_csv)
    b = N["body"]
    V0, T, sc0 = geom.sc0(b)
    Vd = np.vstack(Vd_parts).astype(np.float64) if Vd_parts is not None else V0
    disp = np.array([r_[N["H"]["dispense"]].strip() == "1" for r_ in N["rows"]])
    idx = np.nonzero(disp)[0]
    sW = N["sW"][idx]
    pid, uv, _ = pfr.closest(sc0, sW)
    q0, tri0 = pfr.bary(V0, T, pid, uv)
    qd, trid = pfr.bary(Vd, T, pid, uv)
    r = sW - q0
    n0, nd = pfr.tri_normal(tri0), pfr.tri_normal(trid)
    good = np.isfinite(n0).all(1) & np.isfinite(nd).all(1)
    rr = r.copy()
    rr[good] = pfr.rot_apply(n0[good], nd[good], r[good])
    return dict(body=b, idx=idx, label=N["lab"][idx], s=qd + rr)


def _dense(P):
    if len(P) == 1:
        return P
    out = [P[:1]]
    for a, c in zip(P[:-1], P[1:]):
        L = float(np.linalg.norm(c - a))
        k = max(1, int(np.ceil(L / STEP)))
        t = (np.arange(1, k + 1) / k)[:, None]
        out.append(a + t * (c - a))
    return np.vstack(out)


def near_masks(X, loc):
    """{label: {r: bool mask over X}} plus 'all' (union)."""
    out = {}
    union = {r: np.zeros(len(X), bool) for r in RADII}
    for L in np.unique(loc["label"]):
        P = loc["s"][loc["label"] == L]
        tree = cKDTree(_dense(P))
        d, _ = tree.query(X, distance_upper_bound=max(RADII))
        out[int(L)] = {r: d <= r for r in RADII}
        for r in RADII:
            union[r] |= out[int(L)][r]
    out["all"] = union
    return out


def body_points(sets, b, split):
    return np.nonzero(sets["valid"] & (sets["label"] == b) & (sets["split"] == split))[0]


def selection(ctx: Ctx, geom, nominal: dict, ref_data: dict, sets: dict) -> dict:
    """Fixed point sets per (path, label, split, r), chosen with the reference registration."""
    sel = {}
    for n, nom in nominal.items():
        b = BODY_OF_PATH[n]
        e = ref_data["exps"].get(b)
        if e is None:
            continue
        loc = path_locations(geom, nom, e["deformed"].get(b))
        sel[n] = dict(body=b, loc_labels=sorted(int(x) for x in np.unique(loc["label"])), splits={})
        for sn, sv in SPLITS:
            idx = body_points(sets, b, sv)
            X = ctx.m.scene.transform(e["T"][b], ctx.P[idx])
            masks = near_masks(X, loc)
            sel[n]["splits"][sn] = {L: {r: idx[m] for r, m in rm.items()} for L, rm in masks.items()}
    return sel


def score(ctx: Ctx, data: dict, b: int, pts_idx: np.ndarray, cache: dict):
    """SG _stats of the given PCD points against the run's body b (its pose + deformed surface)."""
    e = data["exps"].get(b)
    if e is None:
        return None
    key = (id(e), b)
    if key not in cache:
        sc = ctx.scene(b, e["deformed"].get(b))
        allidx = cache["_union"][b]
        r = sc.closest(ctx.m.scene.transform(e["T"][b], ctx.P[allidx]))
        cache[key] = (allidx, r["p2pl"], r["dist"])
    allidx, p2pl, p2s = cache[key]
    pos = np.searchsorted(allidx, pts_idx)
    st = ctx.m.evaluate._stats(p2pl[pos], p2s[pos], len(pts_idx))
    return {k: st.get(k) for k in ("n_eval", "n_corr", "ratio", "rmse_p2pl", "p95_abs_p2pl", "mean_signed_p2pl", "max_abs_p2pl")}


def run_values(ctx: Ctx, geom, nominal: dict, sel: dict, data: dict, sets: dict, own: bool = True) -> dict:
    own_sel = own
    """Scores of one run on the fixed selection, plus its own-registration coverage counts."""
    cache = {"_union": {}}
    for n, S in sel.items():
        u = cache["_union"].setdefault(S["body"], set())
        for sn in S["splits"]:
            for L, rr in S["splits"][sn].items():
                u.update(rr[max(RADII)].tolist())
    cache["_union"] = {b: np.array(sorted(u), dtype=np.int64) for b, u in cache["_union"].items()}
    out = {}
    for n, S in sel.items():
        b = S["body"]
        e = data["exps"].get(b)
        if e is None:
            continue
        P = dict(body=b, labels={})
        own = None
        try:
            if not own_sel:
                raise LookupError("own selection skipped")
            loc = path_locations(geom, nominal[n], e["deformed"].get(b))
            own = {}
            for sn, sv in SPLITS:
                idx = body_points(sets, b, sv)
                X = ctx.m.scene.transform(e["T"][b], ctx.P[idx])
                own[sn] = {L: {r: int(m.sum()) for r, m in rm.items()} for L, rm in near_masks(X, loc).items()}
        except LookupError:
            own = None
        except Exception as ex:  # noqa: BLE001
            P["own_selection_error"] = str(ex)
        for L in list(S["splits"]["val"].keys()):
            D = {}
            for sn in S["splits"]:
                D[sn] = {f"r{r}": score(ctx, data, b, S["splits"][sn][L][r], cache) for r in RADII}
                if own is not None:
                    D[sn + "_own_count"] = {f"r{r}": own[sn].get(L, {}).get(r) for r in RADII}
            P["labels"][str(L)] = D
        out[str(n)] = P
    return out


def evaluate_nearpath(ctx: Ctx, ref_run: dict, ref_data: dict, cand_run: dict, cand_data: dict, sets: dict, opts: dict) -> dict:
    geom = pathm.PathGeom(ctx)
    nominal = {}
    for n in (1, 4, 5):
        csvp = ref_run["paths"].get(n) or cand_run["paths"].get(n)
        nominal[n] = pathm.nominal_csv_for(n, opts.get("src_set"), csvp)
    sel = selection(ctx, geom, nominal, ref_data, sets)
    ref_v = run_values(ctx, geom, nominal, sel, ref_data, sets)
    cand_v = run_values(ctx, geom, nominal, sel, cand_data, sets)
    out = dict(radii=list(RADII), low_coverage_threshold=LOW_COV, selection="reference registration (fixed point sets)", paths={})
    for n, S in sel.items():
        P = dict(body=S["body"], labels={})
        for L in S["splits"]["val"]:
            cov = {sn: {f"r{r}": int(len(S["splits"][sn][L][r])) for r in RADII} for sn in S["splits"]}
            P["labels"][str(L)] = dict(ref_coverage=cov, low_coverage=bool(L != "all" and cov["val"]["r2.0"] < LOW_COV),
                                       ref=ref_v.get(str(n), {}).get("labels", {}).get(str(L)),
                                       cand=cand_v.get(str(n), {}).get("labels", {}).get(str(L)))
        P["low_coverage_labels"] = [L for L, d in P["labels"].items() if d["low_coverage"]]
        out["paths"][str(n)] = P
    return out
