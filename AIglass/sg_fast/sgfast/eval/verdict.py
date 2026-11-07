"""Item 6: apply the ACCURACY CRITERION item by item and render JSON + markdown.

(1) fit: per body 1-3, val rmse_p2pl, val p95_abs_p2pl, val ratio, rim_val rmse_p2pl on the reference eval set;
    worse-than-reference by at most max(SG run-to-run spread of that metric, floor). Better is fine.
(2) validity: SG's feasible flag (vertex excess <= FEAS and face excess <= FEAS_FACE, SG face_scan/ExactSD) with the
    candidate's own jig model, and the lift within bounds (envelope of the SG runs in the noise file +- LIFT_MARGIN,
    or |lift| <= LIFT_ABS if no envelope). The reference-jig check is reported (warn only).
(3) paths 1/4/5: per path and per segment (CSV label) max |dxyz| and max normal angle vs the reference CSV within the
    SG spread for that path and label (noise file). Labels with < LOW_COV val points within 2 mm are flagged; a
    failure there is reported as 'warn_low_coverage' instead of 'fail'.
(4) CSV: same rows and seq/label/type/speed_mm_s/dispense as the reference; SG gates and robot-loader re-read pass.
"""
from __future__ import annotations

import math

FLOORS = {"val_rmse_p2pl": 0.002, "val_p95_abs_p2pl": 0.002, "val_ratio": 0.005, "rim_val_rmse_p2pl": 0.002}
HIGHER_IS_BETTER = {"val_ratio"}
PATH_METRICS = ("max_dxyz_mm", "max_normal_deg")
LOW_COV = 50
LIFT_MARGIN = 0.10     # mm around the SG lift envelope
LIFT_ABS = 2.0         # mm, SG path_from_registration FLAG_MOVE, used when no envelope is known


def _get(d, *ks, default=None):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def fit_items(res, noise):
    items = []
    for b, cb in (_get(res, "cand", "fit", "per_body") or {}).items():
        rb = _get(res, "ref", "fit", "per_body", str(b))
        if rb is None:
            continue
        for k, floor in FLOORS.items():
            r, c = rb["crit"].get(k), cb["crit"].get(k)
            if r is None or c is None or (isinstance(r, float) and math.isnan(r)) or (isinstance(c, float) and math.isnan(c)):
                items.append(dict(body=int(b), metric=k, ref=r, cand=c, status="n/a"))
                continue
            worse = (r - c) if k in HIGHER_IS_BETTER else (c - r)
            spread = _get(noise, "spread", "fit", f"b{b}", k) if noise else None
            thr = max(spread if spread is not None else 0.0, floor)
            items.append(dict(body=int(b), metric=k, ref=r, cand=c, worse_by=worse, spread=spread, floor=floor, threshold=thr,
                              status="pass" if worse <= thr else "fail"))
    return items


def coverage_flags(res):
    flags = {}
    np_ = res.get("nearpath") or {}
    for n, P in (np_.get("paths") or {}).items():
        for L, d in (P.get("labels") or {}).items():
            cov = _get(d, "ref_coverage", "val", "r2.0")
            if cov is not None and cov < LOW_COV:
                flags.setdefault(str(n), {})[str(L)] = cov
    return flags


def path_items(res, noise, floor_mm=0.0, floor_deg=0.0):
    items = []
    flags = coverage_flags(res)
    for n, P in (res.get("paths") or {}).items():
        if "per_label" not in P:
            if sorted(P.get("missing") or []) == ["cand", "ref"]:
                continue                       # neither run provides this path (partial runs): not judged
            items.append(dict(path=int(n), label=None, metric="presence", status="n/a" if P.get("missing") else "fail",
                              note=P.get("missing") or P.get("why")))
            continue
        scopes = [("all", P["all_rows"])] + [(L, v["rows"]) for L, v in P["per_label"].items()]
        for L, st in scopes:
            for k in PATH_METRICS:
                dev = st.get(k)
                if L == "all":
                    spread = _get(noise, "spread", "paths", str(n), "all", k) if noise else None
                else:
                    spread = _get(noise, "spread", "paths", str(n), "labels", str(L), k) if noise else None
                floor = floor_mm if k.endswith("_mm") else floor_deg
                low = L != "all" and str(L) in flags.get(str(n), {})
                if spread is None:
                    status = "no_noise"
                    thr = None
                else:
                    thr = max(spread, floor)
                    status = "pass" if dev <= thr else ("warn_low_coverage" if low else "fail")
                items.append(dict(path=int(n), label=L, metric=k, dev=dev, spread=spread, threshold=thr, low_coverage=low,
                                  coverage_val_r2=flags.get(str(n), {}).get(str(L)), status=status))
    return items


def csv_items(res):
    items = []
    for n, P in (res.get("paths") or {}).items():
        st = P.get("structure")
        if st is None:
            continue
        items.append(dict(path=int(n), check="rows+seq/label/type/speed/dispense identical to ref", value=st.get("identical"),
                          status="pass" if st.get("identical") else "fail"))
        items.append(dict(path=int(n), check="nominal comment lines equal (info)", value=st.get("nominal_comments_equal"), status="info"))
    for n, g in (_get(res, "cand", "gates") or {}).items():
        for src in ("csv", "regen"):
            for k, v in (g.get(src) or {}).items():
                if isinstance(v, bool) and k not in ("deformed", "equal"):
                    items.append(dict(path=int(n), check=f"{src}:{k}", value=v, status="pass" if v else "fail"))
        if "csv_vs_sg_regen" in g:
            items.append(dict(path=int(n), check="csv equals SG path step on cand registration (info)", value=g["csv_vs_sg_regen"]["equal"],
                              status="info", max_dxyz_mm=g["csv_vs_sg_regen"]["max_dxyz_mm"]))
    return items


def _lift_bound(res, noise, b):
    """[lo, hi] lift bound of body b: the series' SG envelope +- margin, else ref lift +- max(margin, transferred SG range),
    always within +-LIFT_ABS (SG path step FLAG_MOVE)."""
    env = _get(noise, "spread", "lift_envelope", f"b{b}") if noise else None
    if env:
        lo, hi, src = env[0] - LIFT_MARGIN, env[1] + LIFT_MARGIN, "SG envelope of the noise runs +- %.2f" % LIFT_MARGIN
    else:
        rf = _get(res, "feasibility", "ref", str(b)) or {}
        if rf.get("lift_min") is None:
            return [-LIFT_ABS, LIFT_ABS], "abs (no envelope, no reference lift)"
        sp = (_get(noise, "spread", "lift", f"b{b}") or {}) if noise else {}
        mlo, mhi = max(LIFT_MARGIN, sp.get("lo") or 0.0), max(LIFT_MARGIN, sp.get("hi") or 0.0)
        lo, hi = rf["lift_min"] - mlo, rf["lift_max"] + mhi
        src = "reference lift +- max(%.2f, SG range%s)" % (LIFT_MARGIN, " transferred" if noise and noise.get("transferred_from") else "")
    return [max(lo, -LIFT_ABS), min(hi, LIFT_ABS)], src


def validity_items(res, noise):
    """SG feasibility with the candidate's own jig model: pass if feasible, or if the reference itself is infeasible and the
    candidate is not worse (vertex excess <= ref + FEAS, face excess <= ref + FEAS_FACE). Lift within _lift_bound."""
    items = []
    F = res.get("feasibility")
    if not F:
        return items
    C = F.get("constants") or {}
    tv, tf = C.get("FEAS", 0.005), C.get("FEAS_FACE", 0.01)
    for b, fb in (F.get("cand") or {}).items():
        own = fb.get("own_jig")
        if own is None:
            continue
        ref = _get(F, "ref", str(b), "own_jig")
        if own["feasible"]:
            st, note = "pass", "feasible"
        elif ref is not None and not ref["feasible"] and own["max_excess"] <= ref["max_excess"] + tv and \
                own["face_max_excess"] <= ref["face_max_excess"] + tf:
            st, note = "pass", "infeasible like the reference, not worse"
        else:
            st, note = "fail", "infeasible" + ("" if ref is None else f" (ref feasible={ref['feasible']})")
        items.append(dict(body=int(b), check="SG feasible (own jig)", value=own["feasible"], max_excess=own["max_excess"],
                          face_max_excess=own["face_max_excess"], max_depth=own.get("max_depth"), face_max_depth=own.get("face_max_depth"),
                          ref_max_excess=None if ref is None else ref["max_excess"],
                          ref_face_max_excess=None if ref is None else ref["face_max_excess"], note=note, status=st))
        lo, hi = fb.get("lift_min"), fb.get("lift_max")
        if lo is not None:
            bound, src = _lift_bound(res, noise, b)
            ok = lo >= bound[0] and hi <= bound[1]
            items.append(dict(body=int(b), check="lift within bounds", value=[lo, hi], bound=bound, note=src, status="pass" if ok else "fail"))
        refj = fb.get("ref_jig")
        if refj is not None:
            items.append(dict(body=int(b), check="feasible vs reference jig (info)", value=refj["feasible"], max_excess=refj["max_excess"],
                              face_max_excess=refj["face_max_excess"],
                              status="info" if (refj["feasible"] or (ref is not None and not ref["feasible"])) else "warn"))
    return items


NP_FLOOR = 0.002     # mm, near-path rmse / p95 floor (as the fit floor)


def nearpath_items(res, noise):
    """Near-path accuracy (info, not part of the overall verdict): per path / label, VAL points within r of the path
    (fixed reference selection) -> cand vs ref rmse_p2pl and p95; 'worse' when worse by > max(SG spread, 0.002 mm)."""
    items = []
    NPr = res.get("nearpath") or {}
    for n, P in (NPr.get("paths") or {}).items():
        for L, d in (P.get("labels") or {}).items():
            for rad in ("r1.0", "r2.0"):
                r = _get(d, "ref", "val", rad) or {}
                c = _get(d, "cand", "val", rad) or {}
                cov = _get(d, "ref_coverage", "val", rad)
                for k in ("rmse_p2pl", "p95_abs_p2pl"):
                    rv, cv = r.get(k), c.get(k)
                    if rv is None or cv is None or (isinstance(rv, float) and math.isnan(rv)) or (isinstance(cv, float) and math.isnan(cv)):
                        continue
                    spread = _get(noise, "spread", "nearpath", str(n), str(L), f"val_{rad}", k) if noise else None
                    thr = max(spread or 0.0, NP_FLOOR)
                    w = cv - rv
                    items.append(dict(path=int(n), label=L, radius=rad, metric=k, ref=rv, cand=cv, worse_by=w, spread=spread, threshold=thr,
                                      n_val=cov, low_coverage=bool(d.get("low_coverage")),
                                      status="ok" if w <= thr else ("worse_low_coverage" if d.get("low_coverage") else "worse")))
    return items


def _section(items):
    st = [i["status"] for i in items]
    if not st:
        return "n/a"
    if "fail" in st:
        return "FAIL"
    if "no_noise" in st or "n/a" in st:
        return "INCOMPLETE"
    if "warn_low_coverage" in st or "warn" in st:
        return "PASS*"
    return "PASS"


def verdict(res, noise=None, path_floor_mm=0.0, path_floor_deg=0.0) -> dict:
    v = dict(fit=fit_items(res, noise), validity=validity_items(res, noise), paths=path_items(res, noise, path_floor_mm, path_floor_deg),
             csv=csv_items(res), nearpath=nearpath_items(res, noise))
    v["sections"] = {k: _section(v[k]) for k in ("fit", "validity", "paths", "csv")}
    secs = [s for s in v["sections"].values() if s != "n/a"]
    if "FAIL" in secs:
        overall = "FAIL"
    elif "INCOMPLETE" in secs or len(secs) < 4:
        overall = "INCOMPLETE"
    elif "PASS*" in secs:
        overall = "PASS*"
    else:
        overall = "PASS"
    v["overall"] = overall
    np_worse = [i for i in v["nearpath"] if i["status"] == "worse"]
    v["nearpath_status"] = "n/a" if not v["nearpath"] else ("WORSE" if np_worse else "OK")
    v["noise_file"] = noise.get("file") if noise else None
    v["noise_transferred_from"] = noise.get("transferred_from") if noise else None
    v["low_coverage_segments"] = coverage_flags(res)
    v["failed"] = [{k: i.get(k) for k in ("body", "path", "label", "metric", "check", "dev", "worse_by", "threshold", "value")
                    if i.get(k) is not None} for sec in ("fit", "validity", "paths", "csv") for i in v[sec] if i["status"] == "fail"][:40]
    pr = [i for i in v["paths"] if i.get("threshold") and i.get("dev") is not None]
    v["worst_path_ratio"] = None if not pr else max(({"path": i["path"], "label": i["label"], "metric": i["metric"], "dev": i["dev"],
                                                      "threshold": i["threshold"], "ratio": i["dev"] / i["threshold"]} for i in pr),
                                                     key=lambda d: d["ratio"])
    v["notes"] = ("PASS* = passes except at low-coverage segments (< %d VAL points within 2 mm) or reference-jig warnings; INCOMPLETE = "
                  "an item could not be judged (missing noise floor, paths or feasibility). nearpath is informational (not in overall)."
                  % LOW_COV)
    if res.get("determinism"):
        v["determinism"] = res["determinism"]
    return v


def _f(x, nd=5):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def markdown(res, v) -> str:
    L = [f"# sgfast.eval — {res['series']}: {v['overall']}", "",
         f"- ref: `{res['ref']['run']['root']}` exps {list(res['ref']['run']['exps'].values())}",
         f"- cand: `{res['cand']['run']['root']}` exps {list(res['cand']['run']['exps'].values())}",
         f"- noise: `{v.get('noise_file')}`" + (f" (transferred from {v['noise_transferred_from']})" if v.get("noise_transferred_from") else "")
         + " · sections: " + ", ".join(f"{k} {s}" for k, s in v["sections"].items()) + f" · nearpath (info) {v.get('nearpath_status')}",
         f"- worst path dev/threshold: {v.get('worst_path_ratio')}",
         f"- low-coverage segments (path: {{label: VAL pts within 2 mm}}): {v.get('low_coverage_segments')}",
         f"- timing: {res.get('timing_s', {}).get('total')} s", ""]
    L += ["## (1) Fit on the reference eval set", "", "| body | metric | ref | cand | worse by | spread | threshold | status |", "|---|---|---|---|---|---|---|---|"]
    for i in v["fit"]:
        L.append(f"| {i['body']} | {i['metric']} | {_f(i.get('ref'))} | {_f(i.get('cand'))} | {_f(i.get('worse_by'))} | {_f(i.get('spread'))} | "
                 f"{_f(i.get('threshold'))} | {i['status']} |")
    L += ["", "## (2) Validity", "", "| body | check | value | status |", "|---|---|---|---|"]
    for i in v["validity"]:
        val = i["value"] if not isinstance(i["value"], list) else "[" + ", ".join(_f(x, 3) for x in i["value"]) + "]"
        extra = f" (max_excess {_f(i.get('max_excess'))}, face {_f(i.get('face_max_excess'))})" if "max_excess" in i else ""
        L.append(f"| {i['body']} | {i['check']} | {_f(val)}{extra} | {i['status']} |")
    L += ["", "## (3) Paths vs reference (per path / segment)", "", "| path | label | metric | dev | spread | status |", "|---|---|---|---|---|---|"]
    for i in v["paths"]:
        if i["status"] == "pass" and i["label"] != "all":
            continue
        L.append(f"| {i['path']} | {i['label']} | {i['metric']} | {_f(i.get('dev'), 4)} | {_f(i.get('spread'), 4)} | {i['status']}"
                 f"{' (cov ' + str(i['coverage_val_r2']) + ')' if i.get('low_coverage') else ''} |")
    L.append("")
    L.append("(only 'all' rows and non-passing labels are listed)")
    L += ["", "## (4) CSV structure and SG gates", "", "| path | check | value | status |", "|---|---|---|---|"]
    for i in v["csv"]:
        L.append(f"| {i['path']} | {i['check']} | {_f(i['value'])} | {i['status']} |")
    L += ["", "## Near-path accuracy (info): VAL points within r of the path, fixed reference selection", "",
          "| path | label | r | n_val | metric | ref | cand | worse by | threshold | status |", "|---|---|---|---|---|---|---|---|---|---|"]
    for i in v.get("nearpath", []):
        if i["metric"] != "rmse_p2pl" and i["status"] == "ok":
            continue
        L.append(f"| {i['path']} | {i['label']} | {i['radius']} | {_f(i.get('n_val'))}{' LOW' if i.get('low_coverage') else ''} | {i['metric']} | "
                 f"{_f(i.get('ref'))} | {_f(i.get('cand'))} | {_f(i.get('worse_by'))} | {_f(i.get('threshold'))} | {i['status']} |")
    if v.get("determinism"):
        L += ["", "## Determinism (same PCD twice)", "", f"- {v['determinism']}"]
    return "\n".join(L) + "\n"
