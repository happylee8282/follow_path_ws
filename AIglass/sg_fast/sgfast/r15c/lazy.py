"""Lazy face check: SG's per-start cut loop (face_check -> add samples -> re-solve) only for the starts that can win SG's selection.

SG (contact_lift.fit_start) face-checks every start, then selects: feasible & converged -> min trunc_l2 (fallback feasible).
Here the children skip the face scan (vertex-feasibility only, face fields None); the parent then, in order of trunc_l2,
runs SG's cut loop + SG's final evaluation on the leading start until the best face-checked feasible start has a trunc_l2 not
above the next unchecked candidate's.  The selected start is the same as SG's as long as a cut round never lowers a start's
trunc_l2 (it adds constraints; the re-solve continues SG's descent of F, so trunc_l2 can in principle move either way --
reported per body as lazy['assumption_checks']).  Unchecked starts keep feasible=None (excluded by SG's selection; record shows them).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import sgenv, fit


def _pool(evs):
    feas = [t for t, e in evs.items() if e["feasible"]]
    return [t for t in feas if evs[t]["converged"]] or feas


def lazy_select(runs_dir, n_polish=80, log=print):
    cr, cl = sgenv.STATE["cr"], sgenv.STATE["cl"]
    runs_dir = Path(runs_dir)
    res = {}
    for f in sorted(runs_dir.glob("res_*.json")):
        J = json.loads(f.read_text())
        z = np.load(f.with_suffix(".npz"))
        res[f.stem[4:]] = dict(J=J, T=z["T"], c=z["c"])
    ev = {t: r["J"]["ev"] for t, r in res.items()}
    checked, info = {}, dict(order=[], face_s=0.0, cpu_s=0.0, assumption_checks=[])
    t0, c0 = time.time(), fit._cpu()
    while True:
        cand = sorted([t for t in _pool(ev) if t not in checked], key=lambda t: ev[t]["trunc_l2"])
        done = [t for t in _pool({t: ev[t] for t in checked}) if ev[t]["feasible"]]
        best_done = min(done, key=lambda t: ev[t]["trunc_l2"]) if done else None
        if not cand or (best_done and ev[best_done]["trunc_l2"] <= ev[cand[0]]["trunc_l2"]):
            break
        tag = cand[0]
        r = res[tag]
        pre = dict(ev[tag])
        body = cl.LiftBody()
        clock = fit.Clock()
        tc0 = time.time()
        T, c, h2, n2, reason2, rounds = fit.cut_rounds(body, r["T"], r["c"], n_polish, clock=clock)
        hist = list(pre.get("r15c_polish_hist", [])) + [{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in h.items()} for h in h2]
        extra = {k: v for k, v in pre.items() if k.startswith("r15c_")}
        extra["r15c_polish_hist"] = hist
        extra["r15c_lazy"] = dict(pre_trunc_l2=pre["trunc_l2"], cut_rounds=rounds, cut_iters=len(h2), t_cut=time.time() - tc0)
        e = fit.finalize(body, tag, T, c, hist, int(pre["n_lp"]) + n2, reason2 or pre["stop_reason"], rounds,
                         time.time() - float(pre["time_s"]), extra=extra, clock=clock, face=True)
        for k in ("r15c_time", "r15c_cpu", "r15c_cpu_total", "qpcg_stats", "r15fast_stats", "load_end"):
            if k in pre:
                e[k] = pre[k]
        e["r15c_lazy"]["face_time"] = {k: round(v, 3) for k, v in clock.t.items()}
        ev[tag] = e
        checked[tag] = True
        info["order"].append(tag)
        info["assumption_checks"].append(dict(start=tag, pre=pre["trunc_l2"], post=e["trunc_l2"], rounds=rounds, feasible=e["feasible"]))
        np.savez(runs_dir / f"res_{tag}.npz", T=T, c=c)
        J = dict(r["J"])
        J["ev"] = e
        (runs_dir / f"res_{tag}.json").write_text(json.dumps(J, indent=1, default=float))
        log(f"[lazy] {tag}: cut rounds {rounds} (+{len(h2)} it) L2 {pre['trunc_l2']:.6f} -> {e['trunc_l2']:.6f} feasible {e['feasible']} "
            f"face {e['face_max_excess']:.4f} {time.time() - tc0:.1f}s")
    for t in ev:
        if t not in checked:
            ev[t]["feasible"] = None                      # never face-checked: not eligible (cannot win; see module doc)
            J = dict(res[t]["J"])
            J["ev"] = ev[t]
            (runs_dir / f"res_{t}.json").write_text(json.dumps(J, indent=1, default=float))
    info["face_s"] = time.time() - t0
    info["cpu_s"] = fit._cpu() - c0
    info["checked"] = list(checked)
    (runs_dir / "lazy.json").write_text(json.dumps(info, indent=1, default=float))
    return info
