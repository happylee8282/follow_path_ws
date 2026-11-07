"""Early abandonment of R15 starts that cannot be selected (phase2/jetson_c8.md section 8: on dashboard scan 006 one start ran
210 iterations / 217 s after the other two had finished, ending infeasible and never selectable).

SG's selection: feasible AND converged -> min trunc_l2; fallback feasible. Once two starts of a body have finished and one of them
is feasible and converged, the third can only change the choice by ending feasible, converged and with a lower trunc_l2.
The rule (all must hold) abandons the third start, which then stops with stop_reason 'abandoned' (converged = False):
  1. the finished starts include a feasible and converged one (the current winner W);
  2. the running start is in its final schedule stage (same dmax as W's final iterations) and has done >= K iterations there;
  3. its latest iterate is infeasible with violation > V mm, OR it is feasible and its objective F > (1 + DELTA) * F(W, final).
Calibrated on 86 (body, capture, run) groups of the cloud and Jetson runs (work_cloud/abandon_sim.py): K = 10, V = 0.05 mm,
DELTA = 0.10 abandon 2 starts (both ended infeasible), change 0 selections, and save 440 s of start fit time. With K = 5 one of
three still-infeasible starts recovered; the largest same-stage F decrease after the decision point was 3.4 % (so DELTA >> 3.4 %).
Child side: core.solve appends one JSON line per iteration to $R15A_PROGRESS and stops when the file $R15A_STOP exists.
"""
from __future__ import annotations

import json
from pathlib import Path

K_FINAL, V_ABANDON, DELTA = 10, 0.05, 0.10
FEAS = 1e-3


def select(evs):
    feas = [t for t, e in evs.items() if e["feasible"]]
    pool = [t for t in feas if e_conv(evs[t])] or feas
    return min(pool, key=lambda t: evs[t]["trunc_l2"]) if pool else None


def e_conv(e):
    return bool(e.get("converged"))


def read_progress(path):
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out


def decide(done, running_progress, k=K_FINAL, v=V_ABANDON, delta=DELTA):
    """done: {tag: dict(ev=..., hist=[...])} of the finished starts of one body; running_progress: list of progress dicts of the
    running start. Returns (abandon: bool, why: str)."""
    evs = {t: d["ev"] for t, d in done.items()}
    w = select(evs)
    if w is None or not (evs[w]["feasible"] and e_conv(evs[w])):
        return False, "no feasible converged winner yet"
    hw = done[w]["hist"]
    if not hw or not running_progress:
        return False, "no history"
    dfin = hw[-1]["dmax"]
    fin = [p for p in running_progress if p["dmax"] == dfin]
    if len(fin) < k:
        return False, f"{len(fin)} final-stage iterations < {k}"
    last = fin[-1]
    if last["viol"] > v:
        return True, f"still infeasible after {len(fin)} final-stage iterations: viol {last['viol']:.4f} > {v} (winner {w})"
    if last["viol"] <= FEAS and last["F"] > (1 + delta) * hw[-1]["F"]:
        return True, f"F {last['F']:.6f} > (1+{delta}) x winner {w} F {hw[-1]['F']:.6f}"
    return False, "can still win"
