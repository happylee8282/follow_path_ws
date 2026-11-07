"""v6(E1_1028_1626) Y3 대체안: TEMPLE_R 비강체 후보 42개가 모두 엄격 수렴 미달이라 round4_Y3.select() 가 실패했다(2026-10-28).

마지막 스케일 60회째 disp_rms 1.4–2.5e-3 mm (기준 1e-3), 형상 일관성은 36/42 통과. 처리 규칙이 없으므로 공식 Y3 로 확정하지 않고
대체안 2개를 별도 실험 ID 로 기록한다. 어느 쪽을 채택할지는 사용자 결정.
 - A  Y3A_TRrigid_perbody_devsel: TEMPLE_R = R12 자세 그대로(변형 없음), 나머지 body = select() 규칙(엄격 수렴 ∧ 형상, dev 절단 손실 최소)
 - B  Y3B_TRnonstrict_perbody_devsel: TEMPLE_R = 형상 일관성만 만족하는 후보 중 dev 절단 손실 최소 (수렴 미달로 기록)
 - diag: TEMPLE_R B안 설정을 마지막 스케일 반복 45 → 200 으로 늘려 수렴 여부 확인 (실험 기록 없음, json 만)
선택에 val 은 쓰지 않는다(격자 *.json 의 dev 값만 읽음).
사용 (src 에서): SG_SERIES=v6 SG_RIGID_INIT=R12_piecewise_tukey_multistart ../.venv/bin/python y3_variants_v6.py [refit|A|B|diag]
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time

import numpy as np

import round4_Y3 as Y3

assert Y3._SER == "v6"
TR = 3


def _grid(b):
    return [json.loads(f.read_text()) for f in sorted((Y3.GRID / str(b)).glob("*.json")) if not f.name.endswith(".val.json")]


def _entry(b, r, R, rule):
    from segment import BODIES
    return dict(name=BODIES[b][0], cfg=r["cfg"], key=r["key"], dev=r["dev"], shape=r["shape"], n_candidates=len(R),
                n_valid=sum(1 for x in R if "error" not in x and x["converged_strict"] and x["shape_ok"]), rule=rule)


def selection(variant):
    sel = {}
    for b in Y3.BODY_IDS:
        R = _grid(b)
        ok = [r for r in R if "error" not in r and r["converged_strict"] and r["shape_ok"]]
        if b != TR:
            assert ok, b
            sel[b] = _entry(b, min(ok, key=lambda r: r["dev"]["loss_trunc"]), R, "select(): strict-conv & shape-ok, min dev")
            continue
        assert not ok, "TEMPLE_R 에 유효 후보가 생겼다면 공식 select() 를 쓴다"
        if variant == "A":
            rig = Y3.CACHE / f"{TR}_rigid.npz"
            res = json.loads(str(np.load(rig)["meta"]))["res"]  # refit 단계에서 계산한 R12 자세 그대로의 dev 지표
            sel[b] = _entry(b, res, R, "fallback: no strict-converged candidate -> rigid (R12 pose, no deformation)")
        else:
            shp = [r for r in R if "error" not in r and r["shape_ok"]]
            sel[b] = _entry(b, min(shp, key=lambda r: r["dev"]["loss_trunc"]), R,
                            "relaxed: shape-ok only (strict convergence ignored), min dev")
    (Y3.OUT / f"selection_{variant}.json").write_text(json.dumps(dict(
        variant=variant, timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
        selection={str(b): v for b, v in sel.items()}), indent=1, default=float))
    return sel


def _refit_task(task):
    b, cfg = task
    f = Y3.CACHE / f"{b}_{Y3.cfg_key(cfg)}.npz"
    if f.exists():
        return f"[refit] body{b} {Y3.cfg_key(cfg)} cached"
    res, val, V, info, hist = Y3.fit_body(b, cfg, return_V=True)
    np.savez(f, V=V, meta=json.dumps(dict(res=res, info=info), default=float))
    return (f"[refit] body{b} {res['key']} dev_loss={res['dev']['loss_trunc']:.6f} conv={res['converged_strict']} "
            f"t={res['time_s']:.0f}s")


def refit():
    tasks = []
    for b in Y3.BODY_IDS:
        R = _grid(b)
        if b == TR:
            shp = [r for r in R if "error" not in r and r["shape_ok"]]
            tasks += [(b, dict(model="rigid")), (b, min(shp, key=lambda r: r["dev"]["loss_trunc"])["cfg"])]
        else:
            ok = [r for r in R if "error" not in r and r["converged_strict"] and r["shape_ok"]]
            tasks.append((b, min(ok, key=lambda r: r["dev"]["loss_trunc"])["cfg"]))
    Y3.CACHE.mkdir(parents=True, exist_ok=True)
    Y3._patch()
    with mp.get_context("spawn").Pool(len(tasks), initializer=Y3._init_worker) as pool:
        for line in pool.imap_unordered(_refit_task, tasks):
            print(line, flush=True)


def diag(n_last=200):
    Y3._init_worker()
    shp = [r for r in _grid(TR) if "error" not in r and r["shape_ok"]]
    cfg = min(shp, key=lambda r: r["dev"]["loss_trunc"])["cfg"]
    Y3.SCHED = ((0.75, 15), (0.5, n_last))
    res, val, V, info, hist = Y3.fit_body(TR, cfg, return_V=True)
    tail = [dict(it=h.get("it"), d_max=h["d_max"], disp_rms=h["disp_rms"], rmse=h.get("rmse")) for h in hist[-40:]]
    out = dict(cfg=cfg, schedule=Y3.SCHED, converged_strict=res["converged_strict"], iterations=res["iterations"],
               dev=res["dev"], val=val, shape=res["shape"], shape_ok=res["shape_ok"], time_s=res["time_s"],
               disp_rms_first_below_1um=next((h.get("it") for h in hist if h["d_max"] == 0.5 and h["disp_rms"] < 1e-3), None),
               history_tail=tail)
    (Y3.OUT / "diag_TR_longsched.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "history_tail"}, indent=1, default=float))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "refit":
        refit()
    elif cmd in ("A", "B"):
        exp = dict(A="Y3A_TRrigid_perbody_devsel", B="Y3B_TRnonstrict_perbody_devsel")[cmd]
        note = dict(A="v6 대체안 A: TEMPLE_R 비강체 후보 전부 엄격 수렴 미달 → TEMPLE_R 은 R12 자세(변형 없음). 사용자 채택 전.",
                    B="v6 대체안 B: TEMPLE_R 은 엄격 수렴 무시, 형상 일관성만으로 선택(수렴 미달). 사용자 채택 전.")[cmd]
        Y3.assemble(exp_id=exp, sel=selection(cmd), note=note)
    elif cmd == "diag":
        diag()
