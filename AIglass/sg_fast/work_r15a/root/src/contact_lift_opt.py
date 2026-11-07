"""R15-Optimized: R15(contact_lift.py)와 결과가 비트 단위로 같고 중복 계산만 없앤 판 (사용자 요청 2026-11-01).

근거: results/r15_speed_review/README.md 의 F1–F4. contact_lift.py·contact_rigid.py 원본은 바꾸지 않는다. 이 모듈을 import 하면
(주 프로세스, spawn 작업 프로세스 모두) 아래 넷을 덮어쓴다. 풀이 코드(_model_step·solve·fit_start·run)는 원본 그대로 쓴다.
  F1 LiftBody.scene(c): 같은 c 의 변형 메시 장면을 재사용하고, 같은 질의점의 최근접점 결과를 재사용한다.
     → 줄 탐색에서 채택된 (T, c)의 데이터 최근접을 다음 반복 _model_step 이 다시 계산하지 않는다.
  F2 LiftBody.cons: 같은 (T, c, 제약 표본 수)의 결과를 재사용한다(채택점 viol → 다음 반복 cons). 절단 표본을 더하면 키가 바뀐다.
  F3 LiftBody.face_check: 같은 (T, c, 제약 표본 수)의 결과를 재사용한다(fit_start 가 절단 루프 뒤 같은 자세로 다시 부름).
  F4 contact_rigid.design_allowance: 입력 앞부분이 직전 입력과 같으면 그 몫을 재사용한다(점별 계산).
     → face_scan 이 거친 표본 허용을 두 번 계산하던 것.
사용 (src 에서): contact_lift.py 와 같은 환경변수(SG_SERIES, SG_LIFT_BODY, SG_LIFT_BASE, SG_LIFT_H, SG_LIFT_LAMB, SG_LIFT_SPARSE).
  실험 ID 기본값은 R15 기본 ID 의 앞 토큰에 'opt' 를 붙인다: R15_lift_CR_h15_lb1 → R15opt_lift_CR_h15_lb1, (SG_LIFT_BODY=2) → R15opt_lift_CR_h15_lb1_b2.
  SG_LIFT_EXP 를 주면 그 이름을 쓴다.
  SG_SERIES=<s> [SG_LIFT_BODY=2] [SG_LIFT_BASE=R12_piecewise_tukey_multistart] ../.venv/bin/python contact_lift_opt.py [run|smoke <start>]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

import contact_lift as cl
import contact_rigid as cr
import expt

IMPL = "R15-Optimized (contact_lift_opt.py: F1–F4 중복 계산 재사용, 풀이는 contact_lift.py 그대로 → R15 와 비트 동일)"


class _CachedRaycast:
    """RaycastingScene 감싸기: 같은 질의점(float32 바이트)의 compute_closest_points 결과를 재사용 (F1)."""

    def __init__(self, scene):
        self._s, self._key, self._out = scene, None, None

    def compute_closest_points(self, q):
        k = q.numpy().tobytes()
        if k != self._key:
            self._key, self._out = k, self._s.compute_closest_points(q)
        return self._out

    def __getattr__(self, name):
        return getattr(self._s, name)


def _key(body, T, c):
    return T.tobytes(), c.tobytes(), len(body.P_all)


def _scene(self, c):
    k = c.tobytes()
    hit = getattr(self, "_opt_scene", None)
    if hit is not None and hit[0] == k:
        return hit[1]
    sc = _ORIG["scene"](self, c)
    sc.scene = _CachedRaycast(sc.scene)
    self._opt_scene = (k, sc)
    return sc


def _memo(name, attr):
    def wrapped(self, T, c):
        k = _key(self, T, c)
        hit = getattr(self, attr, None)
        if hit is not None and hit[0] == k:
            return hit[1]
        out = _ORIG[name](self, T, c)
        setattr(self, attr, (k, out))
        return out
    wrapped.__name__ = name
    return wrapped


_DA_LAST = {}


def _design_allowance(V):
    V = np.asarray(V)
    last = _DA_LAST.get("v")
    n = 0 if last is None else len(last[0])
    if n and len(V) >= n and np.array_equal(V[:n], last[0]):
        if len(V) == n:
            return last[1].copy(), last[2]
        a_rest, ov_rest = _ORIG["design_allowance"](V[n:])
        a, ov = np.r_[last[1], a_rest], max(last[2], ov_rest)
    else:
        a, ov = _ORIG["design_allowance"](V)
    _DA_LAST["v"] = (V.copy(), a.copy(), ov)
    return a, ov


def _record(exp_id, feature, algorithm, params, *args, **kw):
    return _ORIG["record"](exp_id, feature, f"[R15-Optimized] {algorithm}", dict(params, implementation=IMPL), *args, **kw)


def _init():
    _ORIG["_init"]()


def apply():
    """덮어쓰기(한 프로세스에 한 번). spawn 작업 프로세스는 Pool initializer(_init, 이 모듈 소속)를 풀 때 이 모듈을 import 해 적용된다."""
    if getattr(cl, "_R15OPT", False):
        return
    _ORIG.update(scene=cl.LiftBody.scene, cons=cl.LiftBody.cons, face_check=cl.LiftBody.face_check,
                 design_allowance=cr.design_allowance, record=expt.record, _init=cr._init)
    cl.LiftBody.scene = _scene
    cl.LiftBody.cons = _memo("cons", "_opt_cons")
    cl.LiftBody.face_check = _memo("face_check", "_opt_fc")
    cr.design_allowance = _design_allowance
    expt.record = _record          # run() 이 함수 안에서 `from expt import record` 하므로 기록에 구현 표시가 붙는다
    cr._init = _init               # run() 의 Pool(initializer=cr._init) → 작업 프로세스가 이 모듈을 import
    if "SG_LIFT_EXP" not in os.environ:
        head, rest = cl.EXP_ID.split("_", 1)
        cl.EXP_ID = f"{head}opt_{rest}"
    cl._R15OPT = True


_ORIG = {}
apply()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    print(f"[{cl.EXP_ID}] {IMPL}", flush=True)
    if mode == "run":
        cl.run()
    elif mode == "smoke":
        cr._init()
        tag = sys.argv[2] if len(sys.argv) > 2 else "R12"
        _, _, _, ev = cl.fit_start(tag)
        print(json.dumps({k: v for k, v in ev.items() if k not in ("shape",)}, ensure_ascii=False, default=float)[:2500])
