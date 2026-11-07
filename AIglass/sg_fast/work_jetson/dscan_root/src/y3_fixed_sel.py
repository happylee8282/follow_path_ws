"""Y3 고정 선택 재사용: 다른 시리즈에서 고른 body 별 비강체 설정(selection json)을 현재 시리즈에 그대로 적합·기록한다.

용도: 평가 집합만 바뀐 시리즈(예: v7 = v6 + 자석 라벨)에서 설정 선택을 다시 하지 않고 변경 효과만 비교.
격자 재선택(round4_Y3.py all)이 아니므로 기록 note 에 원본 selection 경로를 남긴다. repro 의 grid_dev_loss 는 원본 시리즈 값이다.
사용 (src 에서): SG_SERIES=v7 SG_RIGID_INIT=R12_piecewise_tukey_multistart ../.venv/bin/python y3_fixed_sel.py <selection.json> <EXP_ID>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import round4_Y3 as Y3

if __name__ == "__main__":
    src = Path(sys.argv[1]).resolve()
    doc = json.loads(src.read_text())
    sel = {int(b): v for b, v in doc["selection"].items()}
    Y3.OUT.mkdir(parents=True, exist_ok=True)
    Y3.CACHE.mkdir(parents=True, exist_ok=True)
    Y3.assemble(exp_id=sys.argv[2], sel=sel,
                note=f"고정 선택 재사용: {src.relative_to(Y3.ROOT)} (variant {doc.get('variant')}). 이 시리즈에서 격자 재선택하지 않음.")
