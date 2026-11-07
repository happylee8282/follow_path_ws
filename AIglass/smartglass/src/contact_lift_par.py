"""R15 를 부품 3개 동시에 돌릴 때 쓰는 실행 파일 — contact_lift.py(또는 R15-Optimized)를 그대로 돌리고 기록 저장만 파일 잠금으로 감싼다.

부품마다 따로 띄운 프로세스가 같은 experiments 폴더의 index.jsonl(덧붙이기)·metrics_table(다시 쓰기)을 동시에 쓰지 않게 한다.
계산(풀이·시작점 3개 spawn 풀·선택)은 원본 그대로라 결과는 차례로 돌린 것과 같다. 잠금은 기록 저장 순간에만 걸린다.
사용 (src 에서): contact_lift.py 와 같은 환경변수 + SG_PAR_R15=opt(기본, contact_lift_opt.py)|orig  python contact_lift_par.py
"""
from __future__ import annotations

import fcntl
import os

os.environ.setdefault("OPENBLAS_THREAD_TIMEOUT", "4")   # numpy import 전에 — 쉬는 BLAS 스레드의 바쁜 대기만 짧게 (계산 그대로, spawn 자식도 물려받음)

import expt  # noqa: E402

_record = expt.record


def _locked_record(*a, **k):
    with open(expt.EXP_DIR / ".record.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        return _record(*a, **k)


expt.record = _locked_record          # contact_lift_opt 가 import 될 때 이것을 원본 record 로 잡아 감싼다
if os.environ.get("SG_PAR_R15", "opt") == "opt":
    import contact_lift_opt  # noqa: F401  (F1–F4 적용; spawn 작업 프로세스도 이 파일을 __mp_main__ 으로 import 해 같이 적용)
import contact_lift as cl  # noqa: E402

if __name__ == "__main__":
    print(f"[contact_lift_par] {cl.EXP_ID} ({os.environ.get('SG_PAR_R15', 'opt')})", flush=True)
    cl.run()
