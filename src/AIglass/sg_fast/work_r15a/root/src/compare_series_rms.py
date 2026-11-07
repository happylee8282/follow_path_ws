"""같은 촬영을 다른 설정 시리즈로 정합한 결과의 오차 비교표 (사용자 요청 2026-10-29: 새 촬영을 v7·v8 설정 둘 다로 정합해 RMS 비교).

지표는 각 실험 record.json 의 고정 평가 집합 값이다. 필터 시리즈(v8 설정)의 record `metrics` 는 필터 적용 점 기준이라,
필터 없는 시리즈와 같은 점으로 비교하려고 기본은 원본 PCD 기준(`metrics_rawpcd`, 없으면 `metrics`)을 쓴다.
열: RMSE = 대응점(|p2pl| ≤ 0.3 mm) p2pl RMS, RMS = 평가점 전체 p2pl RMS(rmse_p2pl_all), 비율 = 대응점 비율, 최대 = 최대 p2s.
주의: 두 시리즈의 평가 집합(분할·센서 유효점)은 센서 반경(0.6 / 0.53 mm)이 달라 점 집합이 조금 다르다 (n 열).
출력: <out>/compare_rms.{md,json}
사용 (src 에서): ../.venv/bin/python compare_series_rms.py <out 폴더> v10:'v8 설정' v11:'v7 설정' [--bodies COVER_REAR,TEMPLE_L,TEMPLE_R]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from common import RESULTS

STAGES = (("R12", "R12_piecewise_tukey_multistart"), ("R14b", "R14b_contact_rigid_face"), ("R15 (최종)", "R15_lift_CR_h15_lb1"))
GROUPS = ("product_all", "product_val", "rim_all", "rim_val")


def row(m):
    return dict(rmse=m["rmse_p2pl"], rms=m.get("rmse_p2pl_all"), ratio=m["ratio"], max=m["max_p2s_all"], n=m["n_eval"])


def main(out, specs, bodies):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = {}
    for spec in specs:
        s, _, lab = spec.partition(":")
        data[s] = dict(label=lab or s, stages={})
        for st, exp in STAGES:
            rec = json.loads((RESULTS / f"experiments_{s}" / exp / "record.json").read_text())
            m = rec.get("metrics_rawpcd") or rec["metrics"]
            keys = list(GROUPS) + [f"body_{b}" for b in bodies] + [f"body_{b}_rim" for b in bodies]
            data[s]["stages"][st] = dict(exp=exp, pcd_filter=rec.get("pcd_filter"), pcd=rec["inputs"]["pcd"],
                                         basis="raw PCD" if rec.get("metrics_rawpcd") or not rec.get("pcd_filter") else "filtered",
                                         converged=rec.get("converged"), metrics={k: row(m[k]) for k in keys if k in m},
                                         metrics_filtered={k: row(rec["metrics"][k]) for k in keys if k in rec["metrics"]}
                                         if rec.get("pcd_filter") else None)
    title = ", ".join(f"{s} ({d['label']})" for s, d in data.items())
    L = [f"# 오차 비교 — {title}", "",
         f"촬영: {next(iter(data.values()))['stages']['R12']['pcd']}. 지표 = 고정 평가 집합, **원본 PCD 기준**(필터 시리즈도 같은 변환으로 원본 점에서 다시 잰 값), 단위 mm.",
         "RMSE = 대응점(0.3 mm 이내) p2pl, RMS = 평가점 전체 p2pl, 비율 = 대응점 비율, 최대 = 최대 p2s. 굵게 = 행에서 더 작은 RMSE·RMS / 더 큰 비율.", ""]
    names = {"product_all": "제품 전체", "product_val": "제품 val", "rim_all": "테두리 전체", "rim_val": "테두리 val"}
    names.update({f"body_{b}": b for b in bodies})
    names.update({f"body_{b}_rim": f"{b} 테두리" for b in bodies})
    ser = list(data)
    for st, _ in STAGES:
        L += [f"## {st}", "", "| 영역 | " + " | ".join(f"{s} RMSE | {s} RMS | {s} 비율 | {s} 최대 | {s} n" for s in ser) + " |",
              "|---|" + "---:|" * (5 * len(ser))]
        for k, nm in names.items():
            vals = [data[s]["stages"][st]["metrics"].get(k) for s in ser]
            if any(v is None for v in vals):
                continue
            best = {f: (min if f != "ratio" else max)(v[f] for v in vals) for f in ("rmse", "rms", "ratio")}
            cells = []
            for v in vals:
                c = []
                for f, p in (("rmse", 4), ("rms", 4), ("ratio", 3), ("max", 2)):
                    t = f"{v[f]:.{p}f}"
                    c.append(f"**{t}**" if f in best and len(ser) > 1 and abs(v[f] - best[f]) < 1e-12 else t)
                c.append(f"{v['n']:,}")
                cells += c
            L.append(f"| {nm} | " + " | ".join(cells) + " |")
        L.append("")
    (out / "compare_rms.md").write_text("\n".join(L))
    (out / "compare_rms.json").write_text(json.dumps(data, ensure_ascii=False, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    args = sys.argv[1:]
    bodies = ("COVER_REAR", "TEMPLE_L", "TEMPLE_R")
    if "--bodies" in args:
        i = args.index("--bodies")
        bodies = tuple(args[i + 1].split(","))
        args = args[:i] + args[i + 2:]
    main(args[0], args[1:], bodies)
