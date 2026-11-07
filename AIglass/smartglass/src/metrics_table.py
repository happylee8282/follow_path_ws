"""실험 지표 표: 완료된 실험 폴더(record.json + residuals.npz)를 모아 CSV/Markdown 표로 저장.

값은 record.json 의 metrics 를 그대로 옮긴다 (RMSE·최대오차 소수 4자리, 비율 소수 3자리).
  RMSE      = 대응점(p2s <= 0.3 mm) point-to-plane RMSE (rmse_p2pl)
  대응점비율 = 대응점 수 / 고정 평가 집합 크기 (ratio)
  최대오차   = 고정 평가 집합 전체의 point-to-surface 최대값 (max_p2s_all;
              max_abs_p2pl 은 정의상 0.3 상한이라 정보가 없어 사용하지 않음)
  dev_목적함수 = dev 분할(split==0) product 점의 mean(min(p2pl², 0.3²)), p2s>0.3 인 점은 0.3²
              (residuals.npz + eval_sets.npz 에서 계산)

다른 실험 프로세스가 동시에 폴더를 추가하므로 읽기 전용으로만 접근하고, 쓰다 만 폴더는 건너뛴다.
CLI: SG_SERIES=v2 ../.venv/bin/python metrics_table.py
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from common import rdir

TAU = 0.3  # evaluate.TAU 와 동일 (evaluate 는 scene/CAD 를 import 하므로 여기서는 상수만 사용)
SETS = ("product_all", "product_val", "rim_all", "rim_val")
UNF_SETS = ("product_all_unfiltered", "rim_all_unfiltered")
TOPVIEW = "topview_heatmap.png"

COLUMNS = (["exp_id", "알고리즘", "수렴", "형상일관성", "합격"]
           + [f"{s} {c}" for s in SETS for c in ("RMSE(mm)", "대응점비율", "최대오차(mm)", "대응점수")]
           + [f"{s} {c}" for s in UNF_SETS for c in ("RMSE(mm)", "대응점비율")]
           + ["dev_목적함수", "topview 이미지"])
TEXT_COLS = {"exp_id", "알고리즘", "수렴", "형상일관성", "합격", "topview 이미지"}


def _num(v, nd):
    if v is None or isinstance(v, bool):
        return "-"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "-"
    return "-" if not math.isfinite(f) else f"{f:.{nd}f}"


def _int(v):
    try:
        return str(int(v))
    except (TypeError, ValueError):
        return "-"


def _flag(v):
    return "-" if v is None else ("O" if bool(v) else "X")


def _index_order(exp_root: Path) -> dict:
    """index.jsonl 최초 등장 순서. 쓰는 중인 마지막 줄 등 깨진 줄은 무시."""
    order = {}
    try:
        with open(exp_root / "index.jsonl", encoding="utf-8") as f:
            for line in f:
                try:
                    eid = json.loads(line).get("exp_id")
                except (ValueError, AttributeError):
                    continue
                if eid and eid not in order:
                    order[eid] = len(order)
    except OSError:
        pass
    return order


def _dev_objective(res_path: Path, split: np.ndarray) -> float:
    with np.load(res_path) as z:
        idx, p2pl, p2s = z["idx"], z["p2pl"].astype(np.float64), z["p2s"].astype(np.float64)
    dev = split[idx] == 0
    if not dev.any():
        return float("nan")
    loss = np.where(p2s[dev] <= TAU, np.minimum(p2pl[dev] ** 2, TAU ** 2), TAU ** 2)
    return float(loss.mean())


def _is_rigid(eid):
    return eid[:1] in ("R", "P") and not eid.startswith("REPRO_")


def _is_nonrigid(eid):
    return eid[:1] in ("N", "D", "C") and not eid.startswith(("REPRO_", "N_test"))


def collect(exp_root: Path) -> list[dict]:
    split = np.load(rdir("f002") / "eval_sets.npz")["split"]
    order = _index_order(exp_root)
    rows = []
    for d in exp_root.iterdir():
        if not d.is_dir() or not all((d / f).is_file() for f in ("record.json", "residuals.npz", "transforms.npz")):
            continue
        try:
            rec = json.loads((d / "record.json").read_text(encoding="utf-8"))
            dev_obj = _dev_objective(d / "residuals.npz", split)
        except Exception:  # 쓰는 중인 파일 (부분 JSON / 잘린 zip 등)
            continue
        m = rec.get("metrics") or {}
        eid = rec.get("exp_id") or d.name
        row = {"exp_id": eid, "알고리즘": str(rec.get("algorithm", "-")), "수렴": _flag(rec.get("converged")),
               "형상일관성": _flag(rec.get("shape_consistency")), "합격": _flag(rec.get("pass_all"))}
        for s in SETS:
            st = m.get(s) or {}
            row[f"{s} RMSE(mm)"] = _num(st.get("rmse_p2pl"), 4)
            row[f"{s} 대응점비율"] = _num(st.get("ratio"), 3)
            row[f"{s} 최대오차(mm)"] = _num(st.get("max_p2s_all"), 4)
            row[f"{s} 대응점수"] = _int(st.get("n_corr"))
        for s in UNF_SETS:
            st = m.get(s) or {}
            row[f"{s} RMSE(mm)"] = _num(st.get("rmse_p2pl"), 4)
            row[f"{s} 대응점비율"] = _num(st.get("ratio"), 3)
        row["dev_목적함수"] = _num(dev_obj, 6)
        row["topview 이미지"] = f"{d.name}/{TOPVIEW}" if (d / TOPVIEW).is_file() else "-"
        key = (0, order[eid], "") if eid in order else (1, 0, f"{rec.get('timestamp', '')}|{eid}")
        rows.append(dict(row=row, key=key, dev_obj=dev_obj, eligible=bool(rec.get("converged")) and bool(rec.get("shape_consistency")),
                         dir=d.name))
    rows.sort(key=lambda r: r["key"])
    for group, pred in (("강체", _is_rigid), ("비강체", _is_nonrigid)):
        cands = [r for r in rows if pred(r["row"]["exp_id"]) and r["eligible"] and math.isfinite(r["dev_obj"])]
        if cands:
            min(cands, key=lambda r: r["dev_obj"])["star"] = group
    return rows


def _atomic_write(path: Path, text: str, encoding: str):
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _md_cell(s: str) -> str:
    return s.replace("|", "\\|")


def write_table(exp_root=None) -> tuple[Path, Path]:
    """exp_root(기본 rdir('experiments')) 아래 완료 실험을 모아 metrics_table.csv / metrics_table.md 저장."""
    exp_root = Path(exp_root) if exp_root is not None else rdir("experiments")
    rows = collect(exp_root)

    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\r\n")
    w.writerow(COLUMNS)
    for r in rows:
        w.writerow([r["row"][c] for c in COLUMNS])
    csv_path = exp_root / "metrics_table.csv"
    _atomic_write(csv_path, buf.getvalue(), "utf-8-sig")

    stars = {r["row"]["exp_id"]: r["star"] for r in rows if "star" in r}
    lines = [f"# 실험 지표 표 ({exp_root.name})", "",
             f"생성: {time.strftime('%Y-%m-%d %H:%M:%S')} · 실험 {len(rows)}개 (record.json + residuals.npz 가 있는 완료 실험, "
             "실패 실험 포함) · 순서: index.jsonl 최초 등록 순", "",
             "범례", "",
             "- RMSE = 대응점(p2s ≤ 0.3 mm) point-to-plane RMSE (mm)",
             "- 대응점비율 = 대응점 수 / 고정 평가 집합 크기",
             "- 최대오차 = 고정 평가 집합 전체의 point-to-surface 최대값 (mm, 대응점 없음 포함)",
             "- 목표: RMSE ≤ 0.1 mm · 대응점비율 ≥ 0.9 (product·rim 각각 all·val, 필터 적용·미적용(unfiltered) 모두) + 수렴 + 형상 일관성 → 합격",
             "- dev_목적함수 = dev 분할 product 점의 mean(min(p2pl², 0.3²)) (mm², p2s > 0.3 인 점은 0.3²)",
             "- ★ = 수렴·형상 일관성을 만족한 실험 중 dev_목적함수 최소 (강체: R*·P*, 비강체: N*·D*·C*; REPRO_*·N_test* 제외)",
             "- 수렴/형상일관성/합격: O = 예, X = 아니오", ""]
    if stars:
        lines += ["선정: " + " · ".join(f"★ {g} = {e}" for e, g in stars.items()), ""]
    lines.append("| " + " | ".join(COLUMNS) + " |")
    lines.append("|" + "|".join(":---" if c in TEXT_COLS else "---:" for c in COLUMNS) + "|")
    for r in rows:
        cells = []
        for c in COLUMNS:
            v = r["row"][c]
            if c == "exp_id" and "star" in r:
                v = f"★ {v}"
            elif c == "topview 이미지" and v != "-":
                v = f"[{v}]({v})"
            cells.append(_md_cell(v))
        lines.append("| " + " | ".join(cells) + " |")
    md_path = exp_root / "metrics_table.md"
    _atomic_write(md_path, "\n".join(lines) + "\n", "utf-8")
    return csv_path, md_path


if __name__ == "__main__":
    t0 = time.time()
    csv_path, md_path = write_table()
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        n = sum(1 for _ in csv.reader(f)) - 1
    print(f"{csv_path}\n{md_path}\nrows={n} ({time.time() - t0:.1f}s)")
