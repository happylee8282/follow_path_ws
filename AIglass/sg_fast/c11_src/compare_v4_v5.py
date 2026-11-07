"""정합 오차 비교: 기존 PCD(v4) vs 신규 PCD(v5) — 같은 기준 CAD(1028_1), 같은 절차(분할 → R12 → Y3 격자 선택).

입력(읽기 전용): results/experiments_v{4,5}/<EXP>/record.json, topview_heatmap.png,
                results/f007_diag/boundary_cause/v{4,5}/summary.json (있으면), results/f000_v5/projection/pcd_resolution_compare.json
출력: results/compare_v4_v5/{compare.md, compare.json, topview_R12.png, topview_Y3.png}
사용 (src 에서): ../.venv/bin/python compare_v4_v5.py
"""
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import RESULTS  # noqa: E402

plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = RESULTS / "compare_v4_v5"
OUT.mkdir(parents=True, exist_ok=True)
SER = {"v4": "기존 PCD (zivid_20261027_115940, guided1.0)", "v5": "신규 PCD (1027_median7_2230, 원본)"}
EXPS = {"R12": "R12_piecewise_tukey_multistart", "Y3": "Y3_perbody_devsel_trunc"}
KEYS = ("product_all", "product_val", "rim_all", "rim_val", "product_all_unfiltered", "product_val_unfiltered",
        "rim_val_unfiltered")
BODIES = ("COVER_REAR", "TEMPLE_L", "TEMPLE_R", "SPK_R", "SPK_L")


def load(series, exp):
    f = RESULTS / f"experiments_{series}" / EXPS[exp] / "record.json"
    return json.loads(f.read_text()) if f.exists() else None


def main():
    res = {}
    lines = ["# 정합 오차 비교 — 기존 PCD(v4) vs 신규 PCD(v5)", "",
             "- 기준 CAD: `BONDING_FIXING_JIG_1028_1.step` (두 시리즈 공통). 절차: 분할 → R12(부품별 강체 다중 시작) → Y3(부품별 비강체 dev 선택).",
             "- v4 는 v3 사용자 결정에 따라 guided1.0 필터 PCD 로 정합·평가(원본 지표는 `원본` 열). v5 는 원본 PCD.",
             "- 각 칸: RMSE (mm) / 대응점 비율. 목표 RMSE ≤ 0.1, 비율 ≥ 0.9.", ""]
    for exp in EXPS:
        recs = {s: load(s, exp) for s in SER}
        if not all(recs.values()):
            lines += [f"## {exp}: 미완료 ({', '.join(s for s, r in recs.items() if not r)})", ""]
            continue
        lines += [f"## {exp} ({recs['v4']['algorithm']})", "",
                  "| 영역 | v4 기존 PCD | v4 원본 좌표 | v5 신규 PCD |", "|---|---|---|---|"]
        res[exp] = {}
        for k in KEYS:
            row = [k]
            for s in ("v4", "v5"):
                m = recs[s]["metrics"][k]
                row.append(f"{m.get('rmse_p2pl', np.nan):.4f} / {m['ratio']:.3f} (n={m['n_eval']:,})")
                if s == "v4":
                    mr = (recs[s].get("metrics_rawpcd") or {}).get(k)
                    row.append(f"{mr['rmse_p2pl']:.4f} / {mr['ratio']:.3f}" if mr else "-")
                res[exp].setdefault(s, {})[k] = dict(rmse=m.get("rmse_p2pl"), ratio=m["ratio"], n_eval=m["n_eval"],
                                                     max_p2s=m.get("max_p2s_all"))
            lines.append("| " + " | ".join(row) + " |")
        lines += ["", "| body (전체) | v4 | v5 |", "|---|---|---|"]
        for b in BODIES:
            c = [f"{recs[s]['metrics'][f'body_{b}'].get('rmse_p2pl', np.nan):.4f} / {recs[s]['metrics'][f'body_{b}']['ratio']:.3f}"
                 for s in ("v4", "v5")]
            lines.append(f"| {b} | {c[0]} | {c[1]} |")
            for s in ("v4", "v5"):
                mb = recs[s]["metrics"][f"body_{b}"]
                res[exp][s][f"body_{b}"] = dict(rmse=mb.get("rmse_p2pl"), ratio=mb["ratio"], n_eval=mb["n_eval"])
        lines += ["", f"- 수렴/형상 일관성: v4 {recs['v4']['converged']}/{recs['v4']['shape_consistency']}, "
                      f"v5 {recs['v5']['converged']}/{recs['v5']['shape_consistency']}", ""]
        fig, ax = plt.subplots(1, 2, figsize=(30, 18))
        for a, s in zip(ax, ("v4", "v5")):
            a.imshow(plt.imread(RESULTS / f"experiments_{s}" / EXPS[exp] / "topview_heatmap.png"))
            a.set_title(SER[s], fontsize=20)
            a.axis("off")
        plt.tight_layout()
        plt.savefig(OUT / f"topview_{exp}.png", dpi=60)
        plt.close()
    # 경계 거리 구간 (같은 정의: 빈 픽셀 ∪ 라벨 경계까지 mm)
    for s in SER:
        f = RESULTS / "f007_diag" / "boundary_cause" / s / "summary.json"
        if not f.exists():
            continue
        A = json.loads(f.read_text())["exps"]["Y3"]["A_type_x_distance"]["product_val"]
        res.setdefault("boundary", {})[s] = {k: dict(n=v.get("n"), rmse=v.get("rmse"), ratio=v.get("ratio"),
                                                    share=v.get("trunc_sq_share")) for k, v in A.items() if v.get("n")}
    if "boundary" in res and len(res["boundary"]) == 2:
        lines += ["## 경계 유형별 (Y3, 제품 val; 경계 = 빈 픽셀·라벨 경계 2 mm 안)", "",
                  "| 구분 | v4 RMSE / 비율 / 오차 비중 | v5 RMSE / 비율 / 오차 비중 |", "|---|---|---|"]
        for k in ("interior(d_bnd>=2)", "miss|<2", "fg|<2", "flush|<2"):
            c = []
            for s in ("v4", "v5"):
                v = res["boundary"][s].get(k)
                c.append(f"{v['rmse']:.4f} / {v['ratio']:.3f} / {100 * v['share']:.0f} % (n={v['n']:,})" if v else "-")
            lines.append(f"| {k} | {c[0]} | {c[1]} |")
        lines.append("")
    f = RESULTS / "f000_v5" / "projection" / "pcd_resolution_compare.json"
    if f.exists():
        r = json.loads(f.read_text())
        lines += ["## PCD 해상도", "", "| 항목 | 기존 | 신규 median7 |", "|---|---|---|"]
        for k in ("n_points", "grid_rows", "grid_cols", "pitch_mrad", "spacing_product_mm", "density_product_pts_per_mm2",
                  "n_product_valid", "missing_pixel_pct", "depth_noise_jig_median_mm"):
            lines.append(f"| {k} | {r['기존'][k]} | {r['신규 median7'][k]} |")
        lines.append("")
    (OUT / "compare.md").write_text("\n".join(lines))
    (OUT / "compare.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
