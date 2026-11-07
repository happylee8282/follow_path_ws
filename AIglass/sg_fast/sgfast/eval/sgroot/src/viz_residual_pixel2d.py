"""정합 오차의 카메라 픽셀 격자 2D 지도 (사용자 요청 2026-10-28: E1_1028_1626.pcd 정합 결과를 2D 로).

이미 저장된 실험 결과(<EXP>/residuals.npz, record.json)만 읽는다. 정합·평가를 다시 하지 않는다.
픽셀 격자는 원본 PCD 순서에서 복원한다(pixgrid.pixel_grid, viz_pcd_file_2d 와 같은 방향: 세로 = 행, 가로 = 열).
 - 왼쪽: 오차 크기. 대응점(p2s<=0.3)은 |p2pl|, 대응점 없음은 빨강 (viz_topview / viz_heatmap2d 와 같은 색 규칙)
 - 오른쪽: 부호 있는 오차 p2pl (CAD 법선 방향, ±0.3 mm), 대응점 없음은 검정
 - 회색 = 제품 평가 집합 밖(지그·센서 무효점), 흰색 = 빈 픽셀. ◯ = 최대 오차(p2s) 위치
지표는 record.json 값을 그대로 쓴다: RMSE = 대응점 |p2pl| RMS, RMS(전체) = 모든 평가점 p2pl RMS, 최대 = 모든 평가점 p2s 최대.
출력: rdir("f006")/viz/pixel2d/<EXP>_pixel2d.png
사용 (src 에서): SG_SERIES=v6 ../.venv/bin/python viz_residual_pixel2d.py R12_piecewise_tukey_multistart [Y3_perbody_devsel_trunc ...]
"""
from __future__ import annotations

import json
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from common import PCD_PATH, SERIES, load_pcd, rdir  # noqa: E402
from pixgrid import pixel_grid  # noqa: E402

plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
TAU = 0.3
EXP_DIR = rdir("experiments")
OUT = rdir("f006") / "viz" / "pixel2d"
ERR_CMAP = LinearSegmentedColormap.from_list(
    "err_g_y_o_r", [(0.0, "#1a9850"), (1 / 3, "#fee08b"), (2 / 3, "#fc8d59"), (1.0, "#d73027")], N=256)
SGN_CMAP = plt.get_cmap("RdBu_r")


def rgba_layer(shape, rows, cols, rgba):
    img = np.zeros(shape + (4,))
    img[rows, cols] = rgba
    return img


def stats_lines(rec):
    """필터 PCD 로 평가한 실험(v3/v4)은 같은 변환의 원본 PCD 지표(metrics_rawpcd)도 함께 적는다. 지도는 필터 좌표 잔차."""
    sets = [("", rec["metrics"])]
    if rec.get("pcd_filter") and rec.get("metrics_rawpcd"):
        sets = [(f"[{rec['pcd_filter']} 필터 좌표 = 지도] ", rec["metrics"]), ("[원본 PCD 좌표] ", rec["metrics_rawpcd"])]
    out = []
    for tag, m in sets:
        for k, nm in [("product_all", "제품 전체"), ("product_val", "제품 val"), ("rim_all", "테두리 전체"), ("rim_val", "테두리 val")]:
            x = m[k]
            out.append(f"{tag}{nm:<6} RMSE {x['rmse_p2pl']:.4f} | 대응 {x['ratio']:.3f} | RMS(전체) {x['rmse_p2pl_all']:.3f} | "
                       f"최대 {x['max_p2s_all']:.2f} mm  (n={x['n_eval']:,})")
    return out


def render(exp, P, row, col, info):
    rec = json.loads((EXP_DIR / exp / "record.json").read_text())
    R = np.load(EXP_DIR / exp / "residuals.npz")
    idx, p2pl, p2s = R["idx"], R["p2pl"].astype(float), R["p2s"].astype(float)
    corr = p2s <= TAU
    shape = (info["n_rows"], info["n_cols"])
    r, c = row[idx], col[idx]

    # 배경: 모든 측정 픽셀 회색(깊이 음영), 빈 픽셀 흰색
    Z = np.full(shape, np.nan)
    Z[row, col] = P[:, 2]
    lo, hi = np.nanpercentile(Z, [1, 99.5])
    bg = np.ones(shape + (3,))
    g = 0.93 - 0.18 * np.clip((Z - lo) / (hi - lo), 0, 1)
    bg[np.isfinite(Z)] = np.repeat(g[np.isfinite(Z)][:, None], 3, 1)

    # 제품 영역 bbox (+여백)
    pad = 25
    r0, r1 = max(0, r.min() - pad), min(shape[0], r.max() + pad)
    c0, c1 = max(0, c.min() - pad), min(shape[1], c.max() + pad)

    kmax = int(np.argmax(p2s))
    fig, axes = plt.subplots(1, 2, figsize=(21, 11.8), constrained_layout=True)
    # 왼쪽: 오차 크기
    val = np.where(corr, np.minimum(np.abs(p2pl), TAU), TAU)
    rgba = ERR_CMAP(Normalize(0, TAU)(val))
    axes[0].imshow(bg, interpolation="nearest")
    axes[0].imshow(rgba_layer(shape, r, c, rgba), interpolation="nearest")
    # 오른쪽: 부호 오차
    rgba2 = SGN_CMAP(Normalize(-TAU, TAU)(np.clip(p2pl, -TAU, TAU)))
    rgba2[~corr] = (0.05, 0.05, 0.05, 1.0)
    axes[1].imshow(bg, interpolation="nearest")
    axes[1].imshow(rgba_layer(shape, r, c, rgba2), interpolation="nearest")

    for ax in axes:
        ax.set_xlim(c0, c1); ax.set_ylim(r1, r0)
        ax.set_xlabel("열 (col)"); ax.set_ylabel("행 (row)")
        ax.plot(c[kmax], r[kmax], "o", ms=26, mfc="none", mec="#7b00c4", mew=3)
        ax.annotate(f"최대 {p2s[kmax]:.2f} mm", (c[kmax], r[kmax]), xytext=(18, -22), textcoords="offset points",
                    fontsize=14, color="#7b00c4")
    axes[0].set_title("오차 크기: 대응점 |p2pl| (0 녹 → 0.1 노 → 0.2 주 → 0.3 빨), 대응점 없음(p2s>0.3) = 빨강", fontsize=14)
    axes[1].set_title("부호 오차 p2pl (CAD 법선 방향, 파랑 −0.3 ↔ 빨강 +0.3 mm), 대응점 없음 = 검정", fontsize=14)
    cb = fig.colorbar(plt.cm.ScalarMappable(Normalize(0, TAU), ERR_CMAP), ax=axes[0], shrink=0.55, pad=0.01, extend="max")
    cb.set_ticks([0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3])
    cb.set_ticklabels(["0", "0.05", "목표 0.1", "0.15", "0.2", "0.25", "≥0.3 / 대응 없음"])
    cb.ax.axhline(0.1, color="k", lw=2.5)
    cb.set_label("mm")
    cb2 = fig.colorbar(plt.cm.ScalarMappable(Normalize(-TAU, TAU), SGN_CMAP), ax=axes[1], shrink=0.55, pad=0.01, extend="both")
    cb2.set_label("p2pl (mm)")
    fig.legend(handles=[Patch(color="0.82", label="제품 평가 집합 밖 (지그·무효점)"), Patch(facecolor="white", edgecolor="0.5", label="빈 픽셀"),
                        plt.Line2D([], [], marker="o", ls="", ms=14, mfc="none", mec="#7b00c4", mew=2.5, label="최대 오차 위치")],
               loc="lower center", ncol=3, fontsize=13, frameon=False, bbox_to_anchor=(0.5, -0.02))
    ninfo = (f"{PCD_PATH.name}  |  {exp}  |  시리즈 {SERIES}  |  {info['n_rows']}행 × {info['n_cols']}열 카메라 픽셀 격자  |  "
             f"수렴 {rec['converged']}, 형상 일관성 {rec['shape_consistency'] if not isinstance(rec['shape_consistency'], dict) else rec['shape_consistency'].get('ok')}")
    fig.suptitle(ninfo + "\n" + "\n".join(stats_lines(rec)), fontsize=13.5, family=["AppleGothic", "DejaVu Sans Mono"], x=0.5, ha="center")
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{exp}_pixel2d.png"
    fig.savefig(f, dpi=90, bbox_inches="tight")
    plt.close(fig)
    body_names = {1: "COVER_REAR", 2: "TEMPLE_L", 3: "TEMPLE_R", 4: "SPK_R", 5: "SPK_L"}
    print(f"{exp}: max p2s {p2s[kmax]:.3f} mm at row {r[kmax]} col {c[kmax]} body {body_names.get(int(R['body'][kmax]))} -> {f}")
    return f


def main():
    P = load_pcd()
    row, col, info = pixel_grid(P)
    for exp in sys.argv[1:]:
        render(exp, P, row, col, info)


if __name__ == "__main__":
    main()
