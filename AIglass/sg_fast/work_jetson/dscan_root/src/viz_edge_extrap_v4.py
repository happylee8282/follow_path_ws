"""viz_edge_extrap_v4 — 그림자 쪽 모서리 한 단면에서 'CAD 설계 형상 / 실측 PCD 점 / 안쪽 점 외삽'을 구분해 보여 주는 설명 그림 (시각화 전용).

사례: figA 와 같은 단면 (TEMPLE_L 왼쪽 끝, 픽셀 행 585, 열 262–296). R12 자세.
  - CAD 설계 형상: 같은 픽셀 행을 0.05 px 간격 광선으로 다시 raycast 한다 (edge_analysis_v4.render_full 과 같은 픽셀→광선
    4차 다항식, 같은 장면·자세). 정수 픽셀 위치에서 render_full.npz 의 ZCf 와 일치하는지 검사한다.
  - 실측 PCD 점: prep.npz 의 Zraw (원본 PCD)
  - 외삽: 첫 측정점에서 4–14 px 떨어진 안쪽 실측점의 1차 적합 (figA 와 같은 규칙)
CAD 를 쓰는 설명 그림이다. expt.record 를 호출하지 않는다.
출력: results/edge_prep/v4/cases/figD_cad_pcd_extrap.png, figD.json
실행: cd src && SG_SERIES=v4 SG_PCD_FILTER=guided1.0 ../.venv/bin/python viz_edge_extrap_v4.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy import ndimage

import edge_harness as eh

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

assert eh.SERIES == "v4", "SG_SERIES=v4 로 실행 (CAD_CACHE 가 v1 메쉬를 가리키지 않도록)"
plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
V4 = ROOT / "results/edge_prep/v4"
OUT = V4 / "cases"
OUT.mkdir(parents=True, exist_ok=True)

D = eh._prep_load()
F = np.load(V4 / "analysis/render_full.npz")
H, W = int(D["H"]), int(D["W"])
PIX = float(D["pixel_mm"])
Z, LAB, MEAS = D["Zraw"], D["eval_LAB"], D["IDX"] >= 0
ZCf, LRf = F["ZCf"], F["LRf"]
PROD = (LAB >= 1) & (LAB <= 5) & MEAS

ROW, C1, C2 = 585, 262, 296
STEP = 0.05


def _poly(r, c, deg=4):   # edge_analysis_v4._poly 와 동일
    rn = (np.asarray(r, float) - H / 2) / (H / 2)
    cn = (np.asarray(c, float) - W / 2) / (W / 2)
    return np.stack([rn ** p * cn ** q for p in range(deg + 1) for q in range(deg + 1 - p)], 1)


def raycast_row(row, cols):
    from cad_io import load_cached
    from evaluate import load_sets
    from expt import EXP_DIR
    from scene import CAD_CACHE, CadScene
    from segment import BODIES
    P = D["P_raw"]
    A = _poly(D["row"], D["col"])
    cu = np.linalg.lstsq(A, P[:, 0] / P[:, 2], rcond=None)[0]
    cv = np.linalg.lstsq(A, P[:, 1] / P[:, 2], rcond=None)[0]
    B = _poly(np.full(len(cols), row), cols)
    Dr = np.c_[B @ cu, B @ cv, np.ones(len(cols))]
    Dr /= np.linalg.norm(Dr, axis=1, keepdims=True)
    parts = load_cached(CAD_CACHE)
    S = load_sets()
    Tz = np.load(EXP_DIR / eh.R12 / "transforms.npz")
    scenes = [(0, CadScene(parts, groups=("jig",)), S["T_jig"]), (6, CadScene(parts, groups=("magnet",)), S["T_jig"])]
    scenes += [(b, CadScene(parts, groups=("product",), names=ns), Tz[f"T_WC_body{b}"]) for b, (_, ns) in BODIES.items()]
    t = np.full(len(Dr), np.inf)
    lab = np.full(len(Dr), -1)
    for code, sc, T in scenes:
        r = sc.raycast(np.tile(T[:3, 3], (len(Dr), 1)), Dr @ T[:3, :3].T)
        bt = r["hit"] & (r["t"] < t)
        t[bt] = r["t"][bt]
        lab[bt] = code
    return np.where(np.isfinite(t), t * Dr[:, 2], np.nan), lab


cf = np.arange(C1 - 0.5, C2 - 0.5 + 1e-9, STEP)
zf, lf = raycast_row(ROW, cf)
ci = np.arange(C1, C2)
on_px = np.isin(np.round(cf, 6), ci.astype(float))
chk = np.abs(zf[on_px] - ZCf[ROW, ci])
assert np.nanmax(chk) < 0.01 and np.all(lf[on_px] == LRf[ROW, ci]), f"촘촘한 raycast 가 render_full 과 다름: {np.nanmax(chk)}"

zm = np.where(MEAS[ROW, ci], Z[ROW, ci], np.nan)
first = int(np.argmax(np.isfinite(zm)))
REF = float(np.nanmedian(zm))
x_px = (ci - C1) * PIX
x_f = (cf - C1) * PIX
h_m = -(zm - REF)
h_c = -(zf - REF)
fit = np.arange(first + 4, first + 15)
edge = np.arange(first, first + 4)
p = np.polyfit(ci[fit], zm[fit], 1)
ext_cols = np.arange(C1 - 0.5, ci[fit[-1]] + 0.01, STEP)
h_ext = -(np.polyval(p, ext_cols) - REF)
x_ext = (ext_cols - C1) * PIX
h_ext_edge = -(np.polyval(p, ci[edge]) - REF)
gap_cad = h_m[edge] - (-(ZCf[ROW, ci[edge]] - REF))          # 실측 − CAD (+ = 실측이 위)
gap_ext = h_m[edge] - h_ext_edge                               # 실측 − 외삽
x_shadow = (first - 0.5) * PIX

# ---------------------------------------------------------------- 그림
C_PROD, C_JIG, C_EDGE = (0.96, 0.86, 0.68), (0.80, 0.80, 0.80), "#1a1a1a"
C_PCD, C_EXT, C_BAD, C_SH = "#0a58ca", "#16a34a", "#dc2626", (0.86, 0.83, 0.96)
YL = (-4.3, 1.0)


def draw_cad(ax, alpha=1.0, outline=True):
    prod = (lf >= 1) & (lf <= 5)
    jig = (lf == 0) | (lf == 6)
    ax.fill_between(x_f, YL[0], h_c, where=jig, color=C_JIG, alpha=alpha, lw=0, step="mid")
    ax.fill_between(x_f, YL[0], h_c, where=prod, color=C_PROD, alpha=alpha, lw=0, step="mid")
    if outline:
        ax.plot(x_f, h_c, color=C_EDGE, lw=2.4, alpha=alpha, drawstyle="steps-mid")


def draw_shadow(ax):
    ax.axvspan(x_f[0], x_shadow, color=C_SH, alpha=0.55, lw=0, zorder=0.5)


def base(ax, title):
    ax.set_xlim(x_f[0], x_f[-1])
    ax.set_ylim(*YL)
    ax.set_ylabel("높이 (mm)\n↑ 카메라 쪽", fontsize=11)
    ax.grid(alpha=0.25)
    ax.set_title(title, fontsize=13.5, loc="left", fontweight="bold")


fig = plt.figure(figsize=(19, 14.5))
gs = fig.add_gridspec(3, 2, width_ratios=[1, 2.6], hspace=0.32, wspace=0.16)

# 위치 안내 (왼쪽)
sm = np.where(MEAS, Z, np.nan)
fill = ndimage.distance_transform_edt(~MEAS, return_distances=False, return_indices=True)
gy, gx = np.gradient(-sm[tuple(fill)], PIX)
nrm = np.dstack([-gx, gy, np.ones_like(gx)])
nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
L = np.array([-0.6, 0.6, 1.0])
L /= np.linalg.norm(L)
s = 0.25 + 0.75 * np.clip((nrm * L).sum(2), 0, 1)
img = np.dstack([s, s, s])
img[PROD] *= np.array([1.0, 0.93, 0.82])
img[~MEAS] = C_SH
img = np.clip(img, 0, 1)
ax0 = fig.add_subplot(gs[0, 0])
ax0.imshow(img, interpolation="nearest")
ax0.add_patch(Rectangle((C1 - 15, ROW - 25), 50, 50, fill=False, ec=C_BAD, lw=2.5))
ax0.set_xticks([])
ax0.set_yticks([])
ax0.set_title("어디인가: 아래 템플 왼쪽 끝 (빨간 상자)", fontsize=12)
ax1 = fig.add_subplot(gs[1:, 0])
sl = (slice(ROW - 22, ROW + 22), slice(C1 - 8, C2 + 4))
ax1.imshow(img[sl], interpolation="nearest", extent=(sl[1].start - 0.5, sl[1].stop - 0.5, sl[0].stop - 0.5, sl[0].start - 0.5))
ax1.plot([C1 - 0.5, C2 - 0.5], [ROW, ROW], color=C_BAD, lw=2.5)
ax1.text((C1 + C2) / 2, ROW - 1.5, "이 선을 따라 자른 단면", ha="center", va="bottom", fontsize=11.5, color=C_BAD,
         bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
ax1.text(C1 - 4, ROW - 15, "그림자\n(측정 없음)", fontsize=11, color="#4b3f8f")
ax1.set_xticks([])
ax1.set_yticks([])
ax1.set_title("확대: 실측 PCD 음영 (보라 = 그림자)", fontsize=12)

# ① CAD 설계 형상
a = fig.add_subplot(gs[0, 1])
base(a, "① CAD 설계 형상 (정답)")
draw_cad(a)
a.text(x_f[-1] - 0.2, 0.55, "템플 (제품)", ha="right", fontsize=12)
a.annotate("지그", xy=(1.45, -3.95), xytext=(0.9, -3.3), fontsize=12, arrowprops=dict(arrowstyle="->"))
i_top = first + 4
a.annotate("모서리가 둥글게 꺾여 내려간다\n(약 1 mm 폭에서 2 mm 이상)", xy=(x_px[first + 1], -(ZCf[ROW, ci[first + 1]] - REF)),
           xytext=(x_px[i_top] + 0.6, -2.6), fontsize=12, arrowprops=dict(arrowstyle="->", lw=1.5))
a.text(x_f[0] + 0.05, YL[0] + 0.15, "↓ 지그 바닥은 16 mm 아래", fontsize=10, color="#444")

# ② + 실측 PCD 점
a = fig.add_subplot(gs[1, 1])
base(a, "② + 카메라 PCD 측정점")
draw_shadow(a)
draw_cad(a, alpha=0.55)
a.plot(x_px, h_m, "o", color=C_PCD, ms=9, zorder=5, label="카메라 PCD 측정점")
a.plot(x_px[edge], h_m[edge], "o", mfc="none", mec=C_BAD, mew=2.5, ms=16, zorder=6, label="가장자리 측정점 (CAD와 어긋남)")
for i, g in zip(edge, gap_cad):
    a.annotate("", xy=(x_px[i], -(ZCf[ROW, ci[i]] - REF)), xytext=(x_px[i], h_m[i]),
               arrowprops=dict(arrowstyle="<->", color=C_BAD, lw=1.6))
a.text(x_shadow / 2, 0.45, "그림자: 측정 없음", ha="center", fontsize=12, color="#4b3f8f")
a.annotate(f"가장자리 점도 측정은 됐다.\n그런데 꺾임을 따라 내려가지 않고 평평하게 이어진다.\nCAD보다 {gap_cad.min():.2f}–{gap_cad.max():.2f} mm 위",
           xy=(x_px[first + 2], h_m[first + 2]), xytext=(x_px[first + 6], -2.75), fontsize=12, color=C_BAD,
           arrowprops=dict(arrowstyle="->", color=C_BAD, lw=1.5))
a.legend(loc="lower right", fontsize=11, framealpha=0.95)

# ③ + 외삽
a = fig.add_subplot(gs[2, 1])
base(a, "③ + 안쪽 PCD 점으로 그은 외삽선")
draw_shadow(a)
draw_cad(a, alpha=0.55)
a.plot(x_px, h_m, "o", color=C_PCD, ms=9, zorder=5, alpha=0.35)
a.plot(x_px[fit], h_m[fit], "o", color=C_PCD, mec="k", mew=1.2, ms=10, zorder=6, label="외삽에 쓴 안쪽 측정점 (4–14 px)")
a.plot(x_ext, h_ext, "--", color=C_EXT, lw=3, zorder=4, label="외삽으로 추정한 표면")
a.plot(x_px[edge], h_ext_edge, "D", mfc="none", mec=C_EXT, mew=2.5, ms=13, zorder=7, label="외삽이 예측한 가장자리 위치")
a.plot(x_px[edge], h_m[edge], "o", color=C_PCD, ms=9, zorder=8)
a.annotate(f"외삽 예측(◇)과 실측(●)의 차이: {gap_ext.min():+.2f} … {gap_ext.max():+.2f} mm\n"
           "→ PCD만 보면 이 점들은 정상이다. 틀린 점을 골라낼 수 없다.",
           xy=(x_px[first + 1], h_m[first + 1]), xytext=(x_px[first + 6], 0.35), fontsize=12, color="#14662f",
           arrowprops=dict(arrowstyle="->", color=C_EXT, lw=1.5))
a.annotate("외삽은 '평평하게\n이어진다'고만 말한다.\n꺾임은 관측된 적이\n없어 만들어 낼 수 없다.",
           xy=(x_px[first], -(ZCf[ROW, ci[first]] - REF)), xytext=(0.08, -2.75), fontsize=12,
           arrowprops=dict(arrowstyle="->", lw=1.5))
a.legend(loc="lower right", fontsize=10.5, framealpha=0.95)
a.set_xlabel(f"단면 위치 (mm, 픽셀 행 {ROW}, 1 px ≈ {PIX:.2f} mm)  ← 그림자 쪽 | 제품 안쪽 →", fontsize=11)

fig.text(0.5, 0.04,
         "범례   ■ 살구 = CAD 제품(템플)   ■ 회색 = CAD 지그   — 검정 = CAD 설계 윤곽   ● 파랑 = 카메라 PCD 측정점   "
         "-- 초록 = 외삽 추정 표면   ■ 보라 = 그림자(측정 없음)",
         ha="center", fontsize=11.5, bbox=dict(fc="white", ec="#bbb"))
fig.text(0.5, 0.022, f"안쪽에서 실측이 CAD보다 0.1–0.3 mm 위인 것은 이 부위의 강체 정합(R12) 잔차다. 가장자리 4점에서는 차이가 {gap_cad.min():.1f}–{gap_cad.max():.1f} mm로 커진다.",
         ha="center", va="top", fontsize=10.5, color="#555")
fig.suptitle("PCD만으로 모서리 점을 고칠 수 없는 이유: 실제 단면에서 본 CAD 설계 형상 · 카메라 측정점 · 외삽", fontsize=16, y=0.93)
plt.savefig(OUT / "figD_cad_pcd_extrap.png", dpi=125, bbox_inches="tight")
plt.close()

rec = dict(row=ROW, cols=[C1, C2], fine_step_px=STEP, check_vs_render_full_max_abs_dz=float(np.nanmax(chk)),
           first_measured_col=int(ci[first]), fit_cols=ci[fit].tolist(), edge_cols=ci[edge].tolist(),
           meas_minus_cad_mm=gap_cad.round(3).tolist(), meas_minus_extrap_mm=gap_ext.round(3).tolist())
(OUT / "figD.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
print(json.dumps(rec, ensure_ascii=False, indent=1))
