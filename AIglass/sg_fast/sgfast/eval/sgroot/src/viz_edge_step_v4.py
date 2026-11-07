"""viz_edge_step_v4 — 큰 단차 한 단면에서 'CAD 설계 형상 / 실측 PCD 점 / 단차를 넘는 평활(KERN5) 가정'을 구분해 보여 주는 설명 그림 (시각화 전용).

사례: COVER_REAR 아래쪽 팔의 지그→앞판 단차 (픽셀 열 193, 행 402–423, 약 20 mm 단차). R12 자세.
  - 사례 선정: 제품↔지그 단차 > 5 mm 이면서 단차 앞뒤 7 px 모두 측정되고 |실측 − CAD| < 0.12 mm 인 단면 3개 중 오차 최소.
    (figC 의 열 420 은 가장자리 2 px 에 CAD 의 0.5 mm 턱이 있어 평활 설명과 섞이므로 바꿨다.)
  - CAD 설계 형상: 같은 픽셀 열을 0.05 px 간격 광선으로 다시 raycast (viz_edge_extrap_v4 와 같은 방법). 정수 픽셀에서
    render_full.npz 의 ZCf·LRf 와 일치하는지 검사한다.
  - 평활 가정: 픽셀 위치 CAD 깊이에 카메라 평활 지문 KERN5(edge_harness.KERN5_V4)를 단면 방향으로 선형 적용 (단차를 넘어 섞는 경우).
  - 모집단 수치: results/edge_prep/v4/analysis/README.md 2)·3) (단차 ≥ 1 mm 단면 1,587개), REPORT.md 4 (E2 결과)를 인용한다.
CAD 를 쓰는 설명 그림이다. expt.record 를 호출하지 않는다.
출력: results/edge_prep/v4/cases/figF_step_no_mixing.png, figF.json
실행: cd src && SG_SERIES=v4 SG_PCD_FILTER=guided1.0 ../.venv/bin/python viz_edge_step_v4.py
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
Z, LAB, IDX = D["Zraw"], D["eval_LAB"], D["IDX"]
MEAS = IDX >= 0
ZCf, LRf = F["ZCf"], F["LRf"]
PROD = (LAB >= 1) & (LAB <= 5) & MEAS

COL, R1, R2 = 193, 402, 424
STEP = 0.05
TAU_MIX = 0.15      # 사이값 판정 (edge_analysis_v4.TAU_MIX 와 같음)


def _poly(r, c, deg=4):   # edge_analysis_v4._poly 와 동일
    rn = (np.asarray(r, float) - H / 2) / (H / 2)
    cn = (np.asarray(c, float) - W / 2) / (W / 2)
    return np.stack([rn ** p * cn ** q for p in range(deg + 1) for q in range(deg + 1 - p)], 1)


def raycast_col(col, rows):
    from cad_io import load_cached
    from evaluate import load_sets
    from expt import EXP_DIR
    from scene import CAD_CACHE, CadScene
    from segment import BODIES
    P = D["P_raw"]
    A = _poly(D["row"], D["col"])
    cu = np.linalg.lstsq(A, P[:, 0] / P[:, 2], rcond=None)[0]
    cv = np.linalg.lstsq(A, P[:, 1] / P[:, 2], rcond=None)[0]
    B = _poly(rows, np.full(len(rows), col))
    Dr = np.c_[B @ cu, B @ cv, np.ones(len(rows))]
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


rf = np.arange(R1 - 0.5, R2 - 0.5 + 1e-9, STEP)
zf, lf = raycast_col(COL, rf)
ri = np.arange(R1, R2)
on_px = np.isin(np.round(rf, 6), ri.astype(float))
chk = np.abs(zf[on_px] - ZCf[ri, COL])
assert np.nanmax(chk) < 0.01 and np.all(lf[on_px] == LRf[ri, COL]), f"촘촘한 raycast 가 render_full 과 다름: {np.nanmax(chk)}"

zm = Z[ri, COL]
zc = ZCf[ri, COL]
assert MEAS[ri, COL].all()
k5 = np.asarray(eh.KERN5_V4, float)
k5 /= k5.sum()
zb = np.convolve(np.pad(zc, 2, mode="edge"), k5, mode="valid")
JIG = float(np.median(zc[LRf[ri, COL] == 0]))
x_px = (ri - R1) * PIX
x_f = (rf - R1) * PIX
h_m, h_c, h_b, h_f = JIG - zm, JIG - zc, JIG - zb, JIG - zf
i_step = int(np.argmax(np.abs(np.diff(zm))))           # 실측 단차: i_step → i_step + 1
lo, hi = min(zm[i_step], zm[i_step + 1]), max(zm[i_step], zm[i_step + 1])
between_m = (zm > lo + TAU_MIX) & (zm < hi - TAU_MIX)
between_b = (zb > lo + TAU_MIX) & (zb < hi - TAU_MIX)
top = float(np.median(h_c[LRf[ri, COL] >= 1]))
x_wall = x_f[int(np.argmax(lf >= 1))]
err_m = np.abs(zm - zc)

# ---------------------------------------------------------------- 그림
C_PROD, C_JIG, C_EDGE = (0.96, 0.86, 0.68), (0.80, 0.80, 0.80), "#1a1a1a"
C_PCD, C_BLUR, C_BAD = "#0a58ca", "#7c3aed", "#dc2626"
YL = (-1.6, 23.5)


def draw_cad(ax, alpha=1.0):
    ax.axhspan(YL[0], 0, color=C_JIG, alpha=alpha, lw=0)
    ax.fill_between(x_f, 0, h_f, where=lf >= 1, color=C_PROD, alpha=alpha, lw=0, step="mid")
    ax.plot(x_f, h_f, color=C_EDGE, lw=2.4, alpha=alpha, drawstyle="steps-mid")


def base(ax, title):
    ax.set_xlim(x_f[0], x_f[-1])
    ax.set_ylim(*YL)
    ax.set_ylabel("지그 바닥 기준 높이 (mm)\n↑ 카메라 쪽", fontsize=11)
    ax.grid(alpha=0.25)
    ax.set_title(title, fontsize=13.5, loc="left", fontweight="bold")


fig = plt.figure(figsize=(19, 14.5))
gs = fig.add_gridspec(3, 2, width_ratios=[1, 2.6], hspace=0.32, wspace=0.16)

# 위치 안내 (왼쪽)
fill = ndimage.distance_transform_edt(~MEAS, return_distances=False, return_indices=True)
gy, gx = np.gradient(-np.where(MEAS, Z, np.nan)[tuple(fill)], PIX)
nrm = np.dstack([-gx, gy, np.ones_like(gx)])
nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
L = np.array([-0.6, 0.6, 1.0])
L /= np.linalg.norm(L)
s = 0.25 + 0.75 * np.clip((nrm * L).sum(2), 0, 1)
img = np.dstack([s, s, s])
img[PROD] *= np.array([1.0, 0.93, 0.82])
img[~MEAS] = (0.86, 0.83, 0.96)
img = np.clip(img, 0, 1)
ax0 = fig.add_subplot(gs[0, 0])
ax0.imshow(img, interpolation="nearest")
ax0.add_patch(Rectangle((COL - 25, R1 - 14), 50, 50, fill=False, ec=C_BAD, lw=2.5))
ax0.set_xticks([])
ax0.set_yticks([])
ax0.set_title("어디인가: 앞판(COVER_REAR) 아래쪽 팔 (빨간 상자)", fontsize=12)
ax1 = fig.add_subplot(gs[1:, 0])
sl = (slice(R1 - 6, R2 + 6), slice(COL - 18, COL + 18))
ext = (sl[1].start - 0.5, sl[1].stop - 0.5, sl[0].stop - 0.5, sl[0].start - 0.5)
ax1.imshow(img[sl], interpolation="nearest", extent=ext)
yy, xx = np.mgrid[sl[0], sl[1]]
ax1.contour(xx, yy, ((LRf >= 1) & (LRf <= 5))[sl].astype(float), [0.5], colors=C_EDGE, linewidths=2.2)
ax1.plot([COL, COL], [R1 - 0.5, R2 - 0.5], color=C_BAD, lw=2.5)
ax1.text(COL + 1.5, R1 + 3, "이 선을 따라\n자른 단면\n(위 → 아래)", fontsize=11.5, color=C_BAD, va="top",
         bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
ax1.set_xticks([])
ax1.set_yticks([])
ax1.set_title("확대: 실측 PCD 음영\n검정선 = CAD 앞판 외곽", fontsize=12)

# ① CAD 설계 형상
a = fig.add_subplot(gs[0, 1])
base(a, "① CAD 설계 형상 (정답)")
draw_cad(a)
a.text(x_f[-1] - 0.1, top - 2.2, "앞판 (제품)", ha="right", fontsize=12)
a.text(0.15, -0.95, "지그 바닥", fontsize=11, va="center")
a.annotate(f"지그 바닥에서 앞판 윗면까지\n약 {top:.0f} mm 수직 단차", xy=(x_wall, top * 0.5), xytext=(0.3, top * 0.55),
           fontsize=12, arrowprops=dict(arrowstyle="->", lw=1.5))

# ② + 실측 PCD 점
a = fig.add_subplot(gs[1, 1])
base(a, "② + 카메라 PCD 측정점")
draw_cad(a, alpha=0.55)
a.plot(x_px, h_m, "o", color=C_PCD, ms=10, zorder=5, label="카메라 PCD 측정점")
a.plot(x_px[[i_step, i_step + 1]], h_m[[i_step, i_step + 1]], "o", mfc="none", mec=C_BAD, mew=2.5, ms=17, zorder=6,
       label="단차 양쪽 두 점")
a.annotate(f"지그 {zm[i_step]:.2f} mm → 앞판 {zm[i_step + 1]:.2f} mm\n한 픽셀({PIX:.2f} mm) 만에 넘어간다.\n"
           f"단차에 걸친 중간 높이 점: {int(between_m.sum())}개",
           xy=(x_px[i_step] + PIX / 2, top * 0.5), xytext=(0.3, top * 0.45), fontsize=12, color=C_BAD,
           arrowprops=dict(arrowstyle="->", color=C_BAD, lw=1.5))
a.text(x_f[-1] - 0.1, 8.5, f"모든 점이 CAD와\n{err_m.max():.2f} mm 이내로 맞는다", ha="right", fontsize=11.5, color="#14532d")
a.legend(loc="lower right", fontsize=11, framealpha=0.95)

# ③ + 평활 가정
a = fig.add_subplot(gs[2, 1])
base(a, "③ + 만약 카메라 평활이 단차를 넘어 섞었다면 (KERN5 선형 평활)")
draw_cad(a, alpha=0.55)
a.plot(x_px, h_b, "s--", color=C_BLUR, mfc="white", mew=2, ms=9, lw=1.5, zorder=4, label="섞였다면 찍혔을 점 (CAD에 KERN5 적용)")
a.plot(x_px[between_b], h_b[between_b], "s", color=C_BLUR, ms=12, zorder=5, label=f"중간 높이 점 {int(between_b.sum())}개 (섞임의 흔적)")
a.plot(x_px, h_m, "o", color=C_PCD, ms=10, zorder=6, label=f"실제 카메라 PCD 측정점 (중간 높이 점 {int(between_m.sum())}개)")
a.annotate(f"섞였다면 단차 위에 중간 높이 점이\n{int(between_b.sum())}개 생겨야 한다. 실측에는 없다.\n"
           "→ 디블러(섞임 되돌리기)가 되돌릴 대상이\nPCD에 처음부터 없다.",
           xy=(x_px[between_b][len(x_px[between_b]) // 2], h_b[between_b][len(x_px[between_b]) // 2]),
           xytext=(x_wall + 0.35, 7.0), fontsize=12, color="#4c1d95", arrowprops=dict(arrowstyle="->", color=C_BLUR, lw=1.5))
a.legend(loc="lower right", fontsize=10.5, framealpha=0.95)
a.set_xlabel(f"단면 위치 (mm, 픽셀 열 {COL}, 행 {R1}–{R2 - 1}, 1 px ≈ {PIX:.2f} mm)  ← 위(−v) | 아래(+v) →", fontsize=11)
# 삽입: 모집단
ins = a.inset_axes([0.115, 0.38, 0.24, 0.46])
names = ["선형 KERN5\n(섞는 평활)", "무블러\n+ 잡음", "실측 PCD"]
vals = [3.23, 0.79, 0.78]
bars = ins.barh(np.arange(3), vals, color=[C_BLUR, "#9aa5b1", C_PCD])
ins.set_yticks(np.arange(3), names)
for b_, v in zip(bars, vals):
    ins.text(v + 0.06, b_.get_y() + b_.get_height() / 2, f"{v:.2f}", va="center", fontsize=9.5)
ins.set_xlim(0, 4.1)
ins.tick_params(labelsize=9)
ins.set_title("1 mm 이상 단차 단면 1,587개 전체\n단면당 중간 높이 점 폭 (px)", fontsize=9.5)
ins.grid(alpha=0.3, axis="x")

fig.text(0.5, 0.04,
         "범례   ■ 살구 = CAD 앞판   ■ 회색 = CAD 지그 바닥   — 검정 = CAD 설계 윤곽   ● 파랑 = 카메라 PCD 측정점   "
         "□ 보라 = 단차를 넘어 섞였다면 찍혔을 점",
         ha="center", fontsize=11.5, bbox=dict(fc="white", ec="#bbb"))
fig.text(0.5, 0.022,
         "삽입 막대: 실측의 중간 높이 점 폭(0.78 px)은 섞임 없이 잡음만 있는 경우(0.79 px)와 같고, 단차를 넘어 섞는 평활(3.23 px)과 다르다 "
         "(analysis/README.md 2·3).\n실제로 섞임 되돌리기(E2 디블러)는 90개 설정 모두 dev 손실을 늘렸다(+0.004 ~ +2.25 %). "
         "면 안의 약한 평활은 이 검정으로 배제되지 않는다.",
         ha="center", va="top", fontsize=10.5, color="#555")
fig.suptitle("카메라 평활을 되돌리는 보정이 소용없는 이유: 실제 단면에서 본 CAD 설계 형상 · 카메라 측정점 · 평활 가정", fontsize=16, y=0.93)
plt.savefig(OUT / "figF_step_no_mixing.png", dpi=125, bbox_inches="tight")
plt.close()

rec = dict(col=COL, rows=[R1, R2], fine_step_px=STEP, check_vs_render_full_max_abs_dz=float(np.nanmax(chk)),
           step_rows=[int(ri[i_step]), int(ri[i_step + 1])], step_from_to_mm=[float(zm[i_step]), float(zm[i_step + 1])],
           cad_top_above_jig_mm=round(top, 2), meas_vs_cad_max_abs_mm=float(err_m.max()),
           between_meas=int(between_m.sum()), between_if_kern5=int(between_b.sum()), kern5=k5.round(4).tolist())
(OUT / "figF.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
print(json.dumps(rec, ensure_ascii=False, indent=1))
