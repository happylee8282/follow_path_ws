"""viz_edge_skirt_v4 — 스커트 한 단면에서 'CAD 설계 형상 / 실측 PCD 점 / 카메라 광선'을 구분해 보여 주는 설명 그림 (시각화 전용).

사례: figB 와 같은 단면 (COVER_REAR 왼쪽 모서리, 픽셀 행 336, 열 112–146). R12 자세.
  - CAD 설계 형상: 같은 픽셀 행을 0.05 px 간격 광선으로 다시 raycast (viz_edge_extrap_v4 와 같은 방법). 정수 픽셀에서
    render_full.npz 의 ZCf·LRf 와 일치하는지 검사한다.
  - 실측 PCD 점: prep.npz 의 Zraw / P_raw (원본 PCD)
  - 스커트 점: 평가 라벨 = 제품인데 CAD 광선이 지그에 닿는 픽셀 (edge_analysis_v4 README 2 정의)
  - 광선–제품 최단 거리: 스커트 픽셀 광선 위를 0.005 mm 간격으로 표본해 body 1(COVER_REAR) CAD 표면까지 거리의 최솟값.
    광선 방향 이동(깊이만 바꾸기)으로 도달할 수 있는 가장 작은 p2s 다.
CAD 를 쓰는 설명 그림이다. expt.record 를 호출하지 않는다.
출력: results/edge_prep/v4/cases/figE_skirt_rays.png, figE.json
실행: cd src && SG_SERIES=v4 SG_PCD_FILTER=guided1.0 ../.venv/bin/python viz_edge_skirt_v4.py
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
SKIRT = PROD & (LRf == 0)

ROW, C1, C2 = 336, 112, 146
BODY = 1
STEP = 0.05


def _poly(r, c, deg=4):   # edge_analysis_v4._poly 와 동일
    rn = (np.asarray(r, float) - H / 2) / (H / 2)
    cn = (np.asarray(c, float) - W / 2) / (W / 2)
    return np.stack([rn ** p * cn ** q for p in range(deg + 1) for q in range(deg + 1 - p)], 1)


def _ray_coef():
    P = D["P_raw"]
    A = _poly(D["row"], D["col"])
    cu = np.linalg.lstsq(A, P[:, 0] / P[:, 2], rcond=None)[0]
    cv = np.linalg.lstsq(A, P[:, 1] / P[:, 2], rcond=None)[0]
    return cu, cv


def ray_dirs(row, cols, coef):
    B = _poly(np.full(len(cols), row), cols)
    Dr = np.c_[B @ coef[0], B @ coef[1], np.ones(len(cols))]
    return Dr / np.linalg.norm(Dr, axis=1, keepdims=True)


from cad_io import load_cached  # noqa: E402
from evaluate import load_sets  # noqa: E402
from expt import EXP_DIR  # noqa: E402
from scene import CAD_CACHE, CadScene  # noqa: E402
from segment import BODIES  # noqa: E402

PARTS = load_cached(CAD_CACHE)
SETS = load_sets()
TZ = np.load(EXP_DIR / eh.R12 / "transforms.npz")
SCENES = [(0, CadScene(PARTS, groups=("jig",)), SETS["T_jig"]), (6, CadScene(PARTS, groups=("magnet",)), SETS["T_jig"])]
SCENES += [(b, CadScene(PARTS, groups=("product",), names=ns), TZ[f"T_WC_body{b}"]) for b, (_, ns) in BODIES.items()]
COEF = _ray_coef()


def raycast(Dr):
    t = np.full(len(Dr), np.inf)
    lab = np.full(len(Dr), -1)
    for code, sc, T in SCENES:
        r = sc.raycast(np.tile(T[:3, 3], (len(Dr), 1)), Dr @ T[:3, :3].T)
        bt = r["hit"] & (r["t"] < t)
        t[bt] = r["t"][bt]
        lab[bt] = code
    return np.where(np.isfinite(t), t * Dr[:, 2], np.nan), lab


def dist_to_body(Pc, body):
    sc, T = [(s, T) for b, s, T in SCENES if b == body][0]
    return sc.closest(Pc @ T[:3, :3].T + T[:3, 3])["dist"]


cf = np.arange(C1 - 0.5, C2 - 0.5 + 1e-9, STEP)
zf, lf = raycast(ray_dirs(ROW, cf, COEF))
ci = np.arange(C1, C2)
on_px = np.isin(np.round(cf, 6), ci.astype(float))
chk = np.abs(zf[on_px] - ZCf[ROW, ci])
assert np.nanmax(chk) < 0.01 and np.all(lf[on_px] == LRf[ROW, ci]), f"촘촘한 raycast 가 render_full 과 다름: {np.nanmax(chk)}"

# 스커트 픽셀 광선: 깊이를 바꿔 가며 앞판까지 거리
sk = SKIRT[ROW, ci]
skc = ci[sk]
Dsk = ray_dirs(ROW, skc.astype(float), COEF)
zs = np.arange(488.0, 516.0, 0.005)
dmin, zmin, d_meas = [], [], []
for k, c in enumerate(skc):
    Pc = Dsk[k][None, :] * (zs / Dsk[k, 2])[:, None]
    dd = dist_to_body(Pc, BODY)
    dmin.append(float(dd.min()))
    zmin.append(float(zs[int(dd.argmin())]))
    d_meas.append(float(dist_to_body(D["P_raw"][IDX[ROW, c]][None, :], BODY)[0]))
dmin, zmin, d_meas = np.array(dmin), np.array(zmin), np.array(d_meas)
# 대조: 앞판 안쪽 첫 픽셀들의 광선은 앞판 표면을 지난다
ctrl = ci[(LRf[ROW, ci] == BODY)][:3]
Dct = ray_dirs(ROW, ctrl.astype(float), COEF)
dmin_ctrl = [float(dist_to_body(Dct[k][None, :] * (zs / Dct[k, 2])[:, None], BODY).min()) for k in range(len(ctrl))]

zm = np.where(MEAS[ROW, ci], Z[ROW, ci], np.nan)
JIG = float(np.nanmedian(ZCf[ROW, ci][LRf[ROW, ci] == 0]))
x_px = (ci - C1) * PIX
x_f = (cf - C1) * PIX
h_m = JIG - zm
h_c = JIG - zf
x_sk = (skc - C1) * PIX
h_sk = JIG - Z[ROW, skc]
wall_i = int(np.argmax((lf >= 1) & (lf <= 5)))
x_wall = x_f[wall_i]
miss = ~MEAS[ROW, ci]
x_sh0, x_sh1 = x_px[miss].min() - 0.5 * PIX, x_px[miss].max() + 0.5 * PIX
top = float(np.nanmedian(h_c[(lf >= 1) & (lf <= 5)]))

# ---------------------------------------------------------------- 그림
C_PROD, C_JIG, C_EDGE = (0.96, 0.86, 0.68), (0.80, 0.80, 0.80), "#1a1a1a"
C_PCD, C_SK, C_BAD, C_SH, C_RAY = "#0a58ca", "#f59e0b", "#dc2626", (0.86, 0.83, 0.96), "#ea580c"
YL = (-1.6, 23.5)


def draw_cad(ax, alpha=1.0, ylim=YL):
    prod = (lf >= 1) & (lf <= 5)
    ax.axhspan(ylim[0], 0, color=C_JIG, alpha=alpha, lw=0)
    ax.fill_between(x_f, 0, h_c, where=prod, color=C_PROD, alpha=alpha, lw=0, step="mid")
    ax.plot(x_f, h_c, color=C_EDGE, lw=2.4, alpha=alpha, drawstyle="steps-mid")


def draw_shadow(ax):
    ax.axvspan(x_sh0, x_sh1, color=C_SH, alpha=0.55, lw=0, zorder=0.5)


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
img[~MEAS] = C_SH
img = np.clip(img, 0, 1)
ax0 = fig.add_subplot(gs[0, 0])
ax0.imshow(img, interpolation="nearest")
ax0.add_patch(Rectangle((C1 - 12, ROW - 25), 50, 50, fill=False, ec=C_BAD, lw=2.5))
ax0.set_xticks([])
ax0.set_yticks([])
ax0.set_title("어디인가: 앞판(COVER_REAR) 왼쪽 모서리 (빨간 상자)", fontsize=12)
ax1 = fig.add_subplot(gs[1:, 0])
sl = (slice(ROW - 20, ROW + 20), slice(C1 - 4, C2 + 2))
ext = (sl[1].start - 0.5, sl[1].stop - 0.5, sl[0].stop - 0.5, sl[0].start - 0.5)
crop = img[sl].copy()
crop[SKIRT[sl]] = np.array(matplotlib.colors.to_rgb(C_SK))
ax1.imshow(crop, interpolation="nearest", extent=ext)
cad_prod = ((LRf >= 1) & (LRf <= 5))[sl].astype(float)
yy, xx = np.mgrid[sl[0], sl[1]]
ax1.contour(xx, yy, cad_prod, [0.5], colors=C_EDGE, linewidths=2.2)
ax1.plot([C1 - 0.5, C2 - 0.5], [ROW, ROW], color=C_BAD, lw=2.5)
ax1.text((C1 + C2) / 2 + 4, ROW - 1.5, "이 선을 따라 자른 단면", ha="center", va="bottom", fontsize=11.5, color=C_BAD,
         bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
ax1.text(C1 - 2, ROW + 14, "그림자\n(측정 없음)", fontsize=11, color="#4b3f8f")
ax1.set_xticks([])
ax1.set_yticks([])
ax1.set_title("확대: 실측 PCD 음영\n검정선 = CAD 앞판 외곽, 주황 = 스커트 점", fontsize=12)

# ① CAD 설계 형상
a = fig.add_subplot(gs[0, 1])
base(a, "① CAD 설계 형상 (정답)")
draw_cad(a)
a.text(x_f[-1] - 0.2, top - 2.2, "앞판 (제품)", ha="right", fontsize=12)
a.text(0.3, -0.95, "지그 바닥", fontsize=11, va="center")
a.annotate(f"앞판 옆면: 지그 바닥에서\n약 {top:.0f} mm 높이로 선다.\n여기서 앞판이 끝난다.",
           xy=(x_wall, top * 0.5), xytext=(x_wall + 0.35, top * 0.42), fontsize=12, arrowprops=dict(arrowstyle="->", lw=1.5))
a.text(0.3, top * 0.5, "앞판 바깥:\n빈 공간", fontsize=12, color="#555")

# ② + 실측 PCD 점
a = fig.add_subplot(gs[1, 1])
base(a, "② + 카메라 PCD 측정점")
draw_shadow(a)
draw_cad(a, alpha=0.55)
a.plot(x_px, h_m, "o", color=C_PCD, ms=9, zorder=5, label="카메라 PCD 측정점")
a.plot(x_sk, h_sk, "o", mfc="none", mec=C_SK, mew=3, ms=16, zorder=6, label=f"스커트 점 {len(skc)}개 (평가 라벨 = 앞판)")
a.text((x_sh0 + x_sh1) / 2, 11, "그림자:\n측정 없음", ha="center", fontsize=12, color="#4b3f8f")
a.annotate(f"CAD상 앞판이 끝난 바깥\n{len(skc) * PIX:.1f} mm ({len(skc)} px)에도 앞판\n윗면 높이로 점이 찍혔다.\n"
           f"그 아래는 빈 공간이고\n{top:.0f} mm 아래가 지그 바닥이다.",
           xy=(x_sk[len(skc) // 2], h_sk[len(skc) // 2] - 0.6), xytext=(x_wall + 0.35, 6.0), fontsize=12, color="#b45309",
           arrowprops=dict(arrowstyle="->", color=C_SK, lw=1.5))
a.legend(loc="lower right", fontsize=11, framealpha=0.95)

# ③ + 카메라 광선
a = fig.add_subplot(gs[2, 1])
base(a, "③ + 스커트 점의 카메라 광선")
draw_shadow(a)
draw_cad(a, alpha=0.55)
for x in x_sk:
    a.plot([x, x], [0, YL[1]], ":", color=C_RAY, lw=2.2, zorder=4)
a.plot(x_sk, np.zeros_like(x_sk), "x", color="#333", ms=11, mew=2.5, zorder=6, label="광선이 실제로 닿는 곳 = 지그 바닥")
a.plot(x_px, h_m, "o", color=C_PCD, ms=9, zorder=5, alpha=0.35)
a.plot(x_sk, h_sk, "o", color=C_PCD, mec=C_SK, mew=2.5, ms=11, zorder=7, label="스커트 점")
a.plot([], [], ":", color=C_RAY, lw=2.2, label="카메라 광선 (점은 이 선 위에서만 움직일 수 있다)")
a.annotate("광선은 앞판 표면과 만나지 않는다.\n광선 위 어느 깊이로 옮겨도\n앞판 위 점이 될 수 없다.\n"
           "맞는 답은 '앞판 점이 아니다'인데\n그걸 알려면 CAD 외곽선이 필요하다.",
           xy=(x_sk[-1], 10), xytext=(x_wall + 0.35, 7.3), fontsize=12, arrowprops=dict(arrowstyle="->", color=C_RAY, lw=1.5))
a.legend(loc="lower right", fontsize=10.5, framealpha=0.95)
a.set_xlabel(f"단면 위치 (mm, 픽셀 행 {ROW}, 1 px ≈ {PIX:.2f} mm). 가로축이 픽셀이므로 카메라 광선은 세로선이다", fontsize=11)
# 확대 삽입: 모서리 근처에서 광선과 앞판의 최단 거리
ins = a.inset_axes([0.035, 0.10, 0.22, 0.58])
ins.axvspan(x_sh0, x_sh1, color=C_SH, alpha=0.55, lw=0)
ins.fill_between(x_f, 0, h_c, where=(lf >= 1) & (lf <= 5), color=C_PROD, lw=0, step="mid")
ins.plot(x_f, h_c, color=C_EDGE, lw=2.2, drawstyle="steps-mid")
for x in x_sk:
    ins.axvline(x, ls=":", color=C_RAY, lw=2)
ins.plot(x_px, h_m, "o", color=C_PCD, ms=6, alpha=0.4)
ins.plot(x_sk, h_sk, "o", color=C_PCD, mec=C_SK, mew=2, ms=8)
for x, dmn in zip(x_sk, dmin):
    ins.text(x, top - 1.05, f"{dmn:.2f}", ha="center", va="top", fontsize=9.5, rotation=90,
             color=C_BAD if dmn > eh.TAU else "#333", bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.5))
ins.set_xlim(x_sk[0] - 3 * PIX, x_wall + 3 * PIX)
ins.set_ylim(top - 2.4, top + 0.9)
ins.set_xticks([])
ins.set_yticks([])
ins.set_title("확대: 광선이 앞판에 가장 가까이 가는 거리 (mm)", fontsize=10)
a.indicate_inset_zoom(ins, edgecolor="#555")

n_never = int((dmin > eh.TAU).sum())
fig.text(0.5, 0.04,
         "범례   ■ 살구 = CAD 앞판   ■ 회색 = CAD 지그 바닥   — 검정 = CAD 설계 윤곽   ● 파랑 = 카메라 PCD 측정점   "
         "○ 주황 = 스커트 점   ┊ 주황 점선 = 카메라 광선   ■ 보라 = 그림자",
         ha="center", fontsize=11.5, bbox=dict(fc="white", ec="#bbb"))
fig.text(0.5, 0.022,
         f"확대 숫자: 광선을 따라 깊이를 바꿔 가며 잰 앞판 표면까지 최단 거리. 0.3 mm(대응 허용치)를 넘는 {n_never}개(빨강)는 어떤 깊이로도 대응점이 될 수 없다. "
         f"나머지도 표면 위가 아니라 모서리 옆 공중이다.\n"
         f"실측 점의 앞판까지 거리 {' / '.join(f'{v:.2f}' for v in d_meas)} mm는 이미 광선 위 최단 거리와 {np.max(d_meas - dmin):.2f} mm 이내다. "
         f"광선 방향으로 옮겨서 줄일 오차가 거의 없다. (대조: 앞판 안쪽 픽셀의 광선은 표면을 지난다, 최단 거리 ≤ {max(dmin_ctrl):.3f} mm)",
         ha="center", va="top", fontsize=10.5, color="#555")
fig.suptitle("스커트를 PCD만으로 고칠 수 없는 이유: 실제 단면에서 본 CAD 설계 형상 · 카메라 측정점 · 카메라 광선", fontsize=16, y=0.93)
plt.savefig(OUT / "figE_skirt_rays.png", dpi=125, bbox_inches="tight")
plt.close()

rec = dict(row=ROW, cols=[C1, C2], body=BODY, fine_step_px=STEP, check_vs_render_full_max_abs_dz=float(np.nanmax(chk)),
           skirt_cols=skc.tolist(), skirt_height_above_jig_mm=h_sk.round(2).tolist(), cad_top_above_jig_mm=round(top, 2),
           ray_min_dist_to_body_mm=dmin.round(3).tolist(), ray_min_at_depth_mm=np.round(zmin, 2).tolist(),
           meas_point_dist_to_body_mm=d_meas.round(3).tolist(), n_never_within_tau=n_never, tau=eh.TAU,
           control_cols=ctrl.tolist(), control_ray_min_dist_mm=np.round(dmin_ctrl, 4).tolist())
(OUT / "figE.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
print(json.dumps(rec, ensure_ascii=False, indent=1))
