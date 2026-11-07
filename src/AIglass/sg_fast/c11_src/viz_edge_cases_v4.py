"""viz_edge_cases_v4 — '경계 오차의 주 원인은 PCD 안에 정보가 없다'를 실제 안경 PCD 사례로 보여 주는 설명용 그림 (시각화 전용).

입력 (읽기 전용)
  - results/edge_prep/v4/prep.npz: Zraw(원본 PCD 깊이, 카메라 픽셀 격자), eval_LAB(평가 라벨), IDX, RAYN
  - results/edge_prep/v4/analysis/render_full.npz: 같은 픽셀 광선으로 R12 자세 CAD 를 raycast 한 깊이 ZCf·라벨 LRf (빈 픽셀 포함)
원칙
  - CAD 를 쓰는 설명·진단 그림이다. 정합·후보 알고리즘이 아니며 expt.record 를 호출하지 않는다.
  - PCD 필드는 x y z 뿐이라 컬러·밝기 영상이 없다. '안경 사진'은 측정 깊이로 만든 음영 렌더다.
  - 모집단 수치는 results/edge_prep/v4/analysis/{README.md, design.md} 에 기록된 값을 인용한다.
출력: results/edge_prep/v4/cases/{fig0_overview, figA_shadow, figB_skirt, figC_step}.png, cases.json
실행: cd src && ../.venv/bin/python viz_edge_cases_v4.py   (수 초)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy import ndimage

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
V4 = ROOT / "results/edge_prep/v4"
OUT = V4 / "cases"
OUT.mkdir(parents=True, exist_ok=True)

D = np.load(V4 / "prep.npz")
F = np.load(V4 / "analysis/render_full.npz")
Z, LAB, RAYN = D["Zraw"], D["eval_LAB"], D["RAYN"]
ZC, LR = F["ZCf"], F["LRf"]
MEAS = D["IDX"] >= 0
PIX = float(D["pixel_mm"])
H, W = Z.shape
PROD = (LAB >= 1) & (LAB <= 5) & MEAS
MISS = ~MEAS
UP = -(Z - ZC) * RAYN                       # + = 측정이 CAD 보다 카메라 쪽(위로 뜸)
DM = ndimage.distance_transform_edt(~MISS)  # 빈 픽셀까지 거리 (px)
FLOAT = PROD & (LR == LAB) & (DM <= 3) & (UP > 0.3)   # 그림자 경계 부유점 (analysis README 4 정의)
SKIRT = PROD & (LR == 0)                               # 평가 라벨=제품, CAD 광선=지그 (README 2 '스커트')

C_MISS = np.array([0.85, 0.82, 0.95])
C_FLOAT = np.array([0.88, 0.15, 0.10])
C_SKIRT = np.array([1.00, 0.60, 0.00])
C_CADL = "#1f9e4a"


def shade(Zi, valid):
    """깊이 → 음영 (빛: 영상 왼쪽 위). 빈 픽셀은 NaN."""
    Zf = np.where(valid, Zi, np.nan)
    fill = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    Zf = Zf[tuple(fill)]
    gy, gx = np.gradient(-Zf, PIX)
    n = np.dstack([-gx, gy, np.ones_like(gx)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    L = np.array([-0.6, 0.6, 1.0])
    L /= np.linalg.norm(L)
    s = 0.25 + 0.75 * np.clip((n * L).sum(2), 0, 1)
    return np.where(valid, s, np.nan)


S_MEAS = shade(Z, MEAS)
S_CAD = shade(ZC, np.isfinite(ZC))


def rgb_meas(sl, mark=True):
    s = S_MEAS[sl]
    img = np.dstack([s, s, s])
    prod = PROD[sl]
    img[prod] *= np.array([1.0, 0.93, 0.82])
    img[MISS[sl]] = C_MISS
    if mark:
        img[FLOAT[sl]] = C_FLOAT
        img[SKIRT[sl]] = C_SKIRT
    return np.clip(img, 0, 1)


def rgb_cad(sl):
    s = S_CAD[sl]
    img = np.dstack([s, s, s])
    img[(LR[sl] >= 1) & (LR[sl] <= 5)] *= np.array([1.0, 0.93, 0.82])
    return np.clip(np.nan_to_num(img, nan=1.0), 0, 1)


def outline(ax, mask, color, lw=1.6, ls="-"):
    ax.contour(mask.astype(float), [0.5], colors=color, linewidths=lw, linestyles=ls)


def crop_axes(ax, title):
    ax.set_title(title, fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])


def plane_extrap_map(sl, rad=8, dsup=4):
    """CAD 없이 PCD 만으로 만든 이상 점수: 빈 픽셀에서 dsup px 이상 떨어진 같은 부품 측정점으로 국소 평면을 적합해
    중심에서 예측한 깊이와 측정의 차 (+ = 측정이 예측보다 위). design.md 2.1 의 단측 외삽을 단순화한 것."""
    r0, c0 = sl[0].start, sl[1].start
    hh, ww = sl[0].stop - r0, sl[1].stop - c0
    out = np.full((hh, ww), np.nan)
    for i in range(hh):
        for j in range(ww):
            r, c = r0 + i, c0 + j
            if not PROD[r, c]:
                continue
            rr, cc = np.mgrid[r - rad:r + rad + 1, c - rad:c + rad + 1]
            m = (PROD[rr, cc] & (LAB[rr, cc] == LAB[r, c]) & (DM[rr, cc] >= dsup)
                 & ((rr - r) ** 2 + (cc - c) ** 2 <= rad * rad) & ~((rr == r) & (cc == c)))
            if m.sum() < 12:
                continue
            zz = Z[rr[m], cc[m]]
            keep = np.abs(zz - np.median(zz)) < 1.0
            if keep.sum() < 12:
                continue
            A = np.c_[(rr[m] - r)[keep], (cc[m] - c)[keep], np.ones(keep.sum())]
            p = np.linalg.lstsq(A, zz[keep], rcond=None)[0]
            out[i, j] = -(Z[r, c] - p[2]) * RAYN[r, c]
    return out


def line_extrap(z_line, idx_fit, idx_eval):
    p = np.polyfit(idx_fit, z_line[idx_fit], 1)
    return np.polyval(p, idx_eval)


# ============================================================================ 사례 위치
CASE = {
    "A": dict(sl=(slice(560, 606), slice(254, 300)), row=585, cols=(262, 296), name="템플 왼쪽 끝 (TEMPLE_L)"),
    "B": dict(sl=(slice(316, 362), slice(100, 146)), row=336, cols=(112, 146), name="앞판 왼쪽 모서리 (COVER_REAR)"),
    "C": dict(sl=(slice(612, 658), slice(398, 444)), col=420, rows=(626, 652), name="템플 아래 외곽 (TEMPLE_L)"),
}
REC = {}

# ============================================================================ fig0 전체
fig, ax = plt.subplots(figsize=(15, 11.2))
ax.imshow(rgb_meas((slice(0, H), slice(0, W))), interpolation="nearest")
for k, cs in CASE.items():
    r, c = cs["sl"]
    ax.add_patch(Rectangle((c.start - 0.5, r.start - 0.5), c.stop - c.start, r.stop - r.start, fill=False, ec="#0a58ca", lw=2.5))
    ax.text(c.start - 4, r.start - 4, k, color="#0a58ca", fontsize=20, fontweight="bold", ha="right", va="bottom")
for txt, (y, x) in {"COVER_REAR (앞판)": (380, 60), "TEMPLE_R (위 템플)": (85, 520), "TEMPLE_L (아래 템플)": (690, 520),
                    "SPK": (270, 600), "SPK ": (470, 600), "지그(바닥판)": (735, 40)}.items():
    ax.text(x, y, txt.strip(), fontsize=11, color="#333", bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.5))
hand = [Rectangle((0, 0), 1, 1, fc=C_MISS), Rectangle((0, 0), 1, 1, fc=C_FLOAT), Rectangle((0, 0), 1, 1, fc=C_SKIRT),
        Rectangle((0, 0), 1, 1, fc=(0.9, 0.84, 0.74))]
ax.legend(hand, [f"측정 없음 = 구조광 그림자 ({MISS.mean() * 100:.1f} %)",
                 f"원인 1 그림자 경계 부유점 ({int(FLOAT.sum()):,} px)",
                 f"원인 2 스커트 ({int(SKIRT.sum()):,} px)", "제품(안경) 측정점"],
          loc="lower center", bbox_to_anchor=(0.5, -0.075), ncol=4, fontsize=11, frameon=False)
ax.set_title("실제 촬영 PCD (zivid_20261027_115940, 측정 깊이로 만든 카메라 시점 음영 렌더) — 구조광 그림자는 주로 제품 왼쪽(−u)에 생긴다",
             fontsize=13)
ax.set_xticks([])
ax.set_yticks([])
plt.tight_layout()
plt.savefig(OUT / "fig0_overview.png", dpi=130)
plt.close()

# ============================================================================ figA 그림자 경계 부유점
cs = CASE["A"]
sl, r_ = cs["sl"], cs["row"]
r0, c0 = sl[0].start, sl[1].start
fig = plt.figure(figsize=(17, 9.6))
gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.05], hspace=0.22, wspace=0.08)
a = [fig.add_subplot(gs[0, i]) for i in range(4)]
a[0].imshow(rgb_meas(sl, mark=False), interpolation="nearest")
crop_axes(a[0], "① 실측 PCD (보라 = 그림자, 측정 없음)")
a[1].imshow(rgb_cad(sl), interpolation="nearest")
crop_axes(a[1], "② CAD (같은 자세, 같은 픽셀 광선)")
pf = plane_extrap_map(sl)
up = np.where(PROD[sl], UP[sl], np.nan)
cm = plt.get_cmap("RdBu_r").copy()
cm.set_bad((0.93, 0.93, 0.93))
a[2].imshow(pf, cmap=cm, vmin=-1.2, vmax=1.2, interpolation="nearest")
crop_axes(a[2], "③ PCD만 보고 찾은 '튀는 점'\n(주변 면 외삽 대비, CAD 미사용)")
im = a[3].imshow(up, cmap=cm, vmin=-1.2, vmax=1.2, interpolation="nearest")
crop_axes(a[3], "④ CAD와 비교한 실제 오차\n(빨강 = 측정이 CAD보다 위로 뜸)")
for ax in a:
    ax.axhline(r_ - r0, color="#00b8d9", lw=1.3, ls="--")
cb = fig.colorbar(im, ax=a[2:4], shrink=0.8, pad=0.02)
cb.set_label("mm")
# 단면
ax = fig.add_subplot(gs[1, :])
c1, c2 = cs["cols"]
cols = np.arange(c1, c2)
x = (cols - c1) * PIX
zm = np.where(MEAS[r_, cols], Z[r_, cols], np.nan)
zc = ZC[r_, cols]
ref = np.nanmedian(zm)
first = int(np.argmax(np.isfinite(zm)))
fit = np.arange(first + 4, first + 15)
ev = np.arange(first, first + 4)
ex_m = line_extrap(zm, fit, np.arange(first, first + 15))
ex_c = line_extrap(zc, fit, ev)
ex_cl = line_extrap(zc, fit, np.arange(first, first + 15))
ax.axvspan(-0.5 * PIX, (first - 0.5) * PIX, color=C_MISS, alpha=0.7, lw=0)
ax.text((first / 2 - 0.5) * PIX, 0.55, "그림자\n(측정 없음)", ha="center", va="center", fontsize=11, color="#4b3f8f")
ax.plot(x, -(zc - ref), "-", color="k", lw=2.2, drawstyle="steps-mid", label="CAD 표면 (참값)")
ax.plot(x, -(zm - ref), "o", color="#0a58ca", ms=7, label="실측 PCD 점")
ax.plot(x[first:first + 15], -(ex_m - ref), "--", color="#1f9e4a", lw=2, label="PCD 안쪽 점(4–14 px)으로 그은 외삽선")
ax.plot(x[first:first + 15], -(ex_cl - ref), ":", color="#666", lw=1.6, label="CAD 안쪽(4–14 px)으로 그은 외삽선")
ax.fill_between(x[ev], -(zc[ev] - ref), -(zm[ev] - ref), color=C_FLOAT, alpha=0.25, lw=0)
dm_ = -(zm[ev] - ex_m[:4])
dc_ = -(zc[ev] - ex_c)
ax.annotate(f"실측 − 외삽선 = {dm_[0]:+.2f} … {dm_[3]:+.2f} mm\n→ PCD만 보면 정상(매끈하게 이어짐)",
            xy=(x[first + 1], -(zm[first + 1] - ref)), xytext=(x[first + 6], 0.75), fontsize=11,
            arrowprops=dict(arrowstyle="->", color="#1f9e4a"), color="#14662f")
ax.annotate(f"CAD − CAD 외삽선 = {dc_.min():+.2f} mm\n→ 실제 면은 여기서 내려간다 (PCD에 흔적 없음)",
            xy=(x[first], -(zc[first] - ref)), xytext=(x[first + 6], -1.45), fontsize=11,
            arrowprops=dict(arrowstyle="->", color="k"))
ax.set_ylim(-2.0, 1.1)
ax.set_xlim(x[0] - 0.15, x[-1] + 0.15)
ax.set_xlabel(f"픽셀 행 {r_} 을 따라 (mm, 1 px ≈ {PIX:.2f} mm, 오른쪽 = 제품 안쪽)")
ax.set_ylabel("높이 (mm, 위 = 카메라 쪽)")
ax.text(x[1], -1.85, "↓ 그림자 아래 지그 바닥은 16 mm 아래", fontsize=10, color="#555")
ax.text(x[-1], -0.75, "안쪽에서 실측이 CAD보다 0.1–0.3 mm 위인 것은 이 부위의 강체 정합 잔차(공통 성분)다.\n"
        "가장자리 판단은 각자 자기 안쪽 외삽선과 비교한 값으로 한다.", ha="right", fontsize=9.5, color="#555")
ax.legend(loc="upper right", fontsize=10.5)
ax.grid(alpha=0.3)
ax.set_title(f"⑤ 단면 (①–④의 하늘색 점선) — {cs['name']}", fontsize=12)
fig.suptitle("원인 1  그림자 경계 부유점: 측정면이 CAD의 가장자리 내림을 따라가지 않고 안쪽 면을 그대로 연장한다", fontsize=14, y=0.98)
plt.savefig(OUT / "figA_shadow.png", dpi=130, bbox_inches="tight")
plt.close()
band = (DM[sl] <= 3) & PROD[sl] & (LR[sl] == LAB[sl])
REC["A"] = dict(row=r_, cols=[c1, c2], meas_minus_extrap_mm=dm_.round(3).tolist(), cad_minus_extrap_mm=dc_.round(3).tolist(),
                crop_band_px=int(band.sum()), crop_band_float_px=int((band & (up > 0.3)).sum()),
                crop_band_cadfree_score_gt0p3_px=int((band & (pf > 0.3)).sum()),
                crop_band_up_median=float(np.nanmedian(up[band])), crop_band_cadfree_median=float(np.nanmedian(pf[band])))

# ============================================================================ figB 스커트
cs = CASE["B"]
sl, r_ = cs["sl"], cs["row"]
r0, c0 = sl[0].start, sl[1].start
fig = plt.figure(figsize=(17, 9.8))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.24, wspace=0.08)
a = [fig.add_subplot(gs[0, i]) for i in range(3)]
a[0].imshow(rgb_meas(sl, mark=False), interpolation="nearest")
outline(a[0], (LR[sl] >= 1) & (LR[sl] <= 5), C_CADL, lw=2.2)
crop_axes(a[0], "① 실측 PCD + CAD 제품 외곽선(초록)")
a[1].imshow(rgb_cad(sl), interpolation="nearest")
crop_axes(a[1], "② CAD (같은 자세)")
lab_img = np.zeros(LR[sl].shape)
lab_img[LR[sl] == 0] = 1
lab_img[(LR[sl] >= 1) & (LR[sl] <= 5)] = 2
lab_img[SKIRT[sl]] = 3
cmap = ListedColormap([(0.95, 0.95, 0.95), (0.72, 0.72, 0.72), (0.98, 0.88, 0.70), C_SKIRT])
a[2].imshow(lab_img, cmap=cmap, vmin=-0.5, vmax=3.5, interpolation="nearest")
outline(a[2], PROD[sl], "k", lw=1.4)
crop_axes(a[2], "③ 각 픽셀 광선이 CAD에서 맞는 대상\n(회색 = 지그, 살구 = 제품, 주황 = 스커트, 검정선 = PCD 제품 외곽)")
for ax in a:
    ax.axhline(r_ - r0, color="#00b8d9", lw=1.3, ls="--")
ax = fig.add_subplot(gs[1, :])
c1, c2 = cs["cols"]
cols = np.arange(c1, c2)
zm = np.where(MEAS[r_, cols], Z[r_, cols], np.nan)
zc = ZC[r_, cols]
jig = np.nanmedian(zc[LR[r_, cols] == 0])
hm, hc = jig - zm, jig - zc
sk = SKIRT[r_, cols]
ax.fill_between(cols, 0, hc, step="mid", color=(0.98, 0.88, 0.70), alpha=0.9, lw=0)
ax.plot(cols, hc, "-", color="k", lw=2.2, drawstyle="steps-mid", label="CAD 단면 (왼쪽 = 지그 바닥, 오른쪽 = 앞판)")
ax.axhspan(-1.2, 0, color=(0.72, 0.72, 0.72), alpha=0.6, lw=0)
for c in cols[sk]:
    ax.plot([c, c], [-0.2, 23], ":", color=C_SKIRT, lw=2)
ax.plot(cols, hm, "o", color="#0a58ca", ms=7, label="실측 PCD 점")
ax.plot(cols[sk], hm[sk], "o", color=C_SKIRT, mec="k", ms=10, label=f"스커트 점 {int(sk.sum())}개 (평가 라벨 = 제품)")
miss_c = cols[MISS[r_, cols]]
ax.axvspan(miss_c.min() - 0.5, miss_c.max() + 0.5, color=C_MISS, alpha=0.7, lw=0)
ax.text((miss_c.min() + miss_c.max()) / 2, 10, "그림자\n(측정 없음)", ha="center", fontsize=11, color="#4b3f8f")
xs = cols[sk]
ax.annotate("주황 점선 = 이 픽셀의 카메라 광선.\n광선은 앞판 옆을 지나 지그 바닥에 닿는다.\n"
            "광선 위 어느 깊이로 옮겨도 앞판 표면과 만나지 않는다.",
            xy=(xs.mean(), 8), xytext=(xs.max() + 3, 11), fontsize=11.5, arrowprops=dict(arrowstyle="->", color=C_SKIRT))
e_sk = Z[r_, cols][sk] - ZC[r_, cols][sk]
ax.set_ylim(-1.2, 24)
ax.set_xlim(c1 - 0.5, c2 - 0.5)
ax.set_xlabel(f"픽셀 열 (행 {r_}, 1 px ≈ {PIX:.2f} mm). 같은 픽셀 = 같은 광선이므로 광선 방향 이동 = 세로 이동")
ax.set_ylabel("지그 바닥 기준 높이 (mm)")
ax.legend(loc="lower right", fontsize=10.5, framealpha=0.95)
ax.grid(alpha=0.3)
ax.set_title(f"④ 단면 (①–③의 하늘색 점선) — {cs['name']}: 실측은 앞판 윗면 높이로 {int(sk.sum())} px(≈{sk.sum() * PIX:.1f} mm) 더 이어지지만 "
             f"CAD상 그 광선은 {np.median(-e_sk):.1f} mm 아래 지그에 닿는다", fontsize=12)
fig.suptitle("원인 2  스커트: 실루엣 바깥 광선이 제품 CAD를 지나지 않는다 → 점을 광선 방향으로 옮기는 보정은 원리상 불가", fontsize=14, y=0.98)
plt.savefig(OUT / "figB_skirt.png", dpi=130, bbox_inches="tight")
plt.close()
REC["B"] = dict(row=r_, cols=[c1, c2], skirt_px=int(sk.sum()), skirt_cols=cols[sk].tolist(),
                skirt_meas_minus_cad_depth_mm=e_sk.round(2).tolist(), crop_skirt_px=int(SKIRT[sl].sum()))

# ============================================================================ figC 단차: 혼합 없음
cs = CASE["C"]
sl, c_ = cs["sl"], cs["col"]
r0, c0 = sl[0].start, sl[1].start
fig = plt.figure(figsize=(17, 9.8))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.24, wspace=0.12, width_ratios=[1, 1, 1.1])
a = [fig.add_subplot(gs[0, i]) for i in range(2)]
a[0].imshow(rgb_meas(sl, mark=False), interpolation="nearest")
crop_axes(a[0], "① 실측 PCD (템플 → 지그, 약 21 mm 단차)")
a[1].imshow(rgb_cad(sl), interpolation="nearest")
crop_axes(a[1], "② CAD (같은 자세)")
for ax in a:
    ax.axvline(c_ - c0, color="#00b8d9", lw=1.3, ls="--")
# 모집단 막대 (analysis/README.md 2) 표, 단차 >= 1 mm 단면 1,587개)
axb = fig.add_subplot(gs[0, 2])
names = ["실측 PCD", "무블러 + 잡음\n(S0N)", "선형 평활 KERN5\n(단차를 넘어 섞음)"]
vals = [0.78, 0.79, 3.23]
bars = axb.barh(names[::-1], vals[::-1], color=["#0a58ca", "#9aa5b1", "#d9822b"])
for b_, v in zip(bars, vals[::-1]):
    axb.text(v + 0.05, b_.get_y() + b_.get_height() / 2, f"{v:.2f} px", va="center", fontsize=11)
axb.set_xlim(0, 3.9)
axb.set_xlabel("단면 한 줄당 '사이값' 픽셀 폭 (px)")
axb.set_title("③ 1 mm 이상 단차 단면 1,587개 전체\n실측 = 잡음만 있는 경우와 같다 (섞임 ≈ 0)", fontsize=11)
axb.grid(alpha=0.3, axis="x")
ax = fig.add_subplot(gs[1, :])
r1, r2 = cs["rows"]
rows = np.arange(r1, r2)
zm = np.where(MEAS[rows, c_], Z[rows, c_], np.nan)
zc = ZC[rows, c_]
k5 = np.array([0.18, 0.21, 0.22, 0.21, 0.18])
k5 /= k5.sum()
zb = np.convolve(np.pad(zc, 2, mode="edge"), k5, mode="valid")
jig = np.nanmedian(zc[LR[rows, c_] == 0])
ax.plot(rows, jig - zc, "-", color="k", lw=2.2, drawstyle="steps-mid", label="CAD 단면")
ax.plot(rows, jig - zb, "s--", color="#0a58ca", ms=7, mfc="white", lw=1.5, label="만약 카메라 평활(KERN5)이 단차를 넘어 섞었다면")
ax.plot(rows, jig - zm, "o", color="#d9822b", ms=8, label="실측 PCD 점")
step_i = int(np.argmax(np.abs(np.diff(zm))))
mid = (rows > rows[step_i] - 3) & (rows < rows[step_i] + 4)
fg, bg = zm[step_i], zm[step_i + 1]
nb_meas = int(np.sum((zm[mid] > min(fg, bg) + 0.15) & (zm[mid] < max(fg, bg) - 0.15)))
nb_blur = int(np.sum((zb[mid] > min(zc[mid].min(), zc[mid].max()) + 0.15) & (zb[mid] < max(zc[mid]) - 0.15)))
ax.annotate(f"실측: {zm[step_i]:.2f} → {zm[step_i + 1]:.2f} mm, 한 픽셀 만에 뛴다\n사이값 {nb_meas}개 = 섞인 점이 없다",
            xy=(rows[step_i] + 0.5, 10), xytext=(rows[step_i] + 3, 14), fontsize=11.5, arrowprops=dict(arrowstyle="->", color="#d9822b"))
ax.annotate(f"섞였다면 사이값 {nb_blur}개가 생겨야 한다\n→ 디블러가 되돌릴 대상이 PCD에 없다",
            xy=(rows[step_i] + 2, jig - zb[step_i + 2]), xytext=(rows[step_i] + 4, 4), fontsize=11.5,
            arrowprops=dict(arrowstyle="->", color="#0a58ca"))
ax.set_xlabel(f"픽셀 행 (열 {c_}, 1 px ≈ {PIX:.2f} mm, 아래 = +v)")
ax.set_ylabel("지그 바닥 기준 높이 (mm)")
ax.legend(loc="upper right", fontsize=10.5)
ax.grid(alpha=0.3)
ax.set_title(f"④ 단면 (①②의 하늘색 점선) — {cs['name']}", fontsize=12)
fig.suptitle("원인 3  카메라 평활: 1 mm 이상 단차를 넘어 섞지 않는다 → 디블러·혼합 픽셀 보정은 고칠 대상이 없다", fontsize=14, y=0.98)
plt.savefig(OUT / "figC_step.png", dpi=130, bbox_inches="tight")
plt.close()
REC["C"] = dict(col=c_, rows=[r1, r2], step_from_to_mm=[float(fg), float(bg)], between_meas=nb_meas, between_if_kern5=nb_blur)

REC["totals"] = dict(float_px=int(FLOAT.sum()), skirt_px=int(SKIRT.sum()), missing_frac=float(MISS.mean()))
(OUT / "cases.json").write_text(json.dumps(REC, ensure_ascii=False, indent=1))
print(json.dumps(REC, ensure_ascii=False, indent=1))
