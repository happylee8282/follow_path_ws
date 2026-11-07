"""원본 Camera PCD(706,305점, 필터·비강체 보정 없음)를 지그 상면 평면에 직교 투영한 2D 상면도.

투영: T_jig(지그 점만으로 구한 강체 변환, 형상 왜곡 없음)로 CAD 좌표계에 놓은 뒤 지그 상면(Y_W=10) 평면에 투영.
  가로 = X_W(폭), 세로 = Z_W(길이), 색 = 지그 상면 기준 높이(Y_W-10). 0.3 mm 격자, 격자당 최상단 점.
보조: 카메라 자체 시점(핀홀 투영, x/z·y/z) 깊이 영상.
출력: results/f000/projection/pcd_projection_topview.png, pcd_projection_camera_view.png
"""
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LightSource  # noqa: E402

from common import RESULTS, load_pcd  # noqa: E402
from scene import transform  # noqa: E402

plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
OUT = RESULTS / "f000/projection"
OUT.mkdir(parents=True, exist_ok=True)


def raster(u, v, h, res, reducer=np.maximum, init=-np.inf):
    u0, v0 = u.min(), v.min()
    i = ((u - u0) / res).astype(int); j = ((v - v0) / res).astype(int)
    img = np.full((i.max() + 1, j.max() + 1), init)
    reducer.at(img, (i, j), h)
    img[~np.isfinite(img)] = np.nan
    return img, (u0, u0 + img.shape[0] * res, v0, v0 + img.shape[1] * res)


P = load_pcd()
T_jig = np.load(RESULTS / "f002/eval_sets.npz")["T_jig"]
X = transform(T_jig, P)
h = X[:, 1] - 10.0  # 지그 상면(Y_W = 10 mm) 기준 높이
img, ext = raster(X[:, 0], X[:, 2], h, 0.3)  # 0.2mm 는 점 간격(0.206)과 같아 빈 칸 모아레 발생 → 0.3mm
obs = np.isfinite(img)

fig, ax = plt.subplots(1, 2, figsize=(22, 13))
im = ax[0].imshow(img.T, origin="lower", extent=ext, cmap="turbo", vmin=-1, vmax=26, interpolation="nearest")
cb = plt.colorbar(im, ax=ax[0], fraction=0.035, pad=0.02); cb.set_label("지그 상면 기준 높이 (mm)", fontsize=13)
ax[0].set_title("원본 PCD 상면 투영 — 높이 색상\n(파랑 = 지그 상면, 노랑~빨강 = 안경 부품, 흰색 = 관측 없음)", fontsize=14)
ls = LightSource(azdeg=315, altdeg=40)
hs = ls.hillshade(np.nan_to_num(img, nan=np.nanmin(img)).T, vert_exag=2, dx=0.3, dy=0.3)
hs[~obs.T] = np.nan
cmap_g = plt.get_cmap("gray").copy(); cmap_g.set_bad("#ffd0d0")
ax[1].imshow(hs, origin="lower", extent=ext, cmap=cmap_g, interpolation="nearest")
ax[1].set_title("원본 PCD 상면 투영 — 음영(형상 확인용)\n(분홍 = 관측 없음: 구조광 그림자·혼합 픽셀)", fontsize=14)
for a in ax:
    # +Y(위)에서 내려다본 실제 모습: X_W 오른쪽, Z_W 아래쪽 (Z_W 를 위로 그리면 거울상이 됨)
    a.set_xlabel("X_W 폭 방향 (mm)", fontsize=12); a.set_ylabel("Z_W 길이 방향 (mm, 아래로 증가)", fontsize=12)
    a.set_aspect("equal"); a.invert_yaxis()
fig.suptitle(f"카메라 PCD 원본 {len(P):,}점을 지그 상면 평면에 직교 투영 (위에서 본 모습, 0.3 mm 격자, 필터·보정 없음)\n"
             f"관측 격자 {obs.sum():,} / 전체 {obs.size:,} (투영 범위 {ext[1]-ext[0]:.0f} × {ext[3]-ext[2]:.0f} mm)", fontsize=15)
plt.tight_layout(); plt.savefig(OUT / "pcd_projection_topview.png", dpi=90); plt.close()

# 카메라 자체 시점 (핀홀 투영): 카메라가 실제로 본 영상과 같은 배치
u, v = P[:, 0] / P[:, 2], P[:, 1] / P[:, 2]
du = 0.3 / np.median(P[:, 2])
dimg, dext = raster(u, -v, -P[:, 2], du)  # 가까운 점(작은 z) 우선
fig, a = plt.subplots(figsize=(16, 11))
im = a.imshow(-dimg.T, origin="lower", extent=dext, cmap="turbo_r", vmin=490, vmax=521, interpolation="nearest")
cb = plt.colorbar(im, ax=a, fraction=0.035); cb.set_label("카메라로부터 깊이 Z_C (mm)  (작을수록 카메라에 가까움 = 높음)", fontsize=12)
a.set_title("카메라 시점 깊이 영상 (핀홀 투영 x/z, y/z — Zivid 가 본 배치 그대로)", fontsize=14)
a.set_xlabel("x_C / z_C"); a.set_ylabel("-y_C / z_C"); a.set_aspect("equal")
plt.tight_layout(); plt.savefig(OUT / "pcd_projection_camera_view.png", dpi=90); plt.close()
print("saved", obs.sum(), obs.size, ext)
