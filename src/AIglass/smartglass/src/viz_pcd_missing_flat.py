"""납작하게 편(x–y 직교 투영) 그림에서 '진짜 결측'과 '원근에 의한 가림'을 같은 규칙으로 구분해 표시.
- 회색: 점 있음
- 빨강: 카메라 픽셀이 측정 실패한 곳(진짜 결측) — 결측 픽셀의 광선을 지그 상면 깊이까지 연장해 x–y 에 표시
- 흰색: 점이 없지만 카메라 결측도 아닌 곳 = 높은 부품이 그 뒤 지그를 가려 x–y 투영에서만 비어 보이는 곳
출력: results/f000/projection/pcd_missing_vs_occlusion.png
"""
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from align_init import fit_jig_plane  # noqa: E402
from common import RESULTS, load_pcd  # noqa: E402

plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
OUT = RESULTS / "f000/projection"
RES = 0.25

P = load_pcd()
G = np.load(RESULTS / "f007_diag/spectral/pixel_grid.npz")
col, row = G["col"].astype(float), G["row"].astype(float)
u, v = P[:, 0] / P[:, 2], P[:, 1] / P[:, 2]
# 픽셀 인덱스 → 광선 (u,v): 측정점으로 2차 다항 적합 (렌즈 보정 잔차 흡수)
def design(c, r):
    return np.c_[np.ones_like(c), c, r, c * c, c * r, r * r]
cu, *_ = np.linalg.lstsq(design(col, row), u, rcond=None)
cv, *_ = np.linalg.lstsq(design(col, row), v, rcond=None)
ci, ri = col.astype(int) - int(col.min()), row.astype(int) - int(row.min())
Wp, Hp = ci.max() + 1, ri.max() + 1
valid = np.zeros((Wp, Hp), bool); valid[ci, ri] = True
mc, mr = np.nonzero(~valid)
mc, mr = mc + col.min(), mr + row.min()
mu, mv = design(mc, mr) @ cu, design(mc, mr) @ cv
n, d = fit_jig_plane(P)
t = -d / (n[0] * mu + n[1] * mv + n[2])           # 결측 광선이 지그 상면과 만나는 깊이
Mx, My = t * mu, t * mv

x0, y0 = P[:, 0].min(), P[:, 1].min()
W = int((P[:, 0].max() - x0) / RES) + 1; H = int((P[:, 1].max() - y0) / RES) + 1
img = np.zeros((W, H), np.int8)                    # 0 = 흰색(점 없음)
ii = ((Mx - x0) / RES).astype(int); jj = ((My - y0) / RES).astype(int)
ok = (ii >= 0) & (ii < W) & (jj >= 0) & (jj < H)
img[ii[ok], jj[ok]] = 2                            # 2 = 빨강(진짜 결측)
pi_ = ((P[:, 0] - x0) / RES).astype(int); pj = ((P[:, 1] - y0) / RES).astype(int)
img[pi_, pj] = 1                                   # 1 = 회색(점 있음) — 점이 있으면 우선
ext = [x0, x0 + W * RES, y0 + H * RES, y0]
frac = {k: float((img == k).mean()) for k in (0, 1, 2)}
fig, ax = plt.subplots(figsize=(17, 12))
ax.imshow(img.T, extent=ext, cmap=ListedColormap(["#ffffff", "#8c8c8c", "#e0002a"]), vmin=0, vmax=2, interpolation="nearest")
ax.set_aspect("equal"); ax.set_xlabel("x_C (mm, 오른쪽)"); ax.set_ylabel("y_C (mm, 아래쪽)")
ax.set_title("카메라 PCD 원본을 납작하게 편 그림 — 회색 = 점 있음 · 빨강 = 카메라가 측정 못 한 진짜 결측 · "
             "흰색 = 원근 때문에 가려져 비어 보이는 곳(결측 아님)\n"
             f"격자 비율: 회색 {100 * frac[1]:.1f}% · 빨강 {100 * frac[2]:.1f}% · 흰색 {100 * frac[0]:.1f}%  (0.25 mm 격자)", fontsize=13)
plt.tight_layout(); plt.savefig(OUT / "pcd_missing_vs_occlusion.png", dpi=90); plt.close()
print(frac, "missing pixels", len(Mx))
