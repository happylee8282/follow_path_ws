"""원본 카메라 PCD 의 결측(점이 비어 있는 곳)을 카메라 픽셀 격자에서 표시.
PCD 는 비조직화로 저장됐지만 점이 규칙적인 픽셀 광선 격자(u=x/z, v=y/z, pitch≈4.016e-4 rad) 위에 있어
1점=1픽셀로 복원된다(results/f007_diag/spectral, preprocess 검증). 복원 격자에서 점이 없는 픽셀 = 측정 결측.
(x–y 로 눌러 펴면 원근 때문에 부품에 가려진 지그 영역이 빈 띠로 보여 결측과 섞이므로, 결측은 픽셀 격자로 판정)
출력: results/f000/projection/pcd_missing_pixels.png, pcd_missing_pixels.json
"""
import json

import matplotlib
import numpy as np
from scipy import ndimage

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from common import RESULTS, load_pcd  # noqa: E402

plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
OUT = RESULTS / "f000/projection"

P = load_pcd()
u, v, z = P[:, 0] / P[:, 2], P[:, 1] / P[:, 2], P[:, 2]
# 검증된 픽셀 격자(results/f007_diag/spectral/pixel_grid.npz: 점별 row/col, 1점=1픽셀, 광선 잔차 ≤0.003 px) 사용
G = np.load(RESULTS / "f007_diag/spectral/pixel_grid.npz")
i, j = G["col"].astype(int), G["row"].astype(int)
i -= i.min(); j -= j.min()
W, H = i.max() + 1, j.max() + 1
pitch = float(np.median(np.abs(np.diff(u[np.argsort(i)]))[np.diff(np.sort(i)) == 1])) if False else 4.016e-4
cnt = np.zeros((W, H), int); np.add.at(cnt, (i, j), 1)
depth = np.full((W, H), np.nan); depth[i, j] = z
valid = cnt > 0
missing = ~valid
# 결측 덩어리 크기 분류
lab, n = ndimage.label(missing)
sizes = ndimage.sum(missing, lab, range(1, n + 1))
mm2_per_px = (pitch * np.median(z)) ** 2
big = np.isin(lab, np.nonzero(sizes * mm2_per_px >= 1.0)[0] + 1)  # 1 mm² 이상 덩어리
rep = dict(grid=[int(W), int(H)], pitch_rad=pitch, pitch_mm_at_median_z=pitch * float(np.median(z)),
           pixels_total=int(W * H), pixels_with_point=int(valid.sum()), pixels_missing=int(missing.sum()),
           missing_fraction=float(missing.mean()), duplicate_pixels=int((cnt > 1).sum()),
           missing_regions_ge_1mm2=int((sizes * mm2_per_px >= 1.0).sum()),
           missing_in_regions_ge_1mm2_fraction_of_missing=float(big.sum() / max(missing.sum(), 1)),
           largest_missing_regions_mm2=np.round(np.sort(sizes)[::-1][:8] * mm2_per_px, 1).tolist())
(OUT / "pcd_missing_pixels.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))

fig, ax = plt.subplots(1, 2, figsize=(26, 10.5), gridspec_kw=dict(width_ratios=[1, 1]))
ext = [0, W, H, 0]
g = np.where(valid, depth, np.nan)
ax[0].imshow(g.T, extent=ext, cmap="gray_r", vmin=490, vmax=521, interpolation="nearest")
ov = np.ma.masked_where(~missing.T, np.ones_like(missing.T, float))
ax[0].imshow(ov, extent=ext, cmap=ListedColormap(["#e0002a"]), interpolation="nearest", alpha=0.9)
ax[0].set_title(f"카메라 픽셀 격자 {W}×{H} — 회색 = 점 있음(밝을수록 높음·카메라에 가까움), 빨강 = 점 없음(결측)\n"
                f"결측 {missing.sum():,} 픽셀 = {100 * missing.mean():.1f}%  (픽셀 1개 ≈ {pitch * np.median(z):.3f} mm)", fontsize=14)
ax[1].imshow(np.where(missing, 1.0, 0.0).T, extent=ext, cmap=ListedColormap(["#f2f2f2", "#e0002a"]), interpolation="nearest")
ax[1].set_title("결측만 표시 (빨강) — 부품 옆 띠 = 구조광 그림자, 둥근 구멍 = 지그 카운터보어/관통홀, 테두리 점들 = 경계 무효 픽셀", fontsize=13)
for a in ax:
    a.set_xlabel("픽셀 열 (u, 카메라 오른쪽)"); a.set_ylabel("픽셀 행 (v, 카메라 아래쪽)"); a.set_aspect("equal")
plt.tight_layout(); plt.savefig(OUT / "pcd_missing_pixels.png", dpi=80); plt.close()
print(json.dumps(rep, ensure_ascii=False))
