"""원본 카메라 PCD(706,305점, 정합·필터 없음)를 깊이 방향으로 눌러 2D 평면 이미지로 만든다.
카메라 좌표계 x_C(오른쪽), y_C(아래쪽)를 그대로 쓰고 깊이 z_C 는 버린다(직교 투영). 0.25 mm 격자.
출력: results/f000/projection/pcd_flatten_plain.png (점 위치만, 흑백), pcd_flatten_depth.png (깊이 색)
"""
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import RESULTS, load_pcd  # noqa: E402

plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
OUT = RESULTS / "f000/projection"
OUT.mkdir(parents=True, exist_ok=True)
RES = 0.25

P = load_pcd()
x, y, z = P[:, 0], P[:, 1], P[:, 2]
x0, y0 = x.min(), y.min()
i = ((x - x0) / RES).astype(int); j = ((y - y0) / RES).astype(int)
W, H = i.max() + 1, j.max() + 1
cnt = np.zeros((W, H)); np.add.at(cnt, (i, j), 1)
near = np.full((W, H), np.inf); np.minimum.at(near, (i, j), z)  # 격자당 카메라에 가장 가까운 점(위에서 보이는 면)
near[~np.isfinite(near)] = np.nan
ext = [x0, x0 + W * RES, y0 + H * RES, y0]  # y_C 아래쪽 증가 → 카메라 영상과 같은 방향

fig, ax = plt.subplots(figsize=(16, 11.5))
ax.imshow((cnt > 0).T, extent=ext, cmap="gray_r", interpolation="nearest", vmin=0, vmax=1.6)
ax.set_aspect("equal"); ax.set_xlabel("x_C (mm, 오른쪽)"); ax.set_ylabel("y_C (mm, 아래쪽)")
ax.set_title(f"카메라 PCD 원본 {len(P):,}점 — 깊이 방향으로 눌러 만든 2D 평면 (점 있는 곳 = 회색, 빈 곳 = 흰색: 그림자·누락)\n"
             f"카메라 좌표계 x–y 직교 투영, {RES} mm 격자, 정합·필터 없음", fontsize=13)
plt.tight_layout(); plt.savefig(OUT / "pcd_flatten_plain.png", dpi=90); plt.close()

fig, ax = plt.subplots(figsize=(17, 11.5))
im = ax.imshow(near.T, extent=ext, cmap="turbo_r", vmin=490, vmax=521, interpolation="nearest")
cb = plt.colorbar(im, ax=ax, fraction=0.035); cb.set_label("카메라로부터 깊이 z_C (mm) — 작을수록 높음(카메라에 가까움)", fontsize=12)
ax.set_aspect("equal"); ax.set_xlabel("x_C (mm, 오른쪽)"); ax.set_ylabel("y_C (mm, 아래쪽)")
ax.set_title(f"카메라 PCD 원본 {len(P):,}점 — 2D 평면에 깊이를 색으로 표시 (빨강 = 안경 부품, 파랑·보라 = 지그 상면)\n"
             f"카메라 좌표계 x–y 직교 투영, {RES} mm 격자, 정합·필터 없음", fontsize=13)
plt.tight_layout(); plt.savefig(OUT / "pcd_flatten_depth.png", dpi=90); plt.close()
print("grid", W, H, "occupied", int((cnt > 0).sum()), "max pts/cell", int(cnt.max()))
