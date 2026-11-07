"""카메라 PCD 의 빈 점(결측)을 음영 렌더링 위에 표시 (오차 무관, 측정 유무만).

실행: SG_SERIES=v3 (CAD 메쉬 f001_v2, 고정 평가 집합 f002_v2 사용; 없으면 구버전 v1 메쉬와 섞여 잘못된 그림이 됨).
카메라 픽셀 격자(results/f007_diag/spectral/pixel_grid.npz) 기준으로 픽셀마다 광선을 만들고,
정합된 CAD(Y3: 부품별 변환 + 변형 정점, 지그는 T_jig)에 광선을 쏴서 그 픽셀이 제품 위인지 지그 위인지 판단한다.
- 파랑: 제품 위 픽셀, 측정 점 있음(제품 라벨)
- 빨강: 제품 위 픽셀, 측정 점 없음(카메라 결측)
- 주황: 제품 위 픽셀, 측정 점은 있으나 제품 라벨이 아님(지그·미배정)
- 회색: 지그(참고), 어두운 회색: 지그 위 결측(그림자, 참고)
음영은 측정 픽셀은 PCD 국소 법선, 결측 픽셀은 CAD 법선으로 계산한다. 원본 PCD/CAD 는 읽기만 한다.
출력: results/f000/projection/pcd_coverage_render.png (+ _temples.png, .json)
"""
import json

import matplotlib
import numpy as np
import open3d as o3d

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.ndimage import uniform_filter  # noqa: E402

from cad_io import load_cached  # noqa: E402
from common import RESULTS, SERIES, load_pcd  # noqa: E402
from evaluate import load_sets  # noqa: E402
from nonrigid_experiments import bodies  # noqa: E402
from scene import CAD_CACHE, inv, transform  # noqa: E402
from segment import BODIES  # noqa: E402

plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
OUT = RESULTS / "f000/projection"
assert SERIES == "v3", "SG_SERIES=v3 로 실행 (Y3 변형 정점은 v2 CAD 메쉬 기준)"
EXP = RESULTS / "experiments_v3/Y3_perbody_devsel_trunc"

P = load_pcd()
SETS = load_sets()
LAB = SETS["label"]
G = np.load(RESULTS / "f007_diag/spectral/pixel_grid.npz")
col, row = G["col"].astype(int), G["row"].astype(int)
c0, r0 = col.min(), row.min()
Wp, Hp = col.max() - c0 + 1, row.max() - r0 + 1
ci, ri = col - c0, row - r0

# 픽셀 → 광선: u=x/z, v=y/z 를 (col,row) 2차 다항으로 적합 (viz_pcd_missing_flat.py 와 동일)
def design(c, r):
    c, r = c.astype(float), r.astype(float)
    return np.c_[np.ones_like(c), c, r, c * c, c * r, r * r]
cu, *_ = np.linalg.lstsq(design(col, row), P[:, 0] / P[:, 2], rcond=None)
cv, *_ = np.linalg.lstsq(design(col, row), P[:, 1] / P[:, 2], rcond=None)
RR, CC = np.meshgrid(np.arange(Hp) + r0, np.arange(Wp) + c0, indexing="ij")
D = np.c_[design(CC.ravel(), RR.ravel()) @ cu, design(CC.ravel(), RR.ravel()) @ cv, np.ones(CC.size)]
D /= np.linalg.norm(D, axis=1, keepdims=True)

# 카메라 좌표계의 정합 CAD 장면: 제품 = Y3 부품별 변환 + 변형 정점, 지그·자석 = T_jig
Tz = np.load(EXP / "transforms.npz")
Vz = np.load(EXP / "deformed_vertices.npz")
scene = o3d.t.geometry.RaycastingScene()
gid_group = {}
def add(V, T, grp):
    m = o3d.t.geometry.TriangleMesh()
    m.vertex.positions = o3d.core.Tensor(V.astype(np.float32))
    m.triangle.indices = o3d.core.Tensor(T.astype(np.int32))
    gid_group[scene.add_triangles(m)] = grp
for b, db in bodies().items():
    V = np.vstack([Vz[f"V_body{b}_part{k}"] for k in range(len(db.parts))])
    add(transform(inv(Tz[f"T_WC_body{b}"]), V), db.T, b)
for p in load_cached(CAD_CACHE):
    if p["group"] in ("jig", "magnet"):
        add(transform(inv(SETS["T_jig"]), p["vertices"]), p["triangles"], 0 if p["group"] == "jig" else -2)
r = scene.cast_rays(o3d.core.Tensor(np.c_[np.zeros_like(D), D].astype(np.float32)))
t_hit = r["t_hit"].numpy()
gid = r["geometry_ids"].numpy()
hit = np.isfinite(t_hit)
grp = np.full(len(D), -9)
grp[hit] = [gid_group[g] for g in gid[hit]]
Ncad = r["primitive_normals"].numpy().astype(float)
Ncad *= -np.sign((Ncad * D).sum(1))[:, None]
grp = grp.reshape(Hp, Wp); Ncad = Ncad.reshape(Hp, Wp, 3)

# 측정 격자
meas = np.zeros((Hp, Wp), bool); meas[ri, ci] = True
lab = np.full((Hp, Wp), -9); lab[ri, ci] = LAB
X = np.full((Hp, Wp, 3), np.nan); X[ri, ci] = P

# PCD 국소 법선: ±2 픽셀 중앙 차분의 외적 (결측 이웃이면 CAD 법선 사용)
k = 2
dxs = np.full_like(X, np.nan); dys = np.full_like(X, np.nan)
dxs[:, k:-k] = X[:, 2 * k:] - X[:, :-2 * k]
dys[k:-k] = X[2 * k:] - X[:-2 * k]
Npcd = np.cross(dxs, dys)
Npcd /= np.linalg.norm(Npcd, axis=2, keepdims=True)
Npcd *= -np.sign((Npcd * D.reshape(Hp, Wp, 3)).sum(2))[..., None]
okn = np.isfinite(Npcd).all(2) & meas
N = np.where(okn[..., None], Npcd, Ncad)
N = np.nan_to_num(N)
for a in range(3):  # 가벼운 평활 (센서 잡음으로 음영이 지글거리지 않게)
    N[..., a] = uniform_filter(N[..., a], 3)
N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-9)

# 조명 (카메라 쪽 + 좌상단에서), 램버트 + 주변광
L = np.array([-0.45, -0.55, -1.0]); L /= np.linalg.norm(L)
shade = 0.38 + 0.62 * np.clip((N * L).sum(2), 0, 1)

on_prod = grp >= 1
cat = np.zeros((Hp, Wp), np.int8)                       # 0 배경(광선이 아무것도 안 맞음)
cat[(grp == 0) | (grp == -2)] = 4                        # 지그·자석 (측정)
cat[((grp == 0) | (grp == -2)) & ~meas] = 5              # 지그 위 결측
cat[on_prod & meas & (lab >= 1)] = 1                     # 파랑
cat[on_prod & ~meas] = 2                                 # 빨강
cat[on_prod & meas & (lab < 1)] = 3                      # 주황
cat[(grp == -9) & meas] = 4                              # CAD 밖이지만 측정 있음 → 회색
COL = {0: (0.08, 0.08, 0.08), 1: (0.29, 0.56, 0.85), 2: (0.85, 0.25, 0.17), 3: (0.95, 0.66, 0.19),
       4: (0.36, 0.36, 0.36), 5: (0.20, 0.20, 0.20)}
img = np.zeros((Hp, Wp, 3))
for kk, c in COL.items():
    img[cat == kk] = c
img *= shade[..., None]
img[cat == 0] = COL[0]

# 통계: 제품 위 픽셀 기준
stats = dict(product_pixels=int(on_prod.sum()), measured_product_label=int((cat == 1).sum()),
             missing=int((cat == 2).sum()), measured_other_label=int((cat == 3).sum()),
             grid_missing_total=int((~meas).sum()), grid_pixels=int(meas.size))
per_body = {}
for b, (nm, _) in BODIES.items():
    m = grp == b
    per_body[nm] = dict(pixels=int(m.sum()), measured=round(float((m & meas & (lab >= 1)).sum() / m.sum()), 4),
                        missing=round(float((m & ~meas).sum() / m.sum()), 4),
                        other_label=round(float((m & meas & (lab < 1)).sum() / m.sum()), 4))
stats["per_body"] = per_body
(OUT / "pcd_coverage_render.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))

# 방향: 프레임(COVER_REAR)이 위로 오도록 회전 (카메라 영상 기준 회전만, 거울상 없음)
fy, fx = [a.mean() for a in np.nonzero(grp == 1)]
ty, tx = [a.mean() for a in np.nonzero(np.isin(grp, (2, 3)))]
if abs(fx - tx) > abs(fy - ty):
    k_rot = -1 if fx < tx else 1                         # 프레임이 왼쪽이면 시계 방향 90°
else:
    k_rot = 0 if fy < ty else 2
orient = lambda a: np.rot90(a, k_rot)
img_v, grp_v = orient(img), orient(grp)
s = stats
legend = [Patch(color=COL[1], label=f"측정 점 있음 (제품) {100 * s['measured_product_label'] / s['product_pixels']:.1f}%"),
          Patch(color=COL[2], label=f"측정 점 없음 (카메라 결측) {100 * s['missing'] / s['product_pixels']:.1f}%"),
          Patch(color=COL[3], label=f"측정 점은 있으나 다른 라벨 (지그·미배정) {100 * s['measured_other_label'] / s['product_pixels']:.1f}%"),
          Patch(color=COL[4], label="지그 (참고)"), Patch(color=COL[5], label="지그 위 결측·그림자 (참고)")]
fig, ax = plt.subplots(figsize=(img_v.shape[1] / 52, img_v.shape[0] / 52 + 1.2))
ax.imshow(img_v, interpolation="nearest")
ax.set_axis_off()
ax.legend(handles=legend, loc="lower center", ncol=3, fontsize=11, framealpha=0.85, facecolor="#222222", labelcolor="white")
ax.set_title("카메라 PCD 측정 유무 — 카메라 픽셀마다 정합 CAD(Y3)에 광선을 쏴 제품 위 픽셀만 파랑/빨강 표시 (오차 무관, % = 제품 위 픽셀 대비)",
             fontsize=12)
plt.tight_layout(); plt.savefig(OUT / "pcd_coverage_render.png", dpi=110); plt.close()

# 템플 확대 (좌/우)
fig, axs = plt.subplots(1, 2, figsize=(16, 13))
for a, b in zip(axs, (2, 3)):
    ys, xs = np.nonzero(grp_v == b)
    pad = 12
    a.imshow(img_v[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad], interpolation="nearest")
    a.set_title(f"{BODIES[b][0]}: 측정 {100 * per_body[BODIES[b][0]]['measured']:.1f}% · 결측 {100 * per_body[BODIES[b][0]]['missing']:.1f}%",
                fontsize=13)
    a.set_axis_off()
fig.legend(handles=legend[:3], loc="lower center", ncol=3, fontsize=11)
plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.savefig(OUT / "pcd_coverage_render_temples.png", dpi=100); plt.close()
print(json.dumps(stats, ensure_ascii=False), "rot90 k", k_rot)
