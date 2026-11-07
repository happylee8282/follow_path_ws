"""기존 PCD(zivid_20261027_115940) vs 신규 PCD(1027_median7_2230) 해상도 비교 (사용자 요청 2026-10-28).

수치: 픽셀 격자, 각 피치, 작업 거리, 점 간격(지그·제품), 면적당 점 수, 점 수, 빈 픽셀, 파일 크기,
      CAD 미사용 깊이 잡음(지그 상면 국소 평면 잔차, 반경 = 3 × 점 간격).
그림: 같은 위치(지그 기준 변환 T_jig 로만 맞춤, 제품 정합 없음)의 12 × 12 mm 확대 — 점 배치와 깊이.
출력: results/f000_v5/projection/pcd_resolution_compare.{png,json}
"""
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from common import RESULTS, ROOT, load_pcd, save_json  # noqa: E402
from pixgrid import pixel_grid  # noqa: E402
from scene import transform  # noqa: E402

plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
OUT = RESULTS / "f000_v5" / "projection"
PCDS = [("기존", ROOT / "data/PCD/zivid_20261027_115940.pcd", "v4"), ("신규 median7", ROOT / "data/PCD/1027_median7_2230.pcd", "v5")]


def main():
    rows, data = {}, {}
    for nm, path, ser in PCDS:
        P = load_pcd(path)
        r, c, g = pixel_grid(P)
        E = np.load(RESULTS / f"f002_{ser}" / "eval_sets.npz")
        lab, valid = E["label"], E["valid"]
        tree = cKDTree(P)
        d = tree.query(P, k=2)[0][:, 1]
        jig, prod = (lab == 0) & valid, (lab >= 1) & valid
        sp_j, sp_p = float(np.median(d[jig])), float(np.median(d[prod]))
        # CAD 미사용 깊이 잡음: 지그 상면 국소 평면 잔차 (반경 3 × 점 간격, 무작위 3000 점)
        rng = np.random.default_rng(0)
        q = rng.choice(np.nonzero(jig)[0], 3000, replace=False)
        rad = 2.2  # 두 PCD 공통 반경 (신규 PCD 는 이보다 작으면 이웃 점이 부족)
        res = []
        for i, nb in zip(q, tree.query_ball_point(P[q], rad)):
            if len(nb) >= 12:
                X = P[nb] - P[nb].mean(0)
                res.append(np.sqrt(max(np.linalg.eigvalsh(X.T @ X / len(nb))[0], 0)))
        rows[nm] = dict(file=path.name, file_MB=round(path.stat().st_size / 1e6, 2), n_points=int(len(P)),
                        grid_rows=g["n_rows"], grid_cols=g["n_cols"], pitch_mrad=round(g["pitch_u_rad"] * 1e3, 4),
                        working_distance_mm=[round(float(np.percentile(P[:, 2], 5)), 1), round(float(np.percentile(P[:, 2], 95)), 1)],
                        spacing_jig_mm=round(sp_j, 3), spacing_product_mm=round(sp_p, 3),
                        density_product_pts_per_mm2=round(1 / sp_p ** 2, 2), n_product_valid=int(prod.sum()),
                        missing_pixel_pct=round(100 * (1 - g["fill_fraction"]), 1),
                        fov_mm=[round(float(np.ptp(P[:, 0])), 1), round(float(np.ptp(P[:, 1])), 1)],
                        depth_noise_jig_median_mm=round(float(np.median(res)), 4), noise_patch_radius_mm=round(rad, 2))
        data[nm] = (transform(E["T_jig"], P), P, lab)
    save_json(rows, OUT / "pcd_resolution_compare.json")
    # 확대: 오른쪽 템플 바깥 모서리 근처 12 x 12 mm (CAD 좌표, 지그 기준)
    win = dict(x=(41.0, 53.0), z=(-6.0, 6.0))
    fig, ax = plt.subplots(1, 2, figsize=(18, 9.2))
    for a, (nm, _, _) in zip(ax, PCDS):
        X, P, lab = data[nm]
        m = (X[:, 0] >= win["x"][0]) & (X[:, 0] < win["x"][1]) & (X[:, 2] >= win["z"][0]) & (X[:, 2] < win["z"][1])
        k = a.scatter(X[m, 0], X[m, 2], c=X[m, 1] - 10.0, s=9 if nm == "기존" else 60, cmap="turbo", vmin=-1, vmax=26,
                      edgecolors="none")
        rr = rows[nm]
        a.set_title(f"{nm}: {rr['file']}\n12 × 12 mm 안 {m.sum():,}점 · 점 간격 {rr['spacing_product_mm']} mm · "
                    f"{rr['density_product_pts_per_mm2']} 점/mm²", fontsize=13)
        a.set_xlim(*win["x"]); a.set_ylim(*win["z"]); a.set_aspect("equal"); a.invert_yaxis()
        a.set_xlabel("X_W (mm)"); a.set_ylabel("Z_W (mm)")
    plt.colorbar(k, ax=ax, fraction=0.025).set_label("지그 상면 기준 높이 (mm)")
    fig.suptitle("같은 위치(템플 모서리 부근) 12 × 12 mm 확대 — 위치 맞춤은 지그 기준 변환만 사용, 제품 정합·필터 없음", fontsize=14)
    plt.savefig(OUT / "pcd_resolution_compare.png", dpi=85, bbox_inches="tight")
    plt.close()
    print(json.dumps(rows, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
