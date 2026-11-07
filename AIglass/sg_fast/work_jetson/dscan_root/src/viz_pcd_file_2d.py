"""임의 PCD 파일 하나의 2D 깊이 히트맵 (viz_temp_quality50 와 같은 형식, 사용자 요청 2026-10-28: E1_1028_1626.pcd).

정합·분할·필터 없이 PCD 파일 자체를 카메라 픽셀 격자(2D)에 깊이 z_C 로 그린다.
점 간격: 픽셀 간격 ≈ median(z_C) × 픽셀 피치, 최근접 점 간격 = 각 점에서 가장 가까운 다른 점까지 거리의 중앙값.
출력: results/pcd2d/<stem>_2d.{png,json}
사용 (src 에서): ../.venv/bin/python viz_pcd_file_2d.py ../data/PCD/E1_1028_1626.pcd
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from common import RESULTS, ROOT, load_pcd, save_json, sha256  # noqa: E402
from viz_temp_quality50 import depth_image  # noqa: E402

plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
OUT = RESULTS / "pcd2d"


def render(path):
    path = Path(path).resolve()
    P = load_pcd(path)
    Z, info = depth_image(P)
    nn = cKDTree(P).query(P, k=2, workers=-1)[0][:, 1]
    zmed = float(np.median(P[:, 2]))
    r = dict(file=str(path.relative_to(ROOT)), sha256=sha256(path), n_points=int(len(P)), grid_rows=info["n_rows"],
             grid_cols=info["n_cols"], pitch_mrad=round(info["pitch_u_rad"] * 1e3, 4), depth_median_mm=round(zmed, 2),
             pixel_spacing_mm=round(zmed * info["pitch_u_rad"], 4), nn_spacing_median_mm=round(float(np.median(nn)), 4),
             nn_spacing_p95_mm=round(float(np.percentile(nn, 95)), 4),
             missing_pixel_pct=round(100 * (1 - info["fill_fraction"]), 2),
             fov_mm=[round(float(np.ptp(P[:, 0])), 1), round(float(np.ptp(P[:, 1])), 1)], pixel_grid=info)
    lo, hi = np.percentile(P[:, 2], [1, 99.5])
    cm = plt.get_cmap("turbo_r").copy()
    cm.set_bad("#ffffff")
    h, w = Z.shape
    fig, ax = plt.subplots(figsize=(11, 8.4 * h / w + 1.2) if h >= w else (14, 11.5 * h / w + 1.6))
    k = ax.imshow(Z, cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
    plt.colorbar(k, ax=ax, fraction=0.04, pad=0.02).set_label("깊이 z_C (mm, 작을수록 카메라에 가까움)")
    ax.set_title(f"{path.name}\n{r['n_points']:,}점, {h}행 × {w}열, 픽셀 간격 ≈ {r['pixel_spacing_mm']:.3f} mm, "
                 f"최근접 점 간격 {r['nn_spacing_median_mm']:.3f} mm, 빈 픽셀 {r['missing_pixel_pct']:.1f} % (흰색)", fontsize=11)
    ax.set_xlabel("열 (col)")
    ax.set_ylabel("행 (row)")
    fig.suptitle("PCD 파일 자체 — 정합·분할·필터 없음 (카메라 픽셀 격자 2D, 색 = 깊이)", fontsize=12)
    plt.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT / f"{path.stem}_2d.png", dpi=90)
    plt.close()
    save_json(r, OUT / f"{path.stem}_2d.json")
    print({k_: v for k_, v in r.items() if k_ not in ("sha256", "pixel_grid")})
    print("saved", OUT / f"{path.stem}_2d.png")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        render(p)
