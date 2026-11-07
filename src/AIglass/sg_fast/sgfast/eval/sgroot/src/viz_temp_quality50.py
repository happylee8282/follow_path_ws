"""temp 50장 촬영(zivid_quality50_1028_1537) 각 PCD 의 2D 깊이 히트맵 (사용자 요청 2026-10-28).

viz_pcd_2d.raw_compare 와 같은 방식: 정합·분할·필터 없이 PCD 파일 자체를 카메라 픽셀 격자(2D)에 깊이 z_C 로 그린다.
점 간격: 픽셀 간격 ≈ median(z_C) × 픽셀 피치, 최근접 점 간격 = 각 점에서 가장 가까운 다른 점까지 거리의 중앙값.
입력(읽기 전용): data/temp/zivid_quality50_1028_1537/quality_XX.pcd
출력: results/temp_quality50/
  - 2d/quality_XX_2d.png  : 장별 픽셀 격자 깊이 히트맵 (50장 공통 색 범위)
  - quality50_montage.png : 50장 한눈에 보기
  - quality50_trend.png   : 장별 점 수·점 간격 추이
  - quality50_summary.{json,csv}
사용 (src 에서): ../.venv/bin/python viz_temp_quality50.py
"""
import csv

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from common import RESULTS, ROOT, load_pcd, save_json, sha256  # noqa: E402
from pixgrid import pixel_grid  # noqa: E402

plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
SRC = ROOT / "data/temp/zivid_quality50_1028_1537"
OUT = RESULTS / "temp_quality50"
(OUT / "2d").mkdir(parents=True, exist_ok=True)


def depth_image(P):
    r, c, info = pixel_grid(P)
    Z = np.full((info["n_rows"], info["n_cols"]), np.nan)
    Z[r, c] = P[:, 2]
    return Z, info


def main():
    files = sorted(SRC.glob("quality_*.pcd"))
    assert len(files) == 50, len(files)
    rows, imgs = [], []
    for f in files:
        P = load_pcd(f)
        Z, info = depth_image(P)
        nn = cKDTree(P).query(P, k=2, workers=-1)[0][:, 1]
        zmed = float(np.median(P[:, 2]))
        rows.append(dict(file=f.name, sha256=sha256(f), n_points=int(len(P)), grid_rows=info["n_rows"],
                         grid_cols=info["n_cols"], pitch_mrad=round(info["pitch_u_rad"] * 1e3, 4),
                         depth_median_mm=round(zmed, 2), pixel_spacing_mm=round(zmed * info["pitch_u_rad"], 4),
                         nn_spacing_median_mm=round(float(np.median(nn)), 4),
                         nn_spacing_p95_mm=round(float(np.percentile(nn, 95)), 4),
                         missing_pixel_pct=round(100 * (1 - info["fill_fraction"]), 2),
                         depth_p1_mm=float(np.percentile(P[:, 2], 1)), depth_p995_mm=float(np.percentile(P[:, 2], 99.5))))
        imgs.append(Z)
        print(f"{f.name}: {len(P):,}점, {info['n_rows']}x{info['n_cols']}, 픽셀 간격 {rows[-1]['pixel_spacing_mm']} mm, "
              f"최근접 {rows[-1]['nn_spacing_median_mm']} mm, 빈 픽셀 {rows[-1]['missing_pixel_pct']} %")

    # 50장 공통 색 범위 (장별 1–99.5 백분위의 중앙값) → 장끼리 색 비교 가능
    lo = float(np.median([r["depth_p1_mm"] for r in rows]))
    hi = float(np.median([r["depth_p995_mm"] for r in rows]))
    cm = plt.get_cmap("turbo_r").copy()
    cm.set_bad("#ffffff")

    # 1) 장별 히트맵 (기존 raw_compare 형식)
    for r, Z in zip(rows, imgs):
        fig, ax = plt.subplots(figsize=(10, 11.5))
        k = ax.imshow(Z, cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
        plt.colorbar(k, ax=ax, fraction=0.04, pad=0.02).set_label("깊이 z_C (mm, 작을수록 카메라에 가까움)")
        ax.set_title(f"{r['file']}\n{r['n_points']:,}점, {r['grid_rows']}행 × {r['grid_cols']}열, "
                     f"픽셀 간격 ≈ {r['pixel_spacing_mm']:.3f} mm, 최근접 점 간격 {r['nn_spacing_median_mm']:.3f} mm, "
                     f"빈 픽셀 {r['missing_pixel_pct']:.1f} % (흰색)", fontsize=11)
        ax.set_xlabel("열 (col)")
        ax.set_ylabel("행 (row)")
        fig.suptitle("PCD 파일 자체 — 정합·분할·필터 없음 (카메라 픽셀 격자 2D, 색 = 깊이, 50장 공통 색 범위)", fontsize=12)
        plt.tight_layout()
        plt.savefig(OUT / "2d" / f"{r['file'][:-4]}_2d.png", dpi=90)
        plt.close()

    # 2) 50장 몽타주
    fig, axs = plt.subplots(5, 10, figsize=(30, 22))
    for a, r, Z in zip(axs.flat, rows, imgs):
        k = a.imshow(Z, cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
        a.set_title(f"{r['file'][8:10]}  {r['n_points']:,}점\n간격 {r['pixel_spacing_mm']:.3f} / {r['nn_spacing_median_mm']:.3f} mm",
                    fontsize=11)
        a.set_xticks([])
        a.set_yticks([])
    fig.subplots_adjust(top=0.92, right=0.93, hspace=0.22, wspace=0.08)
    fig.colorbar(k, cax=fig.add_axes([0.945, 0.3, 0.008, 0.4])).set_label("깊이 z_C (mm, 작을수록 카메라에 가까움)", fontsize=13)
    n = np.array([r["n_points"] for r in rows])
    ps = np.array([r["pixel_spacing_mm"] for r in rows])
    ns = np.array([r["nn_spacing_median_mm"] for r in rows])
    fig.suptitle(f"zivid_quality50_1028_1537 — 50장 카메라 픽셀 격자 깊이 히트맵 (정합·필터 없음, 흰색 = 측정 없음)\n"
                 f"점 수 {n.min():,}–{n.max():,} (평균 {n.mean():,.0f}), 간격(장별 제목) = 픽셀 간격 {ps.mean():.4f} mm / "
                 f"최근접 점 간격 {ns.mean():.4f} mm, 격자 {rows[0]['grid_rows']}행 × 472–476열", fontsize=16, y=0.97)
    plt.savefig(OUT / "quality50_montage.png", dpi=70, bbox_inches="tight")
    plt.close()

    # 3) 장별 점 수·점 간격 추이
    idx = np.arange(1, 51)
    fig, ax = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    ax[0].plot(idx, n, "o-", color="#2a78d6", ms=4)
    ax[0].axhline(n.mean(), color="#888888", lw=1, ls="--")
    ax[0].set_ylabel("점 수")
    ax[0].set_title(f"점 수: 평균 {n.mean():,.0f}, 표준편차 {n.std(ddof=1):,.0f}, 범위 {n.min():,}–{n.max():,}")
    ax[1].plot(idx, ps, "o-", color="#eb6834", ms=4, label="픽셀 간격 ≈ median(z_C) × 피치")
    ax[1].plot(idx, ns, "s-", color="#1baf7a", ms=4, label="최근접 점 간격 (중앙값)")
    ax[1].set_ylabel("점 간격 (mm)")
    ax[1].set_ylim(0.355, 0.375)  # 장별 차이 ≤ 0.0002 mm — 확대하면 반올림 계단이 잡음처럼 보임
    ax[1].set_xlabel("촬영 번호")
    ax[1].legend(loc="best")
    ax[1].set_title(f"점 간격: 픽셀 {ps.mean():.4f} ± {ps.std(ddof=1):.4f} mm, 최근접 {ns.mean():.4f} ± {ns.std(ddof=1):.4f} mm")
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle("zivid_quality50_1028_1537 — 장별 점 수·점 간격", fontsize=14)
    plt.tight_layout()
    plt.savefig(OUT / "quality50_trend.png", dpi=90)
    plt.close()

    summary = dict(source=str(SRC.relative_to(ROOT)), n_files=len(rows), color_range_mm=[round(lo, 2), round(hi, 2)],
                   n_points=dict(mean=float(n.mean()), std=float(n.std(ddof=1)), min=int(n.min()), max=int(n.max())),
                   pixel_spacing_mm=dict(mean=float(ps.mean()), std=float(ps.std(ddof=1))),
                   nn_spacing_median_mm=dict(mean=float(ns.mean()), std=float(ns.std(ddof=1))), per_file=rows)
    save_json(summary, OUT / "quality50_summary.json")
    keys = [k for k in rows[0] if k not in ("sha256", "depth_p1_mm", "depth_p995_mm")]
    with open(OUT / "quality50_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("saved", OUT)


if __name__ == "__main__":
    main()
