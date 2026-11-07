"""카메라 PCD 의 2D 형태 산출 (사용자 요청 2026-10-28: 1027_median7_2230.pcd 를 2D 형태로).

입력(읽기 전용): 시리즈의 PCD (v5 = data/PCD/1027_median7_2230.pcd), T_jig = rdir("f002")/eval_sets.npz (지그 점만의 강체 변환).
비교용: 기존 PCD(zivid_20261027_115940) + v4 T_jig (같은 1028_1 CAD 좌표계).
출력: results/f000_<series>/projection/
  - <stem>_organized.pcd        : 카메라 픽셀 격자로 복원한 조직화(2D) PCD (WIDTH=열, HEIGHT=행, 빈 픽셀 NaN)
  - pixel_grid.npz               : 점별 (row, col)
  - pcd2d_camera_grid.png        : 픽셀 격자 깊이 영상(카메라가 본 2D 그대로) + 결측 픽셀
  - pcd2d_topview.png            : 지그 상면 평면 직교 투영 (높이 색 + 음영)
  - pcd2d_compare_topview.png    : 기존 PCD vs 신규 PCD 상면 투영 (같은 범위·색 범위)
사용 (src 에서): SG_SERIES=v5 ../.venv/bin/python viz_pcd_2d.py
"""
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LightSource  # noqa: E402

from common import PCD_PATH, RESULTS, ROOT, SERIES, load_pcd, rdir, save_json, verify_inputs  # noqa: E402
from pixgrid import pixel_grid, write_organized_pcd  # noqa: E402
from scene import transform  # noqa: E402

plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
assert SERIES == "v5", "신규 PCD(v5) 전용"
OUT = RESULTS / f"f000_{SERIES}" / "projection"
OUT.mkdir(parents=True, exist_ok=True)
ORIG_PCD = ROOT / "data/PCD/zivid_20261027_115940.pcd"


def raster(u, v, h, res, ext=None):
    if ext is None:
        ext = (u.min(), u.max(), v.min(), v.max())
    nx, ny = int(np.ceil((ext[1] - ext[0]) / res)), int(np.ceil((ext[3] - ext[2]) / res))
    i = ((u - ext[0]) / res).astype(int)
    j = ((v - ext[2]) / res).astype(int)
    ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
    img = np.full((nx, ny), -np.inf)
    np.maximum.at(img, (i[ok], j[ok]), h[ok])
    img[~np.isfinite(img)] = np.nan
    return img, (ext[0], ext[0] + nx * res, ext[2], ext[2] + ny * res)


def main():
    inputs = verify_inputs()
    P = load_pcd()
    row, col, info = pixel_grid(P)
    H, W = info["n_rows"], info["n_cols"]
    stem = PCD_PATH.stem
    write_organized_pcd(OUT / f"{stem}_organized.pcd", P, row, col, H, W)
    np.savez_compressed(OUT / "pixel_grid.npz", row=row.astype(np.int16), col=col.astype(np.int16))
    E = np.load(rdir("f002") / "eval_sets.npz")
    lab = E["label"]

    # 1) 픽셀 격자 깊이 영상
    Z = np.full((H, W), np.nan)
    Z[row, col] = P[:, 2]
    L = np.full((H, W), -9)
    L[row, col] = lab
    fig, ax = plt.subplots(1, 2, figsize=(20, 12))
    lo, hi = np.percentile(P[:, 2], [1, 99.5])
    im = ax[0].imshow(Z, cmap="turbo_r", vmin=lo, vmax=hi, interpolation="nearest")
    cb = plt.colorbar(im, ax=ax[0], fraction=0.04)
    cb.set_label("카메라로부터 깊이 z_C (mm) — 작을수록 카메라에 가까움(높음)")
    ax[0].set_title(f"픽셀 격자 깊이 영상 {H}행 × {W}열 (빈 칸 흰색 = 측정 없음 {100 * (1 - info['fill_fraction']):.1f} %)")
    cm = matplotlib.colors.ListedColormap(["#ffffff", "#d9d9d9", "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"])
    Li = np.where(L == -9, 0, np.where(L <= 0, 1, L + 1))
    ax[1].imshow(Li, cmap=cm, vmin=-0.5, vmax=6.5, interpolation="nearest")
    names = ["측정 없음", "지그/미분류", "COVER_REAR", "TEMPLE_L", "TEMPLE_R", "SPK_R", "SPK_L"]
    handles = [matplotlib.patches.Patch(color=cm(k), label=n) for k, n in enumerate(names)]
    ax[1].legend(handles=handles, loc="lower right", fontsize=10, frameon=True)
    ax[1].set_title("픽셀 격자 라벨 (v5 분할, 1028_1 CAD)")
    for a in ax:
        a.set_xlabel("열 (col)")
        a.set_ylabel("행 (row)")
    fig.suptitle(f"{PCD_PATH.name} — 카메라 픽셀 격자 2D ({len(P):,}점, 픽셀 피치 {info['pitch_u_rad'] * 1e3:.3f} mrad "
                 f"= 기존 PCD 의 {info['pitch_u_rad'] / 4.016e-4:.2f}배, 정합·필터 없음)", fontsize=14)
    plt.tight_layout()
    plt.savefig(OUT / "pcd2d_camera_grid.png", dpi=90)
    plt.close()

    # 2) 상면 투영 (지그 상면 Y_W=10 기준 높이)
    X = transform(E["T_jig"], P)
    res = 0.8  # 점 간격 0.73 mm → 빈 칸 모아레 방지
    img, ext = raster(X[:, 0], X[:, 2], X[:, 1] - 10.0, res)
    obs = np.isfinite(img)
    fig, ax = plt.subplots(1, 2, figsize=(22, 14))
    im = ax[0].imshow(img.T, origin="lower", extent=ext, cmap="turbo", vmin=-1, vmax=26, interpolation="nearest")
    plt.colorbar(im, ax=ax[0], fraction=0.035, pad=0.02).set_label("지그 상면 기준 높이 (mm)")
    ax[0].set_title("상면 투영 — 높이 색상 (흰색 = 관측 없음)")
    ls = LightSource(azdeg=315, altdeg=40)
    hs = ls.hillshade(np.nan_to_num(img, nan=np.nanmin(img)).T, vert_exag=2, dx=res, dy=res)
    hs[~obs.T] = np.nan
    cg = plt.get_cmap("gray").copy()
    cg.set_bad("#ffd0d0")
    ax[1].imshow(hs, origin="lower", extent=ext, cmap=cg, interpolation="nearest")
    ax[1].set_title("상면 투영 — 음영 (분홍 = 관측 없음)")
    for a in ax:
        a.set_xlabel("X_W 폭 방향 (mm)")
        a.set_ylabel("Z_W 길이 방향 (mm, 아래로 증가)")
        a.set_aspect("equal")
        a.invert_yaxis()
    fig.suptitle(f"{PCD_PATH.name} {len(P):,}점을 지그 상면에 직교 투영 (위에서 본 모습, {res} mm 격자, 필터·보정 없음)", fontsize=15)
    plt.tight_layout()
    plt.savefig(OUT / "pcd2d_topview.png", dpi=90)
    plt.close()

    # 3) 기존 PCD 와 비교 (같은 CAD 좌표계, 같은 범위)
    P0 = load_pcd(ORIG_PCD)
    T0 = np.load(RESULTS / "f002_v4" / "eval_sets.npz")["T_jig"]
    X0 = transform(T0, P0)
    ext_c = (min(X[:, 0].min(), X0[:, 0].min()), max(X[:, 0].max(), X0[:, 0].max()),
             min(X[:, 2].min(), X0[:, 2].min()), max(X[:, 2].max(), X0[:, 2].max()))
    fig, ax = plt.subplots(1, 2, figsize=(22, 14))
    for a, XX, nm, r in ((ax[0], X0, f"기존 PCD {ORIG_PCD.name}\n{len(P0):,}점, 점 간격 0.21 mm (0.3 mm 격자)", 0.3),
                         (ax[1], X, f"신규 PCD {PCD_PATH.name}\n{len(P):,}점, 점 간격 0.73 mm (0.8 mm 격자)", 0.8)):
        im_, e_ = raster(XX[:, 0], XX[:, 2], XX[:, 1] - 10.0, r, ext_c)
        m = plt.get_cmap("turbo").copy()
        m.set_bad("#ffffff")
        k = a.imshow(im_.T, origin="lower", extent=e_, cmap=m, vmin=-1, vmax=26, interpolation="nearest")
        a.set_title(nm, fontsize=13)
        a.set_xlabel("X_W (mm)")
        a.set_ylabel("Z_W (mm, 아래로 증가)")
        a.set_aspect("equal")
        a.invert_yaxis()
    plt.colorbar(k, ax=ax, fraction=0.03).set_label("지그 상면 기준 높이 (mm)")
    fig.suptitle("상면 투영 비교 — 같은 1028_1 CAD 좌표계(각 PCD 의 지그 정합 T_jig), 흰색 = 관측 없음", fontsize=15)
    plt.savefig(OUT / "pcd2d_compare_topview.png", dpi=80, bbox_inches="tight")
    plt.close()
    save_json(dict(inputs=inputs, pixel_grid=info, organized_pcd=f"{stem}_organized.pcd",
                   topview_res_mm=res, observed_cells=int(obs.sum()), total_cells=int(obs.size)), OUT / "pcd2d_info.json")
    print(json.dumps(info, indent=1))


if __name__ == "__main__" and len(__import__("sys").argv) == 1:
    main()


def raw_compare():
    """정합·분할·필터 없이 PCD 파일 자체만: 각 PCD 를 자기 카메라 픽셀 격자(2D)에 깊이 z_C 로 그린 비교."""
    P1 = load_pcd()
    P0 = load_pcd(ORIG_PCD)
    fig, ax = plt.subplots(1, 2, figsize=(24, 11), gridspec_kw=dict(width_ratios=[1032 / 747, 233 / 316]))
    for a, PP, nm in ((ax[0], P0, ORIG_PCD.name), (ax[1], P1, PCD_PATH.name)):
        r, c, info = pixel_grid(PP)
        Z = np.full((info["n_rows"], info["n_cols"]), np.nan)
        Z[r, c] = PP[:, 2]
        lo, hi = np.percentile(PP[:, 2], [1, 99.5])
        cm = plt.get_cmap("turbo_r").copy()
        cm.set_bad("#ffffff")
        k = a.imshow(Z, cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
        plt.colorbar(k, ax=a, fraction=0.04, pad=0.02).set_label("깊이 z_C (mm, 작을수록 카메라에 가까움)")
        sp = np.median(PP[:, 2]) * info["pitch_u_rad"]
        a.set_title(f"{nm}\n{len(PP):,}점, {info['n_rows']}행 × {info['n_cols']}열, 픽셀 간격 ≈ {sp:.2f} mm, "
                    f"빈 픽셀 {100 * (1 - info['fill_fraction']):.1f} % (흰색)", fontsize=13)
        a.set_xlabel("열 (col)")
        a.set_ylabel("행 (row)")
    fig.suptitle("PCD 파일 자체 비교 — 정합·분할·필터 없음 (각 카메라의 픽셀 격자 2D, 색 = 깊이)", fontsize=15)
    plt.tight_layout()
    plt.savefig(OUT / "pcd2d_raw_compare.png", dpi=85)
    plt.close()
    print("saved", OUT / "pcd2d_raw_compare.png")


if __name__ == "__main__" and len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "raw":
    raw_compare()
