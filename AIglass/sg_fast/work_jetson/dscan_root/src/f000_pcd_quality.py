"""F000: 촬영 PCD 후보 품질 분석 및 기준 데이터 선정 근거 생성.

출력: results/f000/{pcd_quality.json, *.png}
원본 PCD는 읽기만 한다.
"""
from __future__ import annotations

import glob

import matplotlib
import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.spatial import cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import RESULTS, ROOT, load_pcd, local_plane_stats, read_pcd_header, save_json, sha256  # noqa: E402

OUT = RESULTS / "f000"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)


def analyze(path):
    hdr = read_pcd_header(path)
    P = load_pcd(path)
    finite = np.isfinite(P).all(1)
    P = P[finite]
    rep = dict(path=str(path.relative_to(ROOT)), sha256=sha256(path), header=hdr,
               frame_id=hdr.get("frame_id"), units=hdr.get("units"), n_points=int(len(P)),
               n_nonfinite=int((~finite).sum()), organized=hdr.get("HEIGHT") != "1",
               bbox_min=P.min(0).tolist(), bbox_max=P.max(0).tolist())

    # 1) 점 간격
    tree = cKDTree(P)
    d, _ = tree.query(P[rng.choice(len(P), 100000, replace=False)], k=2)
    nn = d[:, 1]
    rep["nn_spacing_mm"] = dict(median=float(np.median(nn)), p05=float(np.percentile(nn, 5)), p95=float(np.percentile(nn, 95)))

    # 2) 지그 상면 평면 (RANSAC) 및 높이맵
    far = P[P[:, 2] > 511]
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(far))
    plane, inl = pc.segment_plane(distance_threshold=0.3, ransac_n=3, num_iterations=3000)
    a, b, c, dd = plane
    nrm = np.array([a, b, c]); s = np.linalg.norm(nrm); nrm /= s; dd /= s
    if nrm[2] > 0:  # 카메라 쪽(-z)을 +높이로
        nrm, dd = -nrm, -dd
    h = P @ nrm + dd  # 지그 상면 기준 높이 (mm, 카메라 방향 +)
    tilt = np.degrees(np.arccos(abs(nrm[2])))
    rep["jig_plane"] = dict(normal=nrm.tolist(), d=float(dd), tilt_to_optical_axis_deg=float(tilt),
                            ransac_inlier_ratio_of_far=float(len(inl) / len(far)))
    seg = dict(jig_top=np.abs(h) < 0.5, jig_below=h < -0.5, elevated=h > 3.0, mid=(h >= 0.5) & (h <= 3.0))
    rep["height_segments_count"] = {k: int(v.sum()) for k, v in seg.items()}

    # 3) 노이즈: (a) 지그 평면 5x5 mm 패치 평면적합 잔차 RMS, (b) 국소 PCA (r=0.6mm) 잔차
    # 평면 좌표계
    e1 = np.cross(nrm, [0, 1, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(nrm, e1)
    uv = np.c_[P @ e1, P @ e2]
    J = seg["jig_top"]
    cell = 5.0
    key = np.floor(uv[J] / cell).astype(int)
    _, inv, cnts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    patch_rms = []
    PJ = P[J]
    order = np.argsort(inv)
    starts = np.r_[0, np.cumsum(cnts)]
    for k in range(len(cnts)):
        if cnts[k] < 200:
            continue
        X = PJ[order[starts[k]:starts[k + 1]]]
        X = X - X.mean(0)
        w = np.linalg.eigvalsh(X.T @ X / len(X))
        patch_rms.append(np.sqrt(w[0]))
    patch_rms = np.array(patch_rms)
    rep["noise_jig_patch5mm_plane_rms_mm"] = dict(n_patches=int(len(patch_rms)), median=float(np.median(patch_rms)),
                                                  p10=float(np.percentile(patch_rms, 10)),
                                                  p90=float(np.percentile(patch_rms, 90)))
    q = rng.choice(len(P), 80000, replace=False)
    rms, normal, curv, cnt = local_plane_stats(P, 0.6, q)
    rep["local_pca_r0.6mm"] = {}
    for k in ["jig_top", "elevated"]:
        m = seg[k][q] & np.isfinite(rms)
        r = rms[m]
        rep["local_pca_r0.6mm"][k] = dict(n=int(m.sum()), median=float(np.median(r)), p25=float(np.percentile(r, 25)),
                                          p75=float(np.percentile(r, 75)), p95=float(np.percentile(r, 95)),
                                          median_neighbors=float(np.median(cnt[m])))
        # 평탄 표면 (곡률 낮은) 만
        flat = m & (curv < np.nanpercentile(curv[m], 50))
        rep["local_pca_r0.6mm"][k]["flat_half_median"] = float(np.median(rms[flat]))

    # 4) 커버리지(가림·누락): 지그 평면 투영 0.5 mm 격자
    g = 0.5
    umin, vmin = uv.min(0)
    ij = np.floor((uv - [umin, vmin]) / g).astype(int)
    H = ij.max(0) + 1
    occ = np.zeros(H, bool)
    occ[ij[:, 0], ij[:, 1]] = True
    filled = ndimage.binary_fill_holes(ndimage.binary_closing(occ, iterations=3))
    hole = filled & ~occ
    lab, nlab = ndimage.label(hole)
    sizes = ndimage.sum(hole, lab, range(1, nlab + 1)) * g * g
    rep["coverage_grid0.5mm"] = dict(roi_cells=int(filled.sum()), empty_cells_in_roi=int(hole.sum()),
                                     empty_ratio=float(hole.sum() / filled.sum()),
                                     n_empty_regions_gt1mm2=int((sizes > 1).sum()),
                                     largest_empty_regions_mm2=np.sort(sizes)[::-1][:10].round(1).tolist())

    # 5) 상승 물체(제품 후보) 연결 성분
    E = seg["elevated"]
    pe = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[E]))
    labels = np.array(pe.cluster_dbscan(eps=0.8, min_points=10))
    comps = []
    for l in range(labels.max() + 1):
        m = labels == l
        if m.sum() < 500:
            continue
        X = P[E][m]
        U = uv[E][m]
        comps.append(dict(n=int(m.sum()), uv_min=U.min(0).round(1).tolist(), uv_max=U.max(0).round(1).tolist(),
                          height_min=float(h[E][m].min()), height_max=float(h[E][m].max()),
                          xyz_mean=X.mean(0).round(2).tolist()))
    comps.sort(key=lambda c: -c["n"])
    rep["elevated_components"] = comps

    # ---------- 시각화 ----------
    fig, ax = plt.subplots(1, 3, figsize=(24, 7))
    sub = rng.choice(len(P), min(len(P), 400000), replace=False)
    sc = ax[0].scatter(uv[sub, 0], uv[sub, 1], c=h[sub], s=0.03, cmap="turbo", vmin=-3, vmax=25)
    ax[0].set_aspect("equal"); ax[0].set_title("height above jig top plane (mm)"); plt.colorbar(sc, ax=ax[0])
    qs = q[np.isfinite(rms)]
    sc = ax[1].scatter(uv[qs, 0], uv[qs, 1], c=rms[np.isfinite(rms)], s=0.3, cmap="magma", vmin=0, vmax=0.2)
    ax[1].set_aspect("equal"); ax[1].set_title("local PCA plane RMS r=0.6 mm (mm)"); plt.colorbar(sc, ax=ax[1])
    ax[2].imshow(np.where(hole, 2, occ.astype(int)).T, origin="lower", cmap="viridis",
                 extent=[umin, umin + H[0] * g, vmin, vmin + H[1] * g])
    ax[2].set_title("coverage 0.5mm grid (yellow=empty inside ROI)"); ax[2].set_aspect("equal")
    plt.tight_layout(); plt.savefig(OUT / f"quality_maps_{path.stem}.png", dpi=100); plt.close()

    fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
    ax[0].hist(nn, bins=100, range=(0, 0.6)); ax[0].set_title("nearest neighbor spacing (mm)")
    ax[1].hist(patch_rms, bins=60, range=(0, 0.2)); ax[1].set_title("jig-top 5x5mm patch plane RMS (mm)")
    for k, col in [("jig_top", "C0"), ("elevated", "C1")]:
        m = seg[k][q] & np.isfinite(rms)
        ax[2].hist(rms[m], bins=100, range=(0, 0.25), alpha=0.6, label=k, color=col, density=True)
    ax[2].legend(); ax[2].set_title("local PCA RMS r=0.6mm (mm)")
    plt.tight_layout(); plt.savefig(OUT / f"quality_hist_{path.stem}.png", dpi=100); plt.close()
    return rep


if __name__ == "__main__":
    cands = sorted(glob.glob(str(ROOT / "data/PCD/*.pcd")))
    reports = [analyze(__import__("pathlib").Path(c)) for c in cands]
    save_json(dict(candidates=reports), OUT / "pcd_quality.json")
    import json
    for r in reports:
        r2 = {k: v for k, v in r.items() if k not in ("elevated_components", "header")}
        print(json.dumps(r2, indent=1, ensure_ascii=False, default=float))
        for c in r["elevated_components"]:
            print(c)
