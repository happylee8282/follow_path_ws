"""초기 정합 후보 (F003/F009).

- jig_heightmap_init: 지그 상면 RANSAC 평면 → +Y_W 정렬, 지그 상면 높이(Y=10) 일치,
  평면 내 회전/이동은 CAD 상면 높이맵과 PCD 높이맵의 masked NCC(FFT) 전역 탐색.
- fpfh_ransac_init: Open3D FPFH + RANSAC (CAD 상면 가시 표면 샘플 vs PCD).
출력 변환은 모두 T_WC (camera -> CAD world).
"""
from __future__ import annotations

import time

import numpy as np
import open3d as o3d
from scipy.signal import fftconvolve

JIG_TOP_Y = 10.0  # f001: 지그 상면 Y_W = 10.0 mm (면적 최대 +Y 평면)


def rot_a_to_b(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    v = np.cross(a, b); c = a @ b
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else -np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1 / (1 + c))


def Ry(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def fit_jig_plane(P, z_min=511.0, thr=0.3, seed=0):
    """지그 상면 = 카메라에서 먼 쪽의 지배적 평면. 고정 임계값(z>z_min)으로 고른 점이 30% 미만이면
    (예: 교란된 입력) 깊이 분포 기준(z ≥ 35 백분위)으로 대체한다 — v2 교란 시험에서 고정 임계값 실패 발견."""
    o3d.utility.random.seed(seed)
    far_mask = P[:, 2] > z_min
    if far_mask.sum() < 0.3 * len(P):
        far_mask = P[:, 2] >= np.percentile(P[:, 2], 35)
    far = P[far_mask]
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(far))
    (a, b, c, d), _ = pc.segment_plane(distance_threshold=thr, ransac_n=3, num_iterations=3000)
    n = np.array([a, b, c]); s = np.linalg.norm(n); n /= s; d /= s
    if n[2] > 0:
        n, d = -n, -d
    return n, d


def _raster(x, z, h, x0, z0, nx, nz, res):
    i = np.floor((x - x0) / res).astype(int); j = np.floor((z - z0) / res).astype(int)
    ok = (i >= 0) & (i < nx) & (j >= 0) & (j < nz)
    img = np.full((nx, nz), -np.inf)
    np.maximum.at(img, (i[ok], j[ok]), h[ok])
    m = np.isfinite(img)
    img[~m] = 0
    return img, m.astype(float)


def masked_ncc(I, T, M):
    """I: image, T: template, M: template mask. 모든 이동에 대한 NCC (valid 영역)."""
    n = M.sum()
    Tm = (T * M).sum() / n
    Tz = (T - Tm) * M
    Tf, Mf = Tz[::-1, ::-1], M[::-1, ::-1]
    num = fftconvolve(I, Tf, mode="valid")
    s1 = fftconvolve(I, Mf, mode="valid")
    s2 = fftconvolve(I * I, Mf, mode="valid")
    var_i = np.maximum(s2 - s1 * s1 / n, 1e-9)
    return num / np.sqrt(var_i * (Tz ** 2).sum())


def jig_heightmap_init(P, cad_topview, res=1.0, thetas=None, refine=True, h_cap=30.0):
    """cad_topview: dict(xs, zs, H) (W 좌표계 상면 높이맵)."""
    t0 = time.time()
    n, d = fit_jig_plane(P)
    R0 = rot_a_to_b(n, np.array([0, 1.0, 0]))
    Q = P @ R0.T
    ty = d + JIG_TOP_Y  # y_W = y' + d + 10
    xs, zs, H = cad_topview["xs"], cad_topview["zs"], cad_topview["H"]
    cres = xs[1] - xs[0]
    step = max(1, int(round(res / cres)))
    Hc = np.nan_to_num(H[::step, ::step], nan=JIG_TOP_Y - 5)
    Hc = np.minimum(Hc, h_cap + JIG_TOP_Y)
    pad = int(60 / res)
    # 회전한 PCD 템플릿이 CAD 높이맵보다 크면 'valid' 상관을 못 한다 (v9: 시야 204×250 mm 가 45° 에서 321 mm).
    # 그때만 패딩을 늘린다 — 예전 시리즈(시야가 작아 60 mm 로 충분)는 결과가 그대로다.
    c = (Q[:, [0, 2]].min(0) + Q[:, [0, 2]].max(0)) / 2
    span = int(2 * np.linalg.norm(Q[:, [0, 2]] - c, axis=1).max() / res) + 3
    pad = max(pad, -(-(span - min(Hc.shape)) // 2))
    Hc = np.pad(Hc, pad, constant_values=JIG_TOP_Y)
    x0c, z0c = xs[0] - pad * res, zs[0] - pad * res
    yq = np.minimum(Q[:, 1] + ty, h_cap + JIG_TOP_Y)
    best = (-np.inf, None)
    if thetas is None:
        thetas = np.radians(np.arange(0, 360, 2.0))

    def search(ths, r):
        out = []
        for th in ths:
            X = Q @ Ry(th).T
            x, z = X[:, 0], X[:, 2]
            x0, z0 = x.min(), z.min()
            nx, nz = int((x.max() - x0) / r) + 1, int((z.max() - z0) / r) + 1
            T, M = _raster(x, z, yq, x0, z0, nx, nz, r)
            T[M == 0] = 0
            c = masked_ncc(Hcr, T, M)
            k = np.unravel_index(np.argmax(c), c.shape)
            # 템플릿 원점(x0,z0)이 CAD 격자 (k) 위치로 이동
            tx = x0c + k[0] * r - x0
            tz = z0c + k[1] * r - z0
            out.append((c[k], th, tx, tz))
        return out

    Hcr = Hc
    res_all = search(thetas, res)
    res_all.sort(key=lambda r: -r[0])
    score, th, tx, tz = res_all[0]
    second = next((r for r in res_all[1:] if abs(np.degrees(r[1] - th) + 180) % 360 - 180 > 10), None)
    if refine:
        ths = th + np.radians(np.arange(-3, 3.01, 0.25))
        r2 = search(ths, res)
        r2.sort(key=lambda r: -r[0])
        score, th, tx, tz = r2[0]
    T = np.eye(4)
    T[:3, :3] = Ry(th) @ R0
    T[:3, 3] = [tx, ty, tz]
    return T, dict(method="jig_plane+heightmap_NCC", score=float(score), theta_deg=float(np.degrees(th)),
                   second_peak_score=float(second[0]) if second else None,
                   second_peak_theta_deg=float(np.degrees(second[1])) if second else None,
                   plane_normal=n.tolist(), plane_d=float(d), time_s=time.time() - t0)


def cad_top_surface_points(cad_topview, res=None):
    xs, zs, H = cad_topview["xs"], cad_topview["zs"], cad_topview["H"]
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    m = np.isfinite(H)
    return np.c_[X[m], H[m], Z[m]]


def fpfh_ransac_init(P, cad_pts, voxel=1.0, seed=0, dist_mult=1.5, max_iter=2000000, conf=0.9999):
    t0 = time.time()
    o3d.utility.random.seed(seed)

    def prep(X):
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X)).voxel_down_sample(voxel)
        pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 3, max_nn=30))
        pc.orient_normals_towards_camera_location(np.array([0, 0, 0.0]) if X is P else np.array([0, 500.0, 0]))
        f = o3d.pipelines.registration.compute_fpfh_feature(pc, o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 6, max_nn=100))
        return pc, f

    src, fs = prep(P)
    tgt, ft = prep(cad_pts)
    reg = o3d.pipelines.registration
    r = reg.registration_ransac_based_on_feature_matching(
        src, tgt, fs, ft, True, voxel * dist_mult,
        reg.TransformationEstimationPointToPoint(False), 3,
        [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9), reg.CorrespondenceCheckerBasedOnDistance(voxel * dist_mult)],
        reg.RANSACConvergenceCriteria(max_iter, conf))
    return np.asarray(r.transformation).copy(), dict(method="FPFH+RANSAC", voxel=voxel, fitness=float(r.fitness),
                                                    inlier_rmse=float(r.inlier_rmse), n_src=len(src.points),
                                                    n_tgt=len(tgt.points), time_s=time.time() - t0)
