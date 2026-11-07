"""강체 ICP 엔진 (F004/F009).

target 은 `query(X) -> dict(q, n, dist)` 인터페이스를 갖는다.
 - MeshTarget: CAD 메쉬 정확 최근접점 (Baseline A: CAD 고정, PCD 이동)
 - PointTarget: 법선이 있는 점군 KD-tree (Baseline B: PCD 고정, CAD 샘플 이동)
지원: point-to-point / point-to-plane, robust kernel(Huber/Tukey/Cauchy, IRLS), trimmed ICP, 다중 스케일(d_max 스케줄).
"""
from __future__ import annotations

import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


class MeshTarget:
    def __init__(self, scene):
        self.scene = scene

    def query(self, X):
        return self.scene.closest(X)


class PointTarget:
    def __init__(self, P, N):
        self.P, self.N = P, N
        self.tree = cKDTree(P)

    def query(self, X):
        d, i = self.tree.query(X, workers=-1)
        return dict(q=self.P[i], n=self.N[i], dist=d, idx=i)


def kernel_weights(r, kind, k):
    a = np.abs(r)
    if kind is None:
        return np.ones_like(r)
    if kind == "huber":
        return np.where(a <= k, 1.0, k / np.maximum(a, 1e-12))
    if kind == "tukey":
        return np.where(a <= k, (1 - (a / k) ** 2) ** 2, 0.0)
    if kind == "cauchy":
        return 1.0 / (1 + (a / k) ** 2)
    raise ValueError(kind)


def _se3(xi):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(xi[:3]).as_matrix()
    T[:3, 3] = xi[3:]
    return T


def icp(src, target, T0, mode="p2pl", max_iter=60, d_max=1.0, kernel=None, kparam=0.1, trim=None,
        tol_rot=None, tol_trans=None, d_schedule=None, src_weights=None, verbose=False,
        conv_disp=1e-3, conv_window=5):
    """Returns T (src->target frame), info. d_schedule: list of (d_max, iters) 다중 스케일.

    수렴 판정: 마지막 스케일에서 연속 conv_window 회 반복 동안 갱신에 의한 소스점 RMS 이동량 < conv_disp (mm).
    (기본 1 µm = 0.1 mm 목표의 1/100). 대응점 전환에 의한 limit cycle 은 이동량이 이 값을 넘으면 미수렴으로 기록.
    """
    t0 = time.time()
    T = T0.copy()
    hist = []
    schedule = d_schedule or [(d_max, max_iter)]
    converged = False
    it_total = 0
    small = 0
    last_AtA = None
    for si, (dm, iters) in enumerate(schedule):
        converged = False
        small = 0
        for it in range(iters):
            X = src @ T[:3, :3].T + T[:3, 3]
            c = target.query(X)
            valid = c["dist"] < dm
            q, n = c["q"], c["n"]
            if mode == "p2pl":
                r = ((X - q) * n).sum(1)
            else:
                r = c["dist"]
            idx = np.nonzero(valid)[0]
            if trim is not None and len(idx):
                keep = int(np.ceil(trim * len(idx)))
                idx = idx[np.argsort(np.abs(r[idx]))[:keep]]
            w = kernel_weights(r[idx], kernel, kparam)
            if src_weights is not None:
                w = w * src_weights[idx]
            Xi, qi, ni = X[idx], q[idx], n[idx]
            if mode == "p2pl":
                A = np.c_[np.cross(Xi, ni), ni]
                b = -r[idx]
                AtA = (A * w[:, None]).T @ A
                Atb = (A * w[:, None]).T @ b
                xi = np.linalg.solve(AtA + 1e-12 * np.eye(6), Atb)
                dT = _se3(xi)
                last_AtA = AtA / max(w.sum(), 1e-12)
            else:  # weighted Kabsch
                ws = w / w.sum()
                mx, mq = ws @ Xi, ws @ qi
                H = ((Xi - mx) * ws[:, None]).T @ (qi - mq)
                U, S, Vt = np.linalg.svd(H)
                D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
                R = Vt.T @ D @ U.T
                dT = np.eye(4); dT[:3, :3] = R; dT[:3, 3] = mq - R @ mx
                xi = np.r_[Rotation.from_matrix(R).as_rotvec(), dT[:3, 3]]
            T = dT @ T
            disp = float(np.sqrt(np.mean(np.sum((X @ dT[:3, :3].T + dT[:3, 3] - X) ** 2, 1))))
            rr = r[idx]
            hist.append(dict(it=it_total, d_max=dm, n_corr=int(len(idx)), n_valid=int(valid.sum()),
                             rmse=float(np.sqrt(np.mean(rr ** 2))) if len(rr) else np.nan,
                             step_rot=float(np.linalg.norm(xi[:3])), step_trans=float(np.linalg.norm(xi[3:])),
                             disp_rms=disp))
            it_total += 1
            if verbose:
                print(hist[-1])
            small = small + 1 if disp < conv_disp else 0
            if small >= conv_window:
                converged = True
                break
    cond = None
    if last_AtA is not None:
        # 회전은 rad->mm 스케일(소스 중심 기준 반경)로 정규화한 Hessian 고유값 (퇴화 진단)
        Xs = src @ T[:3, :3].T + T[:3, 3]
        c = Xs.mean(0)
        A2 = last_AtA.copy()
        ev = np.linalg.eigvalsh(A2)
        cond = dict(eig=ev.tolist(), cond=float(ev[-1] / max(ev[0], 1e-15)), src_center=c.tolist())
    return T, dict(mode=mode, kernel=kernel, kparam=kparam, trim=trim, schedule=schedule, converged=converged, hessian=cond,
                   iterations=it_total, final=hist[-1] if hist else None, time_s=time.time() - t0, history=hist)


def pose_diff(T1, T2):
    """두 변환의 회전(deg)·이동(mm) 차이."""
    D = np.linalg.inv(T1) @ T2
    ang = np.degrees(np.linalg.norm(Rotation.from_matrix(D[:3, :3]).as_rotvec()))
    return float(ang), float(np.linalg.norm(D[:3, 3]))
