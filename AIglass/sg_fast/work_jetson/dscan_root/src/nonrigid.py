"""F008: 비강체 보정 — body 별 CAD 변형장 (원본 CAD 는 보존, 변형 결과는 별도 저장).

FFD2D: body 상면 투영 평면 (X_W, Z_W) 위 uniform cubic B-spline 제어 격자, 제어점마다 3D 변위 u.
  d(x) = Σ_k B_k(x_W, z_W) u_k ,  변형 CAD 표면점 q' = q + d(q)
비강체 ICP: dev 점 x_i 와 변형 메쉬 최근접점(원 메쉬 무게중심좌표로 q_i 복원) 사이 point-to-plane
  min Σ w_i (n'_i·(x_i - q_i - B(q_i)u))² + λ_b Σ||Δ²u||² + λ_0 ||u||²
제약/검증: 최대 변위, 삼각형 변형률, 법선 반전, dev/val 일반화 간격 (shape consistency).
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from icp import kernel_weights
from scene import CadScene


def _bspline_w(t):
    """uniform cubic B-spline weights for local coord t in [0,1): 4 weights."""
    t2, t3 = t * t, t * t * t
    return np.stack([(1 - t) ** 3 / 6, (3 * t3 - 6 * t2 + 4) / 6, (-3 * t3 + 3 * t2 + 3 * t + 1) / 6, t3 / 6], -1)


class FFD2D:
    def __init__(self, xr, zr, h):
        self.h = h
        self.x0, self.z0 = xr[0] - h, zr[0] - h
        self.nx = int(np.ceil((xr[1] - xr[0]) / h)) + 3
        self.nz = int(np.ceil((zr[1] - zr[0]) / h)) + 3
        self.n = self.nx * self.nz
        self.u = np.zeros((self.n, 3))

    def basis(self, X):
        """sparse (len(X), n) basis matrix."""
        gx = (X[:, 0] - self.x0) / self.h
        gz = (X[:, 2] - self.z0) / self.h
        ix, iz = np.floor(gx).astype(int), np.floor(gz).astype(int)
        wx, wz = _bspline_w(gx - ix), _bspline_w(gz - iz)
        rows, cols, vals = [], [], []
        r = np.arange(len(X))
        for a in range(4):
            for b in range(4):
                cx = np.clip(ix - 1 + a, 0, self.nx - 1)
                cz = np.clip(iz - 1 + b, 0, self.nz - 1)
                rows.append(r); cols.append(cx * self.nz + cz); vals.append(wx[:, a] * wz[:, b])
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(X), self.n))

    def displace(self, X, chunk=200000):
        out = np.empty_like(X)
        for s in range(0, len(X), chunk):
            out[s:s + chunk] = self.basis(X[s:s + chunk]) @ self.u
        return out

    def bending_operator(self):
        """제어 격자 2차 차분 (x, z, 교차) 연산자."""
        idx = np.arange(self.n).reshape(self.nx, self.nz)
        rows, cols, vals = [], [], []
        k = 0
        for (sx, sz) in [((0, 1, 2), (0, 0, 0)), ((0, 0, 0), (0, 1, 2))]:
            for i in range(self.nx - sx[2]):
                for j in range(self.nz - sz[2]):
                    for c, w in zip(range(3), (1, -2, 1)):
                        rows.append(k); cols.append(idx[i + sx[c], j + sz[c]]); vals.append(w)
                    k += 1
        for i in range(self.nx - 1):
            for j in range(self.nz - 1):
                for (a, b, w) in [(0, 0, 1), (1, 1, 1), (1, 0, -1), (0, 1, -1)]:
                    rows.append(k); cols.append(idx[i + a, j + b]); vals.append(w * np.sqrt(2))
                k += 1
        return sp.csr_matrix((vals, (rows, cols)), shape=(k, self.n)) / self.h ** 2  # 곡률 단위 (1/mm)

    def membrane_operator(self):
        """셀 중심 면내 변형률 연산자: [ε_xx; ε_zz; √2 ε_xz] (stacked u = [ux; uy; uz]). 강체 회전은 0."""
        idx = np.arange(self.n).reshape(self.nx, self.nz)
        nc = (self.nx - 1) * (self.nz - 1)
        Dx = sp.lil_matrix((nc, self.n)); Dz = sp.lil_matrix((nc, self.n))
        k = 0
        for i in range(self.nx - 1):
            for j in range(self.nz - 1):
                Dx[k, idx[i + 1, j]] += 0.5; Dx[k, idx[i, j]] -= 0.5; Dx[k, idx[i + 1, j + 1]] += 0.5; Dx[k, idx[i, j + 1]] -= 0.5
                Dz[k, idx[i, j + 1]] += 0.5; Dz[k, idx[i, j]] -= 0.5; Dz[k, idx[i + 1, j + 1]] += 0.5; Dz[k, idx[i + 1, j]] -= 0.5
                k += 1
        Dx = Dx.tocsr() / self.h; Dz = Dz.tocsr() / self.h
        Z = sp.csr_matrix((nc, self.n))
        exx = sp.hstack([Dx, Z, Z]); ezz = sp.hstack([Z, Z, Dz]); exz = sp.hstack([Dz, Z, Dx]) * (np.sqrt(2) / 2)
        return sp.vstack([exx, ezz, exz]).tocsr(), nc


def surface_points_from_hits(V0, T, prim, uv):
    tri = T[prim]
    u, v = uv[:, 0], uv[:, 1]
    return (1 - u - v)[:, None] * V0[tri[:, 0]] + u[:, None] * V0[tri[:, 1]] + v[:, None] * V0[tri[:, 2]]


class DeformableBody:
    """body 의 부품 메쉬들을 하나로 묶어 변형/질의."""

    def __init__(self, parts):
        self.parts = parts
        self.V0 = np.vstack([p["vertices"] for p in parts])
        offs = np.cumsum([0] + [len(p["vertices"]) for p in parts])
        self.T = np.vstack([p["triangles"] + o for p, o in zip(parts, offs[:-1])])
        self.offs = offs
        self.V = self.V0.copy()

    def scene(self):
        merged = dict(name="body", group="product", vertices=self.V, triangles=self.T, face_id=None, surf_type=None)
        return CadScene([merged], groups=("product",))

    def closest_with_origin(self, sc, X):
        import open3d as o3d
        r = sc.scene.compute_closest_points(o3d.core.Tensor(X.astype(np.float32)))
        prim = r["primitive_ids"].numpy().astype(np.int64)
        uv = r["primitive_uvs"].numpy().astype(np.float64)
        q_def = r["points"].numpy().astype(np.float64)
        n_def = r["primitive_normals"].numpy().astype(np.float64)
        q0 = surface_points_from_hits(self.V0, self.T, prim, uv)
        return q0, q_def, n_def

    def deformed_parts(self):
        return [self.V[self.offs[k]:self.offs[k + 1]] for k in range(len(self.parts))]


def fit_ffd(body: DeformableBody, X, h, lam_b, lam_0=1e-6, iters=15, d_max=0.75, kernel="tukey", kparam=0.3,
            d_schedule=None, conv_disp=1e-3, lam_m=1e4):
    """X: dev 점 (W, body 강체 자세 적용 후). 반환 ffd, info."""
    t0 = time.time()
    lo, hi = body.V0.min(0), body.V0.max(0)
    ffd = FFD2D((lo[0], hi[0]), (lo[2], hi[2]), h)
    L = ffd.bending_operator()
    M, nc = ffd.membrane_operator()
    # 정규화 항은 '데이터 점당 평균' 척도: λ_b·mean(κ²) [1/mm²], λ_m·mean(ε²), λ_0·mean(u²) 를 mean(r²) [mm²] 와 비교
    N = len(X)
    reg1 = lam_b * N / max(L.shape[0], 1) * (L.T @ L) + lam_0 * N / ffd.n * sp.eye(ffd.n)
    R3 = sp.block_diag([reg1, reg1, reg1]) + lam_m * N / max(nc, 1) * (M.T @ M)
    hist = []
    sched = d_schedule or [(d_max, iters)]
    converged = False
    for dm, its in sched:
        for it in range(its):
            sc = body.scene()
            q0, qd, nd = body.closest_with_origin(sc, X)
            dist = np.linalg.norm(X - qd, axis=1)
            r = ((X - qd) * nd).sum(1)
            m = dist < dm
            w = kernel_weights(r[m], kernel, kparam)
            B = ffd.basis(q0[m])
            # residual: n·(x - q0 - B u) ; unknown u (n,3) -> stacked [ux, uy, uz]
            nm = nd[m]
            A = sp.hstack([B.multiply(nm[:, [0]]), B.multiply(nm[:, [1]]), B.multiply(nm[:, [2]])]).tocsr()
            b = ((X[m] - q0[m]) * nm).sum(1)
            W = sp.diags(w)
            lhs = (A.T @ W @ A + R3).tocsc()
            rhs = A.T @ (w * b)
            u_new = spsolve(lhs, rhs).reshape(3, ffd.n).T
            du = u_new - ffd.u
            ffd.u = u_new
            Vold = body.V
            body.V = body.V0 + ffd.displace(body.V0)
            disp = float(np.sqrt(np.mean(np.sum((ffd.basis(q0[m]) @ du) ** 2, 1))))
            hist.append(dict(d_max=dm, it=it, n_corr=int(m.sum()), rmse=float(np.sqrt(np.mean(r[m] ** 2))), disp_rms=disp))
            if disp < conv_disp:
                converged = True
                break
    return ffd, dict(converged=converged, iterations=len(hist), final=hist[-1], history=hist, time_s=time.time() - t0,
                     h=h, lam_b=lam_b, lam_0=lam_0, lam_m=lam_m, n_ctrl=ffd.n)


def shape_metrics(body: DeformableBody, X_obs=None, min_alt=0.02):
    """변형 일관성 (shape consistency v2): 최대 변위, 정상 삼각형(최소 고도>=min_alt mm)의 변형률·법선 반전.
    sliver(최소 고도<min_alt) 는 CAD 테셀레이션 품질 문제로 물리적 접힘 판정에서 제외하고 별도 집계한다."""
    D = body.V - body.V0
    dn = np.linalg.norm(D, axis=1)
    T, V0, V = body.T, body.V0, body.V
    E0 = [V0[T[:, (i + 1) % 3]] - V0[T[:, i]] for i in range(3)]
    E1 = [V[T[:, (i + 1) % 3]] - V[T[:, i]] for i in range(3)]
    l0 = np.stack([np.linalg.norm(e, axis=1) for e in E0], 1)
    l1 = np.stack([np.linalg.norm(e, axis=1) for e in E1], 1)
    n0 = np.cross(E0[0], -E0[2]); n1 = np.cross(E1[0], -E1[2])
    area = np.linalg.norm(n0, axis=1) / 2
    alt = 2 * area / np.maximum(l0.max(1), 1e-12)
    good = alt >= min_alt
    strain = np.abs(l1[good] / l0[good] - 1).ravel()
    flip = (n0 * n1).sum(1) <= 0
    return dict(max_disp_mm=float(dn.max()), p99_disp_mm=float(np.percentile(dn, 99)), mean_disp_mm=float(dn.mean()),
                max_dy_up_mm=float(D[:, 1].max()), min_dy_mm=float(D[:, 1].min()),
                strain_p99=float(np.percentile(strain, 99)), strain_max=float(strain.max()),
                flipped_triangles=int((flip & good).sum()), flipped_slivers=int((flip & ~good & (area > 0)).sum()),
                n_good_triangles=int(good.sum()), n_sliver_triangles=int((~good).sum()), min_alt_mm=min_alt)

class FFD3D:
    """3D uniform cubic B-spline FFD. 정규화: 3D 선형 변형률 sym(∇u) (강체 회전 무페널티) + 곡률(2차 차분/h²)."""

    def __init__(self, lo, hi, h):
        self.h = h
        self.o = np.asarray(lo, float) - h
        self.dims = (np.ceil((np.asarray(hi) - np.asarray(lo)) / h).astype(int) + 3)
        self.n = int(np.prod(self.dims))
        self.u = np.zeros((self.n, 3))

    def _lin(self, i, j, k):
        ny, nz = self.dims[1], self.dims[2]
        return (i * ny + j) * nz + k

    def basis(self, X):
        g = (X - self.o) / self.h
        ii = np.floor(g).astype(int)
        w = [_bspline_w(g[:, a] - ii[:, a]) for a in range(3)]
        r = np.arange(len(X))
        rows, cols, vals = [], [], []
        for a in range(4):
            ci = np.clip(ii[:, 0] - 1 + a, 0, self.dims[0] - 1)
            for b in range(4):
                cj = np.clip(ii[:, 1] - 1 + b, 0, self.dims[1] - 1)
                wab = w[0][:, a] * w[1][:, b]
                for c in range(4):
                    ck = np.clip(ii[:, 2] - 1 + c, 0, self.dims[2] - 1)
                    rows.append(r); cols.append(self._lin(ci, cj, ck)); vals.append(wab * w[2][:, c])
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(X), self.n))

    def displace(self, X, chunk=100000):
        out = np.empty_like(X)
        for s in range(0, len(X), chunk):
            out[s:s + chunk] = self.basis(X[s:s + chunk]) @ self.u
        return out

    def bending_operator(self):
        nx, ny, nz = self.dims
        I = np.arange(self.n).reshape(nx, ny, nz)
        blocks = []
        for ax in range(3):
            if self.dims[ax] < 3:
                continue
            sl = [slice(None)] * 3
            a = I[tuple(sl[:ax] + [slice(0, -2)] + sl[ax + 1:])].ravel()
            b = I[tuple(sl[:ax] + [slice(1, -1)] + sl[ax + 1:])].ravel()
            c = I[tuple(sl[:ax] + [slice(2, None)] + sl[ax + 1:])].ravel()
            m = len(a)
            blocks.append(sp.csr_matrix((np.r_[np.ones(m), -2 * np.ones(m), np.ones(m)],
                                         (np.r_[np.arange(m), np.arange(m), np.arange(m)], np.r_[a, b, c])), shape=(m, self.n)))
        return sp.vstack(blocks).tocsr() / self.h ** 2

    def strain_operator(self):
        """셀 중심 1차 미분 D_a (a=x,y,z): 셀의 4개 평행 모서리 평균. 반환: 6 성분 변형률 연산자 (stacked [ux;uy;uz])."""
        nx, ny, nz = self.dims
        I = np.arange(self.n).reshape(nx, ny, nz)
        nc = (nx - 1) * (ny - 1) * (nz - 1)
        D = []
        for ax in range(3):
            rows, cols, vals = [], [], []
            others = [d for d in range(3) if d != ax]
            for o1 in (0, 1):
                for o2 in (0, 1):
                    lo = [None] * 3; hi = [None] * 3
                    lo[ax], hi[ax] = 0, 1
                    lo[others[0]] = hi[others[0]] = o1
                    lo[others[1]] = hi[others[1]] = o2
                    sl_lo = tuple(slice(l, (nx, ny, nz)[d] - 1 + l) for d, l in enumerate(lo))
                    sl_hi = tuple(slice(l, (nx, ny, nz)[d] - 1 + l) for d, l in enumerate(hi))
                    r = np.arange(nc)
                    rows += [r, r]; cols += [I[sl_hi].ravel(), I[sl_lo].ravel()]; vals += [np.full(nc, 0.25), np.full(nc, -0.25)]
            D.append(sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nc, self.n)) / self.h)
        Z = sp.csr_matrix((nc, self.n))
        Dx, Dy, Dz = D
        s2 = np.sqrt(2) / 2
        E = sp.vstack([sp.hstack([Dx, Z, Z]), sp.hstack([Z, Dy, Z]), sp.hstack([Z, Z, Dz]),
                       sp.hstack([Dy, Dx, Z]) * s2, sp.hstack([Dz, Z, Dx]) * s2, sp.hstack([Z, Dz, Dy]) * s2]).tocsr()
        return E, nc


def fit_ffd3d(body: DeformableBody, X, h, lam_b, lam_m, lam_0=1e-6, d_schedule=((0.75, 10), (0.5, 20)), kernel="tukey",
              kparam=0.3, conv_disp=1e-3, mu_p2p=0.0):
    t0 = time.time()
    ffd = FFD3D(body.V0.min(0), body.V0.max(0), h)
    L = ffd.bending_operator()
    E, nc = ffd.strain_operator()
    N = len(X)
    reg1 = lam_b * N / max(L.shape[0], 1) * (L.T @ L) + lam_0 * N / ffd.n * sp.eye(ffd.n)
    R3 = (sp.block_diag([reg1, reg1, reg1]) + lam_m * N / max(nc, 1) * (E.T @ E)).tocsc()
    hist, converged = [], False
    for dm, its in d_schedule:
        for it in range(its):
            sc = body.scene()
            q0, qd, nd = body.closest_with_origin(sc, X)
            dist = np.linalg.norm(X - qd, axis=1)
            r = ((X - qd) * nd).sum(1)
            m = dist < dm
            w = kernel_weights(r[m], kernel, kparam)
            Bm = ffd.basis(q0[m])
            nm = nd[m]
            A = sp.hstack([Bm.multiply(nm[:, [0]]), Bm.multiply(nm[:, [1]]), Bm.multiply(nm[:, [2]])]).tocsr()
            b = ((X[m] - q0[m]) * nm).sum(1)
            Aw = A.multiply(w[:, None]).tocsr()
            lhs = (A.T @ Aw + R3)
            rhs = Aw.T @ b
            if mu_p2p > 0:  # 접선 방향 구속용 약한 point-to-point 항
                Bw = Bm.multiply(w[:, None]).tocsr()
                BtB = mu_p2p * (Bm.T @ Bw)
                lhs = lhs + sp.block_diag([BtB, BtB, BtB])
                dX = X[m] - q0[m]
                rhs = rhs + mu_p2p * np.concatenate([Bw.T @ dX[:, a] for a in range(3)])
            u_new = spsolve(lhs.tocsc(), rhs).reshape(3, ffd.n).T
            du = u_new - ffd.u
            ffd.u = u_new
            body.V = body.V0 + ffd.displace(body.V0)
            disp = float(np.sqrt(np.mean(np.sum((Bm @ du) ** 2, 1))))
            hist.append(dict(d_max=dm, it=it, n_corr=int(m.sum()), rmse=float(np.sqrt(np.mean(r[m] ** 2))), disp_rms=disp))
            if disp < conv_disp:
                converged = True
                break
    return ffd, dict(converged=converged, iterations=len(hist), final=hist[-1], history=hist, time_s=time.time() - t0,
                     h=h, lam_b=lam_b, lam_m=lam_m, lam_0=lam_0, n_ctrl=ffd.n, mu_p2p=mu_p2p)


class DeformationGraph:
    """선형화 Embedded Deformation (Sumner et al. 2007) — 노드 k: 회전 ω_k(소회전), 이동 t_k.
    점 x 의 변위 d(x) = Σ_k w_k(x) [ω_k × (x - g_k) + t_k]
    정규화: E_rigid = Σ_{k~l} ||ω_k × (g_l - g_k) + g_k + t_k - (g_l + t_l)||² / s²  (이웃 예측 일관성 = 국소 강체성)
            E_rot   = Σ_{k~l} ||ω_k - ω_l||²   (회전장 평활 = 휨 곡률 페널티)
    """

    def __init__(self, V0, spacing, k_nn=6, k_w=4):
        import open3d as o3d
        from scipy.spatial import cKDTree
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(V0)).voxel_down_sample(spacing)
        self.g = np.asarray(pc.points)
        self.s = spacing
        self.n = len(self.g)
        self.tree = cKDTree(self.g)
        self.k_w = k_w
        _, nb = self.tree.query(self.g, k=min(k_nn + 1, self.n))
        edges = {(min(i, j), max(i, j)) for i in range(self.n) for j in nb[i, 1:]}
        self.edges = np.array(sorted(edges))
        self.x = np.zeros(6 * self.n)  # [ω(3n), t(3n)] 블록: 노드별 (ωx,ωy,ωz,tx,ty,tz)

    def weights(self, X):
        k = min(self.k_w + 1, self.n)
        d, nb = self.tree.query(X, k=k)
        dmax = d[:, -1:] + 1e-9
        w = (1 - d[:, :-1] / dmax) ** 2
        w /= w.sum(1, keepdims=True) + 1e-12
        return nb[:, :-1], w

    def basis(self, X):
        """d(X) = J x : sparse (3N, 6n)."""
        nb, w = self.weights(X)
        N = len(X)
        rows, cols, vals = [], [], []
        for c in range(nb.shape[1]):
            k = nb[:, c]
            r = X - self.g[k]  # (N,3)
            wc = w[:, c]
            # ω × r = [0 r_z -r_y; -r_z 0 r_x; r_y -r_x 0] ω  (각 출력축 a 행)
            cross = {0: ((1, r[:, 2]), (2, -r[:, 1])), 1: ((0, -r[:, 2]), (2, r[:, 0])), 2: ((0, r[:, 1]), (1, -r[:, 0]))}
            for a in range(3):
                for (wi, coef) in cross[a]:
                    rows.append(3 * np.arange(N) + a); cols.append(6 * k + wi); vals.append(wc * coef)
                rows.append(3 * np.arange(N) + a); cols.append(6 * k + 3 + a); vals.append(wc)
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * N, 6 * self.n))

    def displace(self, X, chunk=100000):
        out = np.empty_like(X)
        for s in range(0, len(X), chunk):
            out[s:s + chunk] = (self.basis(X[s:s + chunk]) @ self.x).reshape(-1, 3)
        return out

    def reg_operators(self):
        k, l = self.edges[:, 0], self.edges[:, 1]
        m = len(k)
        dg = self.g[l] - self.g[k]
        rows, cols, vals = [], [], []
        cross = {0: ((1, dg[:, 2]), (2, -dg[:, 1])), 1: ((0, -dg[:, 2]), (2, dg[:, 0])), 2: ((0, dg[:, 1]), (1, -dg[:, 0]))}
        for a in range(3):
            r = 3 * np.arange(m) + a
            for (wi, coef) in cross[a]:
                rows.append(r); cols.append(6 * k + wi); vals.append(coef / self.s)
            rows += [r, r]; cols += [6 * k + 3 + a, 6 * l + 3 + a]; vals += [np.full(m, 1 / self.s), np.full(m, -1 / self.s)]
        Er = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * m, 6 * self.n))
        rows, cols, vals = [], [], []
        for a in range(3):
            r = 3 * np.arange(m) + a
            rows += [r, r]; cols += [6 * k + a, 6 * l + a]; vals += [np.ones(m), -np.ones(m)]
        Ew = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * m, 6 * self.n))
        return Er, Ew, m


def fit_dgraph(body: DeformableBody, X, spacing, lam_rigid, lam_rot, lam_0=1e-6, d_schedule=((0.75, 10), (0.5, 20)),
               kernel="tukey", kparam=0.3, conv_disp=1e-3, mu_p2p=0.0, pins=None, lam_pin=0.0):
    """pins: (M,3) CAD 표면 고정점 (지그 체결부) — 변위 0 연성 제약, lam_pin 가중.
    lam_rigid: 국소 강체성(이웃 예측 불일치 / spacing, 무차원 변형률 척도), lam_rot: 이웃 회전차 (rad²)."""
    t0 = time.time()
    G = DeformationGraph(body.V0, spacing)
    Er, Ew, m = G.reg_operators()
    N = len(X)
    R = (lam_rigid * N / m * (Er.T @ Er) + lam_rot * N / m * (Ew.T @ Ew) + lam_0 * N / G.n * sp.eye(6 * G.n)).tocsc()
    if pins is not None and len(pins) and lam_pin > 0:
        Jp = G.basis(np.asarray(pins, float))
        R = (R + lam_pin * N / len(pins) * (Jp.T @ Jp)).tocsc()
    hist, converged = [], False
    for dm, its in d_schedule:
        for it in range(its):
            sc = body.scene()
            q0, qd, nd = body.closest_with_origin(sc, X)
            dist = np.linalg.norm(X - qd, axis=1)
            r = ((X - qd) * nd).sum(1)
            mk = dist < dm
            w = kernel_weights(r[mk], kernel, kparam)
            J = G.basis(q0[mk])  # (3M, 6n)
            nm = nd[mk]
            Nn = sp.csr_matrix((nm.ravel(), (np.repeat(np.arange(len(nm)), 3), np.arange(3 * len(nm)))), shape=(len(nm), 3 * len(nm)))
            A = (Nn @ J).tocsr()
            b = ((X[mk] - q0[mk]) * nm).sum(1)
            Aw = A.multiply(w[:, None]).tocsr()
            lhs, rhs = A.T @ Aw + R, Aw.T @ b
            if mu_p2p > 0:
                w3 = np.repeat(w, 3)
                Jw = J.multiply(w3[:, None]).tocsr()
                lhs = lhs + mu_p2p * (J.T @ Jw)
                rhs = rhs + mu_p2p * (Jw.T @ (X[mk] - q0[mk]).ravel())
            x_new = spsolve(lhs.tocsc(), rhs)
            dx = x_new - G.x
            G.x = x_new
            body.V = body.V0 + G.displace(body.V0)
            disp = float(np.sqrt(np.mean(((J @ dx).reshape(-1, 3) ** 2).sum(1))))
            hist.append(dict(d_max=dm, it=it, n_corr=int(mk.sum()), rmse=float(np.sqrt(np.mean(r[mk] ** 2))), disp_rms=disp))
            if disp < conv_disp:
                converged = True
                break
    return G, dict(converged=converged, iterations=len(hist), final=hist[-1], history=hist, time_s=time.time() - t0,
                   spacing=spacing, lam_rigid=lam_rigid, lam_rot=lam_rot, lam_0=lam_0, n_nodes=G.n, mu_p2p=mu_p2p,
                   n_pins=0 if pins is None else int(len(pins)), lam_pin=lam_pin,
                   pin_residual_disp_mm=(float(np.abs(G.displace(np.asarray(pins, float))).max()) if pins is not None and len(pins) else None))
