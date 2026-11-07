# -*- coding: utf-8 -*-
"""최근접점 찾기를 Jetson Orin GPU(NVIDIA Warp)로 — scipy cKDTree(P).query(X, distance_upper_bound=…) (k=1) 대신 쓴다.

같은 결과: 거리는 float64 로 다시 계산하고, 같은 거리면 번호가 작은 점을 고른다. GPU 는 float32 라 거의 같은 거리(상대 1e-6)인
두 CAD 점 중 다른 쪽을 고를 수는 있다 — 둘 다 같은 면 위 0.1mm 안의 점이라 ICP·잔차 차이는 1e-5 mm 수준 (2026-11-02 jet 비교, README 2절).

찾는 법: 해시 격자(칸 CELL_MM) 에서 먼저 반경 CELL_MM 안만 본다 — 실측 점 대부분은 CAD 점이 0.1mm 안에 있어 여기서 끝난다.
못 찾은 점만 반경을 2배씩 넓혀 distance_upper_bound 까지 (한 번에 3mm 를 훑으면 먼 점 10% 가 칸 2,197개씩 봐서 10배 느렸다),
상한이 없으면(inf) RING_MM 다음 전수 비교.

warp 는 시스템 python3 -s 에 없어 PYLIB 에 따로 깔았다 (pip install --no-deps --target, numpy 1.21 그대로).
2026-11-05 사용자 «SSD 는 로깅만, 코드는 aiglass_ws»: PYLIB·커널 캐시를 SSD 에서 ~/aiglass_ws 로 옮김. 커널 캐시는 이미 다 만들어져 있어
평소에는 쓰지 않는다 — 커널이 바뀌어 새로 컴파일하면 eMMC 에 쓰므로(로봇 드라이버가 멈칫할 수 있음) 로봇이 쉴 때 한 번 돌려 둘 것.
못 쓰면(라이브러리·GPU 없음, AIGLASS_GPU=0) available() = False → scanreg 는 cKDTree.
"""
import os, sys, time
import numpy as np

DATA = os.path.expanduser('~/aiglass_ws')
PYLIB = os.environ.get('AIGLASS_PYLIB', os.path.join(DATA, 'pylib'))
CACHE = os.environ.get('AIGLASS_WARP_CACHE', os.path.join(DATA, 'warpcache'))
CELL_MM = 0.5                  # 해시 격자 칸 = 첫 탐색 반경 (CAD 점 간격 ~0.1mm 의 몇 배)
RING_MM = 4.0                  # 상한 없는 찾기에서 두 번째 반경 — 그래도 없으면 전수 비교
MAX_DIM = 256                  # 해시 격자 축마다 칸 수 상한 (넘으면 겹쳐 쓰고 거리로 거른다)
ICP_THREADS = 4096             # ICP 합산 커널 스레드 수 — 스레드마다 점 여러 개의 합을 제 줄에 쓰고 CPU 가 같은 순서로 더한다 (실행마다 같은 답)

wp = None
ERROR = None
if os.environ.get('AIGLASS_GPU', '1') == '0':
    ERROR = 'AIGLASS_GPU=0'
else:
    try:
        if os.path.isdir(PYLIB) and PYLIB not in sys.path:
            sys.path.insert(0, PYLIB)
        import warp as wp
        wp.config.quiet = True
        if os.path.isdir(os.path.dirname(CACHE)):
            wp.config.kernel_cache_dir = CACHE
    except Exception as e:                    # 라이브러리 없음·깨짐 → CPU
        wp, ERROR = None, '%s: %s' % (type(e).__name__, e)

if wp is not None:
    @wp.kernel
    def _nn_grid(grid: wp.uint64, pts: wp.array(dtype=wp.vec3), q: wp.array(dtype=wp.vec3), sel: wp.array(dtype=wp.int32),
                 r: float, best: wp.array(dtype=wp.int32), bd2: wp.array(dtype=float)):
        t = wp.tid()
        i = sel[t]
        p = q[i]
        b = int(-1)
        d2b = r * r
        k = int(0)
        it = wp.hash_grid_query(grid, p, r)
        while wp.hash_grid_query_next(it, k):
            d = pts[k] - p
            d2 = wp.dot(d, d)
            if d2 < d2b or (d2 == d2b and (b < 0 or k < b)):
                b = k
                d2b = d2
        best[i] = b
        bd2[i] = d2b

    @wp.kernel
    def _nn_all(pts: wp.array(dtype=wp.vec3), n: int, chunk: int, q: wp.array(dtype=wp.vec3), sel: wp.array(dtype=wp.int32),
                best: wp.array2d(dtype=wp.int32), bd2: wp.array2d(dtype=float)):
        # 전수 비교 — 찾을 점 t 마다 CAD 를 조각 c 로 나눠 스레드 여럿이 (한 스레드가 210만 점을 다 훑으면 메모리 지연으로 0.4초)
        t, c = wp.tid()
        p = q[sel[t]]
        b = int(-1)
        d2b = float(3.0e38)
        k = c * chunk
        e = wp.min(k + chunk, n)
        while k < e:
            d = pts[k] - p
            d2 = wp.dot(d, d)
            if d2 < d2b:
                b = k
                d2b = d2
            k = k + 1
        best[t, c] = b
        bd2[t, c] = d2b

    vec7d = wp.types.vector(length=7, dtype=wp.float64)
    mat77d = wp.types.matrix(shape=(7, 7), dtype=wp.float64)

    @wp.func
    def _ring_nn(grid: wp.uint64, pts: wp.array(dtype=wp.vec3), xf: wp.vec3, r1: float, rmax: float):
        # 반경 r1 → 2배씩 → rmax: 각 단계가 그 반경 안을 다 보므로 처음 찾은 것이 최근접 (같은 거리면 번호가 작은 점). 없으면 −1
        b = int(-1)
        k = int(0)
        rr = r1
        while b < 0:
            d2b = rr * rr
            it = wp.hash_grid_query(grid, xf, rr)
            while wp.hash_grid_query_next(it, k):
                d = pts[k] - xf
                d2 = wp.dot(d, d)
                if d2 < d2b or (d2 == d2b and (b < 0 or k < b)):
                    b = k
                    d2b = d2
            if rr >= rmax:
                break
            rr = wp.min(rr * 2.0, rmax)
        return b

    @wp.kernel
    def _icp_a(grid: wp.uint64, pts: wp.array(dtype=wp.vec3), P: wp.array(dtype=wp.vec3d), N: wp.array(dtype=wp.vec3d),
               src: wp.array(dtype=wp.vec3d), s: wp.float64, R: wp.mat33d, t: wp.vec3d, o: wp.vec3d, r1: float, dmax: float, tmax: wp.float64,
               X: wp.array(dtype=wp.vec3d), NX: wp.array(dtype=wp.vec3d), res: wp.array(dtype=wp.float64), W: wp.array(dtype=wp.float64)):
        # scanreg.icp 한 반복의 앞 절반 (점마다 스레드 하나 — 최근접 찾기는 메모리 지연이라 스레드가 많아야 빠름):
        # x = s·R·p + t → 최근접 CAD 점(≤ dmax) → 점-면 잔차 r·접선 거리 검사·Tukey 가중 w
        i = wp.tid()
        W[i] = wp.float64(-1.0)                       # −1 = 대응 없음 (0 은 대응은 있는데 가중 0)
        x = s * (R @ src[i]) + t
        b = _ring_nn(grid, pts, wp.vec3(float(x[0] - o[0]), float(x[1] - o[1]), float(x[2] - o[2])), r1, dmax)
        if b < 0:
            return
        dm = wp.float64(dmax)
        n = N[b]
        dv = x - P[b]
        dd2 = wp.dot(dv, dv)
        r = wp.dot(dv, n)
        if dd2 > dm * dm or wp.sqrt(wp.max(dd2 - r * r, wp.float64(0.0))) >= tmax:
            return
        u = wp.float64(1.0) - (r / dm) * (r / dm)
        X[i] = x
        NX[i] = n
        res[i] = r
        W[i] = u * u

    @wp.kernel
    def _icp_sum(X: wp.array(dtype=wp.vec3d), W: wp.array(dtype=wp.float64), m: int, stride: int, acc: wp.array2d(dtype=wp.float64)):
        # 대응 수·Σw·Σwx — 스레드마다 점 여러 개(stride 간격)의 합을 제 줄에 쓴다. 줄들의 합은 CPU 에서 늘 같은 순서로
        # (atomic 은 순서가 실행마다 달라 같은 스캔인데 ICP 반복 수·결과가 0.02 mm 흔들렸다 — 메시 모드)
        i = wp.tid()
        cnt = wp.float64(0.0)
        sw = wp.float64(0.0)
        swx = wp.vec3d()
        while i < m:
            w = W[i]
            if w >= wp.float64(0.0):
                cnt = cnt + wp.float64(1.0)
                sw = sw + w
                swx = swx + w * X[i]
            i = i + stride
        j = wp.tid()
        acc[j, 0] = cnt
        acc[j, 1] = sw
        acc[j, 2] = swx[0]
        acc[j, 3] = swx[1]
        acc[j, 4] = swx[2]

    @wp.kernel
    def _icp_b(X: wp.array(dtype=wp.vec3d), NX: wp.array(dtype=wp.vec3d), res: wp.array(dtype=wp.float64), W: wp.array(dtype=wp.float64),
               c: wp.vec3d, Pin: wp.mat33d, m: int, stride: int, acc: wp.array2d(dtype=wp.float64)):
        # 뒤 절반: 가중 중심 c 기준 열 B = [(x−c)×n, n, ((x−c)·P_in)·n] 의 ΣwBBᵀ(위 삼각 28)·ΣwBr·Σw|x−c|²·Σwr²
        i = wp.tid()
        H = mat77d()
        g = vec7d()
        sxx = wp.float64(0.0)
        srr = wp.float64(0.0)
        while i < m:
            w = W[i]
            if w > wp.float64(0.0):
                xc = X[i] - c
                n = NX[i]
                r = res[i]
                u = wp.cross(xc, n)
                B = vec7d(u[0], u[1], u[2], n[0], n[1], n[2], wp.dot(Pin @ xc, n))
                H = H + w * wp.outer(B, B)
                g = g + (w * r) * B
                sxx = sxx + w * wp.dot(xc, xc)
                srr = srr + w * r * r
            i = i + stride
        j = wp.tid()
        acc[j, 0] = sxx
        acc[j, 1] = srr
        q = int(2)
        for a in range(7):
            acc[j, 30 + a] = g[a]
            for bb in range(a, 7):
                acc[j, q] = H[a, bb]
                q = q + 1

    @wp.kernel
    def _hmap(Q: wp.array(dtype=wp.vec2d), h: wp.array(dtype=wp.float64), cs: wp.array(dtype=wp.float64), sn: wp.array(dtype=wp.float64),
              c0: wp.vec2d, half: wp.float64, res: wp.float64, G: int, H: wp.array3d(dtype=wp.float64)):
        # scanreg.search_inplane 의 높이 지도 — 각도 a 마다 판 평면 좌표 q(가운데 뺀 것)를 돌려 G×G 칸에 최대 높이 (height_map 과 같은 칸 계산)
        a, i = wp.tid()
        q = Q[i]
        x = q[0] * cs[a] - q[1] * sn[a] + c0[0]          # height_map((Qs − m) @ rot2(θ)ᵀ + c0, …, c0, …) 와 같은 순서로
        y = q[0] * sn[a] + q[1] * cs[a] + c0[1]
        ix = int(wp.floor((x - c0[0]) / res + half))
        iy = int(wp.floor((y - c0[1]) / res + half))
        if ix >= 0 and iy >= 0 and ix < G and iy < G:
            wp.atomic_max(H, a, ix, iy, h[i])

    @wp.func
    def _mesh_hit(mesh: wp.uint64, VN: wp.array(dtype=wp.vec3), Ti: wp.array(dtype=wp.int32), o: wp.vec3d, xf: wp.vec3, rmax: float,
                  hit: wp.array(dtype=wp.int32), Q: wp.array(dtype=wp.vec3d), NQ: wp.array(dtype=wp.vec3d), i: int):
        # 메시 면 위 가장 가까운 점 q (< rmax) 와 그 자리 법선 — 꼭짓점 법선을 무게중심 좌표로 섞어 정규화 (mesh_pcd.py 가 CAD 점 법선을 만든 방식)
        f = int(0)
        u = float(0.0)
        v = float(0.0)
        hit[i] = -1
        if wp.mesh_query_point_no_sign(mesh, xf, rmax, f, u, v):
            q = wp.mesh_eval_position(mesh, f, u, v)
            n = VN[Ti[3 * f]] * u + VN[Ti[3 * f + 1]] * v + VN[Ti[3 * f + 2]] * (1.0 - u - v)
            n = wp.normalize(n)
            hit[i] = f
            Q[i] = wp.vec3d(wp.float64(q[0]), wp.float64(q[1]), wp.float64(q[2])) + o
            NQ[i] = wp.vec3d(wp.float64(n[0]), wp.float64(n[1]), wp.float64(n[2]))

    @wp.kernel
    def _mesh_q(mesh: wp.uint64, VN: wp.array(dtype=wp.vec3), Ti: wp.array(dtype=wp.int32), o: wp.vec3d, X: wp.array(dtype=wp.vec3d),
                rmax: float, hit: wp.array(dtype=wp.int32), Q: wp.array(dtype=wp.vec3d), NQ: wp.array(dtype=wp.vec3d)):
        i = wp.tid()
        x = X[i] - o
        _mesh_hit(mesh, VN, Ti, o, wp.vec3(float(x[0]), float(x[1]), float(x[2])), rmax, hit, Q, NQ, i)

    @wp.kernel
    def _icp_a_mesh(mesh: wp.uint64, VN: wp.array(dtype=wp.vec3), Ti: wp.array(dtype=wp.int32), src: wp.array(dtype=wp.vec3d),
                    s: wp.float64, R: wp.mat33d, t: wp.vec3d, o: wp.vec3d, dmax: float, tmax: wp.float64, hit: wp.array(dtype=wp.int32),
                    Q: wp.array(dtype=wp.vec3d), X: wp.array(dtype=wp.vec3d), NX: wp.array(dtype=wp.vec3d), res: wp.array(dtype=wp.float64),
                    W: wp.array(dtype=wp.float64)):
        # _icp_a 의 메시 판: 대응 = CAD 점이 아니라 메시 면 위 가장 가까운 점 (표본 간격·뽑는 자리에 따른 잡음이 없다)
        i = wp.tid()
        W[i] = wp.float64(-1.0)
        x = s * (R @ src[i]) + t
        xo = x - o
        _mesh_hit(mesh, VN, Ti, o, wp.vec3(float(xo[0]), float(xo[1]), float(xo[2])), dmax, hit, Q, NX, i)
        if hit[i] < 0:
            return
        dm = wp.float64(dmax)
        n = NX[i]
        dv = x - Q[i]
        dd2 = wp.dot(dv, dv)
        r = wp.dot(dv, n)
        if dd2 > dm * dm or wp.sqrt(wp.max(dd2 - r * r, wp.float64(0.0))) >= tmax:
            return
        u = wp.float64(1.0) - (r / dm) * (r / dm)
        X[i] = x
        res[i] = r
        W[i] = u * u

_DEV = None


def height_maps(Q, h, ths, c0, res, G):
    """판 평면 점 Q(N×2, 무게 중심 뺀 것) 를 각도 ths 마다 돌린 G×G 최대 높이 지도 묶음 (len(ths)×G×G, float64) — height_map 을 각도마다 부르는 것과 같은 값."""
    q = wp.array(np.ascontiguousarray(Q, np.float64), dtype=wp.vec2d, device=_DEV)
    H = wp.zeros((len(ths), G, G), dtype=wp.float64, device=_DEV)
    wp.launch(_hmap, dim=(len(ths), len(Q)), device=_DEV,
              inputs=[q, wp.array(np.asarray(h, np.float64), dtype=wp.float64, device=_DEV),
                      wp.array(np.cos(ths), dtype=wp.float64, device=_DEV), wp.array(np.sin(ths), dtype=wp.float64, device=_DEV),
                      wp.vec2d(*np.asarray(c0, np.float64)), float(G / 2), float(res), int(G), H])
    return H.numpy()


def available():
    """GPU 를 쓸 수 있으면 True (처음 부를 때 warp 초기화 약 0.6초)."""
    global _DEV, ERROR
    if wp is None:
        return False
    if _DEV is None:
        try:
            wp.init()
            if not wp.is_cuda_available():
                raise RuntimeError('CUDA 장치 없음')
            _DEV = wp.get_device('cuda:0')
        except Exception as e:
            _DEV, ERROR = False, '%s: %s' % (type(e).__name__, e)
    return bool(_DEV)


def describe():
    return ('GPU (Warp %s, %s)' % (wp.__version__, _DEV.name)) if available() else 'CPU (cKDTree — GPU 없음: %s)' % ERROR


class NN:
    """cKDTree(P) 처럼 쓰는 GPU 최근접점 색인 (query 만, k=1). P 는 그대로 참조하지 않고 float32 로 GPU 에 올린다."""

    def __init__(self, P):
        P = np.asarray(P, np.float64)
        self.n = len(P)
        self.P = P
        lo, hi = P.min(0), P.max(0)
        self.o = (lo + hi) / 2                 # 원점을 가운데로 옮겨 float32 자릿수를 아낀다
        dims = [int(min(MAX_DIM, max(1, np.ceil((h - l) / CELL_MM) + 1))) for l, h in zip(lo, hi)]
        self.pts = wp.array((P - self.o).astype(np.float32), dtype=wp.vec3, device=_DEV)
        self.grid = wp.HashGrid(*dims, device=_DEV)
        self.grid.build(self.pts, CELL_MM)

    def _launch(self, Q, sel, r, best, bd2):
        if not len(sel):
            return
        s = wp.array(sel.astype(np.int32), dtype=wp.int32, device=_DEV)
        if r is None:
            nch = 256
            chunk = -(-self.n // nch)
            B = wp.empty((len(sel), nch), dtype=wp.int32, device=_DEV)
            D = wp.empty((len(sel), nch), dtype=float, device=_DEV)
            wp.launch(_nn_all, dim=(len(sel), nch), inputs=[self.pts, self.n, chunk, Q, s, B, D], device=_DEV)
            B, D = B.numpy(), D.numpy()
            D[B < 0] = np.inf
            c = np.argmin(D, 1)                # 조각마다 가장 가까운 것 중 가장 가까운 것 — 같으면 앞 조각(번호 작은 쪽)
            b_, d_ = best.numpy(), bd2.numpy()
            b_[sel], d_[sel] = B[np.arange(len(sel)), c], D[np.arange(len(sel)), c]
            best.assign(b_); bd2.assign(d_)
        else:
            wp.launch(_nn_grid, dim=len(sel), inputs=[self.grid.id, self.pts, Q, s, float(r), best, bd2], device=_DEV)

    def query(self, X, distance_upper_bound=np.inf, workers=None):
        """→ (dd, j) — cKDTree.query(X, distance_upper_bound=…) 와 같은 꼴: 못 찾으면 dd = inf, j = n."""
        X = np.asarray(X, np.float64)
        m = len(X)
        ub = float(distance_upper_bound)
        Q = wp.array((X - self.o).astype(np.float32), dtype=wp.vec3, device=_DEV)
        best = wp.full(m, -1, dtype=wp.int32, device=_DEV)
        bd2 = wp.zeros(m, dtype=float, device=_DEV)
        top = ub if np.isfinite(ub) else RING_MM
        radii = [min(CELL_MM, top)]
        while radii[-1] < top:                 # 0.5 → 1 → 2 → … → 상한: 못 찾은 점만 다음 반경으로 (먼 점이 큰 반경을 처음부터 훑지 않게)
            radii.append(min(radii[-1] * 2, top))
        if not np.isfinite(ub):
            radii.append(None)                 # 그래도 없으면 전수 비교
        b = None
        for r in radii:
            miss = np.arange(m) if b is None else np.flatnonzero(b < 0)
            if not len(miss):
                break
            self._launch(Q, miss, r, best, bd2)
            b = best.numpy()
        ok = b >= 0
        j = np.where(ok, b, self.n).astype(np.int64)
        dd = np.full(m, np.inf)
        dd[ok] = np.linalg.norm(X[ok] - self.P[b[ok]], axis=1)
        if np.isfinite(ub):                    # float32 경계 반올림 — cKDTree 와 같게 float64 거리로 다시 자른다
            far = ok & (dd > ub)
            dd[far], j[far] = np.inf, self.n
        return dd, j

    def icp(self, src, nrm):
        """scanreg.icp 의 GPU 반복 — nrm = 이 색인 점들의 법선. 점·법선 float64 는 처음 한 번만 올린다 (pose_stability 가 같은 색인을 네 번 씀)."""
        if getattr(self, 'P64', None) is None:
            self.P64 = wp.array(self.P, dtype=wp.vec3d, device=_DEV)
            self.N64 = wp.array(np.asarray(nrm, np.float64), dtype=wp.vec3d, device=_DEV)
        return ICP(self, src)


class MeshNN:
    """CAD 메시 면(삼각형 T, 꼭짓점 V·꼭짓점 법선 VN, 지그 좌표 mm) 위 가장 가까운 점 — NN 과 같은 자리(nn_index·icp)에 쓴다.
    점 표본이 아니라 면 그대로라 CAD 를 몇 개 중 하나 뽑느냐에 따른 잡음(path4 템플 0.13 mm, README 8절)이 없다. float32 (원점을 가운데로 옮겨 1e-5 mm)."""

    def __init__(self, V, T, VN):
        V = np.asarray(V, np.float64)
        self.n = len(T)
        self.o = (V.min(0) + V.max(0)) / 2
        self.V = wp.array((V - self.o).astype(np.float32), dtype=wp.vec3, device=_DEV)
        self.Ti = wp.array(np.ascontiguousarray(T, np.int32).ravel(), dtype=wp.int32, device=_DEV)
        self.VN = wp.array(np.asarray(VN, np.float32), dtype=wp.vec3, device=_DEV)
        self.mesh = wp.Mesh(points=self.V, indices=self.Ti)

    def query_full(self, X, distance_upper_bound=np.inf):
        """→ (dd, 삼각형 번호(못 찾으면 n), 가장 가까운 점, 그 자리 법선). 상한이 없으면 1e6 mm."""
        X = np.asarray(X, np.float64)
        m = len(X)
        ub = float(distance_upper_bound) if np.isfinite(distance_upper_bound) else 1e6
        hit = wp.empty(m, dtype=wp.int32, device=_DEV)
        Q = wp.zeros(m, dtype=wp.vec3d, device=_DEV)
        NQ = wp.zeros(m, dtype=wp.vec3d, device=_DEV)
        wp.launch(_mesh_q, dim=m, device=_DEV, inputs=[self.mesh.id, self.VN, self.Ti, wp.vec3d(*self.o),
                                                         wp.array(X, dtype=wp.vec3d, device=_DEV), ub, hit, Q, NQ])
        h, Q, NQ = hit.numpy(), Q.numpy(), NQ.numpy()
        ok = h >= 0
        dd = np.full(m, np.inf)
        dd[ok] = np.linalg.norm(X[ok] - Q[ok], axis=1)
        far = ok & (dd > ub)
        dd[far] = np.inf
        ok &= ~far
        return dd, np.where(ok, h, self.n).astype(np.int64), Q, NQ

    def query(self, X, distance_upper_bound=np.inf, workers=None):
        dd, j, _, _ = self.query_full(X, distance_upper_bound)
        return dd, j

    def icp(self, src, nrm=None):
        return ICP(self, src)


_TRI = [(a, b) for a in range(7) for b in range(a, 7)]


class ICP:
    """한 ICP 호출 동안 GPU 에 둘 실측 점과 반복마다 쓰는 버퍼. step_a → (대응 수, Σw, Σwx), step_b(c) → (Σw|x−c|², Σwr², H, g)."""

    def __init__(self, nn, src):
        self.nn, self.m = nn, len(src)
        self.nth = min(ICP_THREADS, self.m)
        self.src = wp.array(np.asarray(src, np.float64), dtype=wp.vec3d, device=_DEV)
        self.X = wp.empty(self.m, dtype=wp.vec3d, device=_DEV)
        self.NX = wp.empty(self.m, dtype=wp.vec3d, device=_DEV)
        self.r = wp.empty(self.m, dtype=wp.float64, device=_DEV)
        self.W = wp.empty(self.m, dtype=wp.float64, device=_DEV)
        self.acc = wp.zeros((self.nth, 37), dtype=wp.float64, device=_DEV)   # 스레드마다 한 줄 (합은 CPU 에서 같은 순서로)

    def step_a(self, T, dmax, tmax):
        s, R, t = T
        nn = self.nn
        if isinstance(nn, MeshNN):
            if not hasattr(self, 'hit'):
                self.hit = wp.empty(self.m, dtype=wp.int32, device=_DEV)
                self.Q = wp.empty(self.m, dtype=wp.vec3d, device=_DEV)
            wp.launch(_icp_a_mesh, dim=self.m, device=_DEV,
                      inputs=[nn.mesh.id, nn.VN, nn.Ti, self.src, float(s), wp.mat33d(*np.asarray(R, np.float64).ravel()),
                              wp.vec3d(*np.asarray(t, np.float64)), wp.vec3d(*nn.o), float(dmax), float(tmax),
                              self.hit, self.Q, self.X, self.NX, self.r, self.W])
        else:
            wp.launch(_icp_a, dim=self.m, device=_DEV,
                      inputs=[nn.grid.id, nn.pts, nn.P64, nn.N64, self.src, float(s), wp.mat33d(*np.asarray(R, np.float64).ravel()),
                              wp.vec3d(*np.asarray(t, np.float64)), wp.vec3d(*nn.o), float(min(CELL_MM, dmax)), float(dmax), float(tmax),
                              self.X, self.NX, self.r, self.W])
        wp.launch(_icp_sum, dim=self.nth, device=_DEV, inputs=[self.X, self.W, self.m, self.nth, self.acc])
        a = self.acc.numpy()[:, :5].sum(0)
        return int(round(a[0])), a[1], a[2:5].copy()

    def step_b(self, c, P_in):
        wp.launch(_icp_b, dim=self.nth, device=_DEV,
                  inputs=[self.X, self.NX, self.r, self.W, wp.vec3d(*np.asarray(c, np.float64)),
                          wp.mat33d(*np.asarray(P_in, np.float64).ravel()), self.m, self.nth, self.acc])
        a = self.acc.numpy().sum(0)
        H = np.zeros((7, 7))
        for v, (i, j) in zip(a[2:30], _TRI):
            H[i, j] = H[j, i] = v
        return a[0], a[1], H, a[30:37].copy()


if __name__ == '__main__':                     # python3 -s gpu_nn.py — cKDTree 와 같은 답인지·시간
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(0)
    C = rng.uniform(-100, 100, (2_000_000, 3)) * [1, 1, 0.1]
    X = C[rng.integers(0, len(C), 200_000)] + rng.normal(0, 0.3, (200_000, 3))
    print(describe())
    for ub in (0.5, 3.0, np.inf):
        t = time.time(); tr = cKDTree(C); d0, j0 = tr.query(X, distance_upper_bound=ub, workers=-1); tc = time.time() - t
        t = time.time(); g = NN(C); d1, j1 = g.query(X, distance_upper_bound=ub); tg = time.time() - t
        same = (j0 == j1).mean()
        print('ub %-4s CPU %.2fs GPU %.2fs  같은 점 %.6f  거리 차 최대 %.2e' % (ub, tc, tg, same, np.abs(np.where(np.isfinite(d0) & np.isfinite(d1), d0 - d1, 0)).max()))
