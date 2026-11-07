"""접촉 인지 강체 R14 — 템플·SPK 지그 비침투 (사용자 지시 2026-10-29: 템플·SPK 에 지그 비침투 제약을 넣고 관통을 확인한다).

배경: R12(body 별 독립 강체)에는 지그 항이 없어 부품이 지그 위치결정부를 파고든다(정확 판정 기준 R12 최대 깊이
v8 TEMPLE_L 0.431, TEMPLE_R 0.558, SPK_R 0.128, SPK_L 0.213 mm; v7 0.164/0.232/0.257/0.354). 원인 검토(2026-10-29)에서
템플·SPK 는 작은 강체 보정으로 비침투가 가능하다고 확인했다. COVER_REAR 는 CAD↔실물 형상 차가 원인 후보(미판별)라
제약을 걸지 않고 R12 자세를 그대로 둔다(사용자 결정 대기). R13(nonpen_experiments.py)은 옛 부호거리(모서리 오판)로 템플이
12.6–21.5° 회전해 실패했으므로 쓰지 않는다.

방법 (body 2–5, 각 body 독립, T_jig 고정):
  min  dev 점 Tukey(c=0.3) p2pl  (R12 와 같은 데이터 항, d_max 스케줄)
  s.t. s(G·v_j) ≥ −a_j,  G = T_jig·T_WC_b⁻¹
  - s = 정확 부호거리(ExactSD): 지그 판 메시를 1e-6 mm 용접하고 닫힌 방향성 2-다양체인지 검사(실패 시 중단).
        크기 = 최근접 거리, 부호 = 축에 정렬되지 않은 7 방향 광선 홀짝 다수결. 휜 지그는 해석적 역전단 질의
        s(Y) = s_flat(x, y − f(x,z), z) (f = jig_warp.npz 3차 다항식). jig_warp.signed_distance(면 내부 0.7 기준)는
        오목 모서리의 지그 속 점을 바깥으로 판정하는 결함(v8 COVER_REAR 2,151 꼭짓점, 최대 0.711 mm)이 있어 쓰지 않는다.
        판정 통일 모듈이 생기면 그것으로 바꾼다(같은 사양).
  - a_j = max(TOL 0.1, 평판 CAD 지그 기준 설계 겹침_j). 템플·SPK 설계 겹침 ≤ 0.04 mm 라 사실상 0.1.
  - 풀이: 재선형화 SQP. 반복당 신뢰영역 0.1°/0.1 mm, QP = LDP(NNLS), 선형화가 비가능하면 LP(HiGHS)로 최소 최대위반을 먼저
        구한다. merit φ = Tukey + ν·최대위반 역추적. 제약 후보 = 지그 면 2.5 mm 안 꼭짓점(자세가 1 mm 넘게 바뀌면 갱신).
  - 다중 시작 6: R12, 설계(T_jig), R12 + 무작위 교란(0.2 mm/0.2°) 2, R12 를 지그 기준 ±Z 0.5 mm.
  - 선택: 전 꼭짓점 정확 판정 최대 초과(−s − a) ≤ FEAS 인 해 중 dev 절단 제곱 손실 mean(min(p2pl², 0.09)) 최소
        (decisions.md v2 선택 규칙). 가능해가 없으면 그 body 는 R12 를 유지하고 '불가'로 기록한다.
평가: expt.record (고정 평가 집합, COVER_REAR = R12). 관통 점검(penetration_check.json): 5 body 전 꼭짓점을
  정확 부호거리(휜·평판)로 판정, Open3D compute_signed_distance(nsamples 9)로 독립 대조, 자석(명목 위치·수용된 실물)
  겹침은 보고만 한다(경계 포함 여부는 사용자 결정). 자석 경계는 지그 판 자석(MAGNET_3X5:1–17)만 쓴다 — CAD 상부 클램프
  자석 7개는 실물 지그에 없어 뺀다(사용자 결정 2026-10-30). 참고로 옛 판정(jig_warp.signed_distance) 값도 함께 적는다.
사용 (src 에서):
  SG_SERIES=v8 SG_PCD_FILTER=guided1.0 ../.venv/bin/python contact_rigid.py          # 적합 + 기록 + 관통 점검
  SG_SERIES=v7 ../.venv/bin/python contact_rigid.py
  ... contact_rigid.py check                                                         # 관통 점검만 (R12 vs R14)
  ... contact_rigid.py check --save                                                  # 관통 점검을 다시 해 R14b 폴더 penetration_check.json 갱신(기존 파일 보존)
  ... contact_rigid.py smoke 3 R12                                                   # 기록 없이 body 하나·시작점 하나 시험
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

TOL = 0.1              # mm: 허용 침투 (penetration_report·nonpen_nonrigid 와 같음)
FEAS = 0.005           # mm: 가능해 판정 (전 꼭짓점 최대 초과)
REPORT_EXCESS = 0.02   # mm: 보고용 개수 임계 (깊이 − TOL > 0.02, 기존 보고와 같은 정의)
C_T = 0.3              # Tukey 상수 (R12 와 같음)
TAU = 0.3              # 절단 제곱 손실 (선택 규칙)
NU = 1.0               # merit 의 최대위반 가중
CAP_R, CAP_T = np.radians(0.1), 0.1
CAND_R = 2.5           # mm: 제약 후보 꼭짓점 (지그 면까지 거리)
NEAR_LIN = 0.6         # mm: 선형화 제약에 넣는 꼭짓점 (s + a < NEAR_LIN)
FACE_NEAR = 1.0        # mm: 면 조밀 판정 대상 삼각형 (꼭짓점 최근접 거리 < FACE_NEAR + 최장 변/2)
FACE_COARSE, FACE_FINE = 0.1, 0.02   # mm: 면 표본 간격 (거친 → 뜨거운 삼각형만 세밀)
FEAS_FACE = 0.01       # mm: 면 기준 가능해 판정 (표본 간격에 따른 놓침 여유 포함)
CUT_ROUNDS, CUT_ADD = 6, 400   # 절단평면: 면 위반 표본을 제약에 추가하는 횟수·한 번에 추가할 최대 개수
PRED_STAT = 1e-3       # 정지점 판정: 전체 신뢰영역(0.1°/0.1 mm) 2차 모형 예측 감소 < PRED_STAT·F (0.1 %)
N_RAYS = 7
SEED = 20261029
POLY_SCALE = 100.0     # jig_warp.py 의 다항식 좌표 정규화와 같아야 한다 (jig_warp.npz 'scale' 로 확인)
SCHED_NEAR = ((0.75, 25), (0.5, 80))
SCHED_FAR = ((1.5, 20), (0.75, 25), (0.5, 80))
STARTS = ("R12", "design", "R12_pert1", "R12_pert2", "R12_mz0.5", "R12_pz0.5")
CONSTRAINED = (2, 3, 4, 5)
EXP_ID = os.environ.get("SG_R14_EXP", "R14b_contact_rigid_face")   # R14_contact_rigid_TS = 꼭짓점만 제약한 첫 판(면 관통 결함)
RIGID_INIT = os.environ.get("SG_RIGID_INIT", "R12_piecewise_tukey_multistart")
_W = {}


# ----------------------------------------------------------------------------- 정확 부호거리
def poly_terms(x, z, deg):
    u, v = x / POLY_SCALE, z / POLY_SCALE
    return np.stack([u ** i * v ** j for i in range(deg + 1) for j in range(deg + 1 - i)], 1)


def poly_grad(x, z, deg):
    """∂f/∂x, ∂f/∂z 의 기저 (poly_terms 와 같은 항 순서)."""
    u, v = x / POLY_SCALE, z / POLY_SCALE
    gx, gz = [], []
    for i in range(deg + 1):
        for j in range(deg + 1 - i):
            gx.append(i * u ** max(i - 1, 0) * v ** j / POLY_SCALE if i > 0 else np.zeros_like(u))
            gz.append(j * u ** i * v ** max(j - 1, 0) / POLY_SCALE if j > 0 else np.zeros_like(u))
    return np.stack(gx, 1), np.stack(gz, 1)


def weld(V, T, tol=1e-6):
    key = np.round(V / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    Tw = inv.ravel()[T]
    Tw = Tw[(Tw[:, 0] != Tw[:, 1]) & (Tw[:, 1] != Tw[:, 2]) & (Tw[:, 0] != Tw[:, 2])]   # 용접으로 생긴 퇴화(같은 꼭짓점) 삼각형 제거
    return V[first], Tw


def closed_manifold_check(V, T):
    """열린 모서리·비다양체 모서리·같은 방향 중복 모서리 0, 부호 부피 > 0 이면 닫힌 방향성 2-다양체."""
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    _, cnt = np.unique(np.sort(e, 1), axis=0, return_counts=True)
    _, dcnt = np.unique(e, axis=0, return_counts=True)
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    vol = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)
    info = dict(n_vertices=int(len(V)), n_triangles=int(len(T)), open_edges=int((cnt == 1).sum()),
                nonmanifold_edges=int((cnt > 2).sum()), dup_directed_edges=int((dcnt > 1).sum()), volume_mm3=vol)
    ok = info["open_edges"] == 0 and info["nonmanifold_edges"] == 0 and info["dup_directed_edges"] == 0 and vol > 0
    return ok, info


class ExactSD:
    """닫힌 메시(여러 개면 서로 떨어진 닫힌 메시들의 합)의 정확 부호거리. 음수 = 속.
    coef 가 있으면 휜 형상 y' = y + f(x, z) 에 대해 해석적 역전단 질의 s(Y) = s_flat(x, y − f(x,z), z) 로 답한다
    (꼭짓점만 휜 메시는 큰 삼각형 안에서 휨을 선형 보간해 최대 0.64 mm 틀린다). 거리 왜곡 ≤ |∇f|/2 (≈1 %)."""

    def __init__(self, meshes, coef=None, deg=0, n_rays=N_RAYS, seed=SEED, name="", require_closed=True):
        import open3d as o3d
        self.o3c = o3d.core
        self.scene = o3d.t.geometry.RaycastingScene()
        self.name, self.checks = name, []
        for V, T in meshes:
            Vw, Tw = weld(np.asarray(V, np.float64), np.asarray(T))
            ok, info = closed_manifold_check(Vw, Tw)
            self.checks.append(info)
            if require_closed and not ok:
                raise RuntimeError(f"{name}: 닫힌 방향성 2-다양체가 아니다 {info}")
            m = o3d.t.geometry.TriangleMesh()
            m.vertex.positions = o3d.core.Tensor(Vw.astype(np.float32))
            m.triangle.indices = o3d.core.Tensor(Tw.astype(np.int32))
            self.scene.add_triangles(m)
        D = np.random.default_rng(seed).normal(size=(n_rays, 3))
        self.D = D / np.linalg.norm(D, axis=1, keepdims=True)
        assert np.abs(self.D).max() < 0.99, "광선 방향이 축에 거의 정렬됨"
        self.coef = None if coef is None else np.asarray(coef, np.float64)
        self.deg = int(deg)

    def unwarp(self, Y):
        if self.coef is None:
            return Y
        Yq = Y.copy()
        Yq[:, 1] -= poly_terms(Y[:, 0], Y[:, 2], self.deg) @ self.coef
        return Yq

    def votes(self, Yq):
        v = np.zeros(len(Yq), int)
        for dv in self.D:
            rays = np.c_[Yq, np.tile(dv, (len(Yq), 1))].astype(np.float32)
            v += self.scene.count_intersections(self.o3c.Tensor(rays)).numpy() % 2
        return v

    def query(self, Y, parity_max=None):
        """(s, ∂s/∂Y, info). parity_max 가 있으면 최근접 거리가 그 이상인 점은 홀짝을 생략하고 바깥으로 둔다."""
        Y = np.asarray(Y, np.float64)
        Yq = self.unwarp(Y)
        r = self.scene.compute_closest_points(self.o3c.Tensor(Yq.astype(np.float32)))
        q = r["points"].numpy().astype(np.float64)
        n = r["primitive_normals"].numpy().astype(np.float64)
        d = np.linalg.norm(Yq - q, axis=1)
        vt = np.zeros(len(Y), int)
        idx = np.arange(len(Y)) if parity_max is None else np.nonzero(d < parity_max)[0]
        if len(idx):
            vt[idx] = self.votes(Yq[idx])
        inside = vt * 2 > len(self.D)
        s = np.where(inside, -d, d)
        g = n.copy()
        ok = d > 1e-9
        g[ok] = (Yq[ok] - q[ok]) / d[ok, None]
        g[ok & inside] *= -1.0                       # s 가 커지는 방향(바깥쪽)
        if self.coef is not None:                    # 연쇄법칙: ∇_Y s = Jᵀ ∇_q s, J = ∂(x, y−f, z)/∂(x, y, z)
            bx, bz = poly_grad(Y[:, 0], Y[:, 2], self.deg)
            fx, fz = bx @ self.coef, bz @ self.coef
            g = np.c_[g[:, 0] - fx * g[:, 1], g[:, 1], g[:, 2] - fz * g[:, 1]]
        return s, g, dict(d=d, votes=vt, split=(vt > 0) & (vt < len(self.D)))


# ----------------------------------------------------------------------------- 공용 상태 (작업 프로세스마다)
def _init():
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    from common import rdir
    from expt import EXP_DIR
    from rigid_experiments import BSC, DEV, LAB, P, PARTS, SETS, T_JIG
    wz = np.load(rdir("f002") / "jig_warp.npz")
    assert abs(float(wz["scale"]) - POLY_SCALE) < 1e-9, "jig_warp.npz 의 다항식 정규화가 다르다"
    jig = [(p["vertices"], p["triangles"]) for p in PARTS if p["group"] == "jig"]
    _W.update(P=P, SETS=SETS, PARTS=PARTS, BSC=BSC, DEV=DEV, LAB=LAB, T_jig=T_JIG, EXP_DIR=EXP_DIR,
              coef=wz["coef"], deg=int(wz["degree"]),
              SW=ExactSD(jig, wz["coef"], int(wz["degree"]), name="지그(휜, 해석적)"),
              SF=ExactSD(jig, None, 0, name="지그(평판 CAD)"),
              Tz=dict(np.load(EXP_DIR / RIGID_INIT / "transforms.npz")))


def body_vertices(b):
    from segment import BODIES
    return np.vstack([p["vertices"] for p in _W["PARTS"] if p["name"] in BODIES[b][1]]).astype(np.float64)


def design_allowance(V):
    """a_j = max(TOL, 설계 자세(y = v)에서 평판 CAD 지그와의 겹침 깊이)."""
    s, _, _ = _W["SF"].query(V, parity_max=CAND_R)
    return np.maximum(TOL, np.maximum(0.0, -s)), float(max(0.0, -s.min()))


def tukey_rho(r):
    a = np.minimum(np.abs(r) / C_T, 1.0)
    return C_T * C_T / 6.0 * (1 - (1 - a * a) ** 3)


def tukey_w(r):
    a = np.abs(r)
    return np.where(a <= C_T, (1 - (a / C_T) ** 2) ** 2, 0.0)


def se3(xi):
    from scipy.spatial.transform import Rotation as Rot
    T = np.eye(4)
    T[:3, :3] = Rot.from_rotvec(xi[:3]).as_matrix()
    T[:3, 3] = xi[3:]
    return T


def ldp_qp(H, g, C, d):
    """min ½ξᵀHξ − gᵀξ  s.t. Cξ ≥ d  (Lawson–Hanson LDP, NNLS). 반환 (ξ, 가능 여부)."""
    from scipy.optimize import nnls
    n = len(g)
    L = np.linalg.cholesky(H)
    xi0 = np.linalg.solve(H, g)
    Linv_T = np.linalg.inv(L).T
    Ez = C @ Linv_T
    f = d - C @ xi0
    nr = np.linalg.norm(Ez, axis=1)
    nr = np.where(nr > 0, nr, 1.0)
    Ez, f = Ez / nr[:, None], f / nr
    if (f <= 0).all():
        return xi0, True
    M = np.vstack([Ez.T, f[None, :]])
    e = np.zeros(n + 1)
    e[-1] = 1.0
    u, _ = nnls(M, e, maxiter=50 * M.shape[1])
    res = M @ u - e
    if np.linalg.norm(res) < 1e-10 or abs(res[-1]) < 1e-12:
        return None, False
    z = -res[:n] / res[-1]
    return xi0 + Linv_T @ z, True


def tri_samples(V, Tri, spacing):
    """삼각형마다 무게중심 좌표 격자 표본 (최장 변 / spacing 등분, 꼭짓점·변 포함). 반환 (점, 소속 삼각형 행 번호)."""
    if not len(Tri):
        return np.zeros((0, 3)), np.zeros(0, int)
    A, B, C = V[Tri[:, 0]], V[Tri[:, 1]], V[Tri[:, 2]]
    emax = np.max(np.stack([np.linalg.norm(B - A, axis=1), np.linalg.norm(C - B, axis=1), np.linalg.norm(A - C, axis=1)], 1), 1)
    nsub = np.clip(np.ceil(emax / spacing).astype(int), 1, 400)
    pts, own = [], []
    for n in np.unique(nsub):
        k = np.nonzero(nsub == n)[0]
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        m = (i + j) <= n
        u, v = i[m] / n, j[m] / n
        w = 1.0 - u - v
        P = (w[None, :, None] * A[k, None] + u[None, :, None] * B[k, None] + v[None, :, None] * C[k, None]).reshape(-1, 3)
        pts.append(P)
        own.append(np.repeat(k, len(u)))
    return np.vstack(pts), np.concatenate(own)


FACE_MAX_HOT = 3000    # 세밀 표본을 만들 '뜨거운' 삼각형 상한(거친 표본 깊이 순). 침투가 큰 미제약 body(COVER_REAR) 보고용 계산량 제한


def face_scan(V, Tri, emax, G, max_hot=FACE_MAX_HOT):
    """꼭짓점 사이 면 내부 관통: 지그 가까운 삼각형을 무게중심 좌표 격자(FACE_COARSE)로 표본하고, 깊이가 TOL − 0.06 을
    넘는 '뜨거운' 삼각형만 FACE_FINE 으로 다시 표본한다. 반환: 면 기준 최대 깊이·최대 초과, 초과 표본(body 좌표)과 허용."""
    from scene import transform
    _, _, inf = _W["SW"].query(transform(G, V), parity_max=0.0)
    dmin = inf["d"][Tri].min(1)
    near = np.nonzero(dmin < FACE_NEAR + emax / 2)[0]
    S, ti = tri_samples(V, Tri[near], FACE_COARSE)
    if not len(S):
        return dict(max_depth=0.0, max_excess=0.0, n_samples=0, n_over_tol=0, worst=np.zeros((0, 3)), worst_a=np.zeros(0))
    s, _, _ = _W["SW"].query(transform(G, S), parity_max=FACE_NEAR + 0.5)
    a_coarse, _ = design_allowance(S)
    hot_mask = (-s - a_coarse) > -0.06              # 허용(설계 겹침 포함) 대비 0.06 mm 안까지 다가온 삼각형만 세밀 표본
    hot_depth = {}
    for t, dd in zip(near[ti[hot_mask]], -s[hot_mask]):
        if dd > hot_depth.get(t, -1.0):
            hot_depth[t] = dd
    hot = np.array(sorted(hot_depth, key=lambda t: -hot_depth[t]), dtype=int)
    capped = len(hot) > max_hot
    hot = hot[:max_hot]
    if len(hot):
        S2, _ = tri_samples(V, Tri[hot], FACE_FINE)
        s2, _, _ = _W["SW"].query(transform(G, S2), parity_max=FACE_NEAR + 0.5)
        S, s = np.vstack([S, S2]), np.r_[s, s2]
    aS, _ = design_allowance(S)
    ex = -s - aS
    order = np.argsort(-ex)
    bad = order[ex[order] > FEAS]
    return dict(max_depth=float(max(0.0, -s.min())), max_excess=float(max(0.0, ex.max())), n_samples=int(len(S)),
                n_over_tol=int((-s - TOL > REPORT_EXCESS).sum()), worst=S[bad], worst_a=aS[bad], hot_capped=bool(capped),
                n_hot=int(len(hot_depth)))


def body_tris(b):
    from segment import BODIES
    tris, off = [], 0
    for p in [p for p in _W["PARTS"] if p["name"] in BODIES[b][1]]:
        tris.append(np.asarray(p["triangles"]) + off)
        off += len(p["vertices"])
    Tri = np.vstack(tris)
    V = body_vertices(b)
    e = [np.linalg.norm(V[Tri[:, (k + 1) % 3]] - V[Tri[:, k]], axis=1) for k in range(3)]
    return Tri, np.max(np.stack(e, 1), 1)


class Body:
    """body 하나의 데이터 항·비침투 제약. 자세 T = T_WC_b (카메라→W), 지그 기준 위치 y = G·v, G = T_jig·T⁻¹."""

    def __init__(self, b):
        from segment import BODIES
        from scene import transform
        self.tf = transform
        self.b, self.nm = b, BODIES[b][0]
        self.sc = _W["BSC"][b]
        self.V = body_vertices(b)
        idx = _W["DEV"][_W["LAB"][_W["DEV"]] == b]
        self.src = _W["P"][idx]
        self.T_jig = _W["T_jig"]
        self.T12 = _W["Tz"][f"T_WC_body{b}"]
        self.a, self.design_overlap = design_allowance(self.V)
        self.Tri, self.emax = body_tris(b)
        self.reset_samples()

    def reset_samples(self):
        """제약 점 = CAD 꼭짓점 + (절단평면으로 추가한) 면 표본. 표본도 body 에 강체로 붙어 같은 식 s(G·v) ≥ −a 를 쓴다."""
        self.Vc_all, self.a_all = self.V, self.a
        self.n_face_added = 0
        self.cand, self.T_cand = None, None

    def add_samples(self, S, aS):
        self.Vc_all = np.vstack([self.Vc_all, S])
        self.a_all = np.r_[self.a_all, aS]
        self.n_face_added += len(S)
        self.cand, self.T_cand = None, None

    def G(self, T):
        return self.T_jig @ np.linalg.inv(T)

    def data(self, T, dmax=0.5):
        c = self.sc.closest(self.tf(T, self.src))
        r, d = c["p2pl"], c["dist"]
        return dict(tukey=float(np.mean(np.where(d < dmax, tukey_rho(r), C_T ** 2 / 6))),
                    trunc_l2=float(np.mean(np.where(d <= TAU, r ** 2, TAU ** 2))), ratio=float((d <= TAU).mean()))

    def F(self, T, dmax):
        c = self.sc.closest(self.tf(T, self.src))
        return float(np.mean(np.where(c["dist"] < dmax, tukey_rho(c["p2pl"]), C_T ** 2 / 6)))

    def cons(self, T):
        moved = self.cand is None or np.abs(self.tf(self.G(T), self.V[::50]) - self.tf(self.G(self.T_cand), self.V[::50])).max() > 1.0
        if moved:                                    # 갱신 기준: V[::50] 좌표별 L∞ 이동 > 1 mm
            _, _, inf = _W["SW"].query(self.tf(self.G(T), self.Vc_all), parity_max=0.0)   # 최근접 거리만
            self.cand = np.nonzero(inf["d"] < CAND_R)[0]
            self.T_cand = T.copy()
        Gm = self.G(T)
        Vc = self.Vc_all[self.cand]
        s, g, _ = _W["SW"].query(self.tf(Gm, Vc))
        return s, g, Vc, Gm, self.a_all[self.cand]

    def viol(self, T):
        s, _, _, _, a = self.cons(T)
        return float(max(0.0, (-s - a).max())) if len(s) else 0.0

    def face_check(self, T):
        return face_scan(self.V, self.Tri, self.emax, self.G(T))

    def full_check(self, T):
        s, _, inf = _W["SW"].query(self.tf(self.G(T), self.V))
        ex = -s - self.a
        return dict(max_depth=float(max(0.0, -s.min())), max_excess=float(max(0.0, ex.max())),
                    n_over_tol=int((-s - TOL > REPORT_EXCESS).sum()), n_excess=int((ex > FEAS).sum()), split_votes=int(inf["split"].sum()))


def _model_step(body, T, dmax, cap):
    """현재 자세에서 데이터 항 2차 모형(IRLS 가중 고정)과 선형화 비침투 제약으로 한 걸음 ξ 를 구한다."""
    from scipy.optimize import linprog
    X = body.tf(T, body.src)
    c = body.sc.closest(X)
    ok = c["dist"] < dmax
    r = c["p2pl"][ok]
    w = tukey_w(r)
    A = np.c_[np.cross(X[ok], c["n"][ok]), c["n"][ok]]
    H = (A * w[:, None]).T @ A
    H += 1e-9 * np.trace(H) / 6 * np.eye(6)
    gq = (A * w[:, None]).T @ (-r)
    F_old = float(np.mean(np.where(c["dist"] < dmax, tukey_rho(c["p2pl"]), C_T ** 2 / 6)))
    s, gs, Vc, Gm, a = body.cons(T)
    v_old = float(max(0.0, (-s - a).max())) if len(s) else 0.0
    near = (s + a) < NEAR_LIN
    m = gs[near] @ Gm[:3, :3]                    # 행 = (R_Gᵀ ∇s)ᵀ
    Jc = np.c_[np.cross(m, Vc[near]), -m]        # ds/dω = (R_Gᵀ∇s) × v, ds/dt = −R_Gᵀ∇s
    dc = -a[near] - s[near]
    tau, lp, used_lp = 0.0, None, False
    if len(dc) and dc.max() > 0:                 # 신뢰영역 안 최소 최대위반 τ* (선형화)
        used_lp = True
        lp = linprog(np.r_[np.zeros(6), 1.0], A_ub=-np.c_[Jc, np.ones(len(Jc))], b_ub=-dc,
                     bounds=[(-cap[k], cap[k]) for k in range(6)] + [(0, None)], method="highs")
        tau = float(lp.x[-1]) if lp.status == 0 else float(dc.max())
    Cm = np.vstack([Jc, np.eye(6), -np.eye(6)]) if len(Jc) else np.vstack([np.eye(6), -np.eye(6)])
    dm = np.r_[dc - tau - 1e-7, -cap, -cap] if len(Jc) else np.r_[-cap, -cap]
    xi, feas = ldp_qp(H, gq, Cm, dm)
    if not feas:
        xi = lp.x[:6] if (lp is not None and lp.status == 0) else np.zeros(6)
    pred = float((-gq @ xi + 0.5 * xi @ H @ xi) / len(body.src))     # 2차 모형 예측 F 변화 (음수 = 감소)
    return dict(xi=xi, pred=pred, F=F_old, v=v_old, tau=tau, feas=bool(feas), lp=used_lp, X=X)


def solve(body, T0, sched):
    """재선형화 SQP. 반환 (T, 반복 기록, LP 횟수, 마지막 스케일 종료 사유).
    걸음이 거부되면 신뢰영역을 1/4 로 줄여 다시 시도한다(받아들이면 2 배, 최대 1).
    종료 사유: small_steps(받아들인 걸음 이동 < 0.1 µm 4 회 연속) / stationary(전체 신뢰영역에서 2차 모형 예측 감소 < PRED_STAT·F,
    위반 ≤ FEAS: 그 자리에서 0.1 % 넘게 줄일 방향이 없음) / stalled(신뢰영역을 1/256 까지 줄여도 감소 없고 정지점도 아님) / maxiter.
    수렴 = small_steps 또는 stationary."""
    T = T0.copy()
    hist, n_lp, reason = [], 0, "maxiter"
    cap0 = np.r_[[CAP_R] * 3, [CAP_T] * 3]
    for dmax, iters in sched:
        small, scale = 0, 1.0
        reason = "maxiter"
        for it in range(iters):
            st = _model_step(body, T, dmax, cap0 * scale)
            n_lp += st["lp"]
            xi, F_old, v_old = st["xi"], st["F"], st["v"]
            phi_old = F_old + NU * v_old
            acc, alpha, F_new, v_new = False, 0.0, F_old, v_old
            for alpha in (1.0, 0.5, 0.25, 0.125):
                Tn = se3(alpha * xi) @ T
                v_new = body.viol(Tn)
                F_new = body.F(Tn, dmax)
                if F_new + NU * v_new < phi_old - 1e-10:
                    acc = True
                    break
            disp = 0.0
            if acc:
                X = st["X"]
                disp = float(np.sqrt(np.mean(np.sum((body.tf(Tn, body.src[::10]) - X[::10]) ** 2, 1))))
                T = Tn
                scale = min(1.0, scale * 2.0)
            hist.append(dict(dmax=dmax, it=it, F=F_new if acc else F_old, viol=v_new if acc else v_old, alpha=alpha if acc else 0.0,
                             tau=st["tau"], qp_feasible=st["feas"], disp=disp, pred=st["pred"], scale=scale))
            small = small + 1 if (acc and disp < 1e-4) else 0
            if small >= 4:
                reason = "small_steps"
                break
            if not acc:
                full = st if scale == 1.0 else _model_step(body, T, dmax, cap0)   # 정지점 판정은 전체 신뢰영역 예측으로
                if -full["pred"] < PRED_STAT * full["F"] and full["v"] <= FEAS:
                    reason = "stationary"
                    hist[-1]["pred_full"] = full["pred"]
                    break
                scale *= 0.25
                if scale < 1.0 / 256:
                    reason = "stalled"
                    hist[-1]["pred_full"] = full["pred"]
                    break
    return T, hist, n_lp, reason


def rot_deg(T1, T2):
    D = np.linalg.inv(T1) @ T2
    return float(np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1))))


def starts_for(body):
    from scipy.spatial.transform import Rotation as Rot
    rng = np.random.default_rng(SEED + body.b)
    cen = body.tf(body.T12, body.src).mean(0)

    def perturb(T, rdeg=0.2, tmm=0.2):
        ax = rng.normal(size=3)
        ax /= np.linalg.norm(ax)
        D = np.eye(4)
        D[:3, :3] = Rot.from_rotvec(ax * np.radians(rdeg)).as_matrix()
        dv = rng.normal(size=3)
        D[:3, 3] = cen - D[:3, :3] @ cen + dv / np.linalg.norm(dv) * tmm
        return D @ T

    def shift_W(T, delta):                               # 지그 기준 위치를 delta 만큼: G' = D·G → T' = G'⁻¹·T_jig
        D = np.eye(4)
        D[:3, 3] = delta
        return np.linalg.inv(D @ body.G(T)) @ body.T_jig
    return {"R12": (body.T12, SCHED_NEAR), "design": (body.T_jig.copy(), SCHED_FAR),
            "R12_pert1": (perturb(body.T12), SCHED_NEAR), "R12_pert2": (perturb(body.T12), SCHED_NEAR),
            "R12_mz0.5": (shift_W(body.T12, [0, 0, -0.5]), SCHED_NEAR), "R12_pz0.5": (shift_W(body.T12, [0, 0, 0.5]), SCHED_NEAR)}


def evaluate_pose(body, T):
    out = body.data(T)
    out.update(body.full_check(T))
    Y12 = body.tf(body.G(body.T12), body.V)
    Y = body.tf(body.G(T), body.V)
    dd = np.linalg.norm(Y - Y12, axis=1)
    out.update(rot_vs_R12_deg=rot_deg(body.T12, T), disp_rms_vs_R12=float(np.sqrt(np.mean(dd ** 2))), disp_max_vs_R12=float(dd.max()),
               mean_disp_vec_W=(Y - Y12).mean(0).round(4).tolist())
    return out


def fit_body(b, starts=STARTS):
    t0 = time.time()
    body = Body(b)
    base = evaluate_pose(body, body.T12)
    fb = body.face_check(body.T12)
    base.update(face_max_depth=fb["max_depth"], face_max_excess=fb["max_excess"], face_n_over_tol=fb["n_over_tol"])
    cand = starts_for(body)
    runs, poses = {}, {}
    for tag in starts:
        T0, sched = cand[tag]
        ts = time.time()
        body.reset_samples()
        T, hist, n_lp, reason = solve(body, T0, sched)
        rounds = 0
        for rounds in range(1, CUT_ROUNDS + 1):            # 절단평면: 면 위반 표본을 제약에 넣고 다시 푼다
            fc = body.face_check(T)
            if fc["max_excess"] <= FEAS_FACE or not len(fc["worst"]):
                break
            body.add_samples(fc["worst"][:CUT_ADD], fc["worst_a"][:CUT_ADD])
            T, h2, n2, reason = solve(body, T, ((sched[-1][0], sched[-1][1]),))
            hist += h2
            n_lp += n2
        fc = body.face_check(T)
        ev = evaluate_pose(body, T)
        ev.update(face_max_depth=fc["max_depth"], face_max_excess=fc["max_excess"], face_n_over_tol=fc["n_over_tol"],
                  face_samples=fc["n_samples"], face_constraints_added=body.n_face_added, cut_rounds=rounds,
                  iterations=len(hist), n_lp=n_lp, time_s=time.time() - ts, stop_reason=reason,
                  converged=bool(reason in ("small_steps", "stationary")), last_pred=hist[-1]["pred"] if hist else 0.0)
        ev.update(feasible=bool(ev["max_excess"] <= FEAS and fc["max_excess"] <= FEAS_FACE),
                  trunc_l2_rel=ev["trunc_l2"] / base["trunc_l2"] - 1, tukey_rel=ev["tukey"] / base["tukey"] - 1)
        runs[tag], poses[tag] = ev, T
        print(f"  [{os.environ.get('SG_SERIES')}] {body.nm} {tag}: L2 {ev['trunc_l2_rel'] * 100:+.1f}% Tukey {ev['tukey_rel'] * 100:+.1f}% "
              f"ratio {ev['ratio']:.3f} (R12 {base['ratio']:.3f}) depth 꼭짓점 {ev['max_depth']:.3f} 면 {fc['max_depth']:.3f} "
              f"(면 표본 +{body.n_face_added}, {rounds} 회) rot {ev['rot_vs_R12_deg']:.3f}° disp {ev['disp_rms_vs_R12']:.3f} "
              f"it {len(hist)} {reason} {ev['time_s']:.0f}s", flush=True)
    feas = [k for k, v in runs.items() if v["feasible"]]
    pool = [k for k in feas if runs[k]["converged"]] or feas     # decisions.md v2: 수렴한 가능해 중 dev 절단 L2 최소
    if pool:
        best = min(pool, key=lambda k: runs[k]["trunc_l2"])
        T_best, applied = poses[best], True
    else:
        best, T_best, applied = None, body.T12, False
    info = dict(body=body.nm, n_dev=int(len(body.src)), n_vertices=int(len(body.V)), design_overlap_flat=body.design_overlap,
                R12=base, runs=runs, best_start=best, n_feasible=len(feas), n_converged_feasible=len([k for k in feas if runs[k]["converged"]]),
                n_starts=len(starts), applied=applied, converged=bool(applied and runs[best]["converged"]), time_s=time.time() - t0)
    return b, T_best, info


# ----------------------------------------------------------------------------- 관통 점검
# 판정 경계 자석 (사용자 결정 2026-10-30): 지그 판 자석 MAGNET_3X5:1–17 만. CAD 의 상부 클램프 자석 7개는 빈 지그·v7·v8 어느
# 촬영에도 없어(results/emptyjig_review/review_asbuilt_verify.json, magnets 렌즈) 명목·수용 실물 경계 모두에서 뺀다.
CLAMP_MAGNETS = ("MAGNET_3X5:18", "MAGNET_3X5:20", "MAGNET_3X5:23", "MAGNET_3X5:26", "MAGNET_3X5:29", "MAGNET_3X5:30",
                 "MAGNET_3X5(미러):1")


def is_jig_plate_magnet(name):
    """지그 판 자석(MAGNET_3X5:1–17, 미러 제외)인가."""
    if not name.startswith("MAGNET_3X5:"):
        return False
    try:
        return int(name.split(":")[-1]) <= 17
    except ValueError:
        return False


def jig_plate_magnets(parts):
    """CAD 자석 중 지그 판 자석만. 빠지는 것이 정확히 상부 클램프 7개인지 확인한다(CAD 구성이 바뀌면 멈춘다)."""
    mags = [p for p in parts if p["group"] == "magnet"]
    dropped = sorted(p["name"] for p in mags if not is_jig_plate_magnet(p["name"]))
    assert dropped == sorted(CLAMP_MAGNETS), f"자석 구성이 예상과 다르다: 제외 {dropped}"
    return [p for p in mags if is_jig_plate_magnet(p["name"])]


def _magnet_sds():
    """자석 경계(보고 전용): 지그 판 자석만, 명목 위치(지그 휨을 함께 적용)와 segment 가 수용한 실물 자석(W 이동 = CAD − shift)."""
    from common import rdir
    mags = jig_plate_magnets(_W["PARTS"])
    out = {}
    try:
        out["nominal"] = ExactSD([(p["vertices"], p["triangles"]) for p in mags], _W["coef"], _W["deg"], name="자석(명목)")
    except RuntimeError as e:
        out["nominal_error"] = str(e)
    f = rdir("f002") / "f002_report.json"
    if not f.exists():                                    # 보고 전용이므로 없으면 실물 자석 대조만 건너뛴다
        out["real_accepted_error"] = f"{f} 없음"
        out["accepted_names"] = []
        return out
    rep = json.loads(f.read_text()).get("magnet_fit", {})
    acc = {k: np.asarray(v["shift_mm"], float) for k, v in rep.items() if v.get("accepted") and is_jig_plate_magnet(k)}
    out["accepted_excluded"] = sorted(k for k, v in rep.items() if v.get("accepted") and not is_jig_plate_magnet(k))
    real = [(p["vertices"] - acc[p["name"]], p["triangles"]) for p in mags if p["name"] in acc]
    if real:
        try:
            out["real_accepted"] = ExactSD(real, None, 0, name="자석(수용 실물)")
        except RuntimeError as e:
            out["real_accepted_error"] = str(e)
    out["accepted_names"] = sorted(acc)
    return out


def penetration_check(body_T, label):
    """5 body CAD 꼭짓점의 지그 관통(정확 판정)·독립 대조·자석 겹침·옛 판정 참고값."""
    import open3d as o3d
    from expt import BODY_NAMES
    from scene import transform
    SW, SF = _W["SW"], _W["SF"]
    mag = _magnet_sds()
    old = None
    try:                                                   # 참고: 옛 판정(면 내부 0.7 기준) — 비교용
        from jig_warp import signed_distance, warped_jig_scene
        old = (signed_distance, warped_jig_scene(_W["PARTS"], _W["coef"], _W["deg"]))
    except Exception as e:  # noqa: BLE001
        print(f"[check] 옛 판정 생략: {e}")
    rep = dict(label=label, tol_mm=TOL, report_excess_mm=REPORT_EXCESS, feas_mm=FEAS,
               jig_mesh_check=SW.checks, magnet_boundary="jig plate magnets MAGNET_3X5:1-17 only (clamp 7 excluded, 2026-10-30)",
               magnet_accepted=mag.get("accepted_names"), magnet_accepted_excluded=mag.get("accepted_excluded"), bodies={})
    for b in sorted(body_T):
        V = body_vertices(b)
        Y = transform(_W["T_jig"] @ np.linalg.inv(body_T[b]), V)
        a, _ = design_allowance(V)
        sw, _, iw = SW.query(Y)
        sf, _, _ = SF.query(Y)
        # 독립 대조: Open3D compute_signed_distance (홀짝 nsamples 9) — 휜 지그는 같은 역전단으로 질의
        sd_ind = SF.scene.compute_signed_distance(o3d.core.Tensor(SW.unwarp(Y).astype(np.float32)), nsamples=9).numpy().astype(np.float64)
        near = np.abs(sw) < 3.0
        firm = near & (np.abs(sw) > 1e-4)
        r = dict(max_depth_warped=float(max(0.0, -sw.min())), n_over_tol_warped=int((-sw - TOL > REPORT_EXCESS).sum()),
                 max_excess_vs_allow=float(max(0.0, (-sw - a).max())), n_excess_vs_allow=int((-sw - a > FEAS).sum()),
                 max_depth_flat=float(max(0.0, -sf.min())), n_over_tol_flat=int((-sf - TOL > REPORT_EXCESS).sum()),
                 split_votes=int(iw["split"].sum()),
                 indep_max_depth=float(max(0.0, -sd_ind.min())), indep_n_over_tol=int((-sd_ind - TOL > REPORT_EXCESS).sum()),
                 indep_sign_agree=float(np.mean(np.sign(sd_ind[firm]) == np.sign(sw[firm]))) if firm.any() else 1.0,
                 indep_max_abs_diff=float(np.abs(sd_ind[near] - sw[near]).max()) if near.any() else 0.0)
        for k in ("nominal", "real_accepted"):
            if k in mag:
                sm, _, _ = mag[k].query(Y, parity_max=3.0)
                r[f"magnet_{k}_max_depth"] = float(max(0.0, -sm.min()))
                r[f"magnet_{k}_n_over_tol"] = int((-sm - TOL > REPORT_EXCESS).sum())
        if old is not None:
            so, _ = old[0](old[1], Y)
            r["old_judgement_max_depth"] = float(max(0.0, -so.min()))
            r["old_judgement_n_over_tol"] = int((-so - TOL > REPORT_EXCESS).sum())
        Tri, emax = body_tris(b)
        fc = face_scan(V, Tri, emax, _W["T_jig"] @ np.linalg.inv(body_T[b]))
        r.update(face_max_depth=fc["max_depth"], face_n_over_tol=fc["n_over_tol"], face_max_excess=fc["max_excess"], face_samples=fc["n_samples"],
                 face_hot_capped=fc["hot_capped"], face_n_hot=fc["n_hot"])
        rep["bodies"][BODY_NAMES[b]] = r
    return rep


def print_check(rep):
    print(f"[관통 점검] {rep['label']} (정확 판정, 휜 지그 해석적, TOL {TOL}, 개수 = 깊이 − TOL > {REPORT_EXCESS}; 면 = 삼각형 내부 표본)")
    for nm, r in rep["bodies"].items():
        mag = ""
        if "magnet_nominal_max_depth" in r:
            mag = f" | 자석 명목 {r['magnet_nominal_max_depth']:.3f}"
        if "magnet_real_accepted_max_depth" in r:
            mag += f" 실물 {r['magnet_real_accepted_max_depth']:.3f}"
        old = f" | 옛 판정 {r['old_judgement_max_depth']:.3f}/{r['old_judgement_n_over_tol']}" if "old_judgement_max_depth" in r else ""
        print(f"  {nm:10s} 꼭짓점 최대 깊이 {r['max_depth_warped']:.3f} mm (초과 {r['n_over_tol_warped']:6d}) | 면 최대 깊이 "
              f"{r['face_max_depth']:.3f} (초과 표본 {r['face_n_over_tol']}) | 평판 {r['max_depth_flat']:.3f} | 부호 대조 "
              f"{r['indep_sign_agree'] * 100:.3f} %{mag}{old}", flush=True)


# ----------------------------------------------------------------------------- 실행
def run(exp_id=EXP_ID, nproc=4):
    from expt import BODY_NAMES, record
    from segment import BODIES
    _init()
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(nproc, len(CONSTRAINED)), initializer=_init) as pool:
        outs = pool.map(fit_body, CONSTRAINED)
    Tz = _W["Tz"]
    body_T = {b: Tz[f"T_WC_body{b}"] for b in BODIES}
    infos = {}
    for b, T, info in outs:
        body_T[b] = T
        infos[BODY_NAMES[b]] = info
        best = info["best_start"]
        msg = (f"best {best}: L2 {info['runs'][best]['trunc_l2_rel'] * 100:+.1f}% 꼭짓점 {info['runs'][best]['max_depth']:.3f} "
               f"면 {info['runs'][best]['face_max_depth']:.3f} {info['runs'][best]['stop_reason']}" if best else "가능해 없음 → R12 유지")
        print(f"{info['body']}: 가능 {info['n_feasible']}/{info['n_starts']} (수렴 {info['n_converged_feasible']}), {msg}", flush=True)
    infos["COVER_REAR"] = dict(applied=False, reason="제약 대상 아님(사용자 지시 2026-10-29). R12 자세 유지. CAD↔실물 불일치 미판별")
    d_tmp = _W["EXP_DIR"] / exp_id
    d_tmp.mkdir(parents=True, exist_ok=True)
    np.savez(d_tmp / "fit_poses_pre_check.npz", **{f"T_WC_body{b}": T for b, T in body_T.items()})
    (d_tmp / "fit_infos_pre_check.json").write_text(json.dumps(infos, ensure_ascii=False, default=float))
    pen = penetration_check(body_T, exp_id)
    pen12 = penetration_check({b: Tz[f"T_WC_body{b}"] for b in BODIES}, RIGID_INIT)
    fit = dict(converged=bool(all(infos[BODY_NAMES[b]]["converged"] for b in CONSTRAINED)),
               applied_bodies=[BODY_NAMES[b] for b in CONSTRAINED if infos[BODY_NAMES[b]]["applied"]],
               kept_R12_bodies=["COVER_REAR"] + [BODY_NAMES[b] for b in CONSTRAINED if not infos[BODY_NAMES[b]]["applied"]],
               time_s=time.time() - t0, per_body=infos)
    params = dict(init=RIGID_INIT, constrained_bodies=[BODY_NAMES[b] for b in CONSTRAINED], kept_bodies=["COVER_REAR"],
                  data_term=dict(kernel="tukey", c=C_T, sched_near=SCHED_NEAR, sched_far=SCHED_FAR),
                  constraint="exact signed distance of body CAD vertices (y = T_jig·T_WC_b⁻¹·v) to warped jig ≥ −a_j",
                  signed_distance=dict(impl="contact_rigid.ExactSD", weld_mm=1e-6, n_rays=N_RAYS, seed=SEED, warp="analytic inverse shear"),
                  allowance="a_j = max(TOL, flat CAD jig overlap at design pose)", tol_mm=TOL, feas_mm=FEAS, cand_radius_mm=CAND_R,
                  trust_region=dict(rot_deg=0.1, trans_mm=CAP_T), merit_nu=NU, starts=STARTS,
                  face_constraint=dict(near_mm=FACE_NEAR, coarse_mm=FACE_COARSE, fine_mm=FACE_FINE, feas_face_mm=FEAS_FACE,
                                       cutting_plane_rounds=CUT_ROUNDS, add_per_round=CUT_ADD),
                  convergence="small_steps (4× accepted step < 0.1 µm) or stationary (rejected step, predicted ΔF < 1e-5·F, viol ≤ FEAS)",
                  selection="feasible (vertex excess ≤ FEAS and face excess ≤ FEAS_FACE) ∧ converged → min dev truncated L2 (τ=0.3); fallback feasible",
                  magnets="report only (not in constraint); jig plate magnets MAGNET_3X5:1-17 only (clamp 7 excluded, 2026-10-30)")
    rec, _ = record(exp_id, "F004/F007", "Piecewise rigid + exact-SD jig non-penetration (templates·SPK; COVER_REAR = R12)", params,
                    _W["P"], _W["SETS"], body_T, _W["BSC"], fit,
                    hypothesis="템플·SPK 의 R12 지그 관통은 약하게 정해지는 자유도에서 생긴 것이라, 정확 판정 비침투 제약으로 작은 데이터 "
                               "비용(대부분 수 %)에 없앨 수 있다. COVER_REAR 는 제약하지 않는다.",
                    notes="COVER_REAR 는 R12 유지(제약 대상 아님). 관통 점검은 penetration_check.json.",
                    extra=dict(penetration=pen, penetration_R12=pen12))
    d = _W["EXP_DIR"] / exp_id
    (d / "penetration_check.json").write_text(json.dumps(dict(R14=pen, R12=pen12), ensure_ascii=False, indent=1, default=float))
    print_check(pen12)
    print_check(pen)
    return rec


def check(exp_ids, save=False):
    """관통 점검만. save=True 면 EXP_ID 폴더의 penetration_check.json 을 run() 과 같은 구조(R14·R12)로 다시 쓰고,
    기존 파일은 penetration_check_prev_<시각>.json 으로 남긴다(판정 규칙이 바뀌었을 때, 예: 자석 경계 2026-10-30)."""
    from segment import BODIES
    _init()
    if save:
        exp_ids = [RIGID_INIT, EXP_ID]
    if not exp_ids:
        exp_ids = [RIGID_INIT] + ([EXP_ID] if (_W["EXP_DIR"] / EXP_ID / "transforms.npz").exists() else [])
    res = {}
    for e in exp_ids:
        Tz = np.load(_W["EXP_DIR"] / e / "transforms.npz")
        rep = penetration_check({b: Tz[f"T_WC_body{b}"] for b in BODIES}, e)
        print_check(rep)
        res[e] = rep
    if save:
        d = _W["EXP_DIR"] / EXP_ID
        f = d / "penetration_check.json"
        if f.exists():
            f.rename(d / f"penetration_check_prev_{time.strftime('%Y%m%d_%H%M%S')}.json")
        f.write_text(json.dumps(dict(R14=res[EXP_ID], R12=res[RIGID_INIT]), ensure_ascii=False, indent=1, default=float))
        print(f"[check] 저장: {f}")
    return res


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    if mode == "run":
        rec = run()
        print({k: (round(v["rmse_p2pl"], 4), round(v["ratio"], 3), round(v["max_p2s_all"], 2)) for k, v in rec["metrics"].items()
               if k in ("product_all", "product_val", "rim_all", "rim_val")})
    elif mode == "check":
        check([a for a in sys.argv[2:] if a != "--save"], save="--save" in sys.argv[2:])
    elif mode == "smoke":
        _init()
        b = int(sys.argv[2]) if len(sys.argv) > 2 else 3
        st = tuple(sys.argv[3].split(",")) if len(sys.argv) > 3 else ("R12",)
        _, _, info = fit_body(b, st)
        print(json.dumps({k: v for k, v in info.items() if k != "runs"}, ensure_ascii=False, default=float, indent=1))
    else:
        raise SystemExit(f"알 수 없는 모드 {mode}")
