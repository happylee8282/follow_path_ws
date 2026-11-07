"""plan_capture_orientation — CAD + 프로젝터 모델로 '본딩 테두리에 그림자·채움이 가장 적게 생기는' 촬영 배치를 찾는다
(촬영 계획용 시뮬레이션, 측정·정합 결과가 아님).

모델 (diag_projector_shadow 에서 확인한 것만 사용)
  - 장면: 지그 CAD 좌표(W, +Y = 지그 상면 법선). 지그·자석은 CAD 그대로, 제품 body 1–5 는 v4 실제 배치
    (T_jig_v4 · inv(T_body_b_v4), R12) — 지그 위 제품 놓임은 고정하고 지그째 돌린다고 가정.
  - 카메라: 핀홀, 픽셀 각 간격 = v4 촬영(pitch_u_rad). 기준 자세 = v4 카메라(T_jig_v4).
  - 프로젝터: 카메라 좌표 p_C. 주 설정 = v4 빈 픽셀 지도로 추정한 (116, 0, 4) mm. 민감도 = v6 추정 (96, −3, 6), 공칭 (112, 0, 0).
  - 변수
    A. θ: 지그를 탁자 위에서 돌리는 각(위에서 볼 때 반시계, 제품 중심 통과 +Y 축), 0–355°, 5° 간격  ← 주 탐색
    B. 카메라 기울임 (φ: 카메라 y축, ψ: 카메라 x축, 제품 중심 기준) ∈ {−20,−10,0,10,20}° — 상위 θ 3개에서만, 거치대 변경 필요 (탐색용)
    C. 지그 평행 이동 (카메라 x·y 방향 ±60 mm) — 최적 θ 에서만, 위치 민감도 확인용
대상: 본딩 테두리 = 하우징(COVER_REAR, TEMPLE_L, TEMPLE_R) CAD 표면 중 상면 투영 외곽선 2 mm band (segment.rim_band_masks,
  results/f002_v4/rim_bands.npz) 이고 법선 n_Y ≥ 0.3 (윗면·경사면). 면적 비례 표본 (약 0.2 mm 간격).
표본 상태 (사전 고정)
  - visible: 카메라 광선의 첫 적중이 그 표본 (허용 0.05 mm) 이고 앞면
  - lit: 표본 → 프로젝터 광선이 가려지지 않고 n·l > 0
  - d_sh: 영상에서 표본 픽셀과 가장 가까운 '빛이 닿지 않는 픽셀' 사이 거리 (px)
  - clean_k = visible ∧ lit ∧ d_sh > k.  주 지표 k = 3 (v4 에서 채움·부유점이 주로 그림자 3 px 안), 보조 k = 6 (v6 는 더 깊이 채움)
점수: 테두리 표본 중 clean_3 비율 (세 하우징 합산, 면적 가중). 보조: body 별, clean_6, lit, visible, 두 장 촬영 합집합(어느 한 장에서 clean).
검증 (보고 전용): θ=0 시뮬레이션의 unlit 지도와 v4 관측 빈 픽셀 F1, v6 실제 배치(자기 자세) 시뮬레이션과 관측 테두리 품질 비교.
한계: 프로젝터 그림자가 아닌 빈 픽셀(저신호·반사 필터, 제품 주변 빈 픽셀의 26–46 %)과 CAD 에 없는 형상은 모델에 없다.
사용: cd src && SG_SERIES=v4 ../.venv/bin/python plan_capture_orientation.py [run|plot]
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.spatial.transform import Rotation

from common import RESULTS, save_json

OUT = RESULTS / "f007_diag" / "capture_orientation"
SRC = RESULTS / "f007_diag" / "projector_shadow"
PROJ = {"v4fit": np.array([116.0, 0.0, 4.0]), "v6fit": np.array([96.0, -3.0, 6.0]), "nominal": np.array([112.0, 0.0, 0.0])}
THETAS = np.arange(0, 360, 5)
TILTS = (-20, -10, 0, 10, 20)
SHIFTS = (-60, 0, 60)
KS = (3, 6)
NY_MIN = 0.3
SAMPLE_DENS = 25.0          # 표본/mm² (≈ 0.2 mm 간격)
MARGIN_PX = 40
HOUSING = {1: "COVER_REAR", 2: "TEMPLE_L", 3: "TEMPLE_R"}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def inv(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def _tmesh(V, F):
    m = o3d.t.geometry.TriangleMesh()
    m.vertex.positions = o3d.core.Tensor(V.astype(np.float32))
    m.triangle.indices = o3d.core.Tensor(F.astype(np.int32))
    return m


class WScene:
    """지그 CAD 좌표 장면. body b 는 T_place[b] (CAD W → 배치 W) 로 옮긴다."""

    def __init__(self, parts, T_place):
        from segment import BODIES
        name2b = {n: b for b, (_, ns) in BODIES.items() for n in ns}
        self.sc = o3d.t.geometry.RaycastingScene()
        self.verts = {}
        for p in parts:
            if p["group"] in ("jig", "magnet"):
                b, T = (0 if p["group"] == "jig" else 6), np.eye(4)
            elif p["name"] in name2b:
                b = name2b[p["name"]]
                T = T_place[b]
            else:
                continue
            V = p["vertices"] @ T[:3, :3].T + T[:3, 3]
            self.sc.add_triangles(_tmesh(V, p["triangles"]))
            if b in (1, 2, 3, 4, 5):
                self.verts.setdefault(b, []).append(V)

    def cast(self, o, d):
        r = self.sc.cast_rays(o3d.core.Tensor(np.c_[o, d].astype(np.float32)))
        return r["t_hit"].numpy().astype(np.float64), r["primitive_normals"].numpy().astype(np.float64)


def rim_samples(parts, T_place, rng):
    """하우징 테두리 band 표본 (배치 W 좌표, 법선, body)."""
    from segment import BODIES
    rb = np.load(RESULTS / "f002_v4" / "rim_bands.npz")
    X, N, B = [], [], []
    for b in HOUSING:
        for p in parts:
            if p["name"] not in BODIES[b][1]:
                continue
            V, F = p["vertices"], p["triangles"]
            a, bb, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
            cr = np.cross(bb - a, c - a)
            area = 0.5 * np.linalg.norm(cr, axis=1)
            n = cr / np.maximum(2 * area[:, None], 1e-12)
            keep = n[:, 1] >= NY_MIN
            cnt = rng.poisson(area[keep] * SAMPLE_DENS)
            idx = np.repeat(np.flatnonzero(keep), cnt)
            r1, r2 = rng.random(len(idx)), rng.random(len(idx))
            s1 = np.sqrt(r1)
            P = (1 - s1)[:, None] * a[idx] + (s1 * (1 - r2))[:, None] * bb[idx] + (s1 * r2)[:, None] * c[idx]
            xs, zs, M = rb[f"xs_{b}"], rb[f"zs_{b}"], rb[f"band_{b}"]
            res = xs[1] - xs[0]
            i = np.round((P[:, 0] - xs[0]) / res).astype(int)
            j = np.round((P[:, 2] - zs[0]) / res).astype(int)
            ok = (i >= 0) & (i < len(xs)) & (j >= 0) & (j < len(zs))
            inb = np.zeros(len(P), bool)
            inb[ok] = M[i[ok], j[ok]]
            T = T_place[b]
            X.append(P[inb] @ T[:3, :3].T + T[:3, 3])
            N.append(n[idx][inb] @ T[:3, :3].T)
            B.append(np.full(inb.sum(), b))
    return np.vstack(X), np.vstack(N), np.concatenate(B)


def rot_about(axis, deg, c):
    A = np.eye(4)
    A[:3, :3] = Rotation.from_rotvec(np.deg2rad(deg) * np.asarray(axis, float)).as_matrix()
    A[:3, 3] = c - A[:3, :3] @ c
    return A


def camera_pose(T0, c, theta=0.0, phi=0.0, psi=0.0, shift=(0.0, 0.0)):
    """카메라→W 자세. 지그를 θ 만큼 돌림 = 카메라를 W 에서 −θ 돌림. 기울임은 기준 카메라 y·x 축, 제품 중심 c 기준.
    평행 이동은 지그를 카메라 x·y 방향으로 옮긴 것 = 카메라를 반대로 옮김."""
    T = T0.copy()
    if phi:
        T = rot_about(T0[:3, 1], phi, c) @ T
    if psi:
        T = rot_about(T0[:3, 0], psi, c) @ T
    if shift[0] or shift[1]:
        S = np.eye(4)
        S[:3, 3] = -(shift[0] * T0[:3, 0] + shift[1] * T0[:3, 1])
        T = S @ T
    return rot_about([0, 1, 0], -theta, c) @ T


def simulate(ws, T, pC, X, N, f, verts_all, want_maps=False):
    R, o = T[:3, :3], T[:3, 3]
    pW = R @ pC + o
    # 영상 창: 제품 꼭짓점 투영 bbox + 여유
    Vc = (verts_all - o) @ R
    uu, vv = Vc[:, 0] / Vc[:, 2] * f, Vc[:, 1] / Vc[:, 2] * f
    c0, c1 = int(np.floor(uu.min())) - MARGIN_PX, int(np.ceil(uu.max())) + MARGIN_PX
    r0, r1 = int(np.floor(vv.min())) - MARGIN_PX, int(np.ceil(vv.max())) + MARGIN_PX
    cc, rr = np.meshgrid(np.arange(c0, c1 + 1), np.arange(r0, r1 + 1))
    Dc = np.stack([cc.ravel() / f, rr.ravel() / f, np.ones(cc.size)], 1)
    Dc /= np.linalg.norm(Dc, axis=1, keepdims=True)
    Dw = Dc @ R.T
    t, Nw = ws.cast(np.tile(o, (len(Dw), 1)), Dw)
    hit = np.isfinite(t)
    Xh = o + t[hit, None] * Dw[hit]
    Nh = Nw[hit] * -np.sign((Nw[hit] * Dw[hit]).sum(1))[:, None]
    L = pW - Xh
    dist = np.linalg.norm(L, axis=1)
    Lh = L / dist[:, None]
    th, _ = ws.cast(Xh + 0.03 * Lh + 0.01 * Nh, Lh)
    ul = ((Nh * Lh).sum(1) <= 0) | (th < dist - 0.06)
    UL = np.zeros(cc.shape, bool)
    UL.ravel()[np.flatnonzero(hit)] = ul
    dsh = ndimage.distance_transform_edt(~UL)
    # 표본
    V = X - o
    dist_c = np.linalg.norm(V, axis=1)
    Vh = V / dist_c[:, None]
    tc, _ = ws.cast(np.tile(o, (len(X), 1)), Vh)
    vis = (np.abs(tc - dist_c) < 0.05) & ((N * -Vh).sum(1) > 0)
    Ls = pW - X
    dl = np.linalg.norm(Ls, axis=1)
    Lsh = Ls / dl[:, None]
    tl, _ = ws.cast(X + 0.03 * Lsh + 0.01 * N, Lsh)
    lit = ((N * Lsh).sum(1) > 0) & ~(tl < dl - 0.06)
    Xc = V @ R
    pu = np.rint(Xc[:, 0] / Xc[:, 2] * f).astype(int) - c0
    pv = np.rint(Xc[:, 1] / Xc[:, 2] * f).astype(int) - r0
    inside = (pu >= 0) & (pu < cc.shape[1]) & (pv >= 0) & (pv < cc.shape[0])
    ds = np.full(len(X), np.inf)
    ds[inside] = dsh[pv[inside], pu[inside]]
    st = dict(vis=vis, lit=lit, dsh=ds)
    if want_maps:
        st["maps"] = dict(UL=UL, HIT=hit.reshape(cc.shape), Z=np.where(hit, (t * Dc[:, 2]), np.nan).reshape(cc.shape),
                          r0=r0, c0=c0, pu=pu, pv=pv)
    return st


def score(st, B, mask=None):
    m = np.ones(len(B), bool) if mask is None else mask
    out = {}
    for k in KS:
        clean = st["vis"] & st["lit"] & (st["dsh"] > k)
        out[f"clean{k}"] = float(clean[m].mean())
        out[f"clean{k}_body"] = {HOUSING[b]: float(clean[m & (B == b)].mean()) for b in HOUSING}
    out["lit"] = float((st["vis"] & st["lit"])[m].mean())
    out["visible"] = float(st["vis"][m].mean())
    out["near_shadow_le3"] = float((st["vis"] & (st["dsh"] <= 3))[m].mean())
    return out


def v6_theta_equiv(T4, T6):
    a4, a6 = T4[:3, 0].copy(), T6[:3, 0].copy()
    a4[1] = a6[1] = 0
    ang = np.degrees(np.arctan2(np.cross(a4, a6)[1], a4 @ a6))   # 카메라 x축이 +Y 기준으로 돈 각
    return float((-ang) % 360)                                     # 카메라 −θ ⇔ 지그 +θ


def run():
    from cad_io import load_cached
    from scene import CAD_CACHE
    assert CAD_CACHE.name == "f001_v4"
    parts = load_cached(CAD_CACHE)
    rng = np.random.default_rng(20261028)
    Z4 = dict(np.load(SRC / "v4" / "prep.npz"))
    Z6 = dict(np.load(SRC / "v6" / "prep.npz"))
    info4 = json.loads(str(Z4["info"]))
    f = 1.0 / info4["pixel_grid"]["pitch_u_rad"]
    place = lambda Z: {b: Z["T_jig"] @ inv(Z[f"T_body{b}"]) for b in range(1, 6)}
    P4 = place(Z4)
    ws = WScene(parts, P4)
    verts_all = np.vstack([np.vstack(v) for v in ws.verts.values()])
    X, N, B = rim_samples(parts, P4, rng)
    c = np.r_[X[:, 0].mean(), 10.0, X[:, 2].mean()]
    T0 = Z4["T_jig"]
    log("scene", dict(rim_samples=int(len(X)), per_body={HOUSING[b]: int((B == b).sum()) for b in HOUSING}, center=c.tolist(), f_px=f))
    out = dict(model=__doc__.split("대상:")[0].strip(), center_W=c.tolist(), focal_px=f, n_rim_samples=int(len(X)),
               rim_samples_per_body={HOUSING[b]: int((B == b).sum()) for b in HOUSING})
    theta_v6 = v6_theta_equiv(T0, Z6["T_jig"])
    out["v6_equivalent_theta_deg"] = theta_v6
    # A. θ 스캔
    scans = {}
    per_sample = {}
    for pk, pC in PROJ.items():
        rows = []
        cl = []
        for th in THETAS:
            st = simulate(ws, camera_pose(T0, c, th), pC, X, N, f, verts_all)
            rows.append(dict(theta=int(th), **score(st, B)))
            cl.append(st["vis"] & st["lit"] & (st["dsh"] > 3))
        scans[pk] = rows
        per_sample[pk] = np.array(cl)
        best = max(rows, key=lambda r: r["clean3"])
        log("scan", pk, "best θ", best["theta"], round(best["clean3"], 3), "θ=0", round(rows[0]["clean3"], 3))
    out["scan_theta"] = scans
    # 두 장 합집합 (주 설정)
    C = per_sample["v4fit"]
    U = (C[:, None, :] | C[None, :, :]).mean(2)
    i, j = np.unravel_index(np.argmax(np.triu(U, 1)), U.shape)
    opp = {int(t): float(U[k, (k + 36) % 72]) for k, t in enumerate(THETAS)}
    kb = int(max(opp, key=opp.get)) // 5
    out["pairs_v4fit"] = dict(best_pair=[int(THETAS[i]), int(THETAS[j])], best_pair_clean3=float(U[i, j]),
                              best_opposite_pair=[int(THETAS[kb]), int(THETAS[(kb + 36) % 72])], best_opposite_clean3=opp[int(THETAS[kb])],
                              current_v4_plus_180=float(U[0, 36]), current_v4_single=float(C[0].mean()),
                              current_v4_plus_v6like=float(U[0, int(round(theta_v6 / 5)) % 72]))
    np.save(OUT / "pair_union_clean3_v4fit.npy", U)
    # 순위 안정성
    from scipy.stats import spearmanr
    s0 = np.array([r["clean3"] for r in scans["v4fit"]])
    out["rank_stability"] = {pk: float(spearmanr(s0, [r["clean3"] for r in scans[pk]])[0]) for pk in PROJ if pk != "v4fit"}
    # B. 기울임 (상위 θ 3개, 서로 15° 이상 떨어진 것)
    order = np.argsort(-s0)
    tops = []
    for k in order:
        if all(min(abs(THETAS[k] - t), 360 - abs(THETAS[k] - t)) >= 15 for t in tops):
            tops.append(int(THETAS[k]))
        if len(tops) == 3:
            break
    tilt = []
    for th in tops:
        for phi in TILTS:
            for psi in TILTS:
                st = simulate(ws, camera_pose(T0, c, th, phi, psi), PROJ["v4fit"], X, N, f, verts_all)
                tilt.append(dict(theta=th, phi=phi, psi=psi, **score(st, B)))
    out["tilt_scan_v4fit"] = tilt
    log("tilt best", max(tilt, key=lambda r: r["clean3"]))
    # C. 평행 이동 (최적 θ)
    thb = tops[0]
    out["shift_scan_v4fit"] = [dict(theta=thb, dx=dx, dy=dy, **score(simulate(ws, camera_pose(T0, c, thb, shift=(dx, dy)),
                                                                              PROJ["v4fit"], X, N, f, verts_all), B))
                               for dx in SHIFTS for dy in SHIFTS]
    # 검증: v6 실제 배치(자기 자세)로 시뮬레이션
    P6 = place(Z6)
    ws6 = WScene(parts, P6)
    X6, N6, B6 = rim_samples(parts, P6, np.random.default_rng(20261028))
    v6all = np.vstack([np.vstack(v) for v in ws6.verts.values()])
    f6 = 1.0 / json.loads(str(Z6["info"]))["pixel_grid"]["pitch_u_rad"]
    out["validation"] = dict(
        v4_actual=score(simulate(ws, T0, PROJ["v4fit"], X, N, f, verts_all), B),
        v6_actual_own_pose=score(simulate(ws6, Z6["T_jig"], PROJ["v4fit"], X6, N6, f6, v6all), B6),
        scan_at_v6_equiv_theta=scans["v4fit"][int(round(theta_v6 / 5)) % 72],
        observed_rim=observed_rim_quality())
    save_json(out, OUT / "summary.json")
    # 그림용 지도
    maps = {}
    for name, th in (("current_v4", 0), ("best", tops[0]), ("v6like", int(round(theta_v6 / 5) * 5) % 360), ("best_plus180", (tops[0] + 180) % 360)):
        st = simulate(ws, camera_pose(T0, c, th), PROJ["v4fit"], X, N, f, verts_all, want_maps=True)
        m = st.pop("maps")
        maps[name] = dict(theta=th, UL=m["UL"], HIT=m["HIT"], Z=m["Z"].astype(np.float32), pu=m["pu"], pv=m["pv"],
                          clean=st["vis"] & st["lit"] & (st["dsh"] > 3), vis=st["vis"], lit=st["lit"], dsh=st["dsh"])
    np.savez_compressed(OUT / "maps.npz", B=B, **{f"{n}__{k}": v for n, d in maps.items() for k, v in d.items()})
    log("done", json.dumps(out["pairs_v4fit"]), json.dumps(out["rank_stability"]))


def extra():
    """사후 탐색(사전 계획 밖, 결과 본 뒤 추가): 평행 이동·기울임이 격자 끝까지 단조 증가해서 범위를 넓히고,
    180° 두 장 촬영과 겹쳤을 때도 이득이 남는지 본다. 주 설정 프로젝터만."""
    from cad_io import load_cached
    from scene import CAD_CACHE
    parts = load_cached(CAD_CACHE)
    Z4 = dict(np.load(SRC / "v4" / "prep.npz"))
    f = 1.0 / json.loads(str(Z4["info"]))["pixel_grid"]["pitch_u_rad"]
    P4 = {b: Z4["T_jig"] @ inv(Z4[f"T_body{b}"]) for b in range(1, 6)}
    ws = WScene(parts, P4)
    verts_all = np.vstack([np.vstack(v) for v in ws.verts.values()])
    X, N, B = rim_samples(parts, P4, np.random.default_rng(20261028))
    c = np.r_[X[:, 0].mean(), 10.0, X[:, 2].mean()]
    T0 = Z4["T_jig"]
    pC = PROJ["v4fit"]
    rows = []
    for kind, vals in (("shift_x_mm", (0, 30, 60, 90, 120)), ("tilt_phi_deg", (0, 10, 20, 30))):
        for v in vals:
            cl, sc = {}, {}
            for th in (0, 180):
                kw = dict(shift=(v, 0)) if kind == "shift_x_mm" else dict(phi=v)
                st = simulate(ws, camera_pose(T0, c, th, **kw), pC, X, N, f, verts_all)
                cl[th] = st["vis"] & st["lit"] & (st["dsh"] > 3)
                cl6 = st["vis"] & st["lit"] & (st["dsh"] > 6)
                sc[th] = dict(clean3=float(cl[th].mean()), clean6=float(cl6.mean()), visible=float(st["vis"].mean()))
            rows.append(dict(kind=kind, value=v, single_theta0=sc[0], single_theta180=sc[180],
                             pair_0_180_clean3=float((cl[0] | cl[180]).mean())))
            log(kind, v, round(sc[0]["clean3"], 3), round(sc[180]["clean3"], 3), "pair", round(rows[-1]["pair_0_180_clean3"], 3))
    save_json(dict(note="사후 탐색(사전 계획 밖). 주 설정 프로젝터 (116, 0, 4). shift_x = 지그를 카메라 +x(프로젝터 쪽)로 옮긴 거리, "
                        "tilt_phi = 카메라를 제품 중심 기준 카메라 y축으로 기울인 각(+ = 프로젝터가 제품 위로 오는 쪽)", rows=rows),
              OUT / "summary_extra.json")


def observed_rim_quality():
    """실제 촬영의 테두리 평가점(rim ∧ valid ∧ 하우징) 중: 비대응률, 빈 픽셀 3 px 안 비율 (공식 R12 잔차)."""
    out = {}
    for s in ("v4", "v6"):
        Z = dict(np.load(SRC / s / "prep.npz"))
        H, W = int(Z["H"]), int(Z["W"])
        meas = np.zeros((H, W), bool)
        meas[Z["row"], Z["col"]] = True
        dmiss = ndimage.distance_transform_edt(meas)
        rim = Z["rim"] & Z["valid"] & np.isin(Z["label"], (1, 2, 3))
        p2s = np.full(len(rim), np.nan)
        p2s[Z["r_idx"]] = Z["r_p2s"]
        sel = rim & np.isfinite(p2s)
        out[s] = dict(n=int(sel.sum()), noncorr_rate=float(np.mean(p2s[sel] > 0.3)),
                      within3px_of_empty=float(np.mean(dmiss[Z["row"][sel], Z["col"][sel]] <= 3)))
    return out


# ============================================================================ 그림
def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    R = json.load(open(OUT / "summary.json"))
    th6 = R["v6_equivalent_theta_deg"]
    # 그림 1: θ 스캔
    fig, ax = plt.subplots(1, 2, figsize=(17, 7.0), gridspec_kw=dict(width_ratios=[1.6, 1]))
    sty = {"v4fit": ("C0", "-", "프로젝터 (116, 0, 4) mm [v4 추정, 주 설정]"), "v6fit": ("C1", "--", "프로젝터 (96, −3, 6) mm [v6 추정]"),
           "nominal": ("C2", ":", "프로젝터 (112, 0, 0) mm [공칭]")}
    for pk, (cc, ls, lab) in sty.items():
        rows = R["scan_theta"][pk]
        ax[0].plot([r["theta"] for r in rows], [r["clean3"] for r in rows], ls, c=cc, lw=2, label=lab)
    rows = R["scan_theta"]["v4fit"]
    for b, cc in zip(HOUSING.values(), ("C3", "C4", "C5")):
        ax[0].plot([r["theta"] for r in rows], [r["clean3_body"][b] for r in rows], "-", c=cc, lw=1, alpha=0.6, label=f"  {b} (주 설정)")
    ax[0].axvline(0, c="k", lw=1)
    ax[0].text(2, ax[0].get_ylim()[0] if False else 0.02, "현재 v4 배치", rotation=90, va="bottom", fontsize=10, transform=ax[0].get_xaxis_transform())
    ax[0].axvline(th6, c="gray", lw=1, ls="--")
    ax[0].text(th6 + 2, 0.02, "v6 배치 상당", rotation=90, va="bottom", fontsize=10, color="gray", transform=ax[0].get_xaxis_transform())
    best = max(rows, key=lambda r: r["clean3"])
    ax[0].plot(best["theta"], best["clean3"], "r*", ms=16)
    ax[0].set_xlabel("지그 회전각 θ (°, 위에서 볼 때 반시계)")
    ax[0].set_ylabel("본딩 테두리 중 '깨끗한' 비율\n(카메라에 보이고, 빛이 닿고, 그림자에서 3 px 넘게 떨어짐)")
    ax[0].set_xticks(range(0, 361, 30))
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=9.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False)
    ax[0].set_title(f"한 장 촬영: 최적 θ = {best['theta']}° ({best['clean3']:.1%}),  현재 θ = 0° ({rows[0]['clean3']:.1%})", fontsize=13)
    U = np.load(OUT / "pair_union_clean3_v4fit.npy")
    im = ax[1].imshow(U, origin="lower", extent=(-2.5, 357.5, -2.5, 357.5), cmap="viridis")
    pr = R["pairs_v4fit"]
    ax[1].plot(*pr["best_pair"], "r*", ms=14)
    ax[1].plot(0, 180, "wo", ms=8, mfc="none", mew=2)
    ax[1].set_xticks(range(0, 361, 60))
    ax[1].set_yticks(range(0, 361, 60))
    ax[1].set_xlabel("첫째 촬영 θ (°)")
    ax[1].set_ylabel("둘째 촬영 θ (°)")
    plt.colorbar(im, ax=ax[1], fraction=0.046)
    ax[1].set_title(f"두 장 촬영 (어느 한 장에서 깨끗하면 인정)\n최적 {pr['best_pair']} → {pr['best_pair_clean3']:.1%},  "
                    f"현재+180° (흰 원) → {pr['current_v4_plus_180']:.1%}", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_theta_scan.png", dpi=110)
    plt.close(fig)
    # 그림 2: 시뮬레이션 지도
    M = dict(np.load(OUT / "maps.npz"))
    names = [("current_v4", "현재 v4 배치"), ("v6like", "v6 배치 상당"), ("best", "한 장 최적"), ("best_plus180", "한 장 최적 + 180°")]
    fig, axs = plt.subplots(1, 4, figsize=(24, 7.5))
    for a, (n, lab) in zip(axs, names):
        UL, HIT, Zm = M[f"{n}__UL"], M[f"{n}__HIT"], M[f"{n}__Z"]
        g = np.gradient(np.nan_to_num(Zm, nan=np.nanmax(Zm)) / 0.2)
        sh = np.clip(0.55 + 3.0 * (g[1] * 0.6 - g[0] * 0.8), 0.1, 1.0)
        img = np.repeat(sh[..., None], 3, -1) * 0.8 + 0.15
        img[UL] = (0.10, 0.30, 0.65)
        img[~HIT] = 1.0
        a.imshow(img, interpolation="nearest")
        pu, pv = M[f"{n}__pu"], M[f"{n}__pv"]
        vis, clean, lit = M[f"{n}__vis"], M[f"{n}__clean"], M[f"{n}__lit"]
        for m, cc, lb in ((vis & ~lit, (0.85, 0, 0), "그림자 안"), (vis & lit & ~clean, (1.0, 0.6, 0.0), "그림자 3 px 안"),
                          (clean, (0.0, 0.75, 0.3), "깨끗함")):
            a.scatter(pu[m], pv[m], s=0.3, c=[cc], label=lb, rasterized=True)
        th = int(M[f"{n}__theta"])
        a.set_title(f"{lab} (θ = {th}°): 깨끗한 테두리 {clean.mean():.1%}", fontsize=13)
        a.axis("off")
    axs[0].legend(markerscale=25, fontsize=11, loc="lower left")
    fig.suptitle("시뮬레이션 (카메라 시점): 파랑 = 프로젝터 그림자, 점 = 본딩 테두리 표본 (초록 깨끗함 / 주황 그림자 3 px 안 / 빨강 그림자 안)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "fig2_sim_views.png", dpi=90)
    plt.close(fig)
    # 그림 3: 사후 탐색 (평행 이동·기울임 + 180° 두 장)
    E = json.load(open(OUT / "summary_extra.json"))["rows"]
    fig, axs = plt.subplots(1, 2, figsize=(14, 5))
    for a, kind, xl in ((axs[0], "shift_x_mm", "지그를 프로젝터 쪽(카메라 +x)으로 옮긴 거리 (mm)"),
                        (axs[1], "tilt_phi_deg", "카메라 기울임 φ (°, + = 프로젝터가 제품 위로 오는 쪽)")):
        rr = [r for r in E if r["kind"] == kind]
        x = [r["value"] for r in rr]
        a.plot(x, [r["single_theta0"]["clean3"] for r in rr], "o-", label="한 장 (θ = 0°, 현재 방향)")
        a.plot(x, [r["single_theta180"]["clean3"] for r in rr], "s-", label="한 장 (θ = 180°)")
        a.plot(x, [r["pair_0_180_clean3"] for r in rr], "D-", c="C3", lw=2.5, label="두 장 (0° + 180°)")
        a.set_xlabel(xl)
        a.set_ylim(0.5, 1.0)
        a.grid(alpha=0.3)
        a.legend(fontsize=10)
    axs[0].set_ylabel("깨끗한 본딩 테두리 비율")
    fig.suptitle("사후 탐색 (사전 계획 밖): 제품을 프로젝터 아래로 — 평행 이동 또는 카메라 기울임", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_shift_tilt.png", dpi=110)
    plt.close(fig)
    log("plot ok")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"run": run, "plot": plot, "extra": extra}[sys.argv[1]]()
