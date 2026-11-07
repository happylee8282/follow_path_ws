"""F007 진단: 경계 오차 원인 분해 (읽기 전용 분석, 정합·평가 정의 불변).

배경: Y3 제품 val 에서 경계 2 mm 안 점(59 %)이 절단 제곱오차의 71 % (results/f007_diag/boundary_vs_interior.json).
질문: 경계 초과 오차는 (a) 센서 무작위 잡음 증가, (b) 경계 유형별 센서 계통 편향(혼합 픽셀·그림자 가장자리),
      (c) 표면(B-rep face) 단위의 일관된 형상 편차(제조 공차·필렛·외곽 치수), (d) 자세(강체) 오차,
      (e) 이상점(p2s>τ, 비율 저하) 중 무엇인가?
방법 (기존 실험 결과만 읽음, expt.record 호출 없음, 실험 index 미기록):
  1. Y3(현재 최선) / R12(최선 강체) 의 저장된 변환·변형 메쉬로 평가점 잔차를 재계산 (저장 잔차와 일치 확인),
     최근접점의 B-rep face id, 법선, 입사각, 상향 성분을 얻는다.
  2. 픽셀 격자 경계 유형: miss(결측 픽셀=구조광 그림자/구멍), fg(제품이 앞, 이웃 표면이 0.5 mm 이상 멀다 = 가림 윤곽,
     혼합 픽셀 후보), bg(제품이 뒤, 이웃이 0.5 mm 이상 가깝다 = 오목 모서리/가려짐), flush(라벨만 바뀜).
  3. CAD 기하: 각 body CAD(Y3 는 변형 메쉬) 표면 표본에서 날카로운 모서리(0.3 mm 안 법선 차 > 30°) 거리, 0.5 mm 곡률각.
  4. CAD 미사용 PCD 거칠기: 같은 라벨·같은 CAD face 이웃(r=0.6 mm) PCA 평면 잔차 (평면 face 에서만 해석).
  5. CAD 잔차의 국소 평균(r=1 mm, 같은 face)/편차 분해: 계통(공간 일관) vs 무작위.
  6. 선형 설명 모델 (dev 적합 → val 평가, 대응점 집합 고정, 진단값이며 정합 결과가 아님):
     body 강체 미소 twist(경계 dev 점만 / 전체 dev), face 상수 법선 오프셋, (face, 20 mm 칸) 오프셋,
     센서 경계 편향표(유형×거리×방향), 조합.
사용 (src 에서): SG_SERIES=v3 SG_PCD_FILTER=guided1.0 ../.venv/bin/python diag_boundary_cause.py
출력: results/f007_diag/boundary_cause/{summary.json, features.npz, fig*.png}
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

SER = os.environ.get("SG_SERIES")
assert (SER in ("v3", "v4") and os.environ.get("SG_PCD_FILTER") == "guided1.0") or (SER == "v5" and not os.environ.get("SG_PCD_FILTER")), \
    "v3/v4+guided1.0 또는 v5(필터 없음)"

from cad_io import load_cached  # noqa: E402
from common import RESULTS, load_pcd, load_points, rdir, save_json, verify_inputs  # noqa: E402
from pixgrid import pixel_grid  # noqa: E402
from evaluate import TAU, load_sets  # noqa: E402
from scene import CAD_CACHE, CadScene, transform  # noqa: E402
from segment import BODIES  # noqa: E402

# 기준 CAD: 사용자 지시(2026-10-28)로 BONDING_FIXING_JIG_1028_1.step 이 신규 기준. 1028_1 은 1022 대비 하우징·스피커
# 드라이버·브래킷·테이프가 동일(RMS<=0.0003 mm)하고 FPCB 2개·PAD 1개만 삭제됨(results/cad1028_compare/compare.json).
# Y3/R12 는 1022 메쉬로 적합됐으므로, 1028_1 평가는 같은 자세·변형에서 삭제 부품만 뺀 메쉬로 한다(재적합 없음).
# v4/v5: 1028_1 CAD 로 실제 정합한 결과(results/experiments_<series>)를 그대로 사용 (삭제 부품 처리 불필요).
if SER == "v3":
    CAD_TAG = os.environ.get("SG_CAD", "1028_1")
    assert CAD_TAG in ("1022", "1028_1"), CAD_TAG
    REMOVED = set() if CAD_TAG == "1022" else {
        r["name"] for r in json.loads((RESULTS / "cad1028_compare/compare.json").read_text())["only_in_old"]}
    OUT = RESULTS / "f007_diag" / "boundary_cause" / f"cad{CAD_TAG}"
else:
    CAD_TAG, REMOVED = "1028_1(fit)", set()
    OUT = RESULTS / "f007_diag" / "boundary_cause" / SER
OUT.mkdir(parents=True, exist_ok=True)
EXPV3 = RESULTS / "experiments_v3" if SER == "v3" else rdir("experiments")
# 점 간격 배율 (기존 PCD 0.207 mm 기준). v5(median7, 0.73 mm) 는 단차 임계·국소 이웃 반경을 비례 확대
SCALE = {"v5": 0.7297 / 0.2071}.get(SER, 1.0)
EXPS = {"Y3": "Y3_perbody_devsel_trunc", "R12": "R12_piecewise_tukey_multistart"}
BODY_IDS = (1, 2, 3, 4, 5)
BNAME = {b: BODIES[b][0] for b in BODY_IDS}
STEP_MM = 0.5 * SCALE  # 깊이 단차 판정 (Z1 경계 정의와 동일, 픽셀 간격 비례)
BND_MM = 2.0           # 경계/내부 기준 (boundary_vs_interior 와 동일)
DBINS = (0.0, 0.5, 1.0, 2.0, 4.0, np.inf)
TYPES = ("miss", "fg", "bg", "flush")
assert str(CAD_CACHE).endswith("f001_v2" if SER == "v3" else "f001_v4"), CAD_CACHE  # v4/v5: 1028_1 메쉬


# ============================================================================ 1. 잔차 재계산 + CAD 속성
def body_scenes(exp, parts):
    d = EXPV3 / EXPS[exp]
    fdef = d / "deformed_vertices.npz"
    D = np.load(fdef) if fdef.exists() else None
    sc = {}
    for b in BODY_IDS:
        allp = [p for p in parts if p["group"] == "product" and p["name"] in BODIES[b][1]]
        keep = [k for k, p in enumerate(allp) if p["name"] not in REMOVED]
        bparts = [allp[k] for k in keep]
        V = None if D is None else [D[f"V_body{b}_part{k}"] for k in keep]
        if V is not None:
            assert all(v.shape == p["vertices"].shape for v, p in zip(V, bparts))
        names = tuple(p["name"] for p in bparts)
        sc[b] = (CadScene(parts, groups=("product",), names=names, vertices_override=V), bparts, V)
        assert len(sc[b][0].parts) == len(bparts)
    return sc


def residual_features(exp, P, S, parts):
    d = EXPV3 / EXPS[exp]
    R = np.load(d / "residuals.npz")
    Tz = np.load(d / "transforms.npz")
    idx, body = R["idx"], R["body"].astype(int)
    n = len(idx)
    out = dict(X=np.empty((n, 3)), q=np.empty((n, 3)), n=np.empty((n, 3)), p2pl=np.empty(n), p2s=np.empty(n),
               face=np.full(n, -1, np.int64), stype=np.full(n, -1, np.int16), cam=np.empty((n, 3)))
    sc = body_scenes(exp, parts)
    for b in BODY_IDS:
        m = body == b
        T = Tz[f"T_WC_body{b}"]
        X = transform(T, P[idx[m]])
        scene, bparts, _ = sc[b]
        r = scene.closest(X)
        k = r["part"]
        fid = np.array([bparts[kk]["face_id"][pp] for kk, pp in zip(k, r["prim"])])
        st = np.array([bparts[kk]["surf_type"][f_] for kk, f_ in zip(k, fid)])  # surf_type 은 B-rep face 단위
        out["X"][m], out["q"][m], out["n"][m] = X, r["q"], r["n"]
        out["p2pl"][m], out["p2s"][m] = r["p2pl"], r["dist"]
        out["face"][m] = b * 1_000_000 + k * 100_000 + fid
        out["stype"][m] = st
        out["cam"][m] = T[:3, 3]
    hb = body <= 3  # 하우징: 두 CAD 동일 → 저장 잔차(1022)와 일치해야 함
    chk = dict(cad=CAD_TAG, removed_parts=sorted(REMOVED),
               housing_max_abs_dp2pl=float(np.max(np.abs(out["p2pl"][hb] - R["p2pl"][hb]))),
               all_max_abs_dp2s=float(np.max(np.abs(out["p2s"] - R["p2s"]))),
               n_changed_p2s_gt_1um=int((np.abs(out["p2s"] - R["p2s"]) > 1e-3).sum()))
    assert chk["housing_max_abs_dp2pl"] < 1e-5, chk
    v = out["X"] - out["cam"]
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    out["cos_inc"] = np.abs((out["n"] * v).sum(1))
    out["n_up"] = out["n"][:, 1]
    out.update(idx=idx, body=body, check=chk, sc=sc, T={b: Tz[f"T_WC_body{b}"] for b in BODY_IDS})
    return out


def cad_geometry(F, sc, density=25.0, seed=0):
    """body CAD 표면 표본(면적당 density 개/mm²) → 날카로운 모서리 거리, 0.5 mm 곡률각."""
    rng = np.random.default_rng(seed)
    n = len(F["idx"])
    d_crease = np.full(n, np.inf)
    curv05 = np.zeros(n)
    info = {}
    for b in BODY_IDS:
        scene, bparts, V = sc[b]
        Ps, Ns = [], []
        for k, p in enumerate(bparts):
            Vk = p["vertices"] if V is None else V[k]
            T = p["triangles"]
            a, bb, c = Vk[T[:, 0]], Vk[T[:, 1]], Vk[T[:, 2]]
            cr = np.cross(bb - a, c - a)
            area = 0.5 * np.linalg.norm(cr, axis=1)
            nrm = cr / np.maximum(2 * area, 1e-15)[:, None]
            ns = rng.poisson(area * density)
            ti = np.repeat(np.arange(len(T)), ns)
            u, w = rng.random(len(ti)), rng.random(len(ti))
            flip = u + w > 1
            u[flip], w[flip] = 1 - u[flip], 1 - w[flip]
            Ps.append(a[ti] + u[:, None] * (bb[ti] - a[ti]) + w[:, None] * (c[ti] - a[ti]))
            Ns.append(nrm[ti])
        Ps, Ns = np.vstack(Ps), np.vstack(Ns)
        # 카메라에서 보이는 표본만 (얇은 외피 안쪽 리브·내면이 '모서리'로 잡히는 것 방지). body 자기 가림만 고려.
        cam = F["T"][b][:3, 3]
        dv = Ps - cam
        dist = np.linalg.norm(dv, axis=1)
        dv /= dist[:, None]
        hit = scene.raycast(np.repeat(cam[None], len(Ps), 0), dv)
        vis = (np.abs(hit["t"] - dist) < 0.02) & ((Ns * dv).sum(1) < 0)
        n_all = len(Ps)
        Ps, Ns = Ps[vis], Ns[vis]
        tree = cKDTree(Ps)
        # 날카로운 모서리 표본: 0.3 mm 안에 법선 차 > 30° (반대면 dot<-0.7 = 얇은 벽 뒷면 제외)
        crease = np.zeros(len(Ps), bool)
        nb = tree.query_ball_point(Ps, 0.3, workers=-1)
        for i, js in enumerate(nb):
            dots = Ns[js] @ Ns[i]
            crease[i] = np.any((dots < np.cos(np.radians(30))) & (dots > -0.7))
        m = F["body"] == b
        q, nq = F["q"][m], F["n"][m]
        if crease.any():
            d_crease[m] = cKDTree(Ps[crease]).query(q, workers=-1)[0]
        nbq = tree.query_ball_point(q, 0.5, workers=-1)
        cv = np.zeros(m.sum())
        for i, js in enumerate(nbq):
            dots = Ns[js] @ nq[i]
            dots = dots[dots > -0.7]
            cv[i] = np.degrees(np.arccos(np.clip(dots.min(), -1, 1))) if len(dots) else 0.0
        curv05[m] = cv
        info[BNAME[b]] = dict(n_samples=int(n_all), n_visible=int(len(Ps)), crease_fraction_visible=float(crease.mean()))
    return d_crease, curv05, info


# ============================================================================ 2. 픽셀 격자 경계 유형
def pixel_boundary(P0, S):
    row, col, gi = pixel_grid(P0)  # 원본 PCD 에서는 spectral/pixel_grid.npz 와 동일함을 검증 (pixgrid.py)
    H, W = gi["n_rows"], gi["n_cols"]
    samp = (gi["pitch_v_rad"], gi["pitch_u_rad"])
    lab = np.full((H, W), -9, np.int16)
    lab[row, col] = S["label"]
    Z = np.full((H, W), np.nan)
    Z[row, col] = P0[:, 2]
    missing = lab == -9
    marks = {t: np.zeros((H, W), bool) for t in ("fg", "bg", "flush")}
    for ax in (0, 1):
        for sgn in (1, -1):
            nb_lab = np.roll(lab, sgn, axis=ax)
            nb_z = np.roll(Z, sgn, axis=ax)
            edge = np.ones((H, W), bool)
            sl = [slice(None)] * 2
            sl[ax] = slice(0, 1) if sgn == 1 else slice(-1, None)
            edge[tuple(sl)] = False  # roll 순환 제거
            diff = edge & (lab >= 1) & (nb_lab != -9) & (nb_lab != lab)
            step = nb_z - Z  # >0: 이웃이 더 멀다(제품이 앞)
            marks["fg"] |= diff & (step > STEP_MM)
            marks["bg"] |= diff & (step < -STEP_MM)
            marks["flush"] |= diff & (np.abs(step) <= STEP_MM)
    z = P0[:, 2]
    dist = {"miss": ndimage.distance_transform_edt(~missing, sampling=samp)[row, col] * z}
    for t, mk in marks.items():
        dist[t] = (ndimage.distance_transform_edt(~mk, sampling=samp)[row, col] * z) if mk.any() else np.full(len(z), np.inf)
    D = np.stack([dist[t] for t in TYPES], 1)
    # Z1 정의 경계 거리: 빈 픽셀 ∪ 라벨 경계 픽셀(양쪽)
    bz = missing.copy()
    for ax in (0, 1):
        a = [slice(None)] * 2; b = [slice(None)] * 2
        a[ax] = slice(0, -1); b[ax] = slice(1, None)
        la, lb = lab[tuple(a)], lab[tuple(b)]
        dd = (la != lb) & (la != -9) & (lb != -9)
        bz[tuple(a)] |= dd
        bz[tuple(b)] |= dd
    d_bnd_z1 = ndimage.distance_transform_edt(~bz, sampling=samp)[row, col] * z
    return dict(dist=dist, d_min=D.min(1), nearest=D.argmin(1), row=row, col=col, d_bnd_z1=d_bnd_z1,
                info=dict(missing_fraction=float(missing.mean()),
                          mark_pixels={t: int(mk.sum()) for t, mk in marks.items()}))


# ============================================================================ 3. CAD 미사용 거칠기 / 국소 분해
def local_plane_rms(Pc, groups, cand, radius=0.6, min_nb=10):
    """같은 group(라벨×CAD face) 이웃만으로 PCA 평면 잔차 RMS. Pc: 평가점 좌표(카메라계)."""
    out = np.full(len(Pc), np.nan)
    tree = cKDTree(Pc)
    nbs = tree.query_ball_point(Pc[cand], radius, workers=-1)
    for ii, (i, js) in enumerate(zip(np.nonzero(cand)[0], nbs)):
        js = np.asarray(js)
        js = js[groups[js] == groups[i]]
        if len(js) < min_nb:
            continue
        X = Pc[js] - Pc[js].mean(0)
        w = np.linalg.eigvalsh(X.T @ X / len(js))
        out[i] = np.sqrt(max(w[0], 0.0))
    return out


def local_mean(Xw, val, groups, ok, radius=1.0, min_nb=8):
    """같은 face 대응점 이웃(r) 의 val 평균 (자기 자신 포함). ok 밖은 nan."""
    out = np.full(len(Xw), np.nan)
    ii = np.nonzero(ok)[0]
    tree = cKDTree(Xw[ii])
    nbs = tree.query_ball_point(Xw[ii], radius, workers=-1)
    g = groups[ii]
    v = val[ii]
    for k, js in enumerate(nbs):
        js = np.asarray(js)
        js = js[g[js] == g[k]]
        if len(js) >= min_nb:
            out[ii[k]] = v[js].mean()
    return out


def quadric_compare(Pc, p2pl, groups, corr, Xw, radius=0.6, min_nb=12):
    """같은 group 대응점 이웃(r)에서
       noise_pcd : PCD(CAD 미사용) 국소 2차곡면 적합 잔차 RMS (자유도 보정)  → 센서 잡음 + 0.6 mm 이하 실제 미세요철
       res_std   : p2pl - 국소 평균 RMS (자유도 보정)                        → CAD 대비 잔차의 국소 변동 전체
       res_quad  : p2pl 의 국소 2차 다항 적합 잔차 RMS (자유도 보정)          → res_std 중 매끈한(2차 이하) 형상 불일치를 뺀 나머지
    res_std² - res_quad² ≈ 0.6 mm 안의 매끈한 CAD-실측 형상 불일치, res_quad² ≈ noise_pcd² 이면 나머지는 잡음 수준."""
    n = len(Pc)
    out = {k: np.full(n, np.nan) for k in ("noise_pcd", "res_std", "res_quad")}
    ii = np.nonzero(corr)[0]
    tree = cKDTree(Pc[ii])
    nbs = tree.query_ball_point(Pc[ii], radius, workers=-1)
    g = groups[ii]
    for k, js in enumerate(nbs):
        js = np.asarray(js)
        js = js[g[js] == g[k]]
        m = len(js)
        if m < min_nb:
            continue
        X = Pc[ii[js]]
        X = X - X.mean(0)
        _, V = np.linalg.eigh(X.T @ X)
        u, v, w = X @ V[:, 2], X @ V[:, 1], X @ V[:, 0]
        A = np.c_[np.ones(m), u, v, u * u, u * v, v * v]
        cw, *_ = np.linalg.lstsq(A, w, rcond=None)
        out["noise_pcd"][ii[k]] = np.sqrt(np.sum((w - A @ cw) ** 2) / (m - 6))
        r = p2pl[ii[js]]
        out["res_std"][ii[k]] = np.sqrt(np.sum((r - r.mean()) ** 2) / (m - 1))
        cr, *_ = np.linalg.lstsq(A, r, rcond=None)
        out["res_quad"][ii[k]] = np.sqrt(np.sum((r - A @ cr) ** 2) / (m - 6))
    return out


# ============================================================================ 4. 통계 도우미
def stats(p2pl, p2s, m):
    n = int(m.sum())
    if n == 0:
        return dict(n=0)
    inl = m & (p2s <= TAU)
    a = p2pl[inl]
    tr = np.where(p2s[m] <= TAU, np.minimum(p2pl[m] ** 2, TAU ** 2), TAU ** 2)
    return dict(n=n, ratio=float(inl.sum() / n), rmse=float(np.sqrt(np.mean(a ** 2))) if len(a) else np.nan,
                mean=float(a.mean()) if len(a) else np.nan, trunc_sq_sum=float(tr.sum()))


def share(tab, total_key="__total"):
    tot = tab[total_key]["trunc_sq_sum"]
    for k, v in tab.items():
        if v.get("n"):
            v["trunc_sq_share"] = v["trunc_sq_sum"] / tot
    return tab


def ridge_group_offset(g_dev, r_dev, lam):
    """그룹별 상수 오프셋 (축소: sum/(n+lam))."""
    u, inv = np.unique(g_dev, return_inverse=True)
    s = np.bincount(inv, weights=r_dev)
    c = np.bincount(inv)
    return dict(zip(u.tolist(), (s / (c + lam)).tolist())), dict(zip(u.tolist(), c.tolist()))


def apply_offset(g, table):
    return np.array([table.get(int(x), 0.0) for x in g])


def twist_fit(X, n, r, w=None, lam=1e-6):
    """선형화 point-to-plane: r ≈ J ξ, J=[x×n, n] (ξ=[ω, t]). 반환 ξ (r 을 줄이는 보정량)."""
    J = np.c_[np.cross(X, n), n]
    if w is None:
        w = np.ones(len(r))
    A = (J * w[:, None]).T @ J + lam * np.eye(6) * len(r)
    return np.linalg.solve(A, (J * w[:, None]).T @ r)


def twist_pred(X, n, xi):
    return np.c_[np.cross(X, n), n] @ xi


# ============================================================================ main
def main():
    t0 = time.time()
    inputs = verify_inputs()  # 원본 PCD·1022 CAD 해시 (Y3/R12 적합 입력)
    if SER == "v3" and CAD_TAG == "1028_1":
        from common import ROOT, sha256
        c = ROOT / "data/CAD/BONDING_FIXING_JIG_1028_1.step"
        inputs["cad_reference"] = dict(path=str(c.relative_to(ROOT)), sha256=sha256(c),
                                       note="평가 기준 CAD. 하우징 등은 1022 와 동일, 삭제 부품만 평가 메쉬에서 제외")
    P = load_points()
    P0 = load_pcd()
    S = load_sets()
    parts = load_cached(CAD_CACHE)
    PB = pixel_boundary(P0, S)
    Zf = np.load(RESULTS / "f007_round5/Z1/features.npz") if SER == "v3" else {"d_bnd": PB["d_bnd_z1"]}
    summary = dict(inputs=inputs, cad=CAD_TAG, removed_parts=sorted(REMOVED), tau=TAU, bnd_mm=BND_MM, step_mm=STEP_MM, pixel_boundary=PB["info"], exps={})
    for exp in ("Y3", "R12"):
        F = residual_features(exp, P, S, parts)
        print(exp, "recompute check", F["check"], f"{time.time() - t0:.0f}s")
        idx = F["idx"]
        split, rim = S["split"][idx], S["rim"][idx]
        p2pl, p2s = F["p2pl"], F["p2s"]
        corr = p2s <= TAU
        d_bnd = Zf["d_bnd"][idx]           # Z1 정의 (기존 59 %/71 % 수치와 동일 정의)
        bnd = d_bnd < BND_MM
        d_t = {t: PB["dist"][t][idx] for t in TYPES}
        d_min = PB["d_min"][idx]
        ntype = np.array(TYPES)[PB["nearest"][idx]]
        d_crease, curv05, geo_info = cad_geometry(F, F["sc"])
        print(exp, "cad geometry", f"{time.time() - t0:.0f}s")
        ori = np.where(F["n_up"] >= 0.9, "top", np.where(F["n_up"] >= 0.5, "slope", "wall"))
        E = dict(check=F["check"], cad_geometry=geo_info)
        regions = dict(product_val=split == 1, product_all=np.ones(len(idx), bool), rim_val=rim & (split == 1))

        # ---- A. 거리 구간 × 가장 가까운 경계 유형
        A = {}
        for rn, rm in regions.items():
            tab = {"__total": stats(p2pl, p2s, rm)}
            tab["interior(d_bnd>=2)"] = stats(p2pl, p2s, rm & ~bnd)
            for t in TYPES:
                for lo, hi in zip(DBINS[:-1], DBINS[1:]):
                    if lo >= BND_MM:
                        continue
                    m = rm & bnd & (ntype == t) & (d_min >= lo) & (d_min < hi)
                    tab[f"{t}|{lo:g}-{hi:g}"] = stats(p2pl, p2s, m)
                tab[f"{t}|<2"] = stats(p2pl, p2s, rm & bnd & (ntype == t))
            A[rn] = share(tab)
        E["A_type_x_distance"] = A

        # ---- B. 요인 분해: 카메라 경계 × CAD 모서리 × 표면 방향
        B = {}
        for rn in ("product_val", "product_all"):
            rm = regions[rn]
            tab = {"__total": stats(p2pl, p2s, rm)}
            for cb, cbm in (("camB", bnd), ("camI", ~bnd)):
                for gc, gcm in (("creaseNear<1", d_crease < 1.0), ("creaseFar>=1", d_crease >= 1.0)):
                    for o in ("top", "slope", "wall"):
                        tab[f"{cb}|{gc}|{o}"] = stats(p2pl, p2s, rm & cbm & gcm & (ori == o))
                    tab[f"{cb}|{gc}|any"] = stats(p2pl, p2s, rm & cbm & gcm)
            B[rn] = share(tab)
        E["B_factorial"] = B

        # 입사각 대응: 같은 입사각 구간에서 경계 vs 내부
        inc = {}
        for lo, hi in ((0.95, 1.01), (0.85, 0.95), (0.7, 0.85), (0.0, 0.7)):
            m = regions["product_val"] & (F["cos_inc"] >= lo) & (F["cos_inc"] < hi)
            inc[f"cos_inc {lo:g}-{hi:g}"] = dict(boundary=stats(p2pl, p2s, m & bnd), interior=stats(p2pl, p2s, m & ~bnd))
        E["B2_incidence_matched"] = inc

        # ---- C. CAD 미사용 PCD 거칠기 (평면 CAD face 만), 원본/guided
        grp = F["face"] * 8 + F["body"]
        plane = (F["stype"] == 0) & (curv05 < 5.0)
        rough = {}
        for nm, PP in (("raw", P0), ("guided1.0", P)):
            rr = local_plane_rms(PP[idx], grp, plane, radius=0.6 * SCALE)
            rough[nm] = rr
            tab = {}
            for o in ("top", "slope", "wall"):
                for lo, hi in zip(DBINS[:-1], DBINS[1:]):
                    m = plane & (ori == o) & np.isfinite(rr) & (d_bnd >= lo) & (d_bnd < hi)
                    if m.sum() >= 50:
                        tab[f"{o}|{lo:g}-{hi:g}"] = dict(n=int(m.sum()), median=float(np.median(rr[m])),
                                                         p90=float(np.percentile(rr[m], 90)))
            E[f"C_pcd_roughness_planar_{nm}"] = tab
        print(exp, "roughness", f"{time.time() - t0:.0f}s")

        # ---- D. CAD 잔차 국소 평균(계통) / 편차(무작위) 분해 (대응점, 같은 face, r=1 mm)
        lm = local_mean(F["X"], p2pl, grp, corr, radius=1.0 * SCALE)
        okd = corr & np.isfinite(lm)
        Dd = {}
        for rn in ("product_val", "product_all", "rim_val"):
            rm = regions[rn] & okd
            row = {}
            for nm, mm in (("boundary", rm & bnd), ("interior", rm & ~bnd)):
                for lo, hi in (((0, 0.5), (0.5, 1), (1, 2)) if nm == "boundary" else ((2, 4), (4, np.inf))):
                    mk = mm & (d_bnd >= lo) & (d_bnd < hi)
                    if mk.sum():
                        row[f"{nm}|{lo:g}-{hi:g}"] = dict(n=int(mk.sum()), ms_total=float(np.mean(p2pl[mk] ** 2)),
                                                          ms_local_mean=float(np.mean(lm[mk] ** 2)),
                                                          ms_local_dev=float(np.mean((p2pl[mk] - lm[mk]) ** 2)))
                if mm.sum():
                    row[nm] = dict(n=int(mm.sum()), ms_total=float(np.mean(p2pl[mm] ** 2)),
                                   ms_local_mean=float(np.mean(lm[mm] ** 2)), ms_local_dev=float(np.mean((p2pl[mm] - lm[mm]) ** 2)))
            Dd[rn] = row
        E["D_local_mean_vs_dev_r1mm"] = Dd

        # ---- E. 선형 설명 모델: dev 적합 → val 평가 (대응점 고정)
        dev, val = corr & (split == 0), corr & (split == 1)
        Xw, nw = F["X"], F["n"]
        cell20 = (np.floor(Xw[:, 0] / 20).astype(np.int64) * 1000 + np.floor(Xw[:, 2] / 20).astype(np.int64))
        g_face = F["face"]
        g_fseg = g_face * 1_000_000 + (cell20 % 1_000_000)
        dbin = np.digitize(d_min, DBINS[1:-1])
        ori_code = np.select([ori == "slope", ori == "top"], [0, 1], 2)
        g_sens = (PB["nearest"][idx].astype(np.int64) * 100 + dbin * 10 + ori_code).astype(np.int64)
        g_sens = np.where(bnd, g_sens, -1)
        models = {}

        def evaluate(pred, name, extra=None):
            r = p2pl - pred
            row = {}
            for rn, rm in (("val_boundary", val & bnd), ("val_interior", val & ~bnd), ("val_all", val),
                           ("val_rim", val & rim), ("dev_all", dev)):
                row[rn] = float(np.sqrt(np.mean(r[rm] ** 2)))
            row.update(extra or {})
            models[name] = row

        zero = np.zeros(len(p2pl))
        evaluate(zero, "M0_none")
        for nm, sel in (("M1_twist_dev_boundary", dev & bnd), ("M1b_twist_dev_all", dev)):
            pred = zero.copy()
            xis = {}
            for b in BODY_IDS:
                mb = F["body"] == b
                s = sel & mb
                if s.sum() < 50:
                    continue
                c = Xw[s].mean(0)
                xi = twist_fit(Xw[s] - c, nw[s], p2pl[s])
                pred[mb] = twist_pred(Xw[mb] - c, nw[mb], xi)
                xis[BNAME[b]] = dict(rot_deg=float(np.degrees(np.linalg.norm(xi[:3]))), trans_mm=float(np.linalg.norm(xi[3:])))
            evaluate(pred, nm, dict(per_body=xis))
        for lam in (20.0,):
            tf, cnt = ridge_group_offset(g_face[dev], p2pl[dev], lam)
            pf = apply_offset(g_face, tf)
            evaluate(pf, f"M2_face_offset_lam{lam:g}", dict(n_groups=len(tf)))
            ts, _ = ridge_group_offset(g_fseg[dev], p2pl[dev], lam)
            ps = apply_offset(g_fseg, ts)
            evaluate(ps, f"M3_face_cell20_offset_lam{lam:g}", dict(n_groups=len(ts)))
            sb = bnd & dev
            tsen, _ = ridge_group_offset(g_sens[sb], p2pl[sb], lam)
            pse = np.where(bnd, apply_offset(g_sens, tsen), 0.0)
            evaluate(pse, f"M4_sensor_edge_table_lam{lam:g}", dict(n_groups=len(tsen)))
            # 조합: 센서표 먼저 → 나머지에 (face,cell20)
            r1 = p2pl - pse
            ts2, _ = ridge_group_offset(g_fseg[dev], r1[dev], lam)
            evaluate(pse + apply_offset(g_fseg, ts2), f"M5_sensor_then_facecell_lam{lam:g}")
            # face 오프셋의 dev/val 일관성 (같은 face 를 val 로 따로 적합)
            tv, cv = ridge_group_offset(g_face[val], p2pl[val], lam)
            common = [k for k in tf if k in tv and cnt[k] >= 100 and cv[k] >= 100]
            a, bq = np.array([tf[k] for k in common]), np.array([tv[k] for k in common])
            E["E_face_offset_dev_val_consistency"] = dict(
                n_faces=len(common), pearson=float(np.corrcoef(a, bq)[0, 1]) if len(common) > 2 else np.nan,
                rms_dev=float(np.sqrt(np.mean(a ** 2))), rms_val=float(np.sqrt(np.mean(bq ** 2))))
            # 큰 오프셋 face 목록 (dev 기준)
            rows = []
            for k in sorted(tf, key=lambda k: -abs(tf[k]) * np.sqrt(cnt[k])):
                mk = g_face == k
                rows.append(dict(face=int(k), body=BNAME[int(k // 1_000_000)], n_dev=int(cnt[k]),
                                 offset_dev=float(tf[k]), offset_val=float(tv.get(k, np.nan)),
                                 frac_boundary=float(bnd[mk].mean()), n_up_median=float(np.median(F["n_up"][mk])),
                                 surf_type=int(np.bincount(F["stype"][mk].clip(0)).argmax())))
                if len(rows) >= 25:
                    break
            E["E_top_faces"] = rows
            # 센서 경계 편향표 (dev) 해석용
            sens_rows = []
            for k, v in sorted(tsen.items()):
                t = TYPES[k // 100]
                db = (k // 10) % 10
                o = ["slope", "top", "wall"][k % 10]
                sens_rows.append(dict(type=t, dbin=f"{DBINS[db]:g}-{DBINS[db + 1]:g}", ori=o, offset=float(v),
                                      n=int(((g_sens == k) & sb).sum())))
            E["E_sensor_edge_table_dev"] = sens_rows
        E["E_models"] = models

        # ---- F. 비대응점(비율 저하) 분해
        Fo = {}
        for rn in ("product_val", "rim_val"):
            rm = regions[rn]
            nc = rm & ~corr
            tab = dict(n_eval=int(rm.sum()), n_noncorr=int(nc.sum()))
            for t in TYPES:
                for lo, hi in ((0, 0.5), (0.5, 1), (1, 2)):
                    mk = nc & bnd & (ntype == t) & (d_min >= lo) & (d_min < hi)
                    tab[f"{t}|{lo:g}-{hi:g}"] = dict(n=int(mk.sum()), frac_of_noncorr=float(mk.sum() / max(nc.sum(), 1)),
                                                     frac_behind=float((p2pl[mk] < 0).mean()) if mk.any() else np.nan)
            for b in BODY_IDS:
                mk = nc & ~bnd & (F["body"] == b)
                tab[f"interior|{BNAME[b]}"] = dict(n=int(mk.sum()), frac_of_noncorr=float(mk.sum() / max(nc.sum(), 1)))
            Fo[rn] = tab
        E["F_noncorr"] = Fo

        # ---- G. body × 경계 기여
        Gb = {}
        rm = regions["product_val"]
        tot = stats(p2pl, p2s, rm)["trunc_sq_sum"]
        for b in BODY_IDS:
            mb = rm & (F["body"] == b)
            sb_, si_ = stats(p2pl, p2s, mb & bnd), stats(p2pl, p2s, mb & ~bnd)
            Gb[BNAME[b]] = dict(boundary=sb_, interior=si_,
                                boundary_share_of_total=sb_.get("trunc_sq_sum", 0) / tot,
                                interior_share_of_total=si_.get("trunc_sq_sum", 0) / tot)
        E["G_body"] = Gb

        # ---- H. 부호 프로파일 (상면, 경계 거리 × 유형) dev/val 일관성 → 계통(재현) 여부
        H = {}
        top = ori == "top"
        for b in BODY_IDS:
            mb = (F["body"] == b) & top & corr
            rows = {}
            for t_i, t in enumerate(TYPES):
                for lo, hi in zip(DBINS[:-1], DBINS[1:]):
                    sel = mb & ((d_min >= lo) & (d_min < hi)) & ((ntype == t) if lo < BND_MM else True)
                    key = f"{t}|{lo:g}-{hi:g}" if lo < BND_MM else f"interior|{lo:g}-{hi:g}"
                    if key in rows:
                        continue
                    nd, nv = (sel & (split == 0)).sum(), (sel & (split == 1)).sum()
                    if nd >= 30 and nv >= 30:
                        rows[key] = dict(n_dev=int(nd), n_val=int(nv), mean_dev=float(p2pl[sel & (split == 0)].mean()),
                                         mean_val=float(p2pl[sel & (split == 1)].mean()))
            md = np.array([v["mean_dev"] for v in rows.values()])
            mv = np.array([v["mean_val"] for v in rows.values()])
            H[BNAME[b]] = dict(rows=rows, pearson_dev_val=float(np.corrcoef(md, mv)[0, 1]) if len(md) > 2 else np.nan,
                               rms_profile_val=float(np.sqrt(np.mean(mv ** 2))) if len(mv) else np.nan)
        E["H_signed_profile_top"] = H

        # ---- I. CAD 미사용 2차곡면 거칠기 vs CAD 잔차 국소 변동 (같은 라벨×face, r=0.6 mm, 모든 face)
        I_ = quadric_compare(P0[idx], p2pl, grp, corr, F["X"], radius=0.6 * SCALE)
        tabI = {}
        for rn, rm in (("product_val", regions["product_val"]), ("product_all", regions["product_all"])):
            for nm, mk0 in (("boundary", bnd), ("interior", ~bnd)):
                for t in (TYPES if nm == "boundary" else ("-",)):
                    for lo, hi in (((0, 0.5), (0.5, 1), (1, 2)) if nm == "boundary" else ((2, 4), (4, np.inf))):
                        mk = rm & mk0 & corr & np.isfinite(I_["noise_pcd"]) & (d_min >= lo) & (d_min < hi)
                        if nm == "boundary":
                            mk &= ntype == t
                        if mk.sum() < 50:
                            continue
                        tabI[f"{rn}|{nm}|{t}|{lo:g}-{hi:g}"] = dict(
                            n=int(mk.sum()), ms_pcd_quadric_resid=float(np.mean(I_["noise_pcd"][mk] ** 2)),
                            ms_res_minus_localmean=float(np.mean(I_["res_std"][mk] ** 2)),
                            ms_res_minus_localquadric=float(np.mean(I_["res_quad"][mk] ** 2)),
                            ms_res_total=float(np.mean(p2pl[mk] ** 2)))
        E["I_quadric_noise_vs_residual_r0.6"] = tabI

        # ---- J. 반사실 추정 (추정치, 정합 결과 아님): 경계 부분집합의 통계를 다른 부분집합 통계로 치환했을 때 전체 지표
        def pooled(parts_):
            n = sum(p["n"] for p in parts_)
            nc = sum(p["n"] * p["ratio"] for p in parts_)
            ss = sum(p["n"] * p["ratio"] * p["rmse"] ** 2 for p in parts_)
            return dict(ratio=nc / n, rmse=float(np.sqrt(ss / nc)))

        J = {}
        for rn in ("product_val", "rim_val"):
            rm = regions[rn]
            base_parts, cf_miss, cf_all_bnd, cf_hf = [], [], [], []
            ref_int = stats(p2pl, p2s, rm & ~bnd) if (rm & ~bnd).sum() > 500 else stats(p2pl, p2s, regions["product_val"] & ~bnd)
            for lo, hi in ((0, 0.5), (0.5, 1), (1, 2)):
                for t in ("miss", "fg", "flush"):
                    s = stats(p2pl, p2s, rm & bnd & (ntype == t) & (d_min >= lo) & (d_min < hi))
                    if not s.get("n"):
                        continue
                    base_parts.append(s)
                    if t == "miss":  # 그림자 경계 → 같은 거리 fg 경계 통계 (반대편에서 조명된 경우 가정)
                        sf = stats(p2pl, p2s, regions["product_val"] & bnd & (ntype == "fg") & (d_min >= lo) & (d_min < hi))
                        cf_miss.append(dict(n=s["n"], ratio=sf["ratio"], rmse=sf["rmse"]))
                    else:
                        cf_miss.append(s)
                    cf_all_bnd.append(dict(n=s["n"], ratio=ref_int["ratio"], rmse=ref_int["rmse"]))
                    # 1 mm 이하 고주파 초과분만 내부 수준으로 (대응점 MSE 에서 국소편차 초과분 제거)
                    mk = rm & bnd & (ntype == t) & (d_min >= lo) & (d_min < hi) & okd
                    hf_ex = max(float(np.mean((p2pl[mk] - lm[mk]) ** 2)) - Dd["product_val"]["interior"]["ms_local_dev"], 0.0) if mk.any() else 0.0
                    cf_hf.append(dict(n=s["n"], ratio=s["ratio"], rmse=float(np.sqrt(max(s["rmse"] ** 2 - hf_ex, 1e-12)))))
            ip = stats(p2pl, p2s, rm & ~bnd)
            rest = [ip] if ip.get("n") else []
            J[rn] = dict(current=pooled(base_parts + rest), shadow_edges_as_lit_edges=pooled(cf_miss + rest),
                         boundary_highfreq_excess_removed=pooled(cf_hf + rest),
                         all_boundary_as_interior=pooled(cf_all_bnd + rest),
                         note="추정치. 경계 부분집합 통계를 치환한 산술 결과이며 실제 정합·촬영 결과가 아니다.")
        E["J_counterfactual_estimates"] = J
        summary["exps"][exp] = E
        if exp == "Y3":
            np.savez_compressed(OUT / "features_Y3.npz", idx=idx, body=F["body"].astype(np.int8), X=F["X"].astype(np.float32),
                                n=F["n"].astype(np.float32), p2pl=p2pl.astype(np.float32), p2s=p2s.astype(np.float32),
                                face=g_face, stype=F["stype"], cos_inc=F["cos_inc"].astype(np.float32),
                                n_up=F["n_up"].astype(np.float32), d_bnd=d_bnd.astype(np.float32),
                                d_min=d_min.astype(np.float32), ntype=PB["nearest"][idx].astype(np.int8),
                                d_crease=d_crease.astype(np.float32), curv05=curv05.astype(np.float32),
                                rough_raw=rough["raw"].astype(np.float32), rough_guided=rough["guided1.0"].astype(np.float32),
                                local_mean=lm.astype(np.float32), split=split, rim=rim,
                                face_offset_dev=apply_offset(g_face, tf).astype(np.float32),
                                **{f"d_{t}": d_t[t].astype(np.float32) for t in TYPES})
        print(exp, "done", f"{time.time() - t0:.0f}s")
    summary["runtime_s"] = time.time() - t0
    save_json(summary, OUT / "summary.json")
    print("saved", OUT / "summary.json")


def plot():
    """summary.json → fig_boundary_cause.png (Y3, product val)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in ("AppleGothic", "Apple SD Gothic Neo", "NanumGothic"):
        if any(f == x.name for x in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = f
            break
    plt.rcParams["axes.unicode_minus"] = False
    S = json.loads((OUT / "summary.json").read_text())
    E = S["exps"]["Y3"]
    A = E["A_type_x_distance"]["product_val"]
    col = {"miss": "#2a78d6", "fg": "#eb6834", "flush": "#1baf7a"}
    mk = {"miss": "o", "fg": "s", "flush": "^"}
    lab = {"miss": "그림자(결측) 경계", "fg": "단차 경계(제품이 앞)", "flush": "라벨 경계(단차 없음)"}
    xb = [("0-0.5", 0.25), ("0.5-1", 0.75), ("1-2", 1.5)]
    interior = A["interior(d_bnd>=2)"]
    fig, ax = plt.subplots(1, 4, figsize=(22, 5.2))
    for k, (key, ttl, ref) in enumerate((("rmse", "대응점 p2pl RMSE (mm)", interior["rmse"]),
                                          ("ratio", "대응점 비율", interior["ratio"]),
                                          ("mean", "부호 평균 p2pl (mm, +: CAD 밖/위)", interior["mean"]))):
        a = ax[k]
        for t in ("miss", "fg", "flush"):
            y = [A[f"{t}|{b}"][key] for b, _ in xb]
            x = [c for _, c in xb]
            a.plot(x, y, color=col[t], lw=2, marker=mk[t], ms=8, label=lab[t])
            a.annotate(t, (x[-1], y[-1]), xytext=(6, {"miss": -6, "fg": 0, "flush": 6}[t]), textcoords="offset points", va="center", fontsize=10, color="#333333")
        a.axhline(ref, color="#888888", lw=1.2, ls="--")
        a.annotate("내부(≥2 mm)", (0.25, ref), xytext=(0, 4), textcoords="offset points", ha="left", fontsize=9, color="#555555")
        if key == "rmse":
            a.axhline(0.1, color="#222222", lw=0.8, ls=":")
            a.annotate("목표 0.1", (1.5, 0.1), xytext=(0, 4), textcoords="offset points", ha="right", fontsize=9, color="#222222")
        if key == "ratio":
            a.axhline(0.9, color="#222222", lw=0.8, ls=":")
        if key == "mean":
            a.axhline(0, color="#cccccc", lw=0.8)
        a.set_xticks([c for _, c in xb], [f"{b} mm" for b, _ in xb])
        a.set_xlabel("카메라 경계까지 거리")
        a.set_title(ttl, fontsize=11)
        a.grid(axis="y", color="#eeeeee")
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    ax[0].legend(loc="upper right", fontsize=9, frameon=False)
    B = E["B_factorial"]["product_val"]
    cells = [("camI|creaseFar>=1|any", "카메라 내부\nCAD 모서리\n≥1 mm"), ("camI|creaseNear<1|any", "카메라 내부\nCAD 모서리\n<1 mm"),
             ("camB|creaseFar>=1|any", "카메라 경계 <2 mm\nCAD 모서리\n≥1 mm"), ("camB|creaseNear<1|any", "카메라 경계 <2 mm\nCAD 모서리\n<1 mm")]
    a = ax[3]
    v = [B[c]["rmse"] for c, _ in cells]
    bars = a.bar(range(4), v, color="#2a78d6", width=0.6)
    for i, (c, _) in enumerate(cells):
        a.annotate(f"{B[c]['rmse']:.3f}\n비율 {B[c]['ratio']:.2f}\nn={B[c]['n']:,}", (i, v[i]), xytext=(0, 3),
                   textcoords="offset points", ha="center", fontsize=8.5, color="#333333")
    a.axhline(0.1, color="#222222", lw=0.8, ls=":")
    a.set_xticks(range(4), [l for _, l in cells], fontsize=8.5)
    a.set_ylim(0, max(v) * 1.3)
    a.set_title("요인 분해: 카메라 경계 × CAD 모서리 (RMSE mm)", fontsize=11)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
    fig.suptitle(f"경계 오차 원인 분해 — Y3, 제품 val, CAD {S['cad']} (재적합 없음)", fontsize=13)
    plt.tight_layout()
    plt.savefig(OUT / "fig_boundary_cause.png", dpi=110)
    plt.close()
    print("saved", OUT / "fig_boundary_cause.png")


if __name__ == "__main__":
    import sys
    plot() if sys.argv[1:] == ["plot"] else main()
