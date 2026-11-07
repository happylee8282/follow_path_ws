"""휨 정합 결과 3D 뷰어 (three.js 단일 HTML): 기존 CAD(설계 위치) vs 보정 CAD(강체 자세 + 휨), 측정 점군, 휜 지그.

좌표: 지그 기준 W (CAD 1028_1, Y-up, mm). 측정점 = T_jig·p, body 실제 위치 = G_b·v, G_b = T_jig·T_WC_b⁻¹
(본딩 경로 A안의 M_b 와 같은 변환). 기존 CAD = 설계 위치 v 그대로, 강체만 = G_b·v, 보정 CAD = G_b·(v + d(v)).
침투(휜 지그, TOL 0.1 mm)·변형률(shape_metrics 와 같은 변 길이 변화율, 꼭짓점별 인접 변 최대)·변위는 원본 해상도에서 계산하고,
표시 메쉬는 quadric 단순화 후 최근접 원본 꼭짓점 값을 옮긴다. 침투가 남은 꼭짓점·뒤집힌 삼각형은 원본 해상도 그대로 점으로 싣는다.
점군은 원본 PCD(raw) 좌표, 오차는 같은 변환·변형으로 다시 계산 (record 의 metrics_rawpcd 와 같은 정의, 생성 시 대조).
사용 (src 에서): SG_SERIES=v8 SG_PCD_FILTER=guided1.0 ../.venv/bin/python viz_3d_html.py <EXP_ID> [R12_EXP] [Y3_EXP]
출력: EXP_DIR/<EXP_ID>/viewer3d.html
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from cad_io import load_cached
from common import PCD_FILTER, RESULTS, SERIES, load_pcd, rdir
from evaluate import TAU, load_sets, residuals
from expt import BODY_NAMES, EXP_DIR
from jig_warp import poly_terms, signed_distance, warped_jig_scene
from nonrigid import DeformableBody
from scene import CAD_CACHE, CadScene, transform
from segment import BODIES

TOL = 0.1                      # mm: 비침투 허용 (nonpen_nonrigid, penetration_report 와 같음)
EXC_MIN = 0.02                 # mm: '침투 남음' 판정
TARGET_TRIS = {"AG_COVER_REAR:1": 60000, "AG_TEMPLE_LOWER_LEFT:1": 25000, "AG_TEMPLE_LOWER_RIGHT:1": 25000,
               "L01603F-001:1": 12000, "L01603F-001:2": 12000}
TARGET_DEFAULT = 4000
TARGET_JIG = 50000
TARGET_MAGNET = 600
N_JIG_PTS = 60000
TEMPLATE = Path(__file__).with_name("viz_3d_template.html")


def enc(a, dt):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dt).tobytes()).decode("ascii")


def _n_boundary_edges(T):
    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    return int((cnt == 1).sum())


def decimate(V, T, target):
    """quadric 단순화. 단순화가 새 구멍(경계 변 증가)을 만들면 목표 삼각형 수를 1.3 배씩 늘려 다시 (최대 4 회)."""
    m0 = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V.astype(np.float64)), o3d.utility.Vector3iVector(T.astype(np.int32)))
    m0 = m0.merge_close_vertices(1e-4)            # STEP 면 경계의 중복 꼭짓점을 합쳐 단순화 시 틈이 벌어지지 않게
    nb0 = _n_boundary_edges(np.asarray(m0.triangles))
    for k in range(5):
        m = o3d.geometry.TriangleMesh(m0)
        if len(m.triangles) > target:
            m = m.simplify_quadric_decimation(int(target))
        m.remove_degenerate_triangles(); m.remove_unreferenced_vertices()
        if _n_boundary_edges(np.asarray(m.triangles)) <= nb0 or len(m.triangles) >= len(m0.triangles):
            break
        target *= 1.3
    return np.asarray(m.vertices), np.asarray(m.triangles)


def vertex_strain_flip(V0, V, T, min_alt=0.02):
    """shape_metrics 와 같은 변 길이 변화율(정상 삼각형, 최소 고도 ≥ min_alt)을 꼭짓점별 최대로 모은 값, 법선 반전 삼각형,
    p99 용 정상 삼각형의 모든 변 변화율(shape_metrics 의 strain_p99 와 같은 집합)."""
    E0 = [V0[T[:, (i + 1) % 3]] - V0[T[:, i]] for i in range(3)]
    E1 = [V[T[:, (i + 1) % 3]] - V[T[:, i]] for i in range(3)]
    l0 = np.stack([np.linalg.norm(e, axis=1) for e in E0], 1)
    l1 = np.stack([np.linalg.norm(e, axis=1) for e in E1], 1)
    n0 = np.cross(E0[0], -E0[2]); n1 = np.cross(E1[0], -E1[2])
    area = np.linalg.norm(n0, axis=1) / 2
    good = 2 * area / np.maximum(l0.max(1), 1e-12) >= min_alt
    se = np.abs(l1 / np.maximum(l0, 1e-12) - 1)
    vs = np.full(len(V0), np.nan)
    stg = se[good].max(1)
    for i in range(3):
        np.fmax.at(vs, T[good, i], stg)   # 정상 삼각형만 (sliver 만 닿은 꼭짓점 = NaN, 뷰어에서 회색)
    flip = good & ((n0 * n1).sum(1) <= 0)
    return vs, flip, se[good].ravel()


def method_name(e):
    r = json.loads((EXP_DIR / e / "record.json").read_text())
    mode = r.get("params", {}).get("constraint_mode")
    if e.startswith("Y3NP"):
        return {"monotone": "R12+Y3NP (휨이 지그를 더 파고들지 않게)", "strict": "R12+Y3NP (침투 전부 밀어냄)"}.get(mode or "strict")
    return e


def metric_row(m):
    return dict(rmse=m["rmse_p2pl"], ratio=m["ratio"], rms_all=m["rmse_p2pl_all"], max=m["max_p2s_all"])


def main(exp, r12_exp="R12_piecewise_tukey_multistart", y3_exp="Y3_fixedsel_v4", *extra):
    d = EXP_DIR / exp
    rec = json.loads((d / "record.json").read_text())
    Tz = np.load(d / "transforms.npz")
    Dz = np.load(d / "deformed_vertices.npz")
    sets = load_sets()
    T_jig = sets["T_jig"]
    cad = load_cached(CAD_CACHE)
    wz = np.load(rdir("f002") / "jig_warp.npz")
    coef, deg = wz["coef"], int(wz["degree"])
    JW = warped_jig_scene(cad, coef, deg)

    def excess(Y):
        return np.maximum(0.0, -signed_distance(JW, Y)[0] - TOL)

    parts_out, pen_pts, flip_pts, markers, scenes, body_T, check = [], [], [], [], {}, {}, {}
    for b in (1, 2, 3, 4, 5):
        Tb = Tz[f"T_WC_body{b}"]; body_T[b] = Tb
        G = T_jig @ np.linalg.inv(Tb)
        parts_b = [p for p in cad if p["name"] in BODIES[b][1]]
        db = DeformableBody(parts_b)
        db.V = np.vstack([Dz[f"V_body{b}_part{k}"] for k in range(len(parts_b))])
        scenes[b] = db.scene()
        Dfull = db.V - db.V0
        vstrain, flip, st_good = vertex_strain_flip(db.V0, db.V, db.T)
        exc_c = excess(transform(G, db.V)); exc_r = excess(transform(G, db.V0))
        shift = np.linalg.norm(transform(G, db.V) - db.V0, axis=1)
        check[BODY_NAMES[b]] = dict(max_disp=float(np.linalg.norm(Dfull, axis=1).max()), strain_p99=float(np.percentile(st_good, 99)),
                                    flipped=int(flip.sum()), n_exc_after=int((exc_c > EXC_MIN).sum()), max_exc_after=float(exc_c.max()),
                                    n_exc_rigid=int((exc_r > EXC_MIN).sum()), max_exc_rigid=float(exc_r.max()))
        Gl = G.ravel().tolist()
        for k, p in enumerate(parts_b):
            o0, o1 = db.offs[k], db.offs[k + 1]
            V0p = db.V0[o0:o1]
            Vd, Td = decimate(V0p, p["triangles"], TARGET_TRIS.get(p["name"], TARGET_DEFAULT))
            nn = cKDTree(V0p).query(Vd)[1] + o0
            fin = np.nonzero(np.isfinite(vstrain[o0:o1]))[0]
            nn_s = (fin[cKDTree(V0p[fin]).query(Vd)[1]] + o0) if len(fin) else nn
            parts_out.append(dict(body=b, name=p["name"], G=Gl, V0=enc(Vd, np.float32), D=enc(Dfull[nn], np.float32),
                                  F=enc(Td, np.uint32), strain=enc(vstrain[nn_s], np.float32), exc=enc(exc_c[nn], np.float32),
                                  excR=enc(exc_r[nn], np.float32), shift=enc(shift[nn], np.float32), nv=len(Vd), nt=len(Td)))
        sel = np.nonzero(exc_c > EXC_MIN)[0]
        for i in sel:
            pen_pts.append((b, *db.V0[i], *Dfull[i], exc_c[i]))
        fv = np.unique(db.T[flip].ravel())
        for i in fv:
            flip_pts.append((b, *db.V0[i], *Dfull[i]))
        j = int(np.argmax(np.linalg.norm(Dfull, axis=1)))
        markers.append(dict(kind="deform", body=b, label=f"{BODY_NAMES[b]} 최대 휨 변위", value=float(np.linalg.norm(Dfull[j])), unit="mm",
                            v0=db.V0[j].tolist(), d=Dfull[j].tolist(), G=Gl))
        if exc_c.max() > EXC_MIN:
            j = int(np.argmax(exc_c))
            markers.append(dict(kind="excess", body=b, label=f"{BODY_NAMES[b]} 남은 최대 침투", value=float(exc_c.max()), unit="mm",
                                v0=db.V0[j].tolist(), d=Dfull[j].tolist(), G=Gl))
        print(f"{BODY_NAMES[b]}: {check[BODY_NAMES[b]]}", flush=True)

    # 측정 점군 (원본 PCD) — 같은 변환·변형으로 오차 재계산, record 의 metrics_rawpcd 와 대조
    Praw = load_pcd()
    R = residuals(Praw, sets, body_T, scenes)
    idx = R["idx"]
    corr = R["p2s"] <= TAU
    rm = rec["metrics_rawpcd"]["product_all"] if rec.get("metrics_rawpcd") else rec["metrics"]["product_all"]
    re_rmse, re_ratio, re_max = float(np.sqrt(np.mean(R["p2pl"][corr] ** 2))), float(corr.mean()), float(R["p2s"].max())
    assert abs(re_rmse - rm["rmse_p2pl"]) < 1e-4 and abs(re_ratio - rm["ratio"]) < 1e-4 and abs(re_max - rm["max_p2s_all"]) < 1e-4, \
        (re_rmse, re_ratio, re_max, rm)
    Xj = transform(T_jig, Praw[idx])
    for b in (1, 2, 3, 4, 5):
        m = np.nonzero(R["body"] == b)[0]
        k = m[np.argmax(R["p2s"][m])]
        markers.append(dict(kind="point", body=b, label=f"{BODY_NAMES[b]} 최대 오차 점", value=float(R["p2s"][k]), unit="mm", pos=Xj[k].tolist()))
    markers.sort(key=lambda mk: (mk["kind"] != "point", -mk["value"]))

    # 표시용 메쉬 단순화 오차: 측정점 → 단순화 보정 메쉬 거리 vs 원본 해상도 거리 (대응점)
    simp = {}
    for b in (1, 2, 3, 4, 5):
        G = T_jig @ np.linalg.inv(body_T[b])
        pb = [p for p in parts_out if p["body"] == b]
        Vs, Ts, off = [], [], 0
        for p in pb:
            V0d = np.frombuffer(base64.b64decode(p["V0"]), np.float32).reshape(-1, 3).astype(np.float64)
            Dd = np.frombuffer(base64.b64decode(p["D"]), np.float32).reshape(-1, 3)
            Vs.append(transform(G, V0d + Dd)); Ts.append(np.frombuffer(base64.b64decode(p["F"]), np.uint32).reshape(-1, 3) + off); off += len(V0d)
        sc = CadScene([dict(name="s", group="product", vertices=np.vstack(Vs), triangles=np.vstack(Ts), face_id=None, surf_type=None)],
                      groups=("product",))
        m = (R["body"] == b) & corr
        dd = sc.closest(Xj[m])["dist"]
        simp[BODY_NAMES[b]] = dict(median_abs_diff=float(np.median(np.abs(dd - R["p2s"][m]))), p95_abs_diff=float(np.percentile(np.abs(dd - R["p2s"][m]), 95)))
    print("표시 메쉬 단순화 오차:", simp, flush=True)

    # 지그 (설계 CAD + 휨 높이), 지그 측정점, 자석
    jig = [p for p in cad if p["group"] == "jig"][0]
    Vj, Tj = decimate(jig["vertices"], jig["triangles"], TARGET_JIG)
    wj = poly_terms(Vj[:, 0], Vj[:, 2], deg) @ coef
    lab, val = sets["label"], sets["valid"]
    rng = np.random.default_rng(0)
    jidx = np.nonzero((lab == 0) & val)[0]
    jidx = np.sort(rng.choice(jidx, min(N_JIG_PTS, len(jidx)), replace=False))
    mags = []
    E = np.load(rdir("f002") / "eval_sets.npz")
    if "magnet_names" in E:
        for nm, Tm in zip(E["magnet_names"], E["T_mag"]):
            p = [q for q in cad if q["name"] == str(nm)][0]
            Vm, Tmm = decimate(p["vertices"], p["triangles"], TARGET_MAGNET)
            mags.append(dict(name=str(nm), G=(T_jig @ np.linalg.inv(Tm)).ravel().tolist(), V=enc(Vm, np.float32), F=enc(Tmm, np.uint32)))
    midx = np.nonzero((lab == -2) & val)[0]

    def summary(e):
        r = json.loads((EXP_DIR / e / "record.json").read_text())
        mm = r.get("metrics_rawpcd") or r["metrics"]
        return {k: metric_row(mm[k]) for k in ("product_all", "product_val", "rim_all", "rim_val")}
    mm = rec.get("metrics_rawpcd") or rec["metrics"]
    per_body = {}
    for nm, v in rec["fit"]["per_body"].items():
        per_body[nm] = dict(metrics=metric_row(mm[f"body_{nm}"]), excess_before=v["excess_before"], excess_after=v["excess_after"],
                            shape=dict(max_disp=v["shape"]["max_disp_mm"], strain_p99=v["shape"]["strain_p99"],
                                       flipped=v["shape"]["flipped_triangles"]),
                            shape_ok=v["shape_ok"], iterations=v.get("iterations"), converged=v.get("converged_last_stage"),
                            mu_step=v.get("mu_step_final"), time_s=v["time_s"], cfg=v["cfg"], stiffness=v.get("stiffness"),
                            new_pen=v.get("new_penetration_by_bending"))
    pen = np.array(pen_pts, np.float64).reshape(-1, 8); flp = np.array(flip_pts, np.float64).reshape(-1, 7)
    data = dict(
        meta=dict(exp=exp, series=SERIES, mode=rec["params"].get("constraint_mode", "strict"),
                  title=f"{method_name(exp)} 정합 결과 3D", tab_title=f"{exp.split('_')[0]} 정합 3D", pcd_filter=PCD_FILTER, algorithm=rec["algorithm"], timestamp=rec["timestamp"],
                  tol=TOL, exc_min=EXC_MIN, tau=TAU, max_disp_limit=3.0, strain_limit=0.01, simplification=simp,
                  n_points=int(len(idx)), fit_time_s=rec["fit"]["time_s"]),
        tables=dict(methods=[dict(name="R12 강체", exp=r12_exp, m=summary(r12_exp)), dict(name="R12+Y3 (제약 없음)", exp=y3_exp, m=summary(y3_exp))]
                    + [dict(name=method_name(e), exp=e, m=summary(e)) for e in extra] + [dict(name=method_name(exp), exp=exp, m=summary(exp))],
                    per_body=per_body, check=check),
        parts=parts_out,
        pen=dict(n=len(pen), body=enc(pen[:, 0], np.int8), v0=enc(pen[:, 1:4], np.float32), d=enc(pen[:, 4:7], np.float32), e=enc(pen[:, 7], np.float32)),
        flip=dict(n=len(flp), body=enc(flp[:, 0], np.int8), v0=enc(flp[:, 1:4], np.float32), d=enc(flp[:, 4:7], np.float32)),
        points=dict(n=int(len(idx)), X=enc(Xj, np.float32), p2pl=enc(R["p2pl"], np.float32), p2s=enc(R["p2s"], np.float32),
                    body=enc(R["body"], np.int8), rim=enc(sets["rim"][idx], np.uint8)),
        jig=dict(V=enc(Vj, np.float32), F=enc(Tj, np.uint32), w=enc(wj, np.float32), nt=len(Tj)),
        jigpts=dict(n=len(jidx), X=enc(transform(T_jig, Praw[jidx]), np.float32)),
        magnets=mags, magpts=dict(n=len(midx), X=enc(transform(T_jig, Praw[midx]), np.float32)),
        markers=markers, bodies={str(b): BODY_NAMES[b] for b in (1, 2, 3, 4, 5)})
    html = TEMPLATE.read_text().replace("__VIEWER_DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    out = d / "viewer3d.html"
    out.write_text(html)
    print(f"저장: {out} ({out.stat().st_size / 1e6:.1f} MB), 표시 삼각형 {sum(p['nt'] for p in parts_out)} + 지그 {len(Tj)}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
