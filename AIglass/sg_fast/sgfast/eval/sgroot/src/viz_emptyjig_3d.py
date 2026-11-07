"""빈 지그 촬영(BEST1_jig_211343) 3D 검토 뷰어 (three.js 단일 HTML, 사용자 요청 2026-10-29).

목적: '부품은 실물 지그 정위치에 놓여 있는데 CAD 위치결정부가 실물보다 튀어나와 있어서, 알고리즘이 지그를 파고들었다고
오판했다'는 가설을 눈으로 확인한다. 좌표는 지그 기준 W (CAD 1028_1, Y-up, mm).
레이어
  - CAD 지그(설계, 평판) 메쉬. 색 = 빈 지그 실측면의 CAD 대비 법선 오프셋(측정점 p2pl 중앙값, 꼭짓점 0.5 mm 이웃).
    − = 실물 면이 CAD 보다 안쪽(= CAD 가 실물보다 튀어나옴), + = 실물이 더 나옴, 회색 = 미측정(수직 벽 등).
    모드: 'CAD 대비' / 'CAD + 빈 지그 휨 대비'(빈 지그 판 돔 3차 다항식을 해석적으로 뺀 값).
  - 빈 지그 측정 점군(T_jig_empty). 같은 오프셋 색. 위치결정부 묶음 주변 7 mm 는 원해상도, 나머지는 0.5 mm 복셀 1 점.
  - 부품 CAD: COVER_REAR(R12), 템플·SPK(R12 / R14) × v8·v7. 색 = 그 시리즈의 CAD 지그(휜 모델) 대비 침투 깊이
    (contact_rigid.ExactSD 정확 판정). 침투 > 0.12 mm 꼭짓점은 원해상도 점으로 따로 싣는다.
  - 부품 측정 점군: v8(원본 PCD)·v7 의 제품 라벨 점, 각 시리즈 T_jig 로 W 에. 위치결정부 주변 + 성긴 전체 표본.
  - 자석: 지그 판 자석(MAGNET_3X5:1–17) / 상부 클램프 자석(나머지 7개, 실물 지그에 없음).
  - 단면: 묶음 버튼 → 그 위치 수직 단면(클리핑) + 단면 ±0.15 mm 안 측정점만 표시.
입력: data/PCD/zig/BEST1_jig_211343.pcd, results/emptyjig_review/T_jig_empty.npz (없으면 segment.py 와 같은 절차로 정합해 저장),
      results/f001_v4 (CAD), results/f002_v{7,8}/{eval_sets,jig_warp}.npz, experiments_v{7,8}/{R12,R14}/transforms.npz, 원본 PCD.
출력: results/emptyjig_review/viewer3d_emptyjig.html, viewer_data_check.json
사용 (src 에서): SG_SERIES=v7 ../.venv/bin/python viz_emptyjig_3d.py [출력 폴더]
"""
from __future__ import annotations

import base64
import json
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from cad_io import load_cached
from common import ROOT, RESULTS, load_pcd, sha256
from contact_rigid import ExactSD, poly_terms
from icp import kernel_weights
from scene import CadScene, transform
from segment import BODIES, sensor_valid

PCD_EMPTY = ROOT / "data/PCD/zig/BEST1_jig_211343.pcd"
PCD_EMPTY_SHA = "29dcdb2ef2feed3fe3ce42e18f1d9032b02ed8689de67db341944f989dc76510"
SERIES = {"v8": dict(pcd=ROOT / "data/PCD/zivid_20261027_115940.pcd", label="v8 (기존 PCD)"),
          "v7": dict(pcd=ROOT / "data/PCD/E1_1028_1626.pcd", label="v7 (E1)")}
BODY_NAMES = {b: n for b, (n, _) in BODIES.items()}
TOL = 0.1
PEN_PT = 0.12            # mm: 원해상도 침투 점 (깊이 − TOL > 0.02 와 같은 기준)
R_FULL = 7.0             # mm: 묶음 주변 원해상도 반경 (X–Z)
VOX = 0.5                # mm: 나머지 점군 복셀
DEV_R = 0.5              # mm: CAD 지그 꼭짓점 오프셋 이웃 반경
TARGET = {"AG_COVER_REAR:1": 60000, "AG_TEMPLE_LOWER_LEFT:1": 22000, "AG_TEMPLE_LOWER_RIGHT:1": 22000,
          "L01603F-001:1": 8000, "L01603F-001:2": 8000}
TARGET_DEFAULT, TARGET_JIG, TARGET_MAG = 3000, 160000, 400
TEMPLATE = Path(__file__).with_name("viz_emptyjig_template.html")
R14_EXPS = ("R14b_contact_rigid_face", "R14_contact_rigid_TS")   # 면 표본까지 제약한 R14b 우선


def enc(a, dt):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dt).tobytes()).decode("ascii")


def q_um(a):
    """mm → µm int16 (NaN = −32768)."""
    out = np.full(len(a), -32768, np.int16)
    ok = np.isfinite(a)
    out[ok] = np.clip(np.round(a[ok] * 1000), -32000, 32000).astype(np.int16)
    return out


def decimate(V, T, target):
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(V, np.float64)), o3d.utility.Vector3iVector(np.asarray(T, np.int32)))
    m = m.merge_close_vertices(1e-4)
    if len(m.triangles) > target:
        m = m.simplify_quadric_decimation(int(target))
    m.remove_degenerate_triangles()
    m.remove_unreferenced_vertices()
    return np.asarray(m.vertices), np.asarray(m.triangles)


def register_empty(P, valid, parts):
    """segment.py 와 같은 절차: 높이맵 NCC 초기값 → 지그 Tukey ICP."""
    from align_init import jig_heightmap_init
    from icp import MeshTarget, icp
    tv = dict(np.load(RESULTS / "f001_v4" / "cad_topview_0.25.npz"))
    T0, _ = jig_heightmap_init(P, tv, res=1.0)
    full = CadScene(parts)
    r0 = full.closest(transform(T0, P))
    jig0 = (full.groups[r0["part"]] == "jig") & (r0["dist"] < 1.0) & valid
    Jidx = np.random.default_rng(0).choice(np.nonzero(jig0)[0], min(80000, int(jig0.sum())), replace=False)
    T, _ = icp(P[Jidx], MeshTarget(CadScene(parts, groups=("jig",))), T0, mode="p2pl", d_schedule=[(1.0, 40), (0.5, 60)],
               kernel="tukey", kparam=0.3)
    return T


def fit_warp(Y, SJ, deg=3):
    """jig_warp.main 과 같은 적합(위 향한 면 n_y > 0.9, |r| < 0.6, Tukey 0.3 IRLS)을 빈 지그 측정점에 적용."""
    c = SJ.closest(Y)
    r = ((Y - c["q"]) * c["n"]).sum(1)
    up = (c["n"][:, 1] > 0.9) & (np.abs(r) < 0.6)
    X, R = Y[up], r[up]
    A = poly_terms(X[:, 0], X[:, 2], deg)
    coef = np.zeros(A.shape[1])
    for _ in range(20):
        w = kernel_weights(R - A @ coef, "tukey", 0.3)
        coef = np.linalg.lstsq(A * np.sqrt(w)[:, None], R * np.sqrt(w), rcond=None)[0]
    res = R - A @ coef
    xs, zs = np.meshgrid(np.linspace(-85, 85, 35), np.linspace(-115, 115, 47))
    fg = poly_terms(xs.ravel(), zs.ravel(), deg) @ coef
    return coef, dict(n=int(up.sum()), rmse_before=float(np.sqrt(np.mean(R ** 2))), rmse_after=float(np.sqrt(np.mean(res ** 2))),
                      p2v=float(fg.max() - fg.min()))


def clusters_from(Yv, depth, body, thr=0.2, link=1.0):
    """깊이 > thr 꼭짓점을 link mm 로 연결한 묶음 (중심·최대 깊이·개수)."""
    idx = np.nonzero(depth > thr)[0]
    if not len(idx):
        return []
    tr = cKDTree(Yv[idx])
    pairs = tr.query_pairs(link, output_type="ndarray")
    parent = np.arange(len(idx))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    roots = np.array([find(i) for i in range(len(idx))])
    out = []
    for r in np.unique(roots):
        m = idx[roots == r]
        j = m[np.argmax(depth[m])]
        out.append(dict(body=body, center=Yv[m].mean(0).tolist(), deepest=Yv[j].tolist(), depth=float(depth[j]), n=int(len(m))))
    return out


def main(out_dir=None):
    t0 = time.time()
    out = Path(out_dir) if out_dir else RESULTS / "emptyjig_review"
    out.mkdir(parents=True, exist_ok=True)
    assert sha256(PCD_EMPTY) == PCD_EMPTY_SHA, "빈 지그 PCD 해시 불일치"
    parts = load_cached(RESULTS / "f001_v4")
    jig = [p for p in parts if p["group"] == "jig"][0]
    SJ = CadScene(parts, groups=("jig",))
    SM = CadScene(parts, groups=("magnet",))
    check = {}

    # ---------------- 빈 지그 측정
    P = load_pcd(PCD_EMPTY)
    valid, _ = sensor_valid(P)
    tj = out / "T_jig_empty.npz"
    if tj.exists():
        T_e = np.load(tj)["T_jig"]
        check["T_jig_empty"] = "loaded"
    else:
        T_e = register_empty(P, valid, parts)
        np.savez(tj, T_jig=T_e)
        check["T_jig_empty"] = "computed"
    Y = transform(T_e, P[valid])
    cj = SJ.closest(Y)
    cm = SM.closest(Y)
    keep = np.minimum(cj["dist"], cm["dist"]) < 2.0
    Y, cjd, cmd = Y[keep], {k: v[keep] for k, v in cj.items()}, {k: v[keep] for k, v in cm.items()}
    is_mag = cmd["dist"] < cjd["dist"]
    dev_flat = cjd["p2pl"]
    coef_e, warp_info = fit_warp(Y[~is_mag], SJ)
    Yu = Y.copy()
    Yu[:, 1] -= poly_terms(Y[:, 0], Y[:, 2], 3) @ coef_e
    dev_warp = SJ.closest(Yu)["p2pl"]
    jr = dev_flat[(~is_mag) & (cjd["dist"] < 0.5)]
    check.update(empty_points_kept=int(len(Y)), empty_jig_resid_rmse=float(np.sqrt(np.mean(jr ** 2))), empty_warp=warp_info)
    print("빈 지그:", check, flush=True)

    # ---------------- 부품 자세·침투 (시리즈별 휜 CAD 지그, 정확 판정)
    body_parts = {b: [p for p in parts if p["name"] in BODIES[b][1]] for b in BODIES}
    body_V = {b: np.vstack([p["vertices"] for p in body_parts[b]]).astype(np.float64) for b in BODIES}
    poses, pen_pts, clusters, series_info = {}, [], [], {}
    for s in SERIES:
        E = np.load(RESULTS / f"f002_{s}" / "eval_sets.npz")
        wz = np.load(RESULTS / f"f002_{s}" / "jig_warp.npz")
        SW = ExactSD([(jig["vertices"], jig["triangles"])], wz["coef"], int(wz["degree"]), name=f"지그({s}, 휜)")
        T_jig = E["T_jig"]
        series_info[s] = dict(T_jig=T_jig, E=E)
        r14 = next((e for e in R14_EXPS if (RESULTS / f"experiments_{s}" / e / "transforms.npz").exists()), None)
        series_info[s]["r14"] = r14
        for exp, tag in (("R12_piecewise_tukey_multistart", "R12"), (r14, "R14")):
            f = RESULTS / f"experiments_{s}" / exp / "transforms.npz" if exp else None
            if f is None or not f.exists():
                continue
            Tz = np.load(f)
            for b in BODIES:
                if b == 1 and tag == "R14":
                    continue                       # COVER_REAR 는 R14 에서도 R12 와 같음
                G = T_jig @ np.linalg.inv(Tz[f"T_WC_body{b}"])
                Yv = transform(G, body_V[b])
                sd, _, _ = SW.query(Yv, parity_max=3.0)
                depth = np.maximum(0.0, -sd)
                key = f"{s}_{tag}_{b}"
                poses[key] = dict(series=s, pose=tag, body=b, G=G, depth=depth)
                sel = np.nonzero(depth > PEN_PT)[0]
                pen_pts.append((key, Yv[sel], depth[sel]))
                if tag == "R12":
                    clusters += [dict(c, series=s) for c in clusters_from(Yv, depth, b)]
                check[f"max_depth_{key}"] = float(depth.max())
        print(f"{s}: 자세·침투 완료 ({time.time() - t0:.0f}s)", flush=True)

    # 묶음: 시리즈를 합쳐 4 mm 안이면 같은 위치로
    clusters.sort(key=lambda c: -c["depth"])
    merged = []
    for c in clusters:
        if c["depth"] < 0.2 or c["n"] < 3:
            continue
        for m in merged:
            if np.linalg.norm(np.array(m["center"]) - np.array(c["center"])) < 4.0 and m["body"] == c["body"]:
                m["depth_by_series"].setdefault(c["series"], c["depth"])
                break
        else:
            merged.append(dict(body=c["body"], center=c["center"], deepest=c["deepest"], depth_by_series={c["series"]: c["depth"]}))
    merged = merged[:16]
    # 단면 방향: 가장 깊은 꼭짓점의 지그 법선(첫 시리즈)으로 결정
    sw0 = ExactSD([(jig["vertices"], jig["triangles"])], None, 0, name="지그(평판)")
    for m in merged:
        _, g, _ = sw0.query(np.array([m["deepest"]]))
        n = g[0] / max(np.linalg.norm(g[0]), 1e-9)
        h = np.array([n[0], 0.0, n[2]])
        if np.linalg.norm(h) < 0.3:                # 윗면 접촉 → X 법선 단면(측면 형상) 기본
            plane_n = [1.0, 0.0, 0.0]
        else:
            h /= np.linalg.norm(h)
            plane_n = np.cross(h, [0, 1, 0]).tolist()  # 벽 법선과 Y 를 포함하는 수직 단면
        m.update(jig_normal=n.round(3).tolist(), plane_normal=plane_n,
                 name=f"{BODY_NAMES[m['body']]} ({m['center'][0]:.0f}, {m['center'][1]:.0f}, {m['center'][2]:.0f})")
    centers = np.array([m["center"] for m in merged]) if merged else np.zeros((0, 3))

    # ---------------- 점군 표본: 묶음 주변 원해상도 + 나머지 복셀
    def sample(Yp, r_full=R_FULL, vox=VOX, seed=0):
        near = np.zeros(len(Yp), bool)
        if len(centers):
            d, _ = cKDTree(centers[:, [0, 2]]).query(Yp[:, [0, 2]])
            near = d < r_full
        key = np.floor(Yp[~near] / vox).astype(np.int64)
        _, first = np.unique(key, axis=0, return_index=True)
        far_idx = np.nonzero(~near)[0][first]
        return np.sort(np.r_[np.nonzero(near)[0], far_idx])
    ei = sample(Y)
    check["empty_points_shown"] = int(len(ei))

    prod_pts = []
    for s, info in series_info.items():
        Pp = load_pcd(SERIES[s]["pcd"])
        E = info["E"]
        m = (E["label"] >= 1) & E["valid"]
        Yp = transform(info["T_jig"], Pp[m])
        bi = E["label"][m]
        si = sample(Yp, r_full=10.0, vox=1.0)
        prod_pts.append(dict(series=s, P=enc(Yp[si], np.float32), body=enc(bi[si], np.uint8), n=int(len(si))))
        check[f"product_points_{s}"] = int(len(si))

    # ---------------- CAD 지그 메쉬 + 꼭짓점 오프셋
    Vj, Tj = decimate(jig["vertices"], jig["triangles"], TARGET_JIG)
    qj = cjd["q"][~is_mag]
    okq = cjd["dist"][~is_mag] < 0.6
    tr = cKDTree(qj[okq])
    dvf, dvw = dev_flat[~is_mag][okq], dev_warp[~is_mag][okq]
    nb = tr.query_ball_point(Vj, DEV_R)
    vf = np.array([np.median(dvf[i]) if len(i) >= 3 else np.nan for i in nb])
    vw = np.array([np.median(dvw[i]) if len(i) >= 3 else np.nan for i in nb])
    check["jig_mesh"] = dict(nv=int(len(Vj)), nt=int(len(Tj)), measured_vertex_frac=float(np.isfinite(vf).mean()))

    # ---------------- 부품 메쉬(단순화) + 자세별 꼭짓점 깊이
    bodies_out = []
    for b in BODIES:
        off = 0
        offs = []
        for p in body_parts[b]:
            offs.append(off)
            off += len(p["vertices"])
        for k, p in enumerate(body_parts[b]):
            Vd, Td = decimate(p["vertices"], p["triangles"], TARGET.get(p["name"], TARGET_DEFAULT))
            nn = cKDTree(p["vertices"]).query(Vd)[1] + offs[k]
            dep = {key: enc(q_um(v["depth"][nn]), np.int16) for key, v in poses.items() if v["body"] == b}
            bodies_out.append(dict(body=b, name=p["name"], V=enc(Vd, np.float32), F=enc(Td, np.uint32), nv=int(len(Vd)), nt=int(len(Td)),
                                   depth=dep))
    pose_out = {key: dict(series=v["series"], pose=v["pose"], body=v["body"], G=v["G"].ravel().tolist(),
                          max_depth=float(v["depth"].max()), n_over=int((v["depth"] - TOL > 0.02).sum())) for key, v in poses.items()}
    pen_out = [dict(key=k, P=enc(Pk, np.float32), d=enc(q_um(dk), np.int16), n=int(len(Pk))) for k, Pk, dk in pen_pts if len(Pk)]

    mags = []
    for p in [p for p in parts if p["group"] == "magnet"]:
        Vd, Td = decimate(p["vertices"], p["triangles"], TARGET_MAG)
        nm = p["name"]
        try:
            k = int(nm.split(":")[-1])
        except ValueError:
            k = 99
        jig_mag = nm.startswith("MAGNET_3X5:") and "미러" not in nm and k <= 17
        mags.append(dict(name=nm, kind="jig" if jig_mag else "clamp", V=enc(Vd, np.float32), F=enc(Td, np.uint32), nv=int(len(Vd)), nt=int(len(Td))))

    data = dict(
        meta=dict(created=time.strftime("%Y-%m-%d %H:%M"), pcd=str(PCD_EMPTY.relative_to(ROOT)), pcd_sha256=PCD_EMPTY_SHA, tol=TOL,
                  empty_resid_rmse=check["empty_jig_resid_rmse"], empty_warp_p2v=warp_info["p2v"],
                  warp_p2v_series={s: float(json.loads((RESULTS / f"f002_{s}" / "jig_warp.json").read_text())["warp_range_mm"]["p2v"])
                                   for s in SERIES if (RESULTS / f"f002_{s}" / "jig_warp.json").exists()},
                  series_label={s: SERIES[s]["label"] for s in SERIES}, body_names=BODY_NAMES,
                  r14_exp={s: series_info[s].get("r14") for s in SERIES}),
        jig=dict(V=enc(Vj, np.float32), F=enc(Tj, np.uint32), nv=int(len(Vj)), nt=int(len(Tj)), dev_flat=enc(q_um(vf), np.int16),
                 dev_warp=enc(q_um(vw), np.int16)),
        empty=dict(P=enc(Y[ei], np.float32), dev_flat=enc(q_um(dev_flat[ei]), np.int16), dev_warp=enc(q_um(dev_warp[ei]), np.int16),
                   mag=enc(is_mag[ei].astype(np.uint8), np.uint8), n=int(len(ei))),
        bodies=bodies_out, poses=pose_out, pen=pen_out, product=prod_pts, magnets=mags, clusters=merged)
    html = TEMPLATE.read_text().replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    (out / "viewer3d_emptyjig.html").write_text(html)
    check["clusters"] = [dict(name=m["name"], depth=m["depth_by_series"]) for m in merged]
    check["html_mb"] = round(len(html) / 1e6, 2)
    check["time_s"] = round(time.time() - t0, 1)
    (out / "viewer_data_check.json").write_text(json.dumps(check, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(check, ensure_ascii=False, indent=1, default=float)[:4000])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
