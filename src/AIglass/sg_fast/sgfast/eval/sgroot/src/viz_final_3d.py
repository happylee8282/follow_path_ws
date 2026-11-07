"""최종 정합 모델 3D 뷰어 (three.js 단일 HTML, 사용자 요청 2026-10-29).

최종 모델: COVER_REAR = R15(강체 + 두께 보존 들뜸 휨 + 지그 비침투, contact_lift.py), 템플·SPK = R14b(강체 + 지그 비침투,
contact_rigid.py). 비교용으로 R12(이전 최선 강체)와 설계 CAD(원래 위치)를 함께 싣는다. 좌표는 지그 기준 W (CAD 1028_1, Y-up, mm).
레이어 (v8·v7 전환)
  - 정합 결과(최종): body 실제 위치 G·(v + d), G = T_jig·T_WC⁻¹, d = COVER_REAR 들뜸(수직). 색 = 부품 / 지그 침투 깊이 / 설계 대비 이동 / 들뜸.
  - 설계 CAD: 원래 위치 v (반투명).  R12: G₁₂·v (반투명, 비교용).
  - PCD: 원본 촬영 점(제품 라벨 + 지그 일부)을 T_jig 로 W 에. 제품 점 색 = 최종 모델 대비 부호 오차(p2pl) / R12 대비 / 부품.
  - 지그: CAD 지그 + 그 시리즈의 휨 다항식(jig_warp.npz, 화면에서 적용). 자석은 지그 판 자석(:1–:17)만.
  - 침투: 깊이 > 0.12 mm 꼭짓점(최종, R12).  단면: 주요 접촉부 수직 단면 + 단면 ±0.15 mm 안 측정점.
입력: results/experiments_v{8,7}/{R12_piecewise_tukey_multistart, R15_lift_CR_h15_lb1}/ (+ deformed_vertices.npz, _lift_coef.npz),
      results/f002_v{8,7}/{eval_sets,jig_warp}.npz, results/f001_v4, 원본 PCD.
출력: results/final_review/viewer3d_final.html, viewer_final_check.json
사용 (src 에서): SG_SERIES=v7 ../.venv/bin/python viz_final_3d.py [출력 폴더]
  다른 시리즈: SG_VIEW_SERIES="v10:새 촬영 · v8 설정,v11:새 촬영 · v7 설정" (PCD 는 각 최종 record.json inputs 에서),
  SG_VIEW_METRICS=raw 이면 지표 표를 원본 PCD 기준(metrics_rawpcd, 필터 시리즈만 다름)으로 — 필터 유무가 다른 시리즈를 같은 점으로 비교.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from cad_io import load_cached
from common import ROOT, RESULTS, load_pcd
from contact_rigid import ExactSD
from scene import CadScene, transform
from segment import BODIES
from viz_emptyjig_3d import decimate, enc, q_um

SERIES = {"v8": dict(pcd=ROOT / "data/PCD/zivid_20261027_115940.pcd", label="v8 (기존 PCD, 10-27)"),
          "v7": dict(pcd=ROOT / "data/PCD/E1_1028_1626.pcd", label="v7 (E1, 10-28)")}
R12 = "R12_piecewise_tukey_multistart"
FINAL = "R15_lift_CR_h15_lb1"
if os.environ.get("SG_VIEW_SERIES"):
    SERIES = {}
    for item in os.environ["SG_VIEW_SERIES"].split(","):
        s, _, lab = item.strip().partition(":")
        rec = json.loads((RESULTS / f"experiments_{s}" / FINAL / "record.json").read_text())
        SERIES[s] = dict(pcd=ROOT / rec["inputs"]["pcd"], label=lab or s)
RAW_METRICS = os.environ.get("SG_VIEW_METRICS") == "raw"
BODY_NAMES = {b: n for b, (n, _) in BODIES.items()}
TARGET = {"AG_COVER_REAR:1": 70000, "AG_TEMPLE_LOWER_LEFT:1": 24000, "AG_TEMPLE_LOWER_RIGHT:1": 24000,
          "L01603F-001:1": 8000, "L01603F-001:2": 8000}
TARGET_DEFAULT, TARGET_JIG, TARGET_MAG = 3000, 120000, 300
N_JIG_PTS = 70000
PEN_PT = 0.12
TEMPLATE = Path(__file__).with_name("viz_final_template.html")
SECTIONS = [  # (이름, 중심 W, 단면 법선)  — 주요 접촉부
    ("COVER_REAR 오른끝 탭", (67.2, 17.3, -75.0), (1, 0, 0)), ("COVER_REAR 왼끝 탭", (-67.6, 16.5, -75.5), (1, 0, 0)),
    ("COVER_REAR 왼 코받침 팔", (-14.5, 23.5, -50.5), (0, 0, 1)), ("COVER_REAR 오른 코받침 팔", (14.0, 23.9, -50.6), (0, 0, 1)),
    ("COVER_REAR 브리지", (-1.0, 29.9, -66.0), (1, 0, 0)), ("TEMPLE_L 경첩", (-47.0, 24.2, -48.5), (1, 0, 0)),
    ("TEMPLE_R 경첩", (47.3, 24.2, -48.3), (1, 0, 0)), ("SPK_L 받침", (-22.6, 30.0, 6.9), (1, 0, 0)),
    ("SPK_R 받침", (22.6, 30.0, 7.1), (1, 0, 0))]


def lift_basis(npz):
    from nonrigid import FFD2D
    z = np.load(npz)
    f = FFD2D((0, 1), (0, 1), float(z["h"]))
    f.x0, f.z0, f.nx, f.nz = float(z["x0"]), float(z["z0"]), int(z["nx"]), int(z["nz"])
    f.n = f.nx * f.nz
    return f, z["c"]


def metrics_rows(rec):
    m = rec["metrics_rawpcd"] if RAW_METRICS and rec.get("metrics_rawpcd") else rec["metrics"]
    keys = ("product_all", "product_val", "rim_all", "rim_val", "body_COVER_REAR", "body_TEMPLE_L", "body_TEMPLE_R", "body_SPK_R", "body_SPK_L")
    return {k: dict(rmse=m[k]["rmse_p2pl"], rms=m[k].get("rmse_p2pl_all"), ratio=m[k]["ratio"], max=m[k]["max_p2s_all"]) for k in keys if k in m}


def main(out_dir=None):
    t0 = time.time()
    out = Path(out_dir) if out_dir else RESULTS / "final_review"
    out.mkdir(parents=True, exist_ok=True)
    parts = load_cached(RESULTS / "f001_v4")
    jig = [p for p in parts if p["group"] == "jig"][0]
    body_parts = {b: [p for p in parts if p["name"] in BODIES[b][1]] for b in BODIES}
    body_V = {b: np.vstack([p["vertices"] for p in body_parts[b]]).astype(np.float64) for b in BODIES}
    check = {}

    # ---------- 공용 메쉬 (설계 좌표, 단순화)
    meshes = []
    for b in BODIES:
        off = 0
        for p in body_parts[b]:
            Vd, Td = decimate(p["vertices"], p["triangles"], TARGET.get(p["name"], TARGET_DEFAULT))
            nn = cKDTree(p["vertices"]).query(Vd)[1] + off
            meshes.append(dict(body=b, name=p["name"], Vd=Vd, Td=Td, nn=nn))
            off += len(p["vertices"])
    Vj, Tj = decimate(jig["vertices"], jig["triangles"], TARGET_JIG)
    mags = []
    for p in [p for p in parts if p["group"] == "magnet"]:
        nm = p["name"]
        try:
            k = int(nm.split(":")[-1])
        except ValueError:
            k = 99
        if nm.startswith("MAGNET_3X5:") and "미러" not in nm and k <= 17:      # 지그 판 자석만 (상부 클램프 자석은 실물 지그에 없음)
            Vd, Td = decimate(p["vertices"], p["triangles"], TARGET_MAG)
            mags.append(dict(name=nm, V=enc(Vd, np.float32), F=enc(Td, np.uint32), nv=int(len(Vd)), nt=int(len(Td))))

    series_out = {}
    for s, sinfo in SERIES.items():
        E = np.load(RESULTS / f"f002_{s}" / "eval_sets.npz")
        wz = np.load(RESULTS / f"f002_{s}" / "jig_warp.npz")
        T_jig, lab, val = E["T_jig"], E["label"], E["valid"]
        SW = ExactSD([(jig["vertices"], jig["triangles"])], wz["coef"], int(wz["degree"]), name=f"지그({s})")
        d_fin = RESULTS / f"experiments_{s}" / FINAL
        Tf, T12 = np.load(d_fin / "transforms.npz"), np.load(RESULTS / f"experiments_{s}" / R12 / "transforms.npz")
        Vdef1 = np.load(d_fin / "deformed_vertices.npz")["V_body1_part0"]
        ffd, coef = lift_basis(RESULTS / f"experiments_{s}" / f"{FINAL}_lift_coef.npz")
        rec_f = json.loads((d_fin / "record.json").read_text())
        rec_12 = json.loads((RESULTS / f"experiments_{s}" / R12 / "record.json").read_text())
        rec_14 = json.loads((RESULTS / f"experiments_{s}" / "R14b_contact_rigid_face" / "record.json").read_text())

        poses, pen, pen_tab = {}, [], {}
        body_scene_f, body_scene_12 = {}, {}
        for b in BODIES:
            Vd_full = Vdef1 if b == 1 else body_V[b]
            Gf = T_jig @ np.linalg.inv(Tf[f"T_WC_body{b}"])
            G12 = T_jig @ np.linalg.inv(T12[f"T_WC_body{b}"])
            Yf, Y12 = transform(Gf, Vd_full), transform(G12, body_V[b])
            sf, _, _ = SW.query(Yf, parity_max=3.0)
            s12, _, _ = SW.query(Y12, parity_max=3.0)
            df, d12 = np.maximum(0, -sf), np.maximum(0, -s12)
            mv = np.linalg.norm(Yf - body_V[b], axis=1)                       # 설계 대비 이동 (변형 포함)
            poses[b] = dict(Gf=Gf, G12=G12, depth_f=df, depth_12=d12, move=mv)
            pen_tab[BODY_NAMES[b]] = dict(final=float(df.max()), r12=float(d12.max()))
            for tag, Y, d in (("final", Yf, df), ("r12", Y12, d12)):
                sel = np.nonzero(d > PEN_PT)[0]
                if len(sel) > 6000:
                    sel = sel[np.argsort(-d[sel])[:6000]]
                if len(sel):
                    pen.append(dict(tag=tag, body=b, P=enc(Y[sel], np.float32), d=enc(q_um(d[sel]), np.int16), n=int(len(sel))))
            names = BODIES[b][1]
            body_scene_f[b] = CadScene(body_parts[b], groups=("product",), names=names,
                                       vertices_override=[Vdef1] if b == 1 else None)
            body_scene_12[b] = CadScene(body_parts[b], groups=("product",), names=names)

        # 부품별 단순화 메쉬 위 값
        mesh_vals = []
        for mm in meshes:
            b = mm["body"]
            w = (ffd.basis(mm["Vd"]) @ coef) if b == 1 else np.zeros(len(mm["Vd"]))
            mesh_vals.append(dict(Gf=poses[b]["Gf"].ravel().tolist(), G12=poses[b]["G12"].ravel().tolist(),
                                  lift=enc(q_um(w), np.int16), depth_f=enc(q_um(poses[b]["depth_f"][mm["nn"]]), np.int16),
                                  depth_12=enc(q_um(poses[b]["depth_12"][mm["nn"]]), np.int16),
                                  move=enc(q_um(poses[b]["move"][mm["nn"]]), np.int16)))

        # PCD: 제품 점(라벨 ≥ 1) + 지그 점 표본, 원본 PCD
        P = load_pcd(sinfo["pcd"])
        pm = np.nonzero((lab >= 1) & val)[0]
        bp = lab[pm]
        Xw = transform(T_jig, P[pm])
        rf, r12 = np.full(len(pm), np.nan), np.full(len(pm), np.nan)
        for b in BODIES:
            k = np.nonzero(bp == b)[0]
            if not len(k):
                continue
            cf = body_scene_f[b].closest(transform(Tf[f"T_WC_body{b}"], P[pm[k]]))
            c12 = body_scene_12[b].closest(transform(T12[f"T_WC_body{b}"], P[pm[k]]))
            rf[k] = np.where(cf["dist"] <= 1.5, cf["p2pl"], np.sign(cf["p2pl"]) * cf["dist"])
            r12[k] = np.where(c12["dist"] <= 1.5, c12["p2pl"], np.sign(c12["p2pl"]) * c12["dist"])
        jm = np.nonzero((lab == 0) & val)[0]
        jm = np.sort(np.random.default_rng(0).choice(jm, min(N_JIG_PTS, len(jm)), replace=False))
        Xj = transform(T_jig, P[jm])
        corr_f, corr_12 = np.abs(rf) <= 0.3, np.abs(r12) <= 0.3
        check[s] = dict(n_product_pts=int(len(pm)), rmse_check_final=float(np.sqrt(np.mean(rf[corr_f] ** 2))),
                        rmse_check_r12=float(np.sqrt(np.mean(r12[corr_12] ** 2))), penetration=pen_tab,
                        record_product_all_final=rec_f["metrics"]["product_all"]["rmse_p2pl"],
                        record_product_all_r12=rec_12["metrics"]["product_all"]["rmse_p2pl"])
        series_out[s] = dict(label=sinfo["label"], warp=dict(coef=wz["coef"].tolist(), deg=int(wz["degree"])),
                             meshes=mesh_vals, pen=pen, penetration=pen_tab,
                             pcd=dict(P=enc(Xw, np.float32), body=enc(bp, np.uint8), rf=enc(q_um(rf), np.int16), r12=enc(q_um(r12), np.int16),
                                      n=int(len(pm))),
                             jigpts=dict(P=enc(Xj, np.float32), n=int(len(jm))),
                             metrics=dict(R12=metrics_rows(rec_12), R14b=metrics_rows(rec_14), final=metrics_rows(rec_f)),
                             fit=dict(best_start=rec_f["fit"]["best_start"], lift_min=float((Vdef1 - body_V[1])[:, 1].min()),
                                      lift_max=float((Vdef1 - body_V[1])[:, 1].max())))
        check[s]["metrics_basis"] = "raw PCD" if RAW_METRICS or not rec_f.get("pcd_filter") else f"filtered PCD ({rec_f['pcd_filter']})"
        print(f"{s}: {check[s]} ({time.time() - t0:.0f}s)", flush=True)

    data = dict(meta=dict(created=time.strftime("%Y-%m-%d %H:%M"), final=FINAL, r12=R12, body_names=BODY_NAMES,
                          description="COVER_REAR = R15 (강체 + 들뜸 휨 + 비침투), 템플·SPK = R14b (강체 + 비침투)"),
                meshes=[dict(body=m["body"], name=m["name"], V=enc(m["Vd"], np.float32), F=enc(m["Td"], np.uint32), nv=int(len(m["Vd"])),
                             nt=int(len(m["Td"]))) for m in meshes],
                jig=dict(V=enc(Vj, np.float32), F=enc(Tj, np.uint32), nv=int(len(Vj)), nt=int(len(Tj))),
                magnets=mags, series=series_out,
                sections=[dict(name=n, center=list(c), normal=list(nrm)) for n, c, nrm in SECTIONS])
    html = TEMPLATE.read_text().replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    (out / "viewer3d_final.html").write_text(html)
    check["html_mb"] = round(len(html) / 1e6, 2)
    check["time_s"] = round(time.time() - t0, 1)
    (out / "viewer_final_check.json").write_text(json.dumps(check, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(check, ensure_ascii=False, default=float)[:3000])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
