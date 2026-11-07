"""정합 결과로 본딩 경로 CSV 만들기 (사용자 요청 2026-10-29: «정합이 완료된 파일을 바탕으로 본딩 경로 생성, csv, 양식·라벨링 유지»).

goal.md 범위(본딩 경로 생성 제외) 밖의 사용자 요청이다. 방법은 results/bonding_path_interface/research.md 의 A안이다.
명목 본딩 경로(path_generator 대시보드가 내보낸 로봇 CSV, path_div/bonding_pathXXXX/pathN.csv)를 정합으로 구한 실제 부품
위치·형상으로 옮긴다. 행 수·순서·seq·label·type·speed_mm_s·dispense 와 원본 주석 줄은 그대로이고 x·y·z·nx·ny·nz·s_mm 만
바뀐다. 그래서 label YAML(partN_path/yaml_file/label_k.yaml)을 그대로 쓸 수 있다.

좌표: 원본 CSV = 로봇 베이스 B (mm), 헤더 `R=R_Z t=(…)` 는 1015 Z-up CAD 기준. 우리 W(1028_1, Y-up) 기준 회전은 R_Y = R_Z·C,
      C = W→Z-up ((x, y, z)_Z = (x, −z, y)_W). 1029 세트 비드 점 → W 메시 거리 최대 0.03 mm 로 확인했다.
 1) p_W = R_Yᵀ(p_B − t), n_W = R_Yᵀ n_B, 표면점 s = p_W − standoff·n_W (standoff = 헤더 nozzle_standoff_mm)
 2) 파일마다 body 를 정한다(비드 점마다 최근접 body, 모두 같아야 함). 비드 점마다 그 body 설계 메시의 최근접 삼각형·무게중심 좌표와
    잔차 r = s − q
 3) 정합 형상: 같은 삼각형·좌표를 v + d 에 놓고 G = T_jig·T_WC_b⁻¹ 로 옮긴다 (d = deformed_vertices − v, 없는 body 는 0).
    회전 Q = R(G)·R_loc (R_loc = 설계 삼각형 법선 → 변형 삼각형 법선 최소 회전). s' = G·q_def + Q·r, n' = Q·n_W, p' = s' + standoff·n'.
    강체 body 는 s' = G·s 와 같다(검사).
 4) approach/retract: 이웃 앵커(approach → 다음 start, retract → 앞 end)의 Q 로 오프셋 벡터(p − p_anchor)와 법선을 돌려 p'_anchor 에 붙인다.
 5) s_mm: 비드 점(start…end) 노즐 점 누적 거리 (원본과 같은 정의 — 원본에서 재현 오차를 보고).
검사 (report.json `checks`, 하나라도 실패하면 CSV 를 쓰지 않고 종료 코드 1):
  - 원본 대비 바뀐 열이 x,y,z,n,s_mm 뿐 / 강체 body: |s' − G·s| ≤ 1e-6 mm / 정합 형상 위 거리 − |r| ≤ 1e-3 mm
    (법선 기울기 한계는 로더가 path_preview.yaml max_surface_normal_deviation_deg 로 검사한다 — 1029 path1 옆벽 비드는 명목부터 95°)
  - 로봇 로더(data/bonding_path/robot_loader = jet 의 path_preview_data.load_path 사본 + path_preview.yaml)로 다시 읽힘,
    label·행 메타데이터(seq·label·type·speed·dispense)가 원본과 같음
보고 (거부하지 않음 — 거부 규칙 값은 사용자 결정 대기, research.md 10절):
  - 이동량(비드 점 |p' − p| 중앙·최대, 평균 벡터 로봇 좌표), body 회전·이동, COVER_REAR 들뜸
  - 니들 여유: 로더가 만든 실제 툴축(tool_axes_base) 반대 방향으로 노즐 끝에서 니들 길이만큼 원통(반경 = 헤더 needOD/2)을 세워
    그 시리즈의 휜 지그(jig_warp.npz) 정확 부호거리로 잰 최소 여유 (명목 = 설계 배치 vs 보정). 지그 판 자석은 segment 가
    수용한 실물 자석만(위치 = CAD − shift) 따로. CAD 상부 클램프 자석 7개는 실물에 없어 뺀다(사용자 결정 2026-10-30).
출력: results/path_from_reg/<series>_<exp>/<원본 세트 이름>/pathN.csv, report.json, report.md, overview.png
사용 (src 에서):
  SG_SERIES=v10 ../.venv/bin/python path_from_registration.py --paths 1,4,5
  옵션: --exp <최종 실험, 기본 R15_lift_CR_h15_lb1> --src <원본 세트 폴더> --out <폴더> --needle-len 12.7
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d

from cad_io import load_cached
from common import RESULTS, ROOT, SERIES, rdir, sha256
from contact_rigid import ExactSD, is_jig_plate_magnet
from scene import transform
from segment import BODIES

FINAL = "R15_lift_CR_h15_lb1"
SRC_DEFAULT = ROOT / "data/bonding_path/aiglass_ws_bonding_path1029"
LOADER = ROOT / "data/bonding_path/robot_loader"
R_Z_EXPECT = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)
C_W2Z = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)      # W(Y-up) → 1015 Z-up
BEAD = ("start", "path", "end")
CHANGED = ("x", "y", "z", "nx", "ny", "nz", "s_mm")
FLAG_MOVE, FLAG_ROT = 2.0, 1.5                                    # mm, ° (research.md 6절 후보값, 보고만)
NEEDLE_T = np.r_[np.arange(0.0, 2.0, 0.05), np.arange(2.0, 30.0, 0.25)]


def parse_csv(path):
    text = path.read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    comments = [ln for ln in lines if ln.lstrip().startswith("#")]
    body = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
    rows = list(csv.reader(body))
    header, rows = rows[0], rows[1:]
    hdr = comments[0]
    R = np.array(json.loads(re.search(r"R=(\[\[.*?\]\])", hdr).group(1)), float)
    t = np.array([float(v) for v in re.search(r"t=\(([^)]*)\)mm", hdr).group(1).split(",")])
    standoff = float(re.search(r"nozzle_standoff_mm=([-\d.]+)", hdr).group(1))
    m = re.search(r"needOD=([\d.]+)", hdr)
    need_od = float(m.group(1)) if m else None
    return dict(text=text, comments=comments, header=header, rows=rows, R=R, t=t, standoff=standoff, need_od=need_od,
                trailing_newline=text.endswith("\n"))


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def rot_apply(a, b, x):
    """a → b (단위벡터) 최소 회전을 x 에 적용 (점마다). a ≈ −b 는 생기지 않는다(휨은 작음)."""
    v = np.cross(a, b)
    c = np.sum(a * b, -1, keepdims=True)
    return x * c + np.cross(v, x) + v * (np.sum(v * x, -1, keepdims=True) / (1 + c))


def scene_of(V, T):
    sc = o3d.t.geometry.RaycastingScene()
    m = o3d.t.geometry.TriangleMesh()
    m.vertex.positions = o3d.core.Tensor(V.astype(np.float32))
    m.triangle.indices = o3d.core.Tensor(T.astype(np.int32))
    sc.add_triangles(m)
    return sc


def closest(sc, X):
    r = sc.compute_closest_points(o3d.core.Tensor(X.astype(np.float32)))
    return r["primitive_ids"].numpy().astype(np.int64), r["primitive_uvs"].numpy().astype(np.float64), r["points"].numpy()


def bary(V, T, pid, uv):
    tri = V[T[pid]]
    w = np.c_[1 - uv[:, 0] - uv[:, 1], uv]
    return np.einsum("nk,nkd->nd", w, tri), tri


def tri_normal(tri):
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return np.where(ln > 1e-12, n / np.maximum(ln, 1e-12), np.nan)


def load_robot_loader():
    sys.path.insert(0, str(LOADER / "scripts"))
    import path_preview_data as ppd
    from path_preview_orientation import DEFAULTS
    return ppd, dict(DEFAULTS)


def loader_read(ppd, defaults, path):
    return ppd.load_path(str(path), "", "+x", "+z", dict(defaults), "base_link_absolute", None, None, 0.0, None)


NEED_OD_DEFAULT = 0.72   # mm, 22G (HANDOFF: 현장 시험 22G). 헤더에 needOD 가 없는 예전 내보내기(1022 path2–5)에 쓴다


def needle_clearance(SD, R_Y, t, pos_mm, axes, radius, length):
    """노즐 끝 pos(B, mm)에서 −axis 방향 니들 축 표본의 부호거리 최소 − 반경 (점마다)."""
    ts = NEEDLE_T[NEEDLE_T <= length + 1e-9]
    X = pos_mm[:, None, :] - ts[None, :, None] * axes[:, None, :]
    Xw = (X.reshape(-1, 3) - t) @ R_Y
    s, _, _ = SD.query(Xw, parity_max=3.0)
    return s.reshape(len(pos_mm), len(ts)).min(1) - radius


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default=FINAL)
    ap.add_argument("--src", default=str(SRC_DEFAULT))
    ap.add_argument("--paths", default="1,2,3,4,5")
    ap.add_argument("--out", default=None)
    ap.add_argument("--needle-len", type=float, default=12.7)
    a = ap.parse_args()
    t0 = time.time()
    src = Path(a.src).resolve()
    exp_dir = rdir("experiments") / a.exp
    out = Path(a.out) if a.out else RESULTS / "path_from_reg" / f"{SERIES}_{a.exp}" / src.name
    out.mkdir(parents=True, exist_ok=True)
    rec = json.loads((exp_dir / "record.json").read_text())
    E = np.load(rdir("f002") / "eval_sets.npz")
    wz = np.load(rdir("f002") / "jig_warp.npz")
    T_jig = E["T_jig"]
    Tz = np.load(exp_dir / "transforms.npz")
    Dz = np.load(exp_dir / "deformed_vertices.npz") if (exp_dir / "deformed_vertices.npz").exists() else None
    parts = load_cached(RESULTS / "f001_v4")
    sources = {}
    sfile = src.parent / "SOURCES.txt"
    if sfile.exists():
        for ln in sfile.read_text().splitlines():
            f = ln.split()
            if len(f) >= 4 and len(f[0]) == 64:
                sources.setdefault(f[0], f[3])

    # body 메시 (설계 / 변형), 장면
    bodies = {}
    for b, (nm, names) in BODIES.items():
        ps = [p for p in parts if p["name"] in names]
        V0, Vd, T, off = [], [], [], 0
        for k, p in enumerate(ps):
            V0.append(p["vertices"])
            key = f"V_body{b}_part{k}"
            Vd.append(Dz[key] if Dz is not None and key in Dz.files else p["vertices"])
            assert Vd[-1].shape == p["vertices"].shape, key
            T.append(p["triangles"] + off)
            off += len(p["vertices"])
        V0, Vd, T = np.vstack(V0).astype(np.float64), np.vstack(Vd).astype(np.float64), np.vstack(T)
        G = T_jig @ np.linalg.inv(Tz[f"T_WC_body{b}"])
        bodies[b] = dict(name=nm, V0=V0, Vd=Vd, T=T, G=G, deformed=bool(np.abs(Vd - V0).max() > 0), sc0=scene_of(V0, T),
                         scf=scene_of(transform(G, Vd), T))
    jig = [p for p in parts if p["group"] == "jig"][0]
    SW = ExactSD([(jig["vertices"], jig["triangles"])], wz["coef"], int(wz["degree"]), name=f"지그({SERIES}, 휜)")
    frep = json.loads((rdir("f002") / "f002_report.json").read_text()).get("magnet_fit", {})
    acc = {k: np.asarray(v["shift_mm"], float) for k, v in frep.items() if v.get("accepted") and is_jig_plate_magnet(k)}  # 클램프 7개 제외(2026-10-30)
    mags = [(p["vertices"] - acc[p["name"]], p["triangles"]) for p in parts if p["group"] == "magnet" and p["name"] in acc]
    SM = ExactSD(mags, None, 0, name="자석(수용 실물)") if mags else None
    ppd, defaults = load_robot_loader()

    report = dict(created=time.strftime("%Y-%m-%d %H:%M"), series=SERIES, exp=a.exp, scan=rec["inputs"]["pcd"],
                  scan_sha256=rec["inputs"]["pcd_sha256"], pcd_filter=rec.get("pcd_filter"), cad=rec["inputs"]["cad"],
                  cad_sha256=rec["inputs"]["cad_sha256"], source_dir=str(src.relative_to(ROOT)) if src.is_relative_to(ROOT) else str(src),
                  needle_len_mm=a.needle_len, magnets_accepted=sorted(acc), files={}, checks={})
    all_ok = True
    for i in [int(x) for x in a.paths.split(",")]:
        f = src / f"path{i}.csv"
        C = parse_csv(f)
        assert np.allclose(C["R"], R_Z_EXPECT), f"{f.name}: 헤더 R 이 확인한 배치(A, R_Z)와 다르다 {C['R'].tolist()}"
        R_Y, t, so = C["R"] @ C_W2Z, C["t"], C["standoff"]
        H = {k: j for j, k in enumerate(C["header"])}
        rows = C["rows"]
        typ = np.array([r[H["type"]] for r in rows])
        P = np.array([[float(r[H[k]]) for k in "xyz"] for r in rows])
        Nn = np.array([[float(r[H[k]]) for k in ("nx", "ny", "nz")] for r in rows])
        bead = np.isin(typ, BEAD)
        pW, nW = (P - t) @ R_Y, Nn @ R_Y
        sW = pW - so * nW
        # body 고르기
        dist = {}
        for b, B in bodies.items():
            _, _, q = closest(B["sc0"], sW[bead])
            dist[b] = np.linalg.norm(sW[bead] - q, axis=1)
        D = np.array([dist[b] for b in bodies])
        best = np.array(list(bodies))[D.argmin(0)]
        b = int(np.bincount(best).argmax())
        B = bodies[b]
        assert (best == b).all(), f"{f.name}: 비드 점이 여러 body 에 걸친다 {np.unique(best, return_counts=True)}"
        # 대응·변환 (모든 행: 앵커 행은 자기 대응, approach/retract 는 이웃 앵커의 회전)
        idx = np.nonzero(bead)[0]
        pid, uv, _ = closest(B["sc0"], sW[idx])
        q0, tri0 = bary(B["V0"], B["T"], pid, uv)
        qd, trid = bary(B["Vd"], B["T"], pid, uv)
        r = sW[idx] - q0
        n0, nd = tri_normal(tri0), tri_normal(trid)
        good = np.isfinite(n0).all(1) & np.isfinite(nd).all(1)
        RG = B["G"][:3, :3]

        def Qapply(x, k):        # k = idx 안 위치
            y = x.copy()
            y[good[k]] = rot_apply(n0[k][good[k]], nd[k][good[k]], x[good[k]])
            return y @ RG.T

        allk = np.arange(len(idx))
        s1 = transform(B["G"], qd) + Qapply(r, allk)
        n1 = unit(Qapply(nW[idx], allk))
        p1 = np.full_like(pW, np.nan)
        n1_all = np.full_like(nW, np.nan)
        p1[idx] = s1 + so * n1
        n1_all[idx] = n1
        pos = {j: k for k, j in enumerate(idx)}
        approach_dev = []
        for j in np.nonzero(~bead)[0]:
            anc = j + 1 if typ[j] == "approach" else j - 1
            assert typ[j] in ("approach", "retract") and typ[anc] in (("start",) if typ[j] == "approach" else ("end",)), (f.name, j)
            k = np.array([pos[anc]])
            off = pW[j] - pW[anc]
            approach_dev.append(float(np.degrees(np.arccos(np.clip(unit(off) @ unit(nW[anc]), -1, 1)))))
            p1[j] = p1[anc] + Qapply(off[None], k)[0]
            n1_all[j] = unit(Qapply(nW[j][None], k))[0]
        pB, nB = p1 @ R_Y.T + t, unit(n1_all @ R_Y.T)
        # s_mm 재계산 (label 마다 비드 점 누적)
        lab = np.array([int(r_[H["label"]]) for r_ in rows])
        s_new = np.full(len(rows), np.nan)
        s_rep = []
        for L_ in np.unique(lab):
            kk = np.nonzero((lab == L_) & bead)[0]
            s_new[kk] = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pB[kk], axis=0), axis=1))]
            s_old = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[kk], axis=0), axis=1))]
            s_rep.append(float(np.abs(s_old - np.array([float(rows[j][H["s_mm"]]) for j in kk])).max()))
        # 쓰기
        new_rows = []
        for j, r_ in enumerate(rows):
            r2 = list(r_)
            for c, v in zip(("x", "y", "z"), pB[j]):
                r2[H[c]] = f"{v:.5f}"
            for c, v in zip(("nx", "ny", "nz"), nB[j]):
                r2[H[c]] = f"{v:.5f}"
            if bead[j]:
                r2[H["s_mm"]] = f"{s_new[j]:.4f}"
            new_rows.append(r2)
        src_sha = hashlib.sha256(f.read_bytes()).hexdigest()
        ang = np.degrees(np.arccos(np.clip((np.trace(RG) - 1) / 2, -1, 1)))
        dB = pB - P
        dbead = np.linalg.norm(dB[bead], axis=1)
        lift = None
        if B["deformed"]:
            w = (qd - q0)                                        # 설계 좌표 들뜸 (수직 = W y)
            lift = [float(w[:, 1].min()), float(w[:, 1].max())]
        cB = B["V0"].mean(0)
        trans_B = (transform(B["G"], cB[None])[0] - cB) @ R_Y.T
        extra = [f"# registered=src/path_from_registration.py {report['created']}  series={SERIES}  exp={a.exp}  scan={Path(report['scan']).name} "
                 f"(sha256 {report['scan_sha256'][:12]})  filter={report['pcd_filter'] or '없음'}  cad={Path(report['cad']).name} "
                 f"({report['cad_sha256'][:8]})  원본={sources.get(src_sha, str(f))} (sha256 {src_sha[:12]})  "
                 f"| 행·seq·label·type·speed_mm_s·dispense 원본 그대로, x·y·z·n·s_mm 만 바뀜 — 다시 보정하지 말 것",
                 f"# 보정: body={B['name']}  G 회전 {ang:.3f}°  body 중심 이동(로봇) ({trans_B[0]:+.3f},{trans_B[1]:+.3f},{trans_B[2]:+.3f}) mm"
                 + (f"  들뜸 휨 {lift[0]:+.3f}~{lift[1]:+.3f} mm" if lift else "  (강체)")
                 + f"  | 비드 점 이동 중앙 {np.median(dbead):.3f} / 최대 {dbead.max():.3f} mm"]
        buf = io.StringIO()
        w_ = csv.writer(buf, lineterminator="\n")
        w_.writerow(C["header"])
        w_.writerows(new_rows)
        text = "\n".join(C["comments"] + extra) + "\n" + buf.getvalue()
        if not C["trailing_newline"]:
            text = text.rstrip("\n")
        # 검사
        chk = {}
        changed_cols = {C["header"][c] for j, r_ in enumerate(rows) for c in range(len(r_)) if r_[c] != new_rows[j][c]}
        chk["only_xyz_n_s_changed"] = changed_cols <= set(CHANGED)
        if not B["deformed"]:
            chk["rigid_exact_max_mm"] = float(np.abs(s1 - transform(B["G"], sW[idx])).max())
            chk["rigid_exact"] = chk["rigid_exact_max_mm"] <= 1e-6
        _, _, qf = closest(B["scf"], s1)
        dd = np.abs(np.linalg.norm(s1 - qf, axis=1) - np.linalg.norm(r, axis=1))
        chk["on_registered_surface_max_mm"] = float(dd.max())
        chk["on_registered_surface"] = chk["on_registered_surface_max_mm"] <= 1e-3
        tilt = lambda n_: float(np.degrees(np.arccos(np.clip(unit(n_)[:, 2].min(), -1, 1))))   # noqa: E731 — 수직(+Z)에서 최대 기울기
        chk["normal_tilt_max_deg_nominal"], chk["normal_tilt_max_deg_corrected"] = tilt(Nn), tilt(nB)
        tmp = out / f".check_path{i}.csv"
        tmp.write_text(text, encoding="utf-8")
        try:
            Ln, Lc = loader_read(ppd, defaults, f), loader_read(ppd, defaults, tmp)
            meta_eq = [{k: m[k] for k in ("seq", "label", "type", "speed_mm_s", "dispense")} for m in Ln["point_metadata"]] == \
                      [{k: m[k] for k in ("seq", "label", "type", "speed_mm_s", "dispense")} for m in Lc["point_metadata"]]
            chk["robot_loader_ok"] = True
            chk["robot_loader_same_labels_meta"] = bool(meta_eq and list(Ln["available_labels"]) == list(Lc["available_labels"]))
            chk["labels"] = [int(x) for x in Lc["available_labels"]]
        except Exception as e:                                   # noqa: BLE001 — 로더 오류 문구를 그대로 보고
            chk["robot_loader_ok"] = False
            chk["robot_loader_error"] = str(e)
            Ln = Lc = None
        ok = all(v for k, v in chk.items() if isinstance(v, bool))
        all_ok &= ok
        info = dict(body=B["name"], source=sources.get(src_sha, str(f)), source_sha256=src_sha, rows=len(rows), bead_points=int(bead.sum()),
                    labels=sorted({int(x) for x in lab}), standoff_mm=so, need_od=C["need_od"],
                    nominal_to_cad_mm=dict(median=float(np.median(dist[b])), max=float(dist[b].max())),
                    nominal_s_mm_reproduction_max=float(max(s_rep)), approach_offset_vs_normal_deg_max=float(max(approach_dev)),
                    G_rotation_deg=float(ang), body_center_shift_robot_mm=trans_B.tolist(), lift_mm=lift,
                    move_bead_mm=dict(median=float(np.median(dbead)), p95=float(np.percentile(dbead, 95)), max=float(dbead.max()),
                                      mean_vec_robot=dB[bead].mean(0).tolist()),
                    flags=[m for m, c in ((f"이동 > {FLAG_MOVE} mm", dbead.max() > FLAG_MOVE), (f"회전 > {FLAG_ROT}°", ang > FLAG_ROT)) if c],
                    checks=chk, ok=ok)
        info["need_od_used"] = C["need_od"] or NEED_OD_DEFAULT
        if Ln is not None and Lc is not None:
            rad = info["need_od_used"] / 2
            per = {}
            for tag, Ld, pp in (("nominal", Ln, P), ("corrected", Lc, pB)):
                pos_mm = np.asarray(Ld["positions"]) * 1000.0
                ax = np.asarray(Ld["tool_axes_base"])
                assert np.allclose(pos_mm, pp, atol=1e-4), "로더 위치가 CSV 와 다르다"   # CSV 5 자리 반올림
                cj = needle_clearance(SW, R_Y, t, pos_mm[bead], ax[bead], rad, a.needle_len)
                cm = needle_clearance(SM, R_Y, t, pos_mm[bead], ax[bead], rad, a.needle_len) if SM else None
                per[tag] = dict(jig_min=float(cj.min()), jig_n_lt0=int((cj < 0).sum()), jig_n_lt01=int((cj < 0.1).sum()),
                                magnet_min=None if cm is None else float(cm.min()), magnet_n_lt0=None if cm is None else int((cm < 0).sum()),
                                by_label={int(L_): float(cj[lab[bead] == L_].min()) for L_ in np.unique(lab[bead])},
                                max_tilt_deg=float(Ld["orientation_metrics"]["max_tilt_deg"]))
                if tag == "corrected":
                    info["_clear_corr"] = cj
                else:
                    info["_clear_nom"] = cj
            info["needle"] = per
        tmp.unlink(missing_ok=True)
        if ok:
            (out / f"path{i}.csv").write_text(text, encoding="utf-8")
        info["_P"], info["_pB"], info["_bead"], info["_lab"] = P, pB, bead, lab
        report["files"][f"path{i}.csv"] = info
        nd = info.get("needle", {})
        print(f"path{i} {B['name']}: rows {len(rows)} labels {info['labels']} | 이동 중앙 {np.median(dbead):.3f} 최대 {dbead.max():.3f} mm, "
              f"회전 {ang:.3f}° | 니들-지그 여유 명목 {nd.get('nominal', {}).get('jig_min', float('nan')):.3f} → 보정 "
              f"{nd.get('corrected', {}).get('jig_min', float('nan')):.3f} mm | ok={ok}", flush=True)
    report["checks"]["all_ok"] = bool(all_ok)
    report["time_s"] = round(time.time() - t0, 1)
    figure(report, out)
    write_md(report, out)
    for v in report["files"].values():
        for k in [k for k in v if k.startswith("_")]:
            v.pop(k)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=float))
    print(f"출력: {out}  all_ok={all_ok}  ({report['time_s']} s)")
    sys.exit(0 if all_ok else 1)


def figure(report, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fs = report["files"]
    fig, axs = plt.subplots(1, 2, figsize=(17, 8.5), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axs[0]
    vmax = max(float(np.linalg.norm((v["_pB"] - v["_P"])[v["_bead"]], axis=1).max()) for v in fs.values())
    sc = None
    for name, v in fs.items():
        P, pB, bead, lab = v["_P"], v["_pB"], v["_bead"], v["_lab"]
        d = np.linalg.norm(pB - P, axis=1)
        for L_ in np.unique(lab):
            k = np.nonzero((lab == L_) & bead)[0]
            ax.plot(P[k, 0], P[k, 1], color="#b0b0b0", lw=0.8, zorder=1)
            sc = ax.scatter(pB[k, 0], pB[k, 1], c=d[k], s=2.5, cmap="viridis", vmin=0, vmax=vmax, zorder=2)
            ax.annotate(f"{name[4]}-{L_}", pB[k[0], :2], fontsize=7, color="#c03030", zorder=3)
    ax.set_aspect("equal")
    ax.set_xlabel("로봇 X (mm)")
    ax.set_ylabel("로봇 Y (mm)")
    ax.set_title("위에서 본 본딩 경로 (회색 = 명목, 색 = 정합 보정, 숫자 = 파일-label)")
    plt.colorbar(sc, ax=ax, fraction=0.035, pad=0.02).set_label("비드 점 이동 |Δp| (mm)")
    ax = axs[1]
    for name, v in fs.items():
        if "_clear_corr" in v:
            ax.plot(np.sort(v["_clear_nom"]), np.linspace(0, 1, len(v["_clear_nom"])), ls="--", lw=1, label=f"{name} 명목")
            ax.plot(np.sort(v["_clear_corr"]), np.linspace(0, 1, len(v["_clear_corr"])), lw=1.6, label=f"{name} 보정")
    ax.axvline(0, color="#c03030", lw=1)
    ax.set_xlim(-0.5, 5)
    ax.set_xlabel("니들–지그 여유 (mm, 음수 = 간섭)")
    ax.set_ylabel("비드 점 누적 비율")
    ax.set_title(f"니들 여유 (로더 툴축, 니들 길이 {report['needle_len_mm']} mm, 휜 지그)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.suptitle(f"정합 보정 본딩 경로 — {report['series']} {report['exp']} · 촬영 {Path(report['scan']).name} · 원본 {Path(report['source_dir']).name}", fontsize=12)
    plt.tight_layout()
    plt.savefig(out / "overview.png", dpi=110)
    plt.close(fig)


def write_md(report, out):
    L = [f"# 정합 보정 본딩 경로 — {report['series']} / {report['exp']}", "",
         f"- 생성 {report['created']} · 촬영 `{report['scan']}` (sha256 {report['scan_sha256'][:12]}) · PCD 필터 {report['pcd_filter'] or '없음'}",
         f"- 원본 경로 세트 `{report['source_dir']}` · CAD `{report['cad']}` · 수용 실물 자석 {', '.join(report['magnets_accepted']) or '없음'}",
         "- 행·seq·label·type·speed_mm_s·dispense 는 원본 그대로, x·y·z·n·s_mm 만 바뀜. label YAML 은 원본 part 폴더 그대로 사용.", "",
         "| 파일 | body | label | 이동 중앙 / 최대 (mm) | 평균 이동 (로봇 x,y,z) | 회전 (°) | 들뜸 (mm) | 니들–지그 최소 여유 명목 → 보정 (mm) | 간섭 점 (보정) | 검사 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for name, v in report["files"].items():
        m, nd = v["move_bead_mm"], v.get("needle", {})
        mv = ", ".join(f"{x:+.3f}" for x in m["mean_vec_robot"])
        lift = "–" if not v["lift_mm"] else f"{v['lift_mm'][0]:+.2f} ~ {v['lift_mm'][1]:+.2f}"
        nn = f"{nd['nominal']['jig_min']:.3f} → {nd['corrected']['jig_min']:.3f}" if nd else "–"
        ni = f"{nd['corrected']['jig_n_lt0']}" if nd else "–"
        L.append(f"| {name} | {v['body']} | {','.join(map(str, v['labels']))} | {m['median']:.3f} / {m['max']:.3f} | ({mv}) | {v['G_rotation_deg']:.3f} | "
                 f"{lift} | {nn} | {ni} | {'통과' if v['ok'] else '실패'}{' · ' + ', '.join(v['flags']) if v['flags'] else ''} |")
    L += ["", "## 검사", ""]
    for name, v in report["files"].items():
        L.append(f"- `{name}`: " + ", ".join(f"{k}={v}" for k, v in v["checks"].items() if k != "labels"))
    L += ["", "## 주의", "",
          "- 실행 직전 같은 배치에서 찍은 촬영으로 만든 경로만 실기에 쓴다. preview(`part:=N csv_file:=… label_path_dir:=…`) → execute check_only → 디스펜서 끈 시운전 순서.",
          "- label YAML 의 현장 조정 tcp_z_mm 는 명목 경로 기준으로 맞춘 값이다. 보정 경로의 z 이동과 겹치는지(이중 보정) 확인이 필요하다.",
          "- 니들 여유는 니들 원통만 본다(허브·시린지 제외). 이동(retract → approach) 구간 간섭은 검사하지 않는다."]
    (out / "report.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
