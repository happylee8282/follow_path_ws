"""안경다리 귀 끝 U 구간만 다리 끝 방향으로 늘린 경로 (사용자 시험 2026-10-30: «U자 구간만 다리 끝 방향으로 1.0~1.5 mm 늘린 경로를
만들어 돌려 봅니다 … 메인코드 수정하지 말고 별도로 하나 따로 만들어서»). path_from_registration.py 는 고치지 않고 함수만 가져다 쓴다.

입력: path_from_registration 이 만든 보정 경로 CSV (같은 시리즈·실험). 다리 길이 축 = 정합 자세 G 의 설계 +z(귀 끝 방향) 수평 성분.
변형: 지정 label 의 비드 점(start·path·end)만. 길이 축 좌표 a 가 U 꼭지 a_max 에 가까울수록 끝 방향으로 민다:
  이동 = Δ·w, w = 1 (a ≥ a_max − core), a_max − taper 까지 선형으로 0. 높이는 정합(휜) CAD 윗면을 따라
  (새 xz 의 윗면 − 옛 xz 의 윗면) 만큼 바꾼다. 새 xz 에서 윗면이 없으면(부품 밖) 중단. 법선·다른 열은 그대로.
  s_mm 은 path_from_registration 과 같은 방식(label 비드 점 누적 거리, 로봇 좌표)으로 다시 계산한다.
검사: 로봇 로더 읽기·메타(seq·label·type·speed·dispense) 동일, 바뀐 열 ⊆ x·y·z·s_mm, 니들–지그·자석 여유(휜 지그).
출력: <out>/path<i>.csv, tipext_report.json — 옛 s → 새 s 대응(속도 구간 옮기기용) 포함.
사용 (src 에서): SG_SERIES=v17 ../.venv/bin/python path_tip_extend.py --exp R15_lift_T2 --path 4 --label 2 --delta 1.0
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import time
from pathlib import Path

import numpy as np
import open3d as o3d

from cad_io import load_cached
from common import RESULTS, SERIES, rdir
from contact_rigid import ExactSD, is_jig_plate_magnet
from path_from_registration import (BEAD, C_W2Z, NEED_OD_DEFAULT, load_robot_loader, loader_read, needle_clearance,
                                    parse_csv)
from scene import transform
from segment import BODIES

PATH_BODY = {4: 2, 5: 3}                       # path4 = TEMPLE_L, path5 = TEMPLE_R


def top_y(V, T, xz):
    """정합 CAD 윗면 높이 (위에서 아래로 쏜 광선의 첫 교점). 못 맞으면 NaN."""
    sc = o3d.t.geometry.RaycastingScene()
    m = o3d.t.geometry.TriangleMesh()
    m.vertex.positions = o3d.core.Tensor(V.astype(np.float32))
    m.triangle.indices = o3d.core.Tensor(T.astype(np.int32))
    sc.add_triangles(m)
    rays = np.c_[xz[:, 0], np.full(len(xz), 200.0), xz[:, 1], np.zeros(len(xz)), -np.ones(len(xz)), np.zeros(len(xz))]
    th = sc.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))["t_hit"].numpy().astype(np.float64)
    return np.where(np.isfinite(th), 200.0 - th, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--path", type=int, default=4)
    ap.add_argument("--label", type=int, default=2)
    ap.add_argument("--delta", type=float, required=True, help="U 꼭지를 끝 방향으로 미는 양 (mm)")
    ap.add_argument("--core", type=float, default=2.5, help="꼭지에서 이 거리 안은 Δ 그대로 (mm)")
    ap.add_argument("--taper", type=float, default=10.0, help="꼭지에서 이 거리 밖은 그대로, 사이는 선형 (mm)")
    ap.add_argument("--src", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--zones", default="140.1:149.4,286.5:292.8", help="옛 s 구간들 (새 s 로 옮겨 보고)")
    ap.add_argument("--needle-len", type=float, default=12.7)
    ap.add_argument("--allow-off-top", action="store_true",
                    help="정합 CAD 윗면 밖으로 나가는 점을 허용 (끝 모서리 높이 유지) — 실행 쪽 안쪽 어긋남 보상 시험용")
    ap.add_argument("--keep-height", action="store_true",
                    help="높이는 원래 점 그대로, 수평으로만 민다 (실행 쪽 수평 어긋남 보상: 실제로 내려앉을 곳 = 원래 점)")
    a = ap.parse_args()
    exp_dir = rdir("experiments") / a.exp
    src = Path(a.src) if a.src else RESULTS / "path_from_reg" / f"{SERIES}_{a.exp}" / "aiglass_ws_bonding_path1029" / f"path{a.path}.csv"
    out = Path(a.out) if a.out else RESULTS / "path_from_reg" / f"{SERIES}_{a.exp}_tipext{a.delta:g}{'_kh' if a.keep_height else ''}" / "aiglass_ws_bonding_path1029"
    out.mkdir(parents=True, exist_ok=True)
    assert a.core < a.taper

    b = PATH_BODY[a.path]
    E = np.load(rdir("f002") / "eval_sets.npz")
    G = E["T_jig"] @ np.linalg.inv(np.load(exp_dir / "transforms.npz")[f"T_WC_body{b}"])
    parts = load_cached(RESULTS / "f001_v4")
    ps = [p for p in parts if p["name"] in BODIES[b][1]]
    Dz = np.load(exp_dir / "deformed_vertices.npz")
    Vd, Tr, off = [], [], 0
    for k, p in enumerate(ps):
        key = f"V_body{b}_part{k}"
        Vd.append(Dz[key] if key in Dz.files else p["vertices"])
        Tr.append(p["triangles"] + off)
        off += len(p["vertices"])
    VW, Tr = transform(G, np.vstack(Vd).astype(np.float64)), np.vstack(Tr)

    C = parse_csv(src)
    R_Y, t = C["R"] @ C_W2Z, C["t"]
    H = {k: j for j, k in enumerate(C["header"])}
    rows = C["rows"]
    typ = np.array([r[H["type"]] for r in rows])
    lab = np.array([int(r[H["label"]]) for r in rows])
    P = np.array([[float(r[H[k]]) for k in "xyz"] for r in rows])
    bead = np.isin(typ, BEAD)
    pW = (P - t) @ R_Y
    kk = np.nonzero((lab == a.label) & bead)[0]

    ax_ = G[:3, :3] @ np.array([0.0, 0.0, 1.0])
    ax_[1] = 0.0
    ax_ /= np.linalg.norm(ax_)
    s_ax = pW[kk] @ ax_
    a_max = s_ax.max()
    w = np.clip((s_ax - (a_max - a.taper)) / (a.taper - a.core), 0.0, 1.0)
    new = pW[kk] + (a.delta * w)[:, None] * ax_[None]
    y0, y1 = top_y(VW, Tr, pW[kk][:, [0, 2]]), top_y(VW, Tr, new[:, [0, 2]])
    moved = w > 0
    miss = moved & ~np.isfinite(y1)
    beyond = np.zeros(len(kk))
    if miss.any():
        if not a.allow_off_top:
            raise SystemExit(f"중단: 민 점 {int(miss.sum())}개가 정합 CAD 윗면 밖 (부품 밖으로 나감) — Δ 를 줄이거나 --allow-off-top")
        for i_ in np.nonzero(miss)[0]:          # 윗면 밖 점: 미는 선 위 마지막 윗면 점(끝 모서리) 높이를 유지
            sh = new[i_] - pW[kk][i_]
            fr = np.linspace(1.0, 0.0, 201)
            yy = top_y(VW, Tr, (pW[kk][i_][None] + fr[:, None] * sh[None])[:, [0, 2]])
            h = np.nonzero(np.isfinite(yy))[0][0]
            y1[i_] = yy[h]
            beyond[i_] = float((1.0 - fr[h]) * np.linalg.norm(sh))
    dy = np.zeros(len(kk)) if a.keep_height else np.where(moved, y1 - y0, 0.0)
    new[:, 1] += np.nan_to_num(dy)
    pW2 = pW.copy()
    pW2[kk] = new
    pB = pW2 @ R_Y.T + t

    s_old = np.array([float(rows[j][H["s_mm"]]) for j in kk])
    s_new = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pB[kk], axis=0), axis=1))]
    s_chk = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[kk], axis=0), axis=1))]
    zmap = {}
    for z in [x for x in a.zones.split(",") if x.strip()]:
        z0, z1 = (float(v) for v in z.split(":"))
        zmap[z] = [round(float(np.interp(z0, s_old, s_new)), 1), round(float(np.interp(z1, s_old, s_new)), 1)]

    new_rows = [list(r_) for r_ in rows]        # 민 점만 x·y·z, 그 label 비드 점은 s_mm, 나머지는 원래 글자 그대로
    for i_, j in enumerate(kk):
        if moved[i_]:
            for c, v in zip(("x", "y", "z"), pB[j]):
                new_rows[j][H[c]] = f"{v:.5f}"
        new_rows[j][H["s_mm"]] = f"{s_new[i_]:.4f}"

    created = time.strftime("%Y-%m-%d %H:%M")
    dmv = np.linalg.norm(pW2[kk] - pW[kk], axis=1)
    tip_cad = float((VW @ ax_).max())
    extra = [f"# tipext=src/path_tip_extend.py {created}  series={SERIES}  exp={a.exp}  원본={src.name} (보정 경로)  label {a.label} U 꼭지를 "
             f"끝 방향으로 {a.delta:g} mm (core {a.core:g}, taper {a.taper:g} mm, 높이 {'원래 그대로(수평만)' if a.keep_height else '정합 CAD 윗면 따라'})  | 바뀐 열: x·y·z·s_mm — 사용자 시험용"]
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerow(C["header"])
    csv.writer(buf, lineterminator="\n").writerows(new_rows)
    text = "\n".join(C["comments"] + extra) + "\n" + buf.getvalue()
    if not C["trailing_newline"]:
        text = text.rstrip("\n")

    chk = {}
    changed = {C["header"][c] for j, r_ in enumerate(rows) for c in range(len(r_)) if r_[c] != new_rows[j][c]}
    chk["only_xyz_s_changed"] = changed <= {"x", "y", "z", "s_mm"}
    chk["s_old_reproduced_max_mm"] = float(np.abs(s_chk - s_old).max())
    tmp = out / f".check_path{a.path}.csv"
    tmp.write_text(text, encoding="utf-8")
    ppd, defaults = load_robot_loader()
    Ln, Lc = loader_read(ppd, defaults, src), loader_read(ppd, defaults, tmp)
    tmp.unlink(missing_ok=True)
    meta = lambda L_: [{k: m[k] for k in ("seq", "label", "type", "speed_mm_s", "dispense")} for m in L_["point_metadata"]]  # noqa: E731
    chk["robot_loader_same_meta"] = meta(Ln) == meta(Lc) and list(Ln["available_labels"]) == list(Lc["available_labels"])
    wz = np.load(rdir("f002") / "jig_warp.npz")
    jig = [p for p in parts if p["group"] == "jig"][0]
    SW = ExactSD([(jig["vertices"], jig["triangles"])], wz["coef"], int(wz["degree"]), name="지그(휜)")
    frep = json.loads((rdir("f002") / "f002_report.json").read_text()).get("magnet_fit", {})
    acc = {k: np.asarray(v["shift_mm"], float) for k, v in frep.items() if v.get("accepted") and is_jig_plate_magnet(k)}
    mags = [(p["vertices"] - acc[p["name"]], p["triangles"]) for p in parts if p["group"] == "magnet" and p["name"] in acc]
    SM = ExactSD(mags, None, 0, name="자석") if mags else None
    rad = (C["need_od"] or NEED_OD_DEFAULT) / 2
    ndl = {}
    for tag, L_ in (("before", Ln), ("after", Lc)):
        pos = np.asarray(L_["positions"]) * 1000.0
        axs = np.asarray(L_["tool_axes_base"])
        cj = needle_clearance(SW, R_Y, t, pos[bead], axs[bead], rad, a.needle_len)
        cm = needle_clearance(SM, R_Y, t, pos[bead], axs[bead], rad, a.needle_len) if SM else None
        ndl[tag] = dict(jig_min=float(cj.min()), jig_min_label=float(cj[lab[bead] == a.label].min()),
                        magnet_min=None if cm is None else float(cm.min()), max_tilt_deg=float(L_["orientation_metrics"]["max_tilt_deg"]))
    chk["needle_jig_ok"] = ndl["after"]["jig_min"] > 0.1
    chk["needle_magnet_ok"] = ndl["after"]["magnet_min"] is None or ndl["after"]["magnet_min"] > 0.1
    ok = all(v for v in chk.values() if isinstance(v, bool))
    rep = dict(created=created, series=SERIES, exp=a.exp, src=str(src), path=a.path, label=a.label, delta_mm=a.delta, core_mm=a.core,
               keep_height=a.keep_height, height_above_cad_after_mm=[float(np.nanmin(y0 - y1)), float(np.nanmax(y0 - y1))] if a.keep_height else None,
               taper_mm=a.taper, axis_W=ax_.tolist(), rows_moved=int(moved.sum()), move_max_mm=float(dmv.max()),
               off_top_rows=int(miss.sum()), off_top_max_mm=float(beyond.max()),
               height_change_mm=[float(np.nanmin(dy[moved])), float(np.nanmax(dy[moved]))],
               U_apex_before_vs_cad_tip_mm=float(tip_cad - a_max), U_apex_after_vs_cad_tip_mm=float(tip_cad - (new @ ax_).max()),
               label_length_mm=[float(s_old[-1]), float(s_new[-1])], zones_old_to_new=zmap, needle=ndl, checks=chk, ok=ok)
    (out / "tipext_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    if ok:
        (out / f"path{a.path}.csv").write_text(text, encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("delta_mm", "rows_moved", "move_max_mm", "off_top_rows", "off_top_max_mm", "height_change_mm", "U_apex_before_vs_cad_tip_mm",
                                          "U_apex_after_vs_cad_tip_mm", "label_length_mm", "zones_old_to_new", "needle", "checks", "ok")},
                     ensure_ascii=False, default=float))
    print("출력:", out if ok else "(검사 불합격 — CSV 안 씀)", out / "tipext_report.json")


if __name__ == "__main__":
    main()
