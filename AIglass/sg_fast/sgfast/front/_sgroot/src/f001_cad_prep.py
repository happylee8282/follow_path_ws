"""F001: 원본 CAD / Camera PCD 입력, 좌표계·단위 정의, CAD 정밀 테셀레이션 및 샘플링 오차 검증.

출력: results/f001/{cad_parts.npz, cad_parts.json, f001_report.json, *.png}
원본 파일은 해시로 보존 여부를 확인하며 수정하지 않는다.
"""
from __future__ import annotations

import re
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cad_io import SURF_TYPES, chord_error_check, load_step_parts, mesh_boundary_stats  # noqa: E402
from common import CAD_PATH, PCD_PATH, RESULTS, load_pcd, rdir, read_pcd_header, save_json, verify_inputs  # noqa: E402

OUT = rdir("f001")
OUT.mkdir(parents=True, exist_ok=True)
LIN_DEFL, ANG_DEFL = 0.01, 0.1  # mm, rad


def group_of(name: str) -> str:
    if name.startswith("BONDING_FIXING_JIG_PLATE"):
        return "jig"
    if name.startswith("MAGNET_3X5"):
        return "magnet"
    return "product"


def main():
    rep = dict(inputs=verify_inputs())
    txt = CAD_PATH.read_text(errors="replace")
    rep["step_length_unit"] = "MILLI METRE" if re.search(r"LENGTH_UNIT\(\)\s*NAMED_UNIT\(\*\)\s*SI_UNIT\(\.MILLI\.,\.METRE\.\)", txt) else "?"
    m = re.search(r"UNCERTAINTY_MEASURE_WITH_UNIT\(LENGTH_MEASURE\(([0-9.Ee+-]+)\)", txt)
    rep["step_uncertainty_mm"] = float(m.group(1)) if m else None
    del txt
    hdr = read_pcd_header(PCD_PATH)
    rep["pcd"] = dict(frame_id=hdr.get("frame_id"), units=hdr.get("units"), fields=hdr["FIELDS"], type=hdr["TYPE"],
                      points=int(hdr["POINTS"]), viewpoint=hdr["VIEWPOINT"])
    rep["coordinate_frames"] = {
        "W (CAD/world)": "STEP 어셈블리 좌표계, mm. +Y = 지그 플레이트 상면 법선(카메라 방향, 위), X = 지그 단변(170mm), Z = 지그 장변(230mm). 안경 전면(COVER_REAR) = -Z 측, 템플 끝 = +Z 측.",
        "C (camera)": "zivid_optical_frame, mm. +Z = 광축(깊이), +X = 이미지 우측, +Y = 이미지 하측. 원점 = 카메라 광학 중심.",
        "registration_output": "T_WC (4x4): p_W = R p_C + t. Baseline A 는 T_WC 를 직접 추정(CAD 고정, PCD 이동), Baseline B 는 T_CW 를 추정(PCD 고정, CAD 이동) 후 역변환하여 W 에서 비교.",
        "evaluation_frame": "모든 잔차는 W(CAD) 좌표계, mm 단위에서 계산.",
    }

    t0 = time.time()
    parts = load_step_parts(str(CAD_PATH), lin_defl=LIN_DEFL, ang_defl=ANG_DEFL)
    rep["tessellation"] = dict(lin_defl_mm=LIN_DEFL, ang_defl_rad=ANG_DEFL, time_s=time.time() - t0)

    arrays, pmeta = {}, []
    chord = {}
    for i, p in enumerate(parts):
        g = group_of(p["name"])
        V, T = p["vertices"], p["triangles"]
        A = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1).sum() / 2
        arrays[f"v{i}"], arrays[f"t{i}"], arrays[f"f{i}"], arrays[f"s{i}"] = V, T, p["face_id"], p["surf_type"]
        st = {SURF_TYPES.get(int(k), str(k)): int(c) for k, c in zip(*np.unique(p["surf_type"], return_counts=True))}
        pmeta.append(dict(idx=i, name=p["name"], path=p["path"], group=g, n_vert=int(len(V)), n_tri=int(len(T)),
                          n_faces=int(len(p["surf_type"])), n_faces_meshed=int(len(np.unique(p["face_id"]))),
                          retried_faces=p["retried_faces"], failed_faces=p["failed_faces"],
                          boundary=mesh_boundary_stats(V, T) if g != "magnet" else None, surf_types=st, area_mm2=float(A),
                          bbox_min=V.min(0).round(4).tolist(), bbox_max=V.max(0).round(4).tolist()))
        # chord 오차: 제품/지그 전체, 마그넷은 동일 형상이므로 1개만
        if g != "magnet" or p["name"] == "MAGNET_3X5:1":
            chord[p["name"]] = chord_error_check(p, n_samples=3000 if g != "magnet" else 500)
        print(i, p["name"], g, len(T), chord.get(p["name"]))
    np.savez_compressed(OUT / "cad_parts.npz", **arrays)
    save_json(dict(step=str(CAD_PATH.name), sha256=rep["inputs"]["cad_sha256"], unit="mm", lin_defl=LIN_DEFL,
                   ang_defl=ANG_DEFL, parts=pmeta), OUT / "cad_parts.json")
    rep["parts"] = pmeta
    rep["tessellation_failures"] = {m["name"]: dict(retried=m["retried_faces"], failed=m["failed_faces"], boundary=m["boundary"])
                                    for m in pmeta if m["retried_faces"] or m["failed_faces"]}
    rep["chord_error_mm"] = chord
    allc = [c for c in chord.values() if c]
    rep["chord_error_summary"] = dict(worst_max=max(c["max"] for c in allc), worst_p95=max(c["p95"] for c in allc),
                                      worst_rms=max(c["rms"] for c in allc))

    # 지그 상면 높이: +Y 법선 삼각형 면적 가중 히스토그램
    jig = next(p for p in parts if group_of(p["name"]) == "jig")
    V, T = jig["vertices"], jig["triangles"]
    nrm = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    ar = np.linalg.norm(nrm, axis=1) / 2
    nrm = nrm / np.maximum(2 * ar[:, None], 1e-12)
    cy = V[T].mean(1)[:, 1]
    up = nrm[:, 1] > 0.99
    lv, inv = np.unique(np.round(cy[up], 3), return_inverse=True)
    area_lv = np.bincount(inv, weights=ar[up])
    top = np.argsort(area_lv)[::-1][:8]
    rep["jig_up_facing_levels"] = [dict(y=float(lv[k]), area_mm2=float(area_lv[k])) for k in top]

    # 단위 일관성: PCD 지그 상면 ROI 크기 vs CAD 지그 크기 (대략)
    P = load_pcd()
    rep["unit_consistency"] = dict(
        cad_jig_size_xyz=(np.array(pmeta[0]["bbox_max"]) - np.array(pmeta[0]["bbox_min"])).round(3).tolist(),
        pcd_extent_xyz=(P.max(0) - P.min(0)).round(3).tolist(),
        note="PCD 는 지그 상면 내부 ROI 로 크롭된 것으로 보이며 (208x154mm < 230x170mm), 수치 범위가 mm 단위와 일치")
    rep["inputs_after"] = verify_inputs()  # 원본 보존 재확인
    save_json(rep, OUT / "f001_report.json")

    # 시각화: 그룹별 상면도
    fig, ax = plt.subplots(1, 2, figsize=(16, 9))
    cols = dict(jig="0.75", product="C3", magnet="C0")
    for p in parts:
        g = group_of(p["name"])
        V = p["vertices"]
        sub = V[:: max(1, len(V) // 30000)]
        ax[0].scatter(sub[:, 0], sub[:, 2], s=0.05, c=cols[g])
        if g == "product":
            ax[1].scatter(sub[:, 0], sub[:, 2], s=0.05, c=sub[:, 1], cmap="turbo", vmin=15, vmax=36)
    for a, t in zip(ax, ["CAD groups (gray=jig, red=product, blue=magnet) X-Z", "product parts, color = Y height (mm)"]):
        a.set_aspect("equal"); a.set_title(t); a.set_xlabel("X_W"); a.set_ylabel("Z_W")
    plt.tight_layout(); plt.savefig(OUT / "cad_groups.png", dpi=100); plt.close()
    print(rep["chord_error_summary"], rep["jig_up_facing_levels"][:4], rep["unit_consistency"])


if __name__ == "__main__":
    main()
