"""정합 결과의 남은 지그 침투 위치 지도 (위에서 본 X–Z). 침투 = jig_warp.signed_distance (면 내부 + 광선 점유), 0.1 mm 허용.
번호 = 0.2 mm 넘는 침투 영역(1 mm 연결 묶음), 깊이 순. 괄호 = 강체 정합 직후 깊이 / 설계 위치 그대로일 때 깊이.
사용 (src 에서): SG_SERIES=v8 SG_PCD_FILTER=guided1.0 ../.venv/bin/python viz_penetration_map.py <EXP_ID>
출력: EXP_DIR/<EXP_ID>/penetration_map.png, penetration_regions.json
"""
from __future__ import annotations

import json
import sys

import matplotlib
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from cad_io import load_cached  # noqa: E402
from common import rdir  # noqa: E402
from expt import BODY_NAMES, EXP_DIR  # noqa: E402
from jig_warp import signed_distance, warp_vertices, warped_jig_scene  # noqa: E402
from nonrigid import DeformableBody  # noqa: E402
from scene import CAD_CACHE, transform  # noqa: E402
from segment import BODIES  # noqa: E402

plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False
TOL, LABEL_MIN = 0.1, 0.2
CM = LinearSegmentedColormap.from_list("depth", ["#fdae61", "#f46d43", "#d73027", "#67000d"])


def main(exp):
    d = EXP_DIR / exp
    cad = load_cached(CAD_CACHE); wz = np.load(rdir("f002") / "jig_warp.npz")
    JW = warped_jig_scene(cad, wz["coef"], int(wz["degree"]))
    jig = [p for p in cad if p["group"] == "jig"][0]
    Vj = warp_vertices(jig["vertices"], wz["coef"], int(wz["degree"]))
    T_jig = np.load(rdir("f002") / "eval_sets.npz")["T_jig"]
    Tz = np.load(d / "transforms.npz")
    Dz = np.load(d / "deformed_vertices.npz") if (d / "deformed_vertices.npz").exists() else None
    fig, ax = plt.subplots(figsize=(10, 11.5))
    rng = np.random.default_rng(0)
    js = rng.choice(len(Vj), 60000, replace=False)
    ax.scatter(Vj[js, 0], Vj[js, 2], s=0.3, c="#dcdfe4", lw=0, rasterized=True)
    regions = []
    for b in (1, 2, 3, 4, 5):
        parts_b = [p for p in cad if p["name"] in BODIES[b][1]]
        db = DeformableBody(parts_b)
        V = np.vstack([Dz[f"V_body{b}_part{k}"] for k in range(len(parts_b))]) if Dz is not None else db.V0
        G = T_jig @ np.linalg.inv(Tz[f"T_WC_body{b}"])
        Y = transform(G, V)
        dep = np.maximum(0, -signed_distance(JW, Y)[0])
        dep_r = np.maximum(0, -signed_distance(JW, transform(G, db.V0))[0])
        dep_n = np.maximum(0, -signed_distance(JW, db.V0)[0])
        sel = np.arange(0, len(Y), max(1, len(Y) // 30000))
        ax.scatter(Y[sel, 0], Y[sel, 2], s=0.5, c="#9fb4d3", lw=0, rasterized=True)
        pen = np.nonzero(dep > TOL)[0]
        if len(pen):
            o = pen[np.argsort(dep[pen])]
            ax.scatter(Y[o, 0], Y[o, 2], s=3, c=CM(np.clip((dep[o] - TOL) / 0.6, 0, 1)), lw=0, rasterized=True)
            pr = cKDTree(Y[pen]).query_pairs(1.0, output_type="ndarray")
            A = sp.coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(pen),) * 2)
            nc, lab = connected_components(A, directed=False)
            for c in range(nc):
                m = pen[lab == c]; j = m[np.argmax(dep[m])]
                regions.append(dict(body=BODY_NAMES[b], n=int(len(m)), depth=float(dep[m].max()), depth_rigid=float(dep_r[m].max()),
                                    depth_design=float(dep_n[m].max()), pos=Y[j].round(2).tolist()))
    regions.sort(key=lambda r: -r["depth"])
    big = [r for r in regions if r["depth"] > LABEL_MIN]
    for k, r in enumerate(big, 1):
        x, z = r["pos"][0], r["pos"][2]
        ax.scatter([x], [z], s=260, facecolors="none", edgecolors="#1f4fd1", lw=1.6)
        ax.annotate(str(k), (x, z), xytext=(7, -7), textcoords="offset points", color="#1f4fd1", fontsize=11, fontweight="bold")
    ax.set_aspect("equal"); ax.invert_yaxis(); ax.set_xlabel("X (mm)"); ax.set_ylabel("Z (mm)")
    ax.set_title(f"남은 지그 침투 위치 — 위에서 본 전체 ({exp})\n색 점 = 휜 지그 속 0.1 mm 넘게 들어간 CAD 꼭짓점, 파란 원·번호 = 0.2 mm 넘는 영역", fontsize=12)
    sm = plt.cm.ScalarMappable(cmap=CM, norm=plt.Normalize(TOL, TOL + 0.6))
    cb = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02); cb.set_label("지그 속 깊이 (mm)")
    lines = [f"{k}. {r['body']} {r['depth']:.2f} mm (강체 직후 {r['depth_rigid']:.2f} / 설계 위치 {r['depth_design']:.2f}), 꼭짓점 {r['n']}"
             for k, r in enumerate(big, 1)]
    fig.text(0.06, 0.012, "\n".join(lines), fontsize=9, va="bottom", family="AppleGothic")
    fig.subplots_adjust(bottom=0.06 + 0.017 * len(lines), top=0.93, left=0.08, right=0.95)
    fig.savefig(d / "penetration_map.png", dpi=130); plt.close(fig)
    (d / "penetration_regions.json").write_text(json.dumps(regions, ensure_ascii=False, indent=1))
    for line in lines:
        print(line)


if __name__ == "__main__":
    main(sys.argv[1])
