"""정합 결과(강체/휨)의 body 별 지그 침투량을 같은 기준으로 비교한다 (Y3NP 평가용).

기준: body 꼭짓점(휨 결과는 deformed_vertices.npz, 강체는 CAD 꼭짓점)을 G_b = T_jig·T_WC_b⁻¹ 로 지그 기준 실제 위치로 옮기고,
휜 지그(jig_warp.npz) 표면까지 부호 거리 s (jig_warp.signed_distance: 모서리 오판 제거) 의 초과 침투 e = max(0, −s − TOL), TOL = 0.1 mm (nonpen_nonrigid 와 같음).
보고: e > 0.02 mm 꼭짓점 수, 최대 e. 참고로 CAD(평판) 지그 기준 최대 침투도 함께 보고.
사용 (src 에서): SG_SERIES=v8 SG_PCD_FILTER=guided1.0 ../.venv/bin/python penetration_report.py <EXP_ID> [<EXP_ID> ...]
"""
from __future__ import annotations

import json
import sys

import numpy as np

from cad_io import load_cached
from common import RESULTS, rdir
from expt import BODY_NAMES, EXP_DIR
from jig_warp import signed_distance, warped_jig_scene
from scene import CAD_CACHE, CadScene, transform
from segment import BODIES

TOL = 0.1


def body_vertices(exp, b, parts_b):
    f = EXP_DIR / exp / "deformed_vertices.npz"
    if f.exists():
        D = np.load(f)
        keys = [f"V_body{b}_part{k}" for k in range(len(parts_b))]
        if all(k in D for k in keys):
            return np.vstack([D[k] for k in keys]), True
    return np.vstack([p["vertices"] for p in parts_b]), False


def main(exps):
    wz = np.load(rdir("f002") / "jig_warp.npz")
    jparts = load_cached(RESULTS / "f001_v4")
    JW = warped_jig_scene(jparts, wz["coef"], int(wz["degree"]))
    JC = CadScene(jparts, groups=("jig",))
    T_jig = np.load(rdir("f002") / "eval_sets.npz")["T_jig"]
    cad = load_cached(CAD_CACHE)
    out = {}
    for exp in exps:
        Tz = np.load(EXP_DIR / exp / "transforms.npz")
        rep = {}
        for b in (1, 2, 3, 4, 5):
            parts_b = [p for p in cad if p["name"] in BODIES[b][1]]
            V, deformed = body_vertices(exp, b, parts_b)
            Y = transform(T_jig @ np.linalg.inv(Tz[f"T_WC_body{b}"]), V)
            s, _ = signed_distance(JW, Y)
            sc, _ = signed_distance(JC, Y)
            e = np.maximum(0, -s - TOL)
            rep[BODY_NAMES[b]] = dict(deformed=deformed, n_excess=int((e > 0.02).sum()), max_excess=float(e.max()),
                                      max_depth_warped=float(max(0, -s.min())), max_depth_cad_flat=float(max(0, -sc.min())))
        out[exp] = rep
        print(exp)
        for nm, r in rep.items():
            print(f"  {nm:10s} {'휨' if r['deformed'] else '강체'} | 초과 침투 꼭짓점 {r['n_excess']:6d} | 최대 초과 {r['max_excess']:.3f} mm"
                  f" | 최대 깊이(휜 지그) {r['max_depth_warped']:.3f} | (평판 CAD 지그) {r['max_depth_cad_flat']:.3f}")
    (EXP_DIR / "penetration_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
