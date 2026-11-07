"""F008: 지그 고정(마그넷 체결) 경계조건을 제약으로 둔 비강체 모델.

지그 기준 자세(R00, T_jig)에서 출발. 지그 마그넷(:1~:17) 바로 위의 각 body 표면점(최근접, ≤4.1mm)을 핀으로 두고
지그 기준 변위 0 을 연성 제약(λ_pin). 핀 사이 휨은 Deformation Graph 로 허용.
대조군: 같은 설정에서 핀 없음 (지그 기준 자세에서 자유 변형).
가설: 실제 변형이 '양끝(체결부) 고정 + 사이 상방 휨' 이라면 핀 모델이 자유 모델과 비슷한 val RMSE 를 내며 변위가 체결부 사이에 집중된다.
"""
import numpy as np

from nonrigid_experiments import run
from rigid_experiments import BSC, PARTS
from segment import BODIES

JIG_MAGNETS = [p for p in PARTS if p["group"] == "magnet" and int(p["name"].split(":")[-1]) <= 17 and "미러" not in p["name"]]


def pins_per_body(max_d=4.5, ends_only=False):
    """ends_only: 템플은 길이(Z_W) 양 끝 마그넷(최소/최대 Z), COVER_REAR 는 폭(X_W) 양 끝, 스피커는 핀 없음."""
    pins = {b: [] for b in BODIES}
    for p in JIG_MAGNETS:
        c = p["vertices"].mean(0)
        best = min(BODIES, key=lambda b: BSC[b].closest(c[None])["dist"][0])
        r = BSC[best].closest(c[None])
        if r["dist"][0] <= max_d:
            pins[best].append(r["q"][0])
    pins = {b: np.array(v) for b, v in pins.items() if v}
    if ends_only:
        out = {}
        for b, v in pins.items():
            nm = BODIES[b][0]
            if nm.startswith("TEMPLE"):
                out[b] = v[[v[:, 2].argmin(), v[:, 2].argmax()]]
            elif nm == "COVER_REAR":
                out[b] = v[[v[:, 0].argmin(), v[:, 0].argmax()]]
        return out
    return pins


def pin_offsets(rigid_exp):
    """체결점(핀)의 지그 명목 자세(T_jig) 대비 부품 강체 자세 차이: |T_jig·T_body⁻¹·q − q| (W, mm)."""
    import json
    from common import rdir
    from expt import EXP_DIR
    from scene import inv, transform
    from rigid_experiments import T_JIG
    Tz = np.load(EXP_DIR / rigid_exp / "transforms.npz")
    out = {}
    for b, q in pins_per_body().items():
        D = T_JIG @ inv(Tz[f"T_WC_body{b}"])
        d = transform(D, q) - q
        out[BODIES[b][0]] = dict(pins_W=np.round(q, 3).tolist(), offset_xyz_mm=np.round(d, 4).tolist(),
                                 offset_norm_mm=np.round(np.linalg.norm(d, axis=1), 4).tolist())
    (rdir("f005") / "pin_offsets.json").write_text(json.dumps(dict(rigid_exp=rigid_exp, note="T_jig 기준 체결점 위치 - 부품 강체 자세 기준 위치", per_body=out), indent=1, ensure_ascii=False))
    return out


if __name__ == "__main__":
    import sys
    from nonrigid_experiments import RIGID_INIT
    po = pin_offsets(RIGID_INIT)
    print({k: v["offset_norm_mm"] for k, v in po.items()})
    pins = pins_per_body()
    print({BODIES[b][0]: len(v) for b, v in pins.items()})
    S = [(0.75, 15), (0.5, 45)]
    run("D07_fixedend_dg_s5_pins", 5, 1e3, lam_m=1, model="dg", mu_p2p=0.05, sched=S, rigid_exp="R00_jig_referenced",
        pins=pins, lam_pin=1e3, hypothesis="지그 체결부(마그넷) 변위 0 + 사이 휨 허용 (지그 기준 자세에서 출발)")
    run("D08_free_from_jig_dg_s5", 5, 1e3, lam_m=1, model="dg", mu_p2p=0.05, sched=S, rigid_exp="R00_jig_referenced",
        hypothesis="대조군: 지그 기준 자세에서 핀 없이 자유 변형")
    ends = pins_per_body(ends_only=True)
    print("ends-only pins", {BODIES[b][0]: len(v) for b, v in ends.items()})
    run("D09_bothends_dg_s5_pins", 5, 1e3, lam_m=1, model="dg", mu_p2p=0.05, sched=S, rigid_exp="R00_jig_referenced",
        pins=ends, lam_pin=1e3, hypothesis="'양끝 고정' 모델: 템플 길이 양끝·전면 폭 양끝 체결점만 변위 0, 스피커 자유")
    run("D10_bothends_dg_s10_pins", 10, 1e3, lam_m=1, model="dg", mu_p2p=0.05, sched=S, rigid_exp="R00_jig_referenced",
        pins=ends, lam_pin=1e3, hypothesis="양끝 고정 + 더 매끈한 휨(노드 10mm)")
