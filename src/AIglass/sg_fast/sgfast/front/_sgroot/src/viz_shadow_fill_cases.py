"""viz_shadow_fill_cases — '예측 그림자 가장자리 1 px 안쪽에 측정점이 있고 CAD 와 0.3 mm 넘게 다르다'(diag_projector_shadow
채움 확인)가 실제 제품의 어디인지 보여 주는 그림 (시각화 전용, 실험 기록 없음).

입력(읽기 전용): results/f007_diag/projector_shadow/{v4,v6}/prep.npz·maps_p_v4.npz (v4 에서 맞춘 프로젝터 위치), CAD 1028_1 렌더(R12).
상자 선택 규칙(자동, 손으로 고르지 않음): 창 안의 '그림자 1 px 안쪽 + 측정 있음 + CAD 불일치' 픽셀 수가 가장 많은 창부터
  서로 겹치지 않게 촬영당 4개. 단면은 상자 안에서 그런 픽셀이 가장 많은 행(영상 u 방향 = 프로젝터 기선 방향).
출력: results/f007_diag/projector_shadow/fig3_fill_cases_<series>.png, fill_cases.json
주의(2026-10-28 정정): 처음 집계(summary.json fill_check_roi)는 그림자의 두 가장자리를 섞었다. 여기서는 '제품 쪽(가리개 옆)'과
  '그림자 끝쪽(받는 면)'을 나누고, 채움은 '자기 픽셀 CAD 보다 1 mm 넘게 카메라 쪽(앞 표면 높이)'으로 판정한다.
사용: cd src && SG_SERIES=v4 ../.venv/bin/python viz_shadow_fill_cases.py
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from scipy import ndimage  # noqa: E402

import diag_projector_shadow as dps  # noqa: E402
from common import save_json  # noqa: E402

plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
BODY = {1: "COVER_REAR", 2: "TEMPLE_L", 3: "TEMPLE_R", 4: "SPK_R", 5: "SPK_L", 0: "지그", 6: "자석"}
NBOX = 4
COL = dict(nmis=(0.60, 0.25, 0.85), nfab=(0.90, 0.0, 0.0), nok=(1.0, 0.85, 0.0), far=(0.0, 0.70, 0.55), empty_sh=(0.10, 0.30, 0.65),
           empty_lit=(0.0, 0.0, 0.0))


def shift(A, di, dj, fill):
    B = np.full_like(A, fill)
    H, W = A.shape
    B[max(0, -di):H - max(0, di), max(0, -dj):W - max(0, dj)] = A[max(0, di):H - max(0, -di), max(0, dj):W - max(0, -dj)]
    return B


def hillshade(Z, MEAS):
    _, (ir, ic) = ndimage.distance_transform_edt(~MEAS, return_indices=True)   # 빈 픽셀은 최근접 측정값으로 (음영 계산용)
    Zs = Z[ir, ic] / 0.2                                                        # 깊이 → 대략 픽셀 단위 기울기
    gy, gx = np.gradient(Zs)
    sh = np.clip(0.55 + 3.0 * (gx * 0.6 - gy * 0.8) / np.sqrt(1 + gx ** 2 + gy ** 2), 0.05, 1.0)
    rgb = np.repeat(sh[..., None], 3, -1) * 0.85 + 0.1
    rgb[~MEAS] = 0.0
    return rgb


def main(s, parts):
    d = dps.load_series(s, parts)
    M = dict(np.load(dps.OUT / s / "maps_p_v4.npz"))
    UL, MEAS, ROI, code = M["UL"], d["MEAS"], d["ROI"], d["code"]
    H, W = d["H"], d["W"]
    # 예측 그림자 픽셀을 '제품 쪽(가리는 물체 옆)'과 '그림자 끝쪽(받는 면 위)'으로 나눈다.
    #   가리개 경계 = 빛 닿는 픽셀 중, 4-이웃 그림자 픽셀의 CAD 깊이가 1 mm 넘게 더 먼 픽셀 (제품 윗면 가장자리)
    occ = np.zeros((H, W), bool)
    for di, dj in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        occ |= ~UL & shift(UL, di, dj, False) & (shift(d["ZC"], di, dj, np.nan) - d["ZC"] > 1.0)
    other_lit = ~UL & ~occ & d["HIT"]
    dn = ndimage.distance_transform_edt(~occ)
    df = ndimage.distance_transform_edt(~other_lit)
    near = ROI & UL & (dn <= df)
    far = ROI & UL & (df < dn)
    # 받는 면(지그)의 국소 오프셋: 빛 닿는 측정 지그 픽셀 (Zm - ZC) 의 31 px 정규화 평균 (지그 dome 편차 보정, 판정용 아님)
    wj = (~UL & MEAS & (code == 0)).astype(float)
    ej = np.where(wj > 0, (d["Zm"] - d["ZC"]) * d["RAYN"], 0.0)
    cw = ndimage.uniform_filter(wj, 31)
    off = np.where(cw > 0.02, ndimage.uniform_filter(ej, 31) / np.maximum(cw, 1e-9), 0.0)
    fab = MEAS & ((d["ZC"] - d["Zm"]) * d["RAYN"] > 1.0)        # 자기 픽셀 CAD 보다 1 mm 넘게 카메라 쪽 = 앞 표면 높이
    own = MEAS & (np.abs((d["Zm"] - d["ZC"]) * d["RAYN"] - off) <= dps.TAU)
    # CAD 불일치 구역: '자기 CAD 보다 1 mm 넘게 위' 측정 픽셀의 8-연결 덩어리가 빛 닿는 쪽으로 그림자에서 4 px 이상 이어지면
    #   (CAD 에 없는 실제 표면 또는 자세 차이) 덩어리 전체를 채움 판정에서 뺀다. 그림자 옆 1–3 px 빛 쪽 부유점은 덩어리에 남는다.
    dUL = ndimage.distance_transform_edt(~UL)
    lab_f, _ = ndimage.label(fab & d["HIT"], np.ones((3, 3), bool))
    bad = np.unique(lab_f[fab & ~UL & d["HIT"] & (dUL >= 4)])
    mis_zone = np.isin(lab_f, bad[bad > 0])
    NMIS = near & fab & mis_zone                                    # 보라: CAD 불일치 구역 (채움인지 판정 불가)
    NFAB = near & fab & ~mis_zone                                   # 빨강: 제품 쪽 그림자 안, 제품 높이로 뜬 측정점 (채움)
    NOK = near & MEAS & ~fab                                        # 노랑: 제품 쪽 그림자 안, 받는 면 높이 측정점
    FARM = far & MEAS                                               # 청록: 그림자 끝쪽 측정점 (예측 그림자가 실제보다 긺)
    stats = {}
    for name, R, dist in (("near", near, dn), ("far", far, df)):
        for lab, lo, hi in (("1", 0.5, 1.5), ("2", 1.5, 2.5), ("3", 2.5, 3.5), ("4-6", 3.5, 6.5), ("7+", 6.5, 1e9)):
            m = R & (dist > lo) & (dist <= hi)
            mm = m & MEAS
            stats[f"{name}_{lab}"] = dict(n=int(m.sum()), measured_frac=float(mm.sum() / max(m.sum(), 1)),
                                         fabricated_frac_of_measured=float((mm & fab).sum() / max(mm.sum(), 1)),
                                         fill_frac_of_measured=float((mm & fab & ~mis_zone).sum() / max(mm.sum(), 1)),
                                         cad_mismatch_zone_frac_of_measured=float((mm & fab & mis_zone).sum() / max(mm.sum(), 1)),
                                         own_surface_frac_of_measured=float((mm & own).sum() / max(mm.sum(), 1)),
                                         raw_cad_inconsistent_frac_of_measured=float(
                                             (mm & (np.abs(d["Zm"] - d["ZC"]) * d["RAYN"] > dps.TAU)).sum() / max(mm.sum(), 1)))
    lit = ROI & ~UL & MEAS
    stats["lit_reference"] = dict(own_surface_frac=float((lit & own).sum() / lit.sum()),
                                  raw_cad_inconsistent_frac=float((lit & (np.abs(d["Zm"] - d["ZC"]) * d["RAYN"] > dps.TAU)).sum() / lit.sum()))
    SEL = NFAB & (dn <= 3.5)
    pix = float(np.median(d["Zm"][MEAS]) * json.loads(json.dumps(d["info"]))["pixel_grid"]["pitch_u_rad"])
    wh, ww = (50, 70) if s == "v4" else (56, 80)
    cnt = ndimage.uniform_filter(SEL.astype(float), size=(wh, ww), mode="constant") * wh * ww
    boxes = []
    taken = np.zeros((H, W), bool)
    _, (_pr, _pc) = ndimage.distance_transform_edt(~np.isin(code, (1, 2, 3, 4, 5)), return_indices=True)
    for _ in range(NBOX):
        c2 = np.where(taken, -1, cnt)
        r, c = np.unravel_index(np.argmax(c2), c2.shape)
        r0, c0 = int(np.clip(r - wh // 2, 0, H - wh)), int(np.clip(c - ww // 2, 0, W - ww))
        sl = (slice(r0, r0 + wh), slice(c0, c0 + ww))
        taken[max(0, r0 - wh):r0 + 2 * wh, max(0, c0 - ww):c0 + 2 * ww] = True
        # 가장 가까운 제품 body (상자 안 제품 렌더 다수결)
        cb = code[_pr[sl], _pc[sl]][SEL[sl]]                         # 채움 픽셀마다 최근접 제품 렌더 픽셀의 body
        body = int(np.bincount(cb).argmax()) if len(cb) else -1
        rows = SEL[sl].sum(1)
        rsec = r0 + int(np.argmax(rows))
        boxes.append(dict(r0=r0, c0=c0, h=wh, w=ww, body=BODY.get(body, "?"), n_fab_near_le3px=int(SEL[sl].sum()),
                          n_far_measured=int(FARM[sl].sum()), section_row=rsec,
                          size_mm=[round(wh * pix, 1), round(ww * pix, 1)]))
    base = hillshade(d["Zm"], MEAS)
    ov = base.copy()
    ov[ROI & UL & ~MEAS] = COL["empty_sh"]
    ov[FARM] = COL["far"]
    ov[NOK] = COL["nok"]
    ov[NMIS] = COL["nmis"]
    ov[NFAB] = COL["nfab"]
    prod = np.isin(code, (1, 2, 3, 4, 5))
    fig = plt.figure(figsize=(22, 19))
    gs = fig.add_gridspec(3, NBOX, height_ratios=[1.45, 1.0, 0.75], hspace=0.28, wspace=0.18)
    ax0 = fig.add_subplot(gs[0, :])
    ax0.imshow(base, interpolation="nearest")
    for k, b in enumerate(boxes):
        ax0.add_patch(Rectangle((b["c0"] - .5, b["r0"] - .5), b["w"], b["h"], fill=False, ec="red", lw=2.5))
        ax0.text(b["c0"] + b["w"] + 4, b["r0"] + 10, f"{k + 1}", color="red", fontsize=17, weight="bold")
    n1, f1 = stats["near_1"], stats["far_1"]
    ax0.set_title(f"{s}: 측정 깊이 음영 (검정 = 측정 없음).  빨간 상자 = 제품 옆 그림자 안 채움(제품 높이로 뜬 측정점)이 가장 많은 곳 "
                  f"(자동 선택, {wh}×{ww} px ≈ {wh * pix:.0f}×{ww * pix:.0f} mm)\n"
                  f"제품 쪽 그림자 경계 1 px 안쪽: 측정 있음 {n1['measured_frac']:.0%}, 그중 채움(제품 높이로 뜬 점) {n1['fill_frac_of_measured']:.0%}"
                  f" + CAD 불일치 구역 {n1['cad_mismatch_zone_frac_of_measured']:.0%}  |  "
                  f"그림자 끝쪽 1 px 안쪽: 측정 있음 {f1['measured_frac']:.0%}, 그중 지그 정상 측정 {f1['own_surface_frac_of_measured']:.0%}", fontsize=14)
    ax0.axis("off")
    for k, b in enumerate(boxes):
        sl = (slice(b["r0"], b["r0"] + b["h"]), slice(b["c0"], b["c0"] + b["w"]))
        ext = (b["c0"] - .5, b["c0"] + b["w"] - .5, b["r0"] + b["h"] - .5, b["r0"] - .5)
        ax = fig.add_subplot(gs[1, k])
        ax.imshow(ov[sl], interpolation="nearest", extent=ext)
        yy, xx = np.arange(b["r0"], b["r0"] + b["h"]), np.arange(b["c0"], b["c0"] + b["w"])
        ax.contour(xx, yy, UL[sl].astype(float), [0.5], colors="c", linewidths=1.6)
        ax.contour(xx, yy, prod[sl].astype(float), [0.5], colors="lime", linewidths=1.3, linestyles="--")
        ax.axhline(b["section_row"], color="m", lw=1.2, ls=":")
        ax.set_title(f"{k + 1}. {b['body']} 가장자리  (빨강 {b['n_fab_near_le3px']} px)", fontsize=13)
        ax.set_xlabel("열 u (px) → 프로젝터 쪽", fontsize=10)
        ax.tick_params(labelsize=8)
        # 단면
        a2 = fig.add_subplot(gs[2, k])
        r = b["section_row"]
        cs = np.arange(b["c0"], b["c0"] + b["w"])
        zc, zm = d["ZC"][r, cs], np.where(MEAS[r, cs], d["Zm"][r, cs], np.nan)
        ref = np.nanmax(zc)
        a2.plot(cs, ref - zc, "-", c="0.35", lw=2, drawstyle="steps-mid", label="CAD 표면 (R12 자세)")
        for nm, m, cc in (("측정 (빛 닿는 곳)", ~UL[r, cs], "k"), ("제품 쪽 그림자 안: 제품 높이로 뜬 점", NFAB[r, cs], COL["nfab"]),
                          ("제품 쪽 그림자 안: 지그 높이 점", NOK[r, cs], COL["nok"]), ("그림자 끝쪽: 지그 측정점", FARM[r, cs], COL["far"]),
                          ("CAD 불일치 구역 (판정 불가)", NMIS[r, cs], COL["nmis"])):
            a2.plot(cs[m], (ref - zm)[m], "o", ms=4, c=cc, label=nm)
        ulr = UL[r, cs]
        for j in np.flatnonzero(ulr):
            a2.axvspan(cs[j] - .5, cs[j] + .5, color="c", alpha=0.15, lw=0)
        a2.set_title(f"단면: 행 {r} (자홍 점선), 하늘색 띠 = 예측 그림자", fontsize=11)
        a2.set_xlabel("열 u (px)", fontsize=10)
        if k == 0:
            a2.set_ylabel("높이 (mm, 위 = 카메라 쪽)", fontsize=10)
        a2.grid(alpha=0.3)
        a2.tick_params(labelsize=8)
        if k == NBOX - 1:
            a2.legend(fontsize=9, loc="best")
    leg = [Patch(color=COL["nfab"], label="제품 쪽 그림자 안: CAD 보다 1 mm 넘게 위 = 제품 높이로 뜬 가짜 점 (채움)"),
           Patch(color=COL["nok"], label="제품 쪽 그림자 안: 받는 면(지그) 높이 측정점"),
           Patch(color=COL["nmis"], label="CAD 불일치 구역: 떠 있는 면이 빛 닿는 쪽으로 4 px 넘게 이어짐 (실제 표면/자세 차이, 채움 판정 불가)"),
           Patch(color=COL["far"], label="그림자 끝쪽 측정점 (대부분 정상 지그 측정 = 예측 그림자가 실제보다 긺)"),
           Patch(color=COL["empty_sh"], label="예측 그림자 안: 측정 없음"), Patch(color="k", label="예측 그림자 밖: 측정 없음"),
           Patch(fill=False, ec="c", label="하늘색 선 = CAD 로 예측한 프로젝터 그림자 경계"),
           Patch(fill=False, ec="lime", ls="--", label="연두 점선 = CAD 제품 실루엣")]
    fig.legend(handles=leg, loc="lower center", ncol=3, fontsize=11.5, frameon=False)
    fig.subplots_adjust(left=0.04, right=0.99, top=0.95, bottom=0.085)
    fig.savefig(dps.OUT / f"fig3_fill_cases_{s}.png", dpi=100)
    plt.close(fig)
    return dict(boxes=boxes, pixel_mm=pix, rule="창 안 '제품 쪽 그림자 3 px 안 + 채움(CAD 불일치 구역 제외)' 픽셀 수 내림차순, 겹침 금지, 촬영당 4개",
                fill_split=stats,
                definitions=dict(near="예측 그림자 픽셀 중 가리개 경계(제품 윗면 가장자리)에 더 가까운 것", far="그 밖 (그림자 끝, 받는 면 쪽)",
                                 fabricated="자기 픽셀 CAD 보다 광선 방향 1 mm 넘게 카메라 쪽",
                                 fill="fabricated 이고 cad_mismatch_zone 이 아님",
                                 cad_mismatch_zone="fabricated 픽셀의 8-연결 덩어리가 빛 닿는 쪽으로 예측 그림자에서 4 px 이상 이어짐 (CAD 에 없는 실제 표면·자세 차이)",
                                 own_surface="받는 면(지그) 국소 오프셋(31 px 정규화 평균) 보정 후 |오차| <= 0.3 mm"))


if __name__ == "__main__":
    from cad_io import load_cached
    from scene import CAD_CACHE
    parts = load_cached(CAD_CACHE)
    out = {s: main(s, parts) for s in ("v4", "v6")}
    save_json(dict(note="시각화 전용. 상자는 자동 선택(규칙 참조).", **out), dps.OUT / "fill_cases.json")
    print(json.dumps(out, ensure_ascii=False, indent=1)[:3000])
