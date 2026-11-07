"""설명 그림: '2 mm 넘는 잔차가 정합 오류 때문인가?'를 실제 제품 형상 위에서 보여 준다 (사용자 요청 2026-10-28, 기존 PCD 박스 1 예시).

이미 저장된 실험 결과만 읽는다(정합·평가 재실행 없음). viz_maxerr_zoom.load_context 의 픽셀 격자·광선 모델·CAD 장면을 쓴다.
 ① 위에서 본 실제 제품(카메라 픽셀, 음영 + 오차색) 위에 CAD 모서리선과 측정 모서리선(그 부품 라벨 점의 바깥 끝)을 겹치고,
    그림자 쪽 모서리를 따라 행마다 '측정 모서리가 CAD 밖으로 나간 거리'를 표시한다. 반대쪽 모서리의 같은 값도 표시.
 ② 같은 행의 실제 비율(가로·세로 같은 축척) 단면: CAD(부품·지그) + 측정점(오차색).
 ③ 가정 1(강체 정합 오류): 부품 CAD 를 박스 최대점의 잔차 벡터만큼 통째로 옮긴 경우의 같은 단면 (반대쪽 모서리 확인).
 ④ 같은 가정에서 부품 전체 평가점의 오차 지도(현재 vs 옮긴 뒤)와 지표 변화 — 부품 CAD 를 v 만큼 옮기는 것 = 점을 −v 만큼 옮겨 최근접 거리 재계산.
출력: rdir("f006")/viz/explain/<EXP>_box<N>_explain.{png,json}
사용 (src 에서): SG_SERIES=v4 SG_PCD_FILTER=guided1.0 ../.venv/bin/python viz_explain_registration.py Y3_perbody_devsel_trunc 1
"""
from __future__ import annotations

import json
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from common import PCD_PATH, rdir  # noqa: E402
from scene import transform  # noqa: E402
from segment import BODIES  # noqa: E402
from viz_maxerr_zoom import C_JIG, C_MAG, C_MAG_U, C_PROD, C_SH, TAU, _poly, load_context  # noqa: E402

plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
OUT = rdir("f006") / "viz" / "explain"
ERR_COL = {"g": "#16a34a", "o": "#f59e0b", "r": "#dc2626"}


def err_color(e):
    return np.where(e > 1.0, ERR_COL["r"], np.where(e > TAU, ERR_COL["o"], ERR_COL["g"]))


def rays(ctx, rr, cc):
    Bm = _poly(rr, cc, ctx["H"], ctx["W"])
    D = np.c_[Bm @ ctx["cu"], Bm @ ctx["cv"], np.ones(len(rr))]
    return D / np.linalg.norm(D, axis=1, keepdims=True)


def raycast_shift(ctx, rr, cc, body, v):
    """body CAD 를 W 에서 v 만큼 옮긴 장면 raycast (= 그 body 의 광선 원점을 −v)."""
    D = rays(ctx, rr, cc)
    t = np.full(len(D), np.inf); code = np.full(len(D), -1)
    for k, sc, T in ctx["scenes"]:
        o = T[:3, 3] - (v if k == body else 0)
        r = sc.raycast(np.tile(o, (len(D), 1)), D @ T[:3, :3].T)
        bt = r["hit"] & (r["t"] < t)
        t[bt] = r["t"][bt]; code[bt] = k
    return np.where(np.isfinite(t), t * D[:, 2], np.nan), code


def body_segment(code_row, cols, body, c_ref):
    """한 행의 CAD 코드열에서 c_ref 에 가장 가까운 body 구간 [시작, 끝] (열 좌표)."""
    m = code_row == body
    if not m.any():
        return None
    idx = np.nonzero(m)[0]
    breaks = np.nonzero(np.diff(idx) > 1)[0]
    segs = np.split(idx, breaks + 1)
    seg = min(segs, key=lambda s: min(abs(cols[s[0]] - c_ref), abs(cols[s[-1]] - c_ref)))
    return float(cols[seg[0]]), float(cols[seg[-1]])


def main():
    exp = sys.argv[1] if len(sys.argv) > 1 else "Y3_perbody_devsel_trunc"
    box_id = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    tag = sys.argv[3] if len(sys.argv) > 3 else "gt2mm"
    ctx = load_context(exp)
    bj = json.loads((rdir("f006") / "viz" / "top_error" / f"{exp}_{tag}_boxes.json").read_text())
    box = next(b for b in bj["boxes"] if b["id"] == box_id)
    k = box["k_max"]
    body = next(b for b, (n, _) in BODIES.items() if n == box["body"])
    row, col, pix = ctx["row"], ctx["col"], ctx["pix_mm"]
    r0, c0 = int(row[k]), int(col[k])
    LABg, VALg, MEAS, P2S, Z = ctx["LABg"], ctx["VALg"], ctx["MEAS"], ctx["P2S"], ctx["Z"]
    H, W = ctx["H"], ctx["W"]

    # ---- 행마다 CAD 모서리 vs 측정 모서리 (그림자 쪽 = 최대점이 있는 쪽)
    cols_f = np.arange(max(c0 - 40, 0), min(c0 + 140, W - 1), 0.25)
    seg0 = body_segment(raycast_shift(ctx, np.full_like(cols_f, r0), cols_f, body, 0)[1], cols_f, body, c0)
    near_side = "left" if abs(seg0[0] - c0) <= abs(seg0[1] - c0) else "right"
    prof = []
    for rr_ in range(max(r0 - 30, 0), min(r0 + 31, H)):
        code = raycast_shift(ctx, np.full_like(cols_f, rr_), cols_f, body, 0)[1]
        seg = body_segment(code, cols_f, body, c0)
        lab_cols = np.nonzero((LABg[rr_, :] == body) & VALg[rr_, :])[0]
        lab_cols = lab_cols[(lab_cols >= cols_f[0]) & (lab_cols <= cols_f[-1])]
        if seg is None or len(lab_cols) == 0:
            continue
        cad_e, meas_e = (seg[0], lab_cols.min()) if near_side == "left" else (seg[1], lab_cols.max())
        out_mm = (cad_e - meas_e) * pix if near_side == "left" else (meas_e - cad_e) * pix
        far_cad, far_meas = (seg[1], lab_cols.max()) if near_side == "left" else (seg[0], lab_cols.min())
        prof.append(dict(row=rr_, cad_edge=cad_e, meas_edge=float(meas_e), out_mm=float(out_mm), cad_far=far_cad, meas_far=float(far_meas)))
    P0 = next(p for p in prof if p["row"] == r0)
    far_out = (P0["meas_far"] - P0["cad_far"]) * pix if near_side == "left" else (P0["cad_far"] - P0["meas_far"]) * pix

    # ---- 강체 가정: 박스 최대점의 잔차 벡터 v 만큼 body CAD 를 옮김
    E, Pt = ctx["E"], ctx["Pt"]
    Tz = np.load(rdir("experiments") / exp / "transforms.npz")
    Tb = Tz[f"T_WC_body{body}"]
    bsc = next(sc for kk, sc, T in ctx["scenes"] if kk == body)
    Xk = transform(Tb, Pt[[k]])
    rk = bsc.closest(Xk)
    v = (Xk - rk["q"])[0]
    bm = (E["label"] == body) & E["valid"]
    Xb = transform(Tb, Pt[bm])
    e0 = ctx["p2s"][bm]
    e1 = bsc.closest(Xb - v)["dist"]
    corr0, corr1 = e0 <= TAU, e1 <= TAU
    stats = dict(n=int(bm.sum()), shift_mm=v.tolist(), shift_norm_mm=float(np.linalg.norm(v)),
                 before=dict(ratio=float(corr0.mean()), rmse=float(np.sqrt(np.mean(e0[corr0] ** 2))), n_gt1=int((e0 > 1).sum()), n_gt2=int((e0 > 2).sum())),
                 after=dict(ratio=float(corr1.mean()), rmse=float(np.sqrt(np.mean(e1[corr1] ** 2))), n_gt1=int((e1 > 1).sum()), n_gt2=int((e1 > 2).sum())))

    # ---- 단면 (r0 행, body 전체 폭)
    cL, cR = seg0[0] - 18, seg0[1] + 12
    cf = np.arange(cL, cR, 0.05)
    zf0, code0 = raycast_shift(ctx, np.full_like(cf, r0), cf, body, 0)
    zf1, code1 = raycast_shift(ctx, np.full_like(cf, r0), cf, body, v)
    cp = np.arange(int(np.ceil(cL)), int(cR))
    meas = MEAS[r0, cp]; lab = LABg[r0, cp]; val = VALg[r0, cp]
    zm = Z[r0, cp]; e_line = P2S[r0, cp]
    REF = float(np.nanmedian(zm[(lab == body) & val & (np.nan_to_num(e_line, nan=9) <= TAU)]))
    xf, xp = (cf - c0) * pix, (cp - c0) * pix
    hf0, hf1, hm = -(zf0 - REF), -(zf1 - REF), -(zm - REF)
    # 가정 1 에서의 점 오차 (단면 위 평가점)
    idx_line = ctx["IDX"][r0, cp]
    evm = meas & val & (lab == body)
    e_shift_line = np.full(len(cp), np.nan)
    if evm.any():
        e_shift_line[evm] = bsc.closest(transform(Tb, Pt[idx_line[evm]]) - v)["dist"]

    # ================================================================ 그림
    fig = plt.figure(figsize=(21, 17))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.25], height_ratios=[1.0, 1.0], hspace=0.28, wspace=0.12)
    img = ctx["img"].copy()
    ev = MEAS & VALg & (LABg >= 1) & np.isfinite(P2S)
    for key, m in (("g", ev & (P2S <= TAU)), ("o", ev & (P2S > TAU) & (P2S <= 1.0)), ("r", ev & (P2S > 1.0))):
        img[m] = 0.35 * img[m] + 0.65 * np.array(matplotlib.colors.to_rgb(ERR_COL[key]))
    img[MEAS & ~VALg] = (0.3, 0.3, 0.32)

    # ① 위에서 본 실제 제품 + 모서리선
    a = fig.add_subplot(gs[0, 0])
    rs, re_ = max(r0 - 20, 0), min(r0 + 21, H)
    edge_c = P0["cad_edge"]
    cs, ce = (int(max(edge_c - 22, 0)), int(min(edge_c + 32, W))) if near_side == "left" else (int(max(edge_c - 32, 0)), int(min(edge_c + 22, W)))
    a.imshow(img[rs:re_, cs:ce], extent=(cs - 0.5, ce - 0.5, re_ - 0.5, rs - 0.5), interpolation="nearest")
    pv = [p for p in prof if rs <= p["row"] < re_]
    pr = np.array([p["row"] for p in pv])
    a.plot([p["cad_edge"] for p in pv], pr, color="#065f46", lw=3, label="CAD 모서리 (정합된 위치)")
    a.plot([p["meas_edge"] for p in pv], pr, color="#dc2626", lw=2, ls="--", label="측정 모서리 (그 부품 유효 측정점의 바깥 끝)")
    for p in pv:
        if (p["row"] - r0) % 5 == 0 and abs(p["row"] - r0) <= 15:
            a.annotate("", xy=(p["meas_edge"], p["row"]), xytext=(p["cad_edge"], p["row"]), arrowprops=dict(arrowstyle="->", color="#7c2d12", lw=2))
            a.text(min(p["meas_edge"], p["cad_edge"]) - 1.5, p["row"], f"{p['out_mm']:+.1f} mm", ha="right", va="center", fontsize=12,
                   color="#7c2d12", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
    a.axhline(r0, color="k", lw=1, ls=":")
    a.plot(c0, r0, "o", ms=16, mfc="none", mec="k", mew=2.5)
    a.set_xticks([]); a.set_yticks([])
    a.plot([ce - 4 - 1 / pix * 2, ce - 4], [re_ - 3, re_ - 3], color="k", lw=4)
    a.text(ce - 4 - 1 / pix, re_ - 4.5, "2 mm", ha="center", fontsize=11)
    a.legend(loc="upper right", fontsize=11, framealpha=0.92)
    i5 = next((p for p in prof if p["row"] == r0 + 5), None) or next((p for p in prof if p["row"] == r0 - 5), None)
    a.set_title(f"① 위에서 본 실제 {box['body']} 모서리 (카메라 픽셀, 보라 = 그림자)\n"
                f"측정 모서리가 CAD 밖으로 {P0['out_mm']:.1f} mm → 1 mm 옆에서 {i5['out_mm']:.1f} mm (모서리를 따라 급변)", fontsize=12.5, loc="left")

    def draw_section(ax, hf, code, title):
        for cd, colr in [(0, C_JIG), (6, C_MAG), (8, C_MAG_U)] + [(b, C_PROD) for b in BODIES]:
            ax.fill_between(xf, -40, hf, where=code == cd, color=colr, lw=0, step="mid")
        ax.plot(xf, hf, color="#1a1a1a", lw=2, drawstyle="steps-mid")
        ax.set_aspect("equal")
        ax.set_xlim(xf[0], xf[-1]); ax.set_ylim(np.nanmin(hf) - 1.5, max(np.nanmax(hf), np.nanmax(hm)) + 3.5)
        ax.set_ylabel("높이 (mm, ↑ 카메라 쪽)", fontsize=11)
        ax.set_xlabel(f"단면 위치 (mm, 픽셀 {r0}행, 가로·세로 같은 축척)", fontsize=11)
        ax.grid(alpha=0.2)
        ax.set_title(title, fontsize=12.5, loc="left")

    # ② 실제 비율 단면
    a = fig.add_subplot(gs[0, 1])
    draw_section(a, hf0, code0, f"② 같은 자리 단면 (실제 비율): 살구 = 정합된 CAD {box['body']}, 회색 = 지그")
    ok = meas & val & (lab == body)
    a.scatter(xp[ok], hm[ok], c=err_color(np.nan_to_num(e_line[ok])), s=55, zorder=5, edgecolors="k", linewidths=0.4)
    a.scatter(xp[meas & ~val], hm[meas & ~val], marker="x", c="#555", s=40, zorder=5)
    xs_sh = xp[~meas]
    if len(xs_sh):
        a.scatter(xs_sh, np.full(len(xs_sh), np.nanmin(hf0) + 0.5), marker="s", c=[C_SH], s=30, zorder=4)
    cad_x = (P0["cad_edge"] - c0) * pix
    a.annotate(f"CAD로는 이 바깥이 허공\n(지그 바닥은 {-np.nanmin(hf0):.0f} mm 아래)\n그런데 측정면이 {P0['out_mm']:.1f} mm 더 이어짐",
               xy=(0, hm[cp == c0][0]), xytext=(xf[0] + 0.5, np.nanmin(hf0) * 0.45), fontsize=12, color="#b91c1c",
               arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.6), bbox=dict(fc="white", ec="none", alpha=0.85))
    a.annotate("반대쪽 모서리:\n측정 = CAD", xy=((P0["cad_far"] - c0) * pix, 0), xytext=((P0["cad_far"] - c0) * pix - 6, np.nanmin(hf0) * 0.6),
               fontsize=12, color="#065f46", arrowprops=dict(arrowstyle="->", color="#065f46", lw=1.6), bbox=dict(fc="white", ec="none", alpha=0.85))
    a.axvline(cad_x, color="#065f46", lw=1, ls=":")

    # ③ 가정 1: 강체 정합 오류라면 (CAD 통째 이동)
    a = fig.add_subplot(gs[1, 1])
    draw_section(a, hf1, code1, f"③ 가정 '정합이 틀렸다': {box['body']} 를 통째로 {np.linalg.norm(v):.1f} mm 옮겨 빨간 점을 맞추면? (최소 이동)")
    a.plot(xf, hf0, color="#065f46", lw=1.5, ls="--", drawstyle="steps-mid", label="원래(현재) CAD 위치")
    ok2 = ok & np.isfinite(e_shift_line)
    a.scatter(xp[ok2], hm[ok2], c=err_color(e_shift_line[ok2]), s=55, zorder=5, edgecolors="k", linewidths=0.4)
    inner = ok2 & (xp > cad_x)            # 원래 CAD 모서리 안쪽(제품 윗면) 평가점
    bad_in = inner & (e_shift_line > TAU)
    if inner.any():
        j = np.nonzero(inner)[0][len(np.nonzero(inner)[0]) // 2]
        a.annotate(f"빨간 점은 맞지만, 원래 잘 맞던 윗면 점\n{int(bad_in.sum())}/{int(inner.sum())}개가 0.3 mm 넘게 틀어짐 (최대 {np.nanmax(e_shift_line[inner]):.1f} mm)",
                   xy=(xp[j], hm[j]), xytext=(xf[0] + 3, np.nanmin(hf1) * 0.5), fontsize=12, color="#b91c1c",
                   arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.6), bbox=dict(fc="white", ec="none", alpha=0.85))
    a.legend(loc="lower right", fontsize=11)

    # ④ 같은 가정에서 부품 전체
    sub = gs[1, 0].subgridspec(1, 2, wspace=0.05)
    bmask = np.zeros((H, W), bool); bmask[row[bm], col[bm]] = True
    rr_b, cc_b = row[bm], col[bm]
    r_lo, r_hi, c_lo, c_hi = rr_b.min() - 5, rr_b.max() + 6, cc_b.min() - 5, cc_b.max() + 6
    for j, (e_, nm, st) in enumerate(((e0, "현재 (Y3 정합)", stats["before"]), (e1, f"통째로 {np.linalg.norm(v):.1f} mm 옮긴 뒤", stats["after"]))):
        ax = fig.add_subplot(sub[0, j])
        base = ctx["img"][r_lo:r_hi, c_lo:c_hi].copy() * 0.55 + 0.45
        g = np.full((H, W, 3), np.nan)
        g[rr_b, cc_b] = np.array([matplotlib.colors.to_rgb(c) for c in err_color(e_)])
        gg = g[r_lo:r_hi, c_lo:c_hi]
        msk = np.isfinite(gg[..., 0])
        base[msk] = gg[msk]
        ax.imshow(np.clip(base, 0, 1), extent=(c_lo - 0.5, c_hi - 0.5, r_hi - 0.5, r_lo - 0.5), interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{nm}\n대응점 비율 {st['ratio']:.3f}\n1 mm 초과 {st['n_gt1']:,}점 · 2 mm 초과 {st['n_gt2']}점", fontsize=12)
        if j == 0:
            ax.plot(c0, r0, "o", ms=14, mfc="none", mec="k", mew=2)
    fig.text(0.07, 0.505, f"④ 같은 가정을 {box['body']} 전체({stats['n']:,}점)에 적용하면: 한 군데를 맞추려다 부품 곳곳이 틀어진다", fontsize=13.5,
             fontweight="bold")

    fig.suptitle(f"정합 오류인가? — {PCD_PATH.name} · {exp} · 박스 {box_id} ({box['body']}, 최대 {box['max_p2s']:.2f} mm) 를 실제 형상으로 확인",
                 fontsize=16, y=0.955)
    fig.legend(handles=[Patch(color=ERR_COL["g"], label="오차 ≤ 0.3 mm (대응)"), Patch(color=ERR_COL["o"], label="0.3–1 mm"), Patch(color=ERR_COL["r"], label="> 1 mm"),
                        Patch(color=(0.3, 0.3, 0.32), label="센서 무효점"), Patch(color=C_SH, label="빈 픽셀 (그림자)"),
                        Patch(color=C_PROD, label="CAD 제품"), Patch(color=C_JIG, label="CAD 지그")],
               loc="lower center", ncol=7, fontsize=11.5, frameon=False, bbox_to_anchor=(0.5, 0.005))
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{exp}_box{box_id}_explain.png"
    fig.savefig(f, dpi=100, bbox_inches="tight")
    plt.close(fig)
    out = dict(exp=exp, box=box_id, body=box["body"], row=r0, col=c0, side=near_side, edge_profile=prof, far_edge_meas_minus_cad_mm=far_out,
               rigid_shift=stats)
    (OUT / f"{exp}_box{box_id}_explain.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    print(f, "| side", near_side, "| far edge", round(far_out, 2), "| shift", round(stats["shift_norm_mm"], 2), "| before", stats["before"], "| after", stats["after"])
    print("profile (row, out_mm):", [(p["row"], round(p["out_mm"], 2)) for p in prof if (p["row"] - r0) % 5 == 0])


if __name__ == "__main__":
    main()
