"""최대 오차 위치 확대 + 단면 (사용자 요청 2026-10-28: E1 Y3-A 최대오차 부분을 상자로 표시하고 그 구간을 확대).

viz_edge_extrap_v4 (figD) 와 같은 형식: 왼쪽 = 전체 음영 렌더(상자) + 확대, 오른쪽 = 같은 단면의
 ① 정합된 CAD 설계 형상, ② + 카메라 PCD 측정점(라벨·센서 유효 여부별), ③ 단면 점별 오차 p2s.
 - 픽셀 격자: pixgrid.pixel_grid(원본 PCD). 픽셀 → 광선: u=x/z, v=y/z 를 (row, col) 4차 다항으로 적합.
 - CAD: 지그·자석 = T_jig, 제품 body = 실험의 T_WC_body + 변형 정점(deformed_vertices.npz). 단면은 0.05 px 간격 광선 raycast.
 - 오차: 실험 residuals.npz 의 p2s (해당 body CAD 까지 3D 최단거리, 평가 정의 그대로). 정합·평가를 다시 하지 않는다.
CAD 를 쓰는 설명 그림이다. expt.record 를 호출하지 않는다.
다른 스크립트(viz_top_error_boxes --detail)는 load_context + render_detail 로 임의의 점(박스별 최대점)을 그린다.
 - 단면 방향 auto: 그 점에서 경계(빈 픽셀·센서 무효·다른 라벨)까지 거리장의 기울기 방향 (경계를 가로지르는 단면)
 - 자석: 자석 정합 시리즈(eval_sets 에 T_mag)는 수용된 자석을 그 자세로, 나머지 CAD 자석은 T_jig 로 그린다. 자석 라벨(-2) 점 별도 표시
 - 높이·잔차는 평가 좌표(필터 시리즈는 필터 PCD), 픽셀 격자·음영은 원본 PCD
출력: rdir("f006")/viz/maxerr/<EXP>_maxerr_zoom.{png,json}
사용 (src 에서): SG_SERIES=v6 ../.venv/bin/python viz_maxerr_zoom.py Y3A_TRrigid_perbody_devsel [col|row|auto]
"""
from __future__ import annotations

import json
import sys

import matplotlib
import numpy as np
from scipy import ndimage

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from cad_io import load_cached  # noqa: E402
from common import PCD_FILTER, PCD_PATH, SERIES, load_pcd, load_points, rdir  # noqa: E402
from nonrigid_experiments import bodies  # noqa: E402
from pixgrid import pixel_grid  # noqa: E402
from scene import CAD_CACHE, CadScene  # noqa: E402
from segment import BODIES  # noqa: E402

plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
TAU = 0.3
STEP = 0.05
HALF = 18          # 단면 반길이 (px)
ZOOM = 26          # 확대 창 반폭 (px)
OUT = rdir("f006") / "viz" / "maxerr"
C_PROD, C_JIG, C_MAG, C_MAG_U = (0.96, 0.86, 0.68), (0.80, 0.80, 0.80), (0.62, 0.72, 0.86), (0.80, 0.86, 0.95)
C_PCD, C_BAD, C_SH, C_INV, C_UNL = "#0a58ca", "#dc2626", (0.86, 0.83, 0.96), "#6b7280", "#7c3aed"
# 6 = 자석(자석 정합 없는 시리즈는 전부, 자석 정합 시리즈는 실물 확인·수용분), 8 = 실물 미확인 CAD 자석(자석 정합 시리즈)
CODE_NAME = {0: "지그", 6: "자석", 8: "CAD 자석(실물 미확인)"} | {b: n for b, (n, _) in BODIES.items()}


def _poly(r, c, H, W, deg=4):
    rn = (np.asarray(r, float) - H / 2) / (H / 2)
    cn = (np.asarray(c, float) - W / 2) / (W / 2)
    return np.stack([rn ** p * cn ** q for p in range(deg + 1) for q in range(deg + 1 - p)], 1)


def load_context(exp):
    """실험 하나의 그림 공통 자료(픽셀 격자, 잔차, CAD 장면, 음영 렌더)를 한 번 읽는다."""
    P = load_pcd()
    Pt = load_points() if PCD_FILTER else P
    row, col, info = pixel_grid(P)
    H, W = info["n_rows"], info["n_cols"]
    E = np.load(rdir("f002") / "eval_sets.npz")
    lab, valid = E["label"].astype(int), E["valid"]
    ed = rdir("experiments") / exp
    rec = json.loads((ed / "record.json").read_text())
    R = np.load(ed / "residuals.npz")
    p2s = np.full(len(P), np.nan); p2s[R["idx"]] = R["p2s"]
    p2pl = np.full(len(P), np.nan); p2pl[R["idx"]] = R["p2pl"]
    pix_mm = float(np.median(P[:, 2])) * 0.5 * (info["pitch_u_rad"] + info["pitch_v_rad"])
    IDX = np.full((H, W), -1); IDX[row, col] = np.arange(len(P))
    MEAS = IDX >= 0
    Z = np.full((H, W), np.nan); Z[row, col] = Pt[:, 2]
    Zraw = np.full((H, W), np.nan); Zraw[row, col] = P[:, 2]
    LABg = np.full((H, W), -9); LABg[row, col] = lab
    VALg = np.zeros((H, W), bool); VALg[row, col] = valid
    P2S = np.full((H, W), np.nan); P2S[row, col] = p2s
    # 픽셀 → 광선 (4차 다항)
    A = _poly(row, col, H, W)
    cu = np.linalg.lstsq(A, P[:, 0] / P[:, 2], rcond=None)[0]
    cv = np.linalg.lstsq(A, P[:, 1] / P[:, 2], rcond=None)[0]
    ray_fit_rms = float(np.sqrt(np.mean((A @ cu - P[:, 0] / P[:, 2]) ** 2 + (A @ cv - P[:, 1] / P[:, 2]) ** 2)) * np.median(P[:, 2]))
    parts = load_cached(CAD_CACHE)
    Tz = np.load(ed / "transforms.npz")
    dvf = ed / "deformed_vertices.npz"
    Vd = np.load(dvf) if dvf.exists() else None
    scenes = [(0, CadScene(parts, groups=("jig",)), E["T_jig"])]
    fitted = {str(n): E["T_mag"][i] for i, n in enumerate(E["magnet_names"])} if "T_mag" in E.files else {}
    rest = tuple(p["name"] for p in parts if p["group"] == "magnet" and p["name"] not in fitted)
    scenes.append((8 if "T_mag" in E.files else 6, CadScene(parts, groups=("magnet",), names=rest), E["T_jig"]))
    scenes += [(6, CadScene(parts, groups=("magnet",), names=(n,)), T) for n, T in fitted.items()]
    for b, db in bodies().items():
        vo = None if Vd is None else [Vd[f"V_body{b}_part{k}"] for k in range(len(db.parts))]
        scenes.append((b, CadScene(db.parts, groups=("product",), vertices_override=vo), Tz[f"T_WC_body{b}"]))
    # 음영 렌더 (원본 측정 깊이, 빈 픽셀은 최근접 측정값으로 채운 뒤 보라)
    fill = ndimage.distance_transform_edt(~MEAS, return_distances=False, return_indices=True)
    gy, gx = np.gradient(-Zraw[tuple(fill)], pix_mm)
    nrm = np.dstack([-gx, gy, np.ones_like(gx)]); nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    L = np.array([-0.6, 0.6, 1.0]); L /= np.linalg.norm(L)
    sh = 0.25 + 0.75 * np.clip((nrm * L).sum(2), 0, 1)
    img = np.dstack([sh, sh, sh])
    img[MEAS & (LABg >= 1)] *= np.array([1.0, 0.93, 0.82])
    img[~MEAS] = C_SH
    img = np.clip(img, 0, 1)
    # 경계(빈 픽셀·센서 무효·다른 라벨) 거리장: auto 단면 방향용
    BND = ~MEAS | (MEAS & ~VALg) | (LABg < 1)
    dist_bnd = ndimage.distance_transform_edt(~BND)
    return dict(exp=exp, P=P, Pt=Pt, row=row, col=col, info=info, H=H, W=W, E=E, lab=lab, valid=valid, rec=rec, p2s=p2s, p2pl=p2pl,
                pix_mm=pix_mm, IDX=IDX, MEAS=MEAS, Z=Z, LABg=LABg, VALg=VALg, P2S=P2S, cu=cu, cv=cv, ray_fit_rms=ray_fit_rms,
                scenes=scenes, img=img, dist_bnd=dist_bnd, magnet_fitted=list(fitted))


def raycast(ctx, rr, cc):
    Bm = _poly(rr, cc, ctx["H"], ctx["W"])
    D = np.c_[Bm @ ctx["cu"], Bm @ ctx["cv"], np.ones(len(rr))]
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    t = np.full(len(D), np.inf); code = np.full(len(D), -1)
    for k, sc, T in ctx["scenes"]:
        r = sc.raycast(np.tile(T[:3, 3], (len(D), 1)), D @ T[:3, :3].T)
        bt = r["hit"] & (r["t"] < t)
        t[bt] = r["t"][bt]; code[bt] = k
    return np.where(np.isfinite(t), t * D[:, 2], np.nan), code


def auto_cut(ctx, r0, c0, rad=4):
    """경계 거리장의 국소 기울기 방향: 열 방향 변화가 크면 행 고정(가로) 단면, 아니면 열 고정(세로) 단면."""
    d = ctx["dist_bnd"]
    sl = d[max(r0 - rad, 0):r0 + rad + 1, max(c0 - rad, 0):c0 + rad + 1]
    gr, gc = np.gradient(sl)
    return "row" if np.abs(gc).mean() >= np.abs(gr).mean() else "col"


def render_detail(ctx, kmax, cut, out_png, title, point_name="최대점"):
    """PCD 점 kmax 를 지나는 단면의 상세 그림(figD 형식)을 out_png 에 저장하고 요약 dict 를 반환."""
    EXP, P, row, col = ctx["exp"], ctx["P"], ctx["row"], ctx["col"]
    lab, rec, p2s, p2pl, pix_mm = ctx["lab"], ctx["rec"], ctx["p2s"], ctx["p2pl"], ctx["pix_mm"]
    IDX, MEAS, Z, LABg, VALg, P2S, img = ctx["IDX"], ctx["MEAS"], ctx["Z"], ctx["LABg"], ctx["VALg"], ctx["P2S"], ctx["img"]
    r0, c0 = int(row[kmax]), int(col[kmax])
    CUT = auto_cut(ctx, r0, c0) if cut == "auto" else cut

    # 단면 (최대점을 지나는 열 또는 행)
    s_px = np.arange(-HALF, HALF + 1)
    s_f = np.arange(-HALF - 0.5, HALF + 0.5 + 1e-9, STEP)
    H, W = ctx["H"], ctx["W"]
    if CUT == "col":
        pr, pc = r0 + s_px, np.full_like(s_px, c0)
        fr, fc = r0 + s_f, np.full_like(s_f, c0)
    else:
        pr, pc = np.full_like(s_px, r0), c0 + s_px
        fr, fc = np.full_like(s_f, r0), c0 + s_f
    pr, pc = np.clip(pr, 0, H - 1), np.clip(pc, 0, W - 1)
    zf, cf = raycast(ctx, fr, fc)
    zc_px, cc_px = raycast(ctx, pr.astype(float), pc.astype(float))
    idx_line = IDX[pr, pc]
    meas = idx_line >= 0
    zm = np.where(meas, Z[pr, pc], np.nan)
    lab_line = np.where(meas, LABg[pr, pc], -9)
    val_line = np.where(meas, VALg[pr, pc], False)
    p2s_line = np.where(meas, P2S[pr, pc], np.nan)
    body = int(lab[kmax])
    REF = float(np.nanmedian(zm[(lab_line == body) & val_line & (p2s_line <= TAU)]))
    h_f, h_c, h_m = -(zf - REF), -(zc_px - REF), -(zm - REF)
    x_f, x_px = s_f * pix_mm, s_px * pix_mm
    YL = (np.nanmin(np.r_[h_f, h_m]) - 0.6, np.nanmax(np.r_[h_f, h_m]) + 0.9)

    # ---------------------------------------------------------------- 그림
    fig = plt.figure(figsize=(20, 15.5))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.05, 2.5], hspace=0.34, wspace=0.14)
    m = (rec.get("metrics_rawpcd") or rec["metrics"])["product_all"]

    # 왼쪽 위: 전체 + 상자
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(img, interpolation="nearest")
    ax0.add_patch(Rectangle((c0 - ZOOM, r0 - ZOOM), 2 * ZOOM, 2 * ZOOM, fill=False, ec=C_BAD, lw=2.5))
    ax0.annotate(f"{p2s[kmax]:.2f} mm", (c0 - ZOOM, r0 - ZOOM), xytext=(-10, -40), textcoords="offset points",
                 ha="right", color=C_BAD, fontsize=12, arrowprops=dict(arrowstyle="->", color=C_BAD))
    ax0.set_xticks([]); ax0.set_yticks([])
    ax0.set_title(f"어디인가: {BODIES[body][0]} (픽셀 {r0}행 {c0}열, 빨간 상자)", fontsize=12)

    # 왼쪽 아래: 확대
    ax1 = fig.add_subplot(gs[1:, 0])
    sl = (slice(max(r0 - ZOOM, 0), min(r0 + ZOOM + 1, H)), slice(max(c0 - ZOOM, 0), min(c0 + ZOOM + 1, W)))
    ext = (sl[1].start - 0.5, sl[1].stop - 0.5, sl[0].stop - 0.5, sl[0].start - 0.5)
    ax1.imshow(img[sl], interpolation="nearest", extent=ext)
    rr, cc = np.mgrid[sl]
    ov = np.zeros(rr.shape + (4,))
    lw_ = LABg[sl]; vw = VALg[sl]; ew = P2S[sl]; mw = MEAS[sl]
    ov[mw & ~vw] = (0.25, 0.25, 0.28, 0.75)                                        # 센서 무효점
    ov[mw & vw & (lw_ == -1)] = (0.49, 0.23, 0.93, 0.45)                            # 미분류
    ov[mw & vw & (lw_ == -2)] = (0.11, 0.31, 0.85, 0.55)                            # 자석 라벨
    ov[mw & vw & (lw_ >= 1) & (ew > TAU) & (ew <= 1.0)] = (1.0, 0.6, 0.0, 0.85)     # 0.3–1 mm
    ov[mw & vw & (lw_ >= 1) & (ew > 1.0)] = (0.86, 0.15, 0.15, 0.95)                # > 1 mm
    ax1.imshow(ov, interpolation="nearest", extent=ext)
    # CAD 자석 윤곽 (같은 창의 픽셀 중심 raycast)
    zc_w, cc_w = raycast(ctx, rr.ravel().astype(float), cc.ravel().astype(float))
    cc_w = cc_w.reshape(rr.shape)
    for code, colr, lw in [(body, "#065f46", 2.0), (8, "#93a5c8", 2.5), (6, "#1d4ed8", 3.0)]:   # 자석 윤곽을 위에 (경계가 겹침)
        if (cc_w == code).any():
            ax1.contour(cc[0], rr[:, 0], (cc_w == code).astype(float), levels=[0.5], colors=[colr], linewidths=lw,
                        linestyles="-" if code == body else ("--" if code == 6 else ":"))
    if CUT == "col":
        ax1.plot([c0, c0], [r0 - HALF - 0.5, r0 + HALF + 0.5], color=C_BAD, lw=2.5)
    else:
        ax1.plot([c0 - HALF - 0.5, c0 + HALF + 0.5], [r0, r0], color=C_BAD, lw=2.5)
    ax1.plot(c0, r0, "o", ms=20, mfc="none", mec=C_BAD, mew=2.5)
    ax1.set_xticks([]); ax1.set_yticks([])
    ax1.set_title(f"확대: 음영 + 오차 (빨간 선 = 단면, ◯ = {point_name})", fontsize=11.5)
    ax1.legend(handles=[Patch(color=C_SH, label="빈 픽셀 (측정 없음)"), Patch(color=(0.25, 0.25, 0.28, 0.75), label="센서 무효점 (SOR·radius 제외)"),
                        Patch(color=(0.49, 0.23, 0.93, 0.45), label="미분류 점 (라벨 없음)"),
                        Patch(color=(0.11, 0.31, 0.85, 0.55), label="자석 라벨 점 (평가 제외)"),
                        Patch(color=(1.0, 0.6, 0.0, 0.85), label="제품 오차 0.3–1 mm"), Patch(color=(0.86, 0.15, 0.15, 0.95), label="제품 오차 > 1 mm"),
                        Line2D([], [], color="#1d4ed8", ls="--", lw=2, label="CAD 자석 윤곽" + (" (실물 확인)" if ctx["magnet_fitted"] else "")),
                        *([Line2D([], [], color="#93a5c8", ls=":", lw=2.5, label="CAD 자석 윤곽 (실물 미확인)")] if ctx["magnet_fitted"] else []),
                        Line2D([], [], color="#065f46", lw=2, label=f"CAD {BODIES[body][0]} 윤곽")],
               loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=10.5, frameon=False)

    def draw_cad(ax, alpha=1.0, outline=True):
        for code, colr in [(0, C_JIG), (6, C_MAG), (8, C_MAG_U)] + [(b, C_PROD) for b in BODIES]:
            ax.fill_between(x_f, YL[0], h_f, where=cf == code, color=colr, alpha=alpha, lw=0, step="mid")
        if outline:
            ax.plot(x_f, h_f, color="#1a1a1a", lw=2.2, alpha=alpha, drawstyle="steps-mid")

    def base(ax, title):
        ax.set_xlim(x_f[0], x_f[-1]); ax.set_ylim(*YL)
        ax.set_ylabel("높이 (mm)\n↑ 카메라 쪽", fontsize=11)
        ax.grid(alpha=0.25)
        ax.set_title(title, fontsize=13.5, loc="left", fontweight="bold")

    def label_regions(ax, y):
        seg_start = 0
        for i in range(1, len(cf) + 1):
            if i == len(cf) or cf[i] != cf[seg_start]:
                if cf[seg_start] >= 0 and (x_f[i - 1] - x_f[seg_start]) > 0.5:
                    ax.text((x_f[seg_start] + x_f[i - 1]) / 2, y, CODE_NAME.get(int(cf[seg_start]), "?"), ha="center", fontsize=11.5,
                            bbox=dict(fc="white", ec="none", alpha=0.75, pad=1))
                seg_start = i

    # ① CAD
    a = fig.add_subplot(gs[0, 1])
    mag_txt = "자석 = 자석별 정합(수용분)·나머지 지그 정합" if ctx["magnet_fitted"] else "지그·자석 = 지그 정합"
    base(a, f"① 정합된 CAD 설계 형상 ({EXP}: 제품 = 부품별 정합·변형, {mag_txt})")
    draw_cad(a)
    label_regions(a, YL[1] - 0.55)

    # 자석 윤곽 위치 차: 자석 윗면과 기준면의 중간 높이에서 CAD·실측이 그 높이를 지나는 위치 비교 (단면에 자석이 있을 때만)
    shift = None
    if (cf == 6).any():
        hth = 0.5 * float(np.nanmax(h_f[cf == 6]))
        up = np.nonzero((cf == 6) & (h_f >= hth))[0]
        mi = np.nonzero(meas)[0]
        hm_, xm_ = h_m[mi], x_px[mi]
        k_up = next((j for j in range(1, len(mi)) if hm_[j] >= hth and hm_[j - 1] < hth), None)
        if len(up) and k_up is not None:
            xr = float(np.interp(hth, [hm_[k_up - 1], hm_[k_up]], [xm_[k_up - 1], xm_[k_up]]))
            k_dn = next((j for j in range(k_up + 1, len(mi)) if hm_[j] < hth), None)
            last_hi = mi[k_dn - 1] if k_dn is not None else mi[-1]
            nxt = mi[k_dn] if k_dn is not None else None
            # 내려가는 면: 높은 마지막 측정점 다음이 빈 픽셀이면 그 경계(반 픽셀)까지만 알 수 있다
            xf_meas = None if nxt is None else float(np.interp(hth, [h_m[nxt], h_m[last_hi]], [x_px[nxt], x_px[last_hi]])) \
                if nxt == last_hi + 1 else float(x_px[last_hi] + 0.5 * pix_mm)
            shift = dict(h_mm=hth, cad_rise_mm=float(x_f[up[0]]), meas_rise_mm=xr, rise_shift_mm=xr - float(x_f[up[0]]),
                         cad_fall_mm=float(x_f[up[-1]]), meas_fall_mm=xf_meas,
                         fall_shift_mm=None if xf_meas is None else xf_meas - float(x_f[up[-1]]),
                         fall_next_pixel_empty=bool(nxt is not None and nxt != last_hi + 1))

    # ② + PCD 점
    a = fig.add_subplot(gs[1, 1])
    base(a, "② + 카메라 PCD 측정점 (같은 단면의 픽셀)")
    draw_cad(a, alpha=0.5)
    pb = meas & val_line & (lab_line == body)
    a.plot(x_px[pb], h_m[pb], "o", color=C_PCD, ms=9, zorder=5, label=f"{BODIES[body][0]} 라벨 측정점 (평가 대상)")
    pu = meas & val_line & (lab_line == -1)
    a.plot(x_px[pu], h_m[pu], "s", color=C_UNL, ms=8, zorder=5, label="미분류 측정점 (평가 제외)")
    pm_ = meas & val_line & (lab_line == -2)
    a.plot(x_px[pm_], h_m[pm_], "D", color="#1d4ed8", ms=7, zorder=5, label="자석 라벨 측정점 (평가 제외)")
    pj = meas & val_line & (lab_line == 0)
    a.plot(x_px[pj], h_m[pj], "o", color="#9ca3af", ms=7, zorder=5, label="지그 라벨 측정점")
    po = meas & val_line & (lab_line >= 1) & (lab_line != body)
    a.plot(x_px[po], h_m[po], "o", color="#0e7490", ms=7, zorder=5, label="다른 부품 라벨 측정점")
    pi = meas & ~val_line
    a.plot(x_px[pi], h_m[pi], "x", color=C_INV, ms=9, mew=2, zorder=5, label="센서 무효 측정점 (평가 제외)")
    bad = pb & (p2s_line > TAU)
    a.plot(x_px[bad], h_m[bad], "o", mfc="none", mec=C_BAD, mew=2.5, ms=16, zorder=6, label="대응점 없음 (p2s > 0.3 mm)")
    i0 = HALF
    under = CODE_NAME.get(int(cc_px[i0]), "없음")
    a.annotate(f"{point_name} ({BODIES[body][0]} 라벨로 평가됨)\n"
               f"· {BODIES[body][0]} CAD까지 3D 최단거리 p2s = {p2s_line[i0]:.2f} mm\n"
               f"· 이 픽셀 광선이 처음 만나는 CAD 면 = {under} (측정이 {abs(gap0 := h_m[i0] - h_c[i0]):.2f} mm {'아래' if gap0 < 0 else '위'})",
               xy=(x_px[i0], h_m[i0]), xytext=(x_f[0] + 0.1, YL[1] - 0.35), va="top", fontsize=11.5, color=C_BAD,
               bbox=dict(fc="white", ec="none", alpha=0.85, pad=2), arrowprops=dict(arrowstyle="->", color=C_BAD, lw=1.5))
    if np.isfinite(h_c[i0]):
        a.annotate("", xy=(x_px[i0], h_c[i0]), xytext=(x_px[i0], h_m[i0]), arrowprops=dict(arrowstyle="<->", color=C_BAD, lw=1.6))
    if shift is not None:
        a.annotate("", xy=(shift["meas_rise_mm"], shift["h_mm"]), xytext=(shift["cad_rise_mm"], shift["h_mm"]),
                   arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=2.2))
        if shift["meas_fall_mm"] is not None:
            a.annotate("", xy=(shift["meas_fall_mm"], shift["h_mm"]), xytext=(shift["cad_fall_mm"], shift["h_mm"]),
                       arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=2.2))
        a.text((shift["cad_fall_mm"] + x_f[-1]) / 2, shift["h_mm"] - 1.1,
               f"실측 자석 윤곽이 CAD 자석보다\n{shift['rise_shift_mm']:+.2f} mm(올라가는 면)"
               + (f", {shift['fall_shift_mm']:+.2f} mm(내려가는 면)" if shift["fall_shift_mm"] is not None else "")
               + "\n어긋나 있다 (높이 " + f"{shift['h_mm']:.1f} mm 기준)", ha="center", va="top", fontsize=11, color="#1d4ed8",
               bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))
    a.legend(loc="lower left", fontsize=10, framealpha=0.95, ncol=2)

    # ③ 점별 오차
    a = fig.add_subplot(gs[2, 1])
    a.set_xlim(x_f[0], x_f[-1])
    ev = np.isfinite(p2s_line)
    colr = np.where(p2s_line[ev] > 1.0, C_BAD, np.where(p2s_line[ev] > TAU, "#f59e0b", "#16a34a"))
    a.bar(x_px[ev], p2s_line[ev], width=pix_mm * 0.8, color=colr, zorder=3)
    a.axhline(TAU, color="k", ls="--", lw=1.5); a.text(x_f[-1], TAU, " 대응 기준 0.3 mm", va="bottom", ha="right", fontsize=11)
    a.axhline(0.1, color="#16a34a", ls=":", lw=1.5); a.text(x_f[-1], 0.1, " 목표 0.1 mm", va="bottom", ha="right", fontsize=10.5, color="#166534")
    for x, v in zip(x_px[ev], p2s_line[ev]):
        if v > 1.0:
            a.text(x, v + 0.05, f"{v:.2f}", ha="center", fontsize=9.5, color=C_BAD)
    nev = meas & ~ev
    a.plot(x_px[nev], np.zeros(nev.sum()), "|", color=C_INV, ms=14, mew=2, label="측정은 됐으나 평가 제외 (무효·미분류·지그)")
    a.plot(x_px[~meas], np.zeros((~meas).sum()), "|", color=C_SH, ms=14, mew=3, label="빈 픽셀")
    a.set_ylim(0, max(TAU * 1.5, np.nanmax(p2s_line) * 1.15))
    a.grid(alpha=0.25)
    a.set_ylabel("오차 p2s (mm)", fontsize=11)
    a.set_title("③ 단면 위 평가점의 오차 (해당 부품 CAD까지 3D 최단거리)", fontsize=13.5, loc="left", fontweight="bold")
    a.legend(loc="upper left", fontsize=10, framealpha=0.95)
    lab_ax = (f"단면 위치 (mm, {'픽셀 열 ' + str(c0) + ' 고정, 행 ' + str(r0 - HALF) + '→' + str(r0 + HALF) if CUT == 'col' else '픽셀 행 ' + str(r0) + ' 고정, 열 ' + str(c0 - HALF) + '→' + str(c0 + HALF)}, "
              f"1 px ≈ {pix_mm:.3f} mm, 0 = {point_name})")
    a.set_xlabel(lab_ax, fontsize=11)

    fig.suptitle(f"{title} — {PCD_PATH.name} · {EXP} · 제품 전체 RMSE {m['rmse_p2pl']:.4f} mm, 대응 {m['ratio']:.3f}, "
                 f"최대 {m['max_p2s_all']:.2f} mm", fontsize=15.5, y=0.935)
    fig.text(0.5, 0.045, "범례   ■ 살구 = CAD 제품   ■ 회색 = CAD 지그   ■ 하늘 = CAD 자석   — 검정 = CAD 윤곽   ● 파랑 = 평가 대상 측정점   "
             "× 회색 = 센서 무효점   ■ 보라 = 미분류 점 / 빈 픽셀", ha="center", fontsize=11.5, bbox=dict(fc="white", ec="#bbb"))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110, bbox_inches="tight")
    plt.close(fig)

    gap = h_m - h_c
    out = dict(exp=EXP, series=SERIES, pcd=PCD_PATH.name, max_pcd_index=kmax, max_row=r0, max_col=c0, max_body=BODIES[body][0],
               max_p2s=float(p2s[kmax]), max_p2pl=float(p2pl[kmax]), cut=CUT, half_px=HALF, pixel_mm=pix_mm,
               magnet_outline_shift=shift, under_cad=under, meas_minus_under_cad_mm=float(gap0) if np.isfinite(gap0) else None,
               ray_fit_rms_mm=ctx["ray_fit_rms"],
               line=[dict(s_px=int(s), row=int(r), col=int(c), measured=bool(mm), label=int(l), valid=bool(v),
                          cad_code=int(k), cad_name=CODE_NAME.get(int(k), "없음"),
                          meas_minus_cad_mm=None if not np.isfinite(g) else round(float(g), 3),
                          p2s=None if not np.isfinite(e) else round(float(e), 3))
                     for s, r, c, mm, l, v, k, g, e in zip(s_px, pr, pc, meas, lab_line, val_line, cc_px, gap, p2s_line)],
               window_counts=dict(measured=int(mw.sum()), invalid=int((mw & ~vw).sum()), unlabeled=int((mw & vw & (lw_ == -1)).sum()),
                                  prod_over_1mm=int((mw & vw & (lw_ >= 1) & (ew > 1.0)).sum()),
                                  magnet_label=int((mw & vw & (lw_ == -2)).sum()), cad_magnet_px=int((cc_w == 6).sum())))
    out_png.with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def main():
    exp = sys.argv[1] if len(sys.argv) > 1 else "Y3A_TRrigid_perbody_devsel"
    cut = sys.argv[2] if len(sys.argv) > 2 else "col"   # col = 열 고정(세로), row = 행 고정(가로), auto = 경계를 가로지르는 방향
    ctx = load_context(exp)
    R = np.load(rdir("experiments") / exp / "residuals.npz")
    kmax = int(R["idx"][np.argmax(R["p2s"])])
    f = OUT / f"{exp}_maxerr_zoom.png"
    out = render_detail(ctx, kmax, cut, f, "최대오차 위치 확대")
    print(f, "| ray fit rms", round(ctx["ray_fit_rms"], 5), "mm | window", out["window_counts"], "| shift", out["magnet_outline_shift"])


if __name__ == "__main__":
    main()
