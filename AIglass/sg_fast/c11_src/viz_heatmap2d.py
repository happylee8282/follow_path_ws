"""F006 시각화: 최선 강체(R11) / 최선 비강체(N10) 정합 오차의 2D 상면 투영 히트맵.

이미 계산된 결과(results/experiments/<EXP>/residuals.npz, transforms.npz, record.json,
N10 deformed_vertices.npz)만 읽어 그림을 만든다. 정합/평가를 다시 실행하지 않는다.

사용: cd src && ../.venv/bin/python viz_heatmap2d.py
출력: results/f006/viz/2d/*.png, README.md
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy import ndimage  # noqa: E402

import os  # noqa: E402

from common import load_pcd, rdir  # noqa: E402
from nonrigid_experiments import bodies  # noqa: E402
from scene import transform  # noqa: E402
from segment import BODIES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = rdir("experiments")          # SG_SERIES=v2 이면 results/experiments_v2
SETS_PATH = rdir("f002") / "eval_sets.npz"
OUT = rdir("f006") / "viz" / "2d"

RIGID = os.environ.get("VIZ_RIGID", "R11_piecewise_tukey")
NONRIGID = os.environ.get("VIZ_NONRIGID", "N10_ffd3d_h5_b1_m100_mu0.05")
SR, SN = RIGID.split("_")[0], NONRIGID.split("_")[0]
_NDESC = {"N": "3D 변형장", "D": "Deformation Graph", "C": "CPD"}.get(SN[0], "비강체")
LABEL = {RIGID: f"{SR} 강체 (부품별 강체)", NONRIGID: f"{SN} 비강체 ({_NDESC})"}
SHORT = {RIGID: SR, NONRIGID: SN}

TAU = 0.3        # 대응점 판정 거리 (evaluate.TAU 와 동일)
VMAX = 0.3
TARGET = 0.1
DPI = 110
PT_SPACING = 0.2  # mm: 평가점 XZ 투영 최근접 간격 중앙값(측정값 0.198)
NOCORR_LABEL = "대응점 없음(>0.3mm)"
CAD_GRAY = (0.86, 0.86, 0.86, 1.0)


# ----------------------------------------------------------------------------- 폰트 / 색
def setup_font():
    ok = False
    try:
        font_manager.findfont(font_manager.FontProperties(family="AppleGothic"), fallback_to_default=False)
        ok = True
    except Exception:
        pass
    plt.rcParams["font.family"] = ["DejaVu Sans", "AppleGothic"] if ok else ["DejaVu Sans"]  # 한글 글리프는 AppleGothic
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
                         "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 12})
    return ok


def error_cmap():
    """0.0 녹색 -> 0.1 노랑 -> 0.2 주황 -> 0.3 빨강 (vmin 0, vmax 0.3, 초과분은 빨강)."""
    cm = LinearSegmentedColormap.from_list(
        "err_g_y_o_r", [(0.0, "#1a9850"), (1 / 3, "#fee08b"), (2 / 3, "#fc8d59"), (1.0, "#d73027")], N=256)
    cm.set_over("#d73027")
    cm.set_under("#1a9850")
    return cm, Normalize(vmin=0.0, vmax=VMAX)


def change_cmap():
    """파랑 = 개선(오차 감소), 회색 = 변화 없음, 빨강 = 악화."""
    cm = LinearSegmentedColormap.from_list(
        "chg_b_g_r", [(0.0, "#2166ac"), (0.25, "#67a9cf"), (0.5, "#e3e3e3"), (0.75, "#ef8a62"), (1.0, "#b2182b")], N=256)
    cm.set_over("#b2182b")
    cm.set_under("#2166ac")
    return cm, Normalize(vmin=-0.1, vmax=0.1)


CMAP, NORM = error_cmap()
DCMAP, DNORM = change_cmap()


def color_value(p2pl, p2s):
    """색 값: 대응점(p2s<=0.3)은 |p2pl|, 비대응점은 최대값(0.3 = 진한 빨강)."""
    corr = p2s <= TAU
    return np.where(corr, np.minimum(np.abs(p2pl), VMAX), VMAX), corr


def add_error_cbar(fig, cax):
    cb = fig.colorbar(ScalarMappable(norm=NORM, cmap=CMAP), cax=cax, extend="max")
    ticks = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
    cb.set_ticks(ticks)
    cb.set_ticklabels(["0", "0.05", "목표 0.1", "0.15", "0.2", "0.25", "0.3 이상\n+ 대응점 없음"])
    cb.ax.axhline(TARGET, color="black", lw=2.5)
    cb.set_label("오차 |point-to-plane| (mm)")
    return cb


# ----------------------------------------------------------------------------- 데이터
def load_exp(e, P, sets):
    d = EXP_DIR / e
    rec = json.loads((d / "record.json").read_text())
    R = np.load(d / "residuals.npz")
    T = np.load(d / "transforms.npz")
    idx, body = R["idx"], R["body"].astype(int)
    X = np.empty((len(idx), 3))
    for b in BODIES:
        m = body == b
        X[m] = transform(T[f"T_WC_body{b}"], P[idx[m]])
    p2pl = R["p2pl"].astype(np.float64)
    p2s = R["p2s"].astype(np.float64)
    cval, corr = color_value(p2pl, p2s)
    return dict(id=e, m=rec["metrics"], idx=idx, body=body, X=X, p2pl=p2pl, p2s=p2s, cval=cval, corr=corr,
                rim=sets["rim"][idx].astype(bool), split=sets["split"][idx])


def check_official(E):
    """record.json 수치가 residuals.npz 로부터 재현되는지 확인(표시는 record.json 값을 그대로 사용)."""
    for key, mask in (("product_all", np.ones_like(E["corr"])), ("product_val", E["split"] == 1),
                      ("rim_all", E["rim"]), ("rim_val", E["rim"] & (E["split"] == 1))):
        c = E["corr"] & mask
        rmse = float(np.sqrt(np.mean(E["p2pl"][c] ** 2)))
        ratio = c.sum() / mask.sum()
        off = E["m"][key]
        assert abs(rmse - off["rmse_p2pl"]) < 1e-6 and abs(ratio - off["ratio"]) < 1e-9, (E["id"], key)
        assert off["n_eval"] == mask.sum() and off["n_corr"] == c.sum(), (E["id"], key)


def cad_vertices(B, deformed=None):
    out = {}
    for b, db in B.items():
        if deformed is None:
            out[b] = db.V0
        else:
            out[b] = np.vstack([deformed[f"V_body{b}_part{k}"] for k in range(len(db.parts))])
    return out


def footprint(Vs, Ts, res=0.25, seed=0):
    """CAD 메쉬의 XZ 상면 투영 실루엣(점유 격자). 반환: bool grid, extent(x0,x1,z0,z1)."""
    rng = np.random.default_rng(seed)
    pts = []
    for V, T in zip(Vs, Ts):
        A = V[T][:, :, [0, 2]]
        e1, e2 = A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]
        area = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
        n = np.clip(np.ceil(area / res ** 2 * 3).astype(int), 1, 5000)
        rep = np.repeat(np.arange(len(T)), n)
        r1, r2 = rng.random(len(rep)), rng.random(len(rep))
        f = r1 + r2 > 1
        r1[f], r2[f] = 1 - r1[f], 1 - r2[f]
        pts.append(A[rep, 0] + r1[:, None] * e1[rep] + r2[:, None] * e2[rep])
        pts.append(V[:, [0, 2]])
    Q = np.vstack(pts)
    x0, z0 = Q.min(0) - res
    x1, z1 = Q.max(0) + res
    nx, nz = int(np.ceil((x1 - x0) / res)), int(np.ceil((z1 - z0) / res))
    g = np.zeros((nz, nx), bool)
    ix = np.clip(((Q[:, 0] - x0) / res).astype(int), 0, nx - 1)
    iz = np.clip(((Q[:, 1] - z0) / res).astype(int), 0, nz - 1)
    g[iz, ix] = True
    g = ndimage.binary_closing(g, structure=np.ones((3, 3)), iterations=1) | g
    return g, (x0, x0 + nx * res, z0, z0 + nz * res)


def draw_footprint(ax, fp, color=CAD_GRAY):
    g, ext = fp
    rgba = np.zeros(g.shape + (4,))
    rgba[g] = color
    ax.imshow(rgba, extent=ext, origin="lower", interpolation="nearest", zorder=0)


# ----------------------------------------------------------------------------- 그리기 도우미
def setup_topview(ax, xlim, zlim, xlabel=True, ylabel=True):
    ax.set_xlim(*xlim)
    ax.set_ylim(*zlim)
    ax.invert_yaxis()  # +Y(위)에서 내려다본 실제 상면: Z_W 아래로 증가 (v1 그림은 거울상이었음)
    ax.set_aspect("equal", adjustable="box")
    if xlabel:
        ax.set_xlabel("X_W 폭 방향 (mm)")
    if ylabel:
        ax.set_ylabel("Z_W 길이 방향 (mm, 아래로 증가)")
    ax.tick_params(direction="out")
    for s in ax.spines.values():
        s.set_color("#999999")


def marker_size(ax, k=1.3, min_px=1.3):
    """축의 화면 배율(px/mm)에서 점 간격(0.2mm)을 덮는 사각 마커 크기(pt^2)."""
    ax.apply_aspect()
    bb = ax.get_window_extent()
    x0, x1 = ax.get_xlim()
    ppm = bb.width / abs(x1 - x0)
    d_px = max(k * PT_SPACING * ppm, min_px)
    return (d_px * 72.0 / ax.figure.dpi) ** 2


def scatter_err(ax, X, cval, s):
    o = np.argsort(cval, kind="stable")  # 작은 오차 먼저, 큰 오차(빨강)는 위에
    return ax.scatter(X[o, 0], X[o, 2], c=cval[o], cmap=CMAP, norm=NORM, s=s, marker="s", linewidths=0,
                      rasterized=True, zorder=2)


def fmt_mm(v):
    return f"{v:.4f}"


def fmt_r(v):
    return f"{v:.3f}"


def body_labels(ax, X, body):
    for b, (nm, _) in BODIES.items():
        Xb = X[body == b]
        if nm == "COVER_REAR":
            ax.text(0, Xb[:, 2].max() + 7, nm, ha="center", va="center", fontsize=11, color="#555555", zorder=5)
        elif nm == "TEMPLE_L":
            ax.text(Xb[:, 0].max() - 2, 27, nm, ha="left", va="center", fontsize=11, color="#555555", zorder=5)
        elif nm == "TEMPLE_R":
            ax.text(Xb[:, 0].min() + 2, 27, nm, ha="right", va="center", fontsize=11, color="#555555", zorder=5)
        else:
            ax.text(Xb[:, 0].mean(), Xb[:, 2].max() + 2, nm, ha="center", va="bottom", fontsize=11,
                    color="#555555", zorder=5)


def stats_box(ax, xy, lines, fontsize=11.5):
    ax.text(*xy, "\n".join(lines), ha="center", va="center", fontsize=fontsize, zorder=6,
            bbox=dict(boxstyle="round,pad=0.45", fc="white", ec="#aaaaaa", alpha=0.93))


def legend_handles(include_cad=True):
    h = [Patch(fc="#d73027", ec="none", label=NOCORR_LABEL + " = 진한 빨강")]
    if include_cad:
        h.append(Patch(fc=CAD_GRAY, ec="none", label="CAD 상면 윤곽(평가점 없는 영역)"))
    return h


def limits(Xs, fps, pad=3.0):
    lo = np.min([X[:, [0, 2]].min(0) for X in Xs] + [np.array([f[1][0], f[1][2]]) for f in fps], axis=0) - pad
    hi = np.max([X[:, [0, 2]].max(0) for X in Xs] + [np.array([f[1][1], f[1][3]]) for f in fps], axis=0) + pad
    return (lo[0], hi[0]), (lo[1], hi[1])


# ----------------------------------------------------------------------------- 그림 1, 2: 제품 / 테두리 비교
def fig_compare(exps, fps, region, fname):
    fig = plt.figure(figsize=(17.5, 11.2), dpi=DPI)
    gs = GridSpec(1, 3, width_ratios=[1, 1, 0.032], wspace=0.10, left=0.05, right=0.885, top=0.80, bottom=0.07)
    xlim, zlim = limits([E["X"] for E in exps], fps)
    rim_mode = region == "rim"
    for j, (E, fp) in enumerate(zip(exps, fps)):
        ax = fig.add_subplot(gs[0, j])
        draw_footprint(ax, fp)
        setup_topview(ax, xlim, zlim, ylabel=(j == 0))
        mask = E["rim"] if rim_mode else np.ones(len(E["idx"]), bool)
        s = marker_size(ax, k=2.4, min_px=2.6) if rim_mode else marker_size(ax, k=1.35, min_px=1.3)
        scatter_err(ax, E["X"][mask], E["cval"][mask], s)
        body_labels(ax, E["X"], E["body"])
        m = E["m"]
        ka, kv = ("rim_all", "rim_val") if rim_mode else ("product_all", "product_val")
        reg = "본딩 테두리" if rim_mode else "제품 전체"
        ax.set_title(f"{LABEL[E['id']]}\n{reg} RMSE {fmt_mm(m[ka]['rmse_p2pl'])} mm  |  검증 분할 {fmt_mm(m[kv]['rmse_p2pl'])} mm\n"
                     f"대응점 비율 {fmt_r(m[ka]['ratio'])}  |  검증 분할 {fmt_r(m[kv]['ratio'])}", fontsize=14.5, pad=10)
        n_eval = int(mask.sum())
        corr = E["corr"][mask]
        n_nc = int((~corr).sum())
        le01 = int((corr & (np.abs(E["p2pl"][mask]) <= TARGET)).sum())
        stats_box(ax, (0, 52), [f"평가점 {n_eval:,}", f"대응점 {int(corr.sum()):,}",
                                NOCORR_LABEL, f"  {n_nc:,}점 ({100 * n_nc / n_eval:.1f}%)",
                                f"|오차| ≤ 0.1 mm: {100 * le01 / n_eval:.1f}%", "(평가점 전체 대비)"])
    cax = fig.add_subplot(gs[0, 2])
    add_error_cbar(fig, cax)
    fig.legend(handles=legend_handles(), loc="upper center", bbox_to_anchor=(0.47, 0.925), ncol=2, fontsize=12,
               frameon=False)
    what = "본딩 테두리(rim) 평가점만" if rim_mode else "제품 평가점 전체"
    fig.suptitle(f"2D 오차 히트맵 (Y_W 방향 상면 투영) — {what}\n"
                 "녹색 = 오차 작음, 빨강 = 오차 큼 · 두 그림 동일 색 척도 · 겹치는 점은 큰 오차가 위에 표시",
                 fontsize=16, y=0.985)
    fig.savefig(OUT / fname, dpi=DPI)
    plt.close(fig)


# ----------------------------------------------------------------------------- 그림 3: N10 body 별 확대
def fig_bodies(E, B, Vdef, fname):
    fig = plt.figure(figsize=(18, 18), dpi=DPI)
    outer = GridSpec(2, 2, height_ratios=[0.23, 0.77], width_ratios=[1, 0.022], hspace=0.13, wspace=0.10,
                     left=0.05, right=0.88, top=0.89, bottom=0.06)
    inner = GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[1, 0], width_ratios=[1, 1.25, 1.25, 1], wspace=0.30)
    slots = {1: outer[0, 0], 2: inner[0, 0], 5: inner[0, 1], 4: inner[0, 2], 3: inner[0, 3]}  # 좌->우 = X_W 순서
    m = E["m"]
    for b, slot in slots.items():
        nm = BODIES[b][0]
        ax = fig.add_subplot(slot)
        mb = E["body"] == b
        fp = footprint([Vdef[b]], [B[b].T], res=0.12)
        draw_footprint(ax, fp)
        xlim, zlim = limits([E["X"][mb]], [fp], pad=1.5)
        setup_topview(ax, xlim, zlim, xlabel=True, ylabel=True)
        s = marker_size(ax, k=1.25, min_px=1.4)
        scatter_err(ax, E["X"][mb], E["cval"][mb], s)
        bm, br = m[f"body_{nm}"], m[f"body_{nm}_rim"]
        lines = [nm, f"RMSE {fmt_mm(bm['rmse_p2pl'])} mm | 비율 {fmt_r(bm['ratio'])}"]
        if br["n_eval"] > 0:
            lines.append(f"테두리 RMSE {fmt_mm(br['rmse_p2pl'])} mm | 비율 {fmt_r(br['ratio'])}")
        else:
            lines.append("테두리 평가점 없음")
        n_nc = int((~E["corr"][mb]).sum())
        lines.append(f"{NOCORR_LABEL}: {n_nc:,} / {int(mb.sum()):,}점")
        ax.set_title("\n".join(lines), fontsize=13 if b != 1 else 14, pad=8)
        if b in (2, 3, 4, 5):
            ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(20 if b in (2, 3) else 5))
    cax = fig.add_subplot(outer[:, 1])
    add_error_cbar(fig, cax)
    fig.legend(handles=legend_handles(), loc="lower center", bbox_to_anchor=(0.47, 0.005), ncol=2, fontsize=12.5,
               frameon=False)
    pa, pv = m["product_all"], m["product_val"]
    fig.suptitle(f"{LABEL[E['id']]} — 부품(body)별 확대 2D 오차 히트맵 (패널마다 확대 배율 다름, 색 척도 동일)\n"
                 f"제품 전체 RMSE {fmt_mm(pa['rmse_p2pl'])} mm (검증 {fmt_mm(pv['rmse_p2pl'])}) · "
                 f"대응점 비율 {fmt_r(pa['ratio'])} (검증 {fmt_r(pv['ratio'])})", fontsize=16, y=0.995)
    fig.savefig(OUT / fname, dpi=DPI)
    plt.close(fig)


# ----------------------------------------------------------------------------- 그림 4: 오차 분포
def fig_distribution(exps, fname):
    fig = plt.figure(figsize=(17, 12), dpi=DPI)
    gs = GridSpec(2, 2, height_ratios=[1, 1.05], hspace=0.42, wspace=0.14, left=0.06, right=0.97, top=0.88, bottom=0.07)
    edges = np.arange(0, VMAX + 1e-9, 0.01)
    ctr = 0.5 * (edges[:-1] + edges[1:])
    H = {}
    for E in exps:
        a = np.abs(E["p2pl"][E["corr"]])
        H[E["id"]] = 100 * np.histogram(a, edges)[0] / len(E["idx"])
    ymax = max(h.max() for h in H.values()) * 1.18
    summary = {}
    for j, E in enumerate(exps):
        other = exps[1 - j]
        ax = fig.add_subplot(gs[0, j])
        ax.bar(ctr, H[E["id"]], width=0.0092, color=CMAP(NORM(ctr)), edgecolor="none", zorder=2)
        ax.step(edges, np.r_[H[other["id"]], H[other["id"]][-1]], where="post", color="#333333", lw=1.4, ls="--",
                zorder=3, label=f"{SHORT[other['id']]} 분포(비교용)")
        ax.axvline(TARGET, color="black", lw=2, zorder=4)
        ax.text(TARGET + 0.003, ymax * 0.97, "목표 0.1 mm", ha="left", va="top", fontsize=12.5)
        n = len(E["idx"])
        le = int((E["corr"] & (np.abs(E["p2pl"]) <= TARGET)).sum())
        mid = int((E["corr"] & (np.abs(E["p2pl"]) > TARGET)).sum())
        nc = int((~E["corr"]).sum())
        summary[E["id"]] = dict(le=le / n, mid=mid / n, nc=nc / n)
        pa, pv = E["m"]["product_all"], E["m"]["product_val"]
        ax.text(0.985, 0.80, f"|오차| ≤ 0.1 mm: {100 * le / n:.1f}%\n0.1 < |오차| ≤ 0.3 mm: {100 * mid / n:.1f}%\n"
                f"{NOCORR_LABEL}: {100 * nc / n:.1f}%\n(평가점 {n:,}개 전체 대비)",
                transform=ax.transAxes, ha="right", va="top", fontsize=12,
                bbox=dict(boxstyle="round,pad=0.45", fc="white", ec="#aaaaaa"))
        ax.set_title(f"{LABEL[E['id']]}\n제품 전체 RMSE {fmt_mm(pa['rmse_p2pl'])} mm (검증 {fmt_mm(pv['rmse_p2pl'])}) · "
                     f"대응점 비율 {fmt_r(pa['ratio'])} (검증 {fmt_r(pv['ratio'])})", fontsize=13.5)
        ax.set_xlim(0, VMAX)
        ax.set_ylim(0, ymax)
        ax.set_xlabel("오차 |point-to-plane| (mm), 대응점만 (0.01 mm 구간)")
        if j == 0:
            ax.set_ylabel("평가점 전체 대비 비율 (%)")
        ax.grid(axis="y", color="#e5e5e5", zorder=0)
        ax.legend(loc="upper right", bbox_to_anchor=(0.985, 0.99), fontsize=11, frameon=False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    # 누적 곡선 (분모 = 평가점 전체 → 0.3 mm 에서 대응점 비율로 끝남) + 오른쪽에 대응점 없음 막대
    ax = fig.add_subplot(gs[1, :])
    styles = {RIGID: dict(color="#6a51a3", ls="--"), NONRIGID: dict(color="#08519c", ls="-")}
    xs = np.linspace(0, VMAX, 601)
    barx = {RIGID: 0.330, NONRIGID: 0.375}
    for E in exps:
        st = styles[E["id"]]
        a = np.sort(np.abs(E["p2pl"][E["corr"]]))
        y = 100 * np.searchsorted(a, xs, side="right") / len(E["idx"])
        ax.plot(xs, y, lw=2.4, **st, zorder=3)
        r = 100 * E["m"]["product_all"]["ratio"]
        bx = barx[E["id"]]
        ax.plot([VMAX, bx - 0.012], [r, r], lw=1.2, color=st["color"], ls=":", zorder=2)
        ax.bar(bx, 100 - r, bottom=r, width=0.024, color="#d73027", edgecolor="none", zorder=4)
        ax.text(bx, r - 1.5, f"{SHORT[E['id']]}\n대응점 비율\n{fmt_r(E['m']['product_all']['ratio'])}", ha="center",
                va="top", fontsize=11.5, color=st["color"])
        ax.text(bx, 100.8, f"{100 * summary[E['id']]['nc']:.1f}%", ha="center", va="bottom", fontsize=12,
                color="#a50026")
        y01 = 100 * summary[E["id"]]["le"]
        ax.plot([TARGET], [y01], "o", ms=8, color=st["color"], zorder=4)
        if E["id"] == RIGID:
            ax.annotate(f"{SHORT[E['id']]}: {y01:.1f}%", (TARGET, y01), (TARGET + 0.006, y01 - 6), ha="left",
                        va="center", fontsize=13, color=st["color"])
        else:
            ax.annotate(f"{SHORT[E['id']]}: {y01:.1f}%", (TARGET, y01), (TARGET - 0.006, y01 + 6), ha="right",
                        va="center", fontsize=13, color=st["color"])
        ax.text(0.205, y[int(0.2 / VMAX * 600)] + (7 if E["id"] == NONRIGID else -7), LABEL[E["id"]],
                color=st["color"], fontsize=12.5, ha="center", va="center")
    ax.text(0.3525, 60, f"빨간 막대 =\n{NOCORR_LABEL}\n(= 100% − 대응점 비율)", ha="center", va="center",
            fontsize=11.5, color="#a50026")
    ax.axvline(TARGET, color="black", lw=2, zorder=2)
    ax.axvline(VMAX, color="#bbbbbb", lw=1, zorder=2)
    ax.text(TARGET + 0.003, 3, "목표 0.1 mm", fontsize=12.5, va="bottom")
    # 색 띠: x 축 값과 히트맵 색의 대응
    ax.imshow(np.linspace(0, VMAX, 256)[None, :], extent=(0, VMAX, -4.5, -1), aspect="auto", cmap=CMAP, norm=NORM,
              zorder=1)
    ax.set_xlim(0, 0.395)
    ax.set_ylim(-5, 106)
    ax.set_xticks(np.arange(0, 0.301, 0.05))
    ax.set_xlabel("오차 임계값 x (mm)")
    ax.set_ylabel("|오차| ≤ x 인 대응점 (평가점 전체 대비 %)")
    ax.set_title("누적 분포: 오차가 x 이하인 평가점 비율 (0.3 mm 에서 대응점 비율과 같아짐)", fontsize=14)
    ax.grid(color="#e5e5e5", zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.suptitle(f"오차 분포 비교 — {SR} 강체 vs {SN} 비강체 (막대 색 = 히트맵과 같은 색 척도)", fontsize=16, y=0.975)
    fig.savefig(OUT / fname, dpi=DPI)
    plt.close(fig)
    return summary


# ----------------------------------------------------------------------------- 그림 5: 개선 지도
def fig_improvement(R, N, fname):
    assert np.array_equal(R["idx"], N["idx"]) and np.array_equal(R["body"], N["body"])
    assert np.allclose(R["X"], N["X"])
    d = N["cval"] - R["cval"]  # 비대응점은 0.3 으로 캡된 색 값 기준
    both = R["corr"] & N["corr"]
    neither = ~R["corr"] & ~N["corr"]
    gained = ~R["corr"] & N["corr"]
    lost = R["corr"] & ~N["corr"]
    show = ~neither
    st = dict(mean_both=float(d[both].mean()), mean_all_capped=float(d.mean()),
              improved=float((d[both] < 0).mean()), worse=float((d[both] > 0).mean()),
              n_both=int(both.sum()), n_neither=int(neither.sum()), n_gained=int(gained.sum()), n_lost=int(lost.sum()),
              n=len(d))
    fig = plt.figure(figsize=(18, 11.6), dpi=DPI)
    gs = GridSpec(1, 4, width_ratios=[1.55, 0.03, 0.20, 0.78], wspace=0.06, left=0.05, right=0.97, top=0.85,
                  bottom=0.12)
    ax = fig.add_subplot(gs[0, 0])
    xlim, zlim = limits([R["X"]], [], pad=3.0)
    setup_topview(ax, xlim, zlim)
    ax.set_anchor("E")
    s = marker_size(ax, k=1.35, min_px=1.3)
    X = R["X"]
    ax.scatter(X[neither, 0], X[neither, 2], s=s, marker="s", c="#7a7a7a", linewidths=0, rasterized=True, zorder=1)
    o = np.nonzero(show)[0]
    o = o[np.argsort(np.abs(d[o]), kind="stable")]
    ax.scatter(X[o, 0], X[o, 2], c=d[o], cmap=DCMAP, norm=DNORM, s=s, marker="s", linewidths=0, rasterized=True,
               zorder=2)
    body_labels(ax, X, R["body"])
    stats_box(ax, (0, 52), [f"양쪽 대응점 {st['n_both']:,}점 중", f"개선(감소) {100 * st['improved']:.1f}%",
                            f"악화(증가) {100 * st['worse']:.1f}%",
                            f"새로 대응점 됨 {st['n_gained']:,}점", f"대응점 잃음 {st['n_lost']:,}점"])
    ax.legend(handles=[Patch(fc="#7a7a7a", label=f"양쪽 모두 {NOCORR_LABEL} ({st['n_neither']:,}점)"),
                       Patch(fc="#2166ac", label="파랑 = N10 에서 오차 감소(개선)"),
                       Patch(fc="#b2182b", label="빨강 = N10 에서 오차 증가(악화)")],
              loc="upper left", bbox_to_anchor=(0.0, -0.075), ncol=3, fontsize=11.5, frameon=False)
    ax.set_title(f"점별 오차 변화 |e_{SN}| − |e_{SR}| (같은 PCD 점)\n평균 변화(양쪽 대응점) {st['mean_both']:+.4f} mm · "
                 f"전체 평균(비대응=0.3 캡) {st['mean_all_capped']:+.4f} mm", fontsize=14.5)
    cax = fig.add_subplot(gs[0, 1])
    cb = fig.colorbar(ScalarMappable(norm=DNORM, cmap=DCMAP), cax=cax, extend="both")
    cb.set_ticks([-0.1, -0.05, 0, 0.05, 0.1])
    cb.set_ticklabels(["−0.1 이하\n(개선)", "−0.05", "0", "+0.05", "+0.1 이상\n(악화)"])
    cb.set_label("오차 변화 (mm)")
    # 변화량 히스토그램 (양쪽 대응점)
    hx = fig.add_subplot(gs[0, 3])
    edges = np.linspace(-0.15, 0.15, 61)
    h = 100 * np.histogram(np.clip(d[both], -0.1499, 0.1499), edges)[0] / both.sum()
    c = 0.5 * (edges[:-1] + edges[1:])
    hx.bar(c, h, width=(edges[1] - edges[0]) * 0.9, color=DCMAP(DNORM(c)), edgecolor="none", zorder=2)
    hx.axvline(0, color="#555555", lw=1)
    hx.axvline(st["mean_both"], color="black", lw=2, ls="--")
    hx.text(st["mean_both"] - 0.004, h.max() * 1.02, f"평균 {st['mean_both']:+.4f} mm", ha="right", va="bottom",
            fontsize=12)
    hx.set_xlim(-0.15, 0.15)
    hx.set_ylim(0, h.max() * 1.12)
    hx.set_xlabel("오차 변화 (mm), 양쪽 대응점만\n(±0.15 밖은 끝 구간에 포함)")
    hx.set_ylabel("비율 (%)")
    hx.set_title("변화량 분포", fontsize=14)
    hx.grid(axis="y", color="#e5e5e5", zorder=0)
    for s_ in ("top", "right"):
        hx.spines[s_].set_visible(False)
    ma, na = R["m"]["product_all"], N["m"]["product_all"]
    fig.suptitle(f"{SN} 비강체 보정의 점별 개선 지도 ({SN} − {SR})\n제품 전체 RMSE {fmt_mm(ma['rmse_p2pl'])} → "
                 f"{fmt_mm(na['rmse_p2pl'])} mm · 대응점 비율 {fmt_r(ma['ratio'])} → {fmt_r(na['ratio'])}",
                 fontsize=16, y=0.985)
    fig.savefig(OUT / fname, dpi=DPI)
    plt.close(fig)
    return st


# ----------------------------------------------------------------------------- README
def write_readme(R, N, dist, imp, korean):
    def row(E, k):
        x = E["m"][k]
        return f"{fmt_mm(x['rmse_p2pl'])} | {fmt_r(x['ratio'])} | {x['n_corr']:,} / {x['n_eval']:,}"

    lines = [
        f"# F006 2D 오차 히트맵 ({SR} 강체 vs {SN} 비강체)",
        "",
        "생성 스크립트: `src/viz_heatmap2d.py` (기존 결과 파일만 읽음, 실험 재실행 없음).",
        f"대상 실험: 최선 강체 `{RIGID}`, 최선 비강체 `{NONRIGID}`.",
        "",
        "## 파일",
        "",
        "| 파일 | 내용 |",
        "|---|---|",
        f"| `heatmap2d_product_{SR}_vs_{SN}.png` | 제품 평가점 전체(98,434점)를 상면 투영으로 {SR}(왼쪽) / {SN}(오른쪽) 나란히 표시. 같은 색 척도. |",
        f"| `heatmap2d_rim_{SR}_vs_{SN}.png` | 본딩 테두리(rim) 평가점만 같은 방식으로 표시(마커 크게). |",
        f"| `heatmap2d_bodies_{SN}.png` | {SN} 의 body 5개(COVER_REAR, TEMPLE_L, SPK_L, SPK_R, TEMPLE_R)를 각각 확대. 패널마다 확대 배율은 다르고 색 척도는 같음. 제목에 body 별 RMSE/비율과 테두리 RMSE/비율. |",
        f"| `error_distribution_{SR}_vs_{SN}.png` | 대응점 오차 \\|p2pl\\| 히스토그램(0.01 mm 구간, 막대 색 = 히트맵 색)과 누적 분포. 0.1 mm 이하 비율과 대응점 없음 비율 표시. |",
        f"| `improvement2d_{SN}_minus_{SR}.png` | 같은 PCD 점에서 \\|e_{SN}\\| − \\|e_{SR}\\| (파랑 = 개선, 빨강 = 악화, ±0.1 mm) 지도와 변화량 분포. |",
        "",
        "## 색 규칙 (모든 그림 공통)",
        "",
        "- 대응점(p2s ≤ 0.3 mm): 색 값 = |point-to-plane 잔차| (mm).",
        "- 대응점 없음(p2s > 0.3 mm): 최대 색(진한 빨강 `#d73027`)으로 표시하고 `대응점 없음(>0.3mm)`으로 따로 셈.",
        "- 연속 색 척도: 0.0 mm `#1a9850`(녹색) → 0.1 mm `#fee08b`(노랑) → 0.2 mm `#fc8d59`(주황) → 0.3 mm `#d73027`(빨강). "
        "vmin 0, vmax 0.3, 0.3 초과는 빨강. 색 막대의 0.1 mm 위치에 `목표 0.1` 표시선.",
        f"- {SR} 과 {SN} 은 같은 척도를 쓰므로 색을 그대로 비교할 수 있음.",
        "- 개선 지도만 별도 발산형 척도: −0.1 mm(파랑, 개선) … 0(회색) … +0.1 mm(빨강, 악화). 비대응점의 오차는 0.3 으로 캡한 값으로 "
        "차이를 계산하고, 양쪽 모두 대응점이 없는 점은 진회색으로 따로 표시.",
        "",
        "## 좌표와 표시 방법",
        "",
        "- 평면: X_W(폭) 가로, Z_W(길이) 세로, Y_W(높이) 방향으로 투영. Z_W 는 위로 증가(앞 프레임 −Z 아래쪽, 다리 끝 +Z 위쪽) — "
        "기존 `residual_map.png` 와 같은 방향. 축 비율 1:1.",
        f"- 점 위치: `transforms.npz` 의 `T_WC_body{{b}}` 로 PCD 점을 W 로 변환({SR} 과 {SN} 의 변환은 동일).",
        "- 그리는 순서: 오차가 작은 점부터, 큰 점을 위에 그림. 투영에서 겹치는 점(옆면 등)은 큰 오차가 보이므로 빨간 영역은 다소 넓게 보일 수 있음.",
        f"- 연회색 바탕: CAD 메쉬의 상면 투영 윤곽({SN} 패널은 변형된 정점 사용). 색 점이 없는 회색 부분은 평가점이 없는 영역(가려짐/필터링 등).",
        "",
        "## 사용한 공식 수치 (record.json 그대로)",
        "",
        "| 실험 | 구간 | RMSE p2pl (mm) | 대응점 비율 | 대응점 / 평가점 |",
        "|---|---|---|---|---|",
    ]
    for E in (R, N):
        for k, nm in (("product_all", "제품 전체"), ("product_val", "제품 검증 분할"), ("rim_all", "테두리 전체"),
                      ("rim_val", "테두리 검증 분할")):
            lines.append(f"| {SHORT[E['id']]} | {nm} | {row(E, k)} |")
    lines += ["", f"body 별 ({SN}, `heatmap2d_bodies_{SN}.png` 제목에 사용):", "",
              "| body | RMSE (mm) | 비율 | 테두리 RMSE (mm) | 테두리 비율 |", "|---|---|---|---|---|"]
    for b, (nm, _) in BODIES.items():
        bm, br = N["m"][f"body_{nm}"], N["m"][f"body_{nm}_rim"]
        rr = (f"{fmt_mm(br['rmse_p2pl'])} | {fmt_r(br['ratio'])}" if br["n_eval"] > 0 else "평가점 없음 | –")
        lines.append(f"| {nm} | {fmt_mm(bm['rmse_p2pl'])} | {fmt_r(bm['ratio'])} | {rr} |")
    lines += ["", "## 그림에서 계산한 보조 수치 (residuals.npz 기준)", "",
              "| 실험 | \\|오차\\| ≤ 0.1 mm (평가점 전체 대비) | 0.1~0.3 mm | 대응점 없음(>0.3mm) |", "|---|---|---|---|"]
    for e in (RIGID, NONRIGID):
        s = dist[e]
        lines.append(f"| {SHORT[e]} | {100 * s['le']:.1f}% | {100 * s['mid']:.1f}% | {100 * s['nc']:.1f}% |")
    lines += ["",
              f"개선 지도: 양쪽 대응점 {imp['n_both']:,}점의 평균 변화 {imp['mean_both']:+.4f} mm "
              f"(개선 {100 * imp['improved']:.1f}%, 악화 {100 * imp['worse']:.1f}%), "
              f"비대응점 0.3 캡 포함 전체 평균 {imp['mean_all_capped']:+.4f} mm, "
              f"새로 대응점 {imp['n_gained']:,}점, 대응점 잃음 {imp['n_lost']:,}점, 양쪽 모두 대응점 없음 {imp['n_neither']:,}점.",
              "",
              "residuals.npz 에서 다시 계산한 RMSE/비율/점 수가 record.json 과 일치하는지 스크립트에서 확인함(assert).",
              ]
    if not korean:
        lines += ["", "주의: 한글 폰트(AppleGothic)를 찾지 못해 그림 글꼴이 대체되었음."]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- main
def main():
    korean = setup_font()
    OUT.mkdir(parents=True, exist_ok=True)
    P = load_pcd()
    sets = np.load(SETS_PATH)
    R = load_exp(RIGID, P, sets)
    N = load_exp(NONRIGID, P, sets)
    for E in (R, N):
        check_official(E)
    assert np.array_equal(R["idx"], N["idx"]), f"{SR}/{SN} 평가점 순서 불일치"

    B = bodies()
    V0 = cad_vertices(B)
    Vd = cad_vertices(B, np.load(EXP_DIR / NONRIGID / "deformed_vertices.npz"))
    fp_R = footprint([V0[b] for b in B], [B[b].T for b in B])
    fp_N = footprint([Vd[b] for b in B], [B[b].T for b in B])

    fig_compare([R, N], [fp_R, fp_N], "product", f"heatmap2d_product_{SR}_vs_{SN}.png")
    fig_compare([R, N], [fp_R, fp_N], "rim", f"heatmap2d_rim_{SR}_vs_{SN}.png")
    fig_bodies(N, B, Vd, f"heatmap2d_bodies_{SN}.png")
    dist = fig_distribution([R, N], f"error_distribution_{SR}_vs_{SN}.png")
    imp = fig_improvement(R, N, f"improvement2d_{SN}_minus_{SR}.png")
    write_readme(R, N, dist, imp, korean)

    print(f"korean_font={korean}")
    for E in (R, N):
        m = E["m"]
        print(SHORT[E["id"]], " ".join(f"{k}: rmse={fmt_mm(m[k]['rmse_p2pl'])} ratio={fmt_r(m[k]['ratio'])}"
                                       for k in ("product_all", "product_val", "rim_all", "rim_val")))
        s = dist[E["id"]]
        print(f"   <=0.1mm {100 * s['le']:.1f}%  0.1-0.3 {100 * s['mid']:.1f}%  nocorr {100 * s['nc']:.1f}%")
    print("improvement", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in imp.items()})
    for p in sorted(OUT.iterdir()):
        print(p)


if __name__ == "__main__":
    main()
