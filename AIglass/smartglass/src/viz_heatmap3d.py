"""F006 시각화: 3D 오차 히트맵 (최선 강체 R11 vs 최선 비강체 N10).

기존 실험 결과(residuals/transforms/deformed_vertices/record.json)만 읽어 그림을 만든다. 실험을 다시 돌리지 않는다.
출력: results/f006/viz/3d/
  heatmap3d_points_R11_vs_N10.html   평가점 3D 산점도 (R11/N10, 전체/본딩 테두리 전환 버튼)
  heatmap3d_cad_surface_{R11,N10}.html CAD 표면에 매핑한 오차 (꼭짓점 반경 0.6 mm 평균)
  heatmap3d_static_{R11,N10}.png, heatmap3d_static_rim_N10.png  matplotlib 정적 렌더

색 규칙 (모든 그림 공통): 대응점(p2s<=0.3mm) 은 |p2pl| (mm), 대응점 없음(p2s>0.3mm) 은 최댓값 색(빨강).
색상표 0.0 초록 -> 0.1 노랑 -> 0.2 주황 -> 0.3 빨강 (vmin 0, vmax 0.3, 초과는 빨강).

사용: cd src && ../.venv/bin/python viz_heatmap3d.py [points] [surface] [static]   (인자 없으면 전체)
"""
from __future__ import annotations

import itertools
import json
import sys

import matplotlib
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402

import plotly.graph_objects as go  # noqa: E402

import os  # noqa: E402

from common import RESULTS, load_points, rdir  # noqa: E402
from nonrigid_experiments import bodies  # noqa: E402
from scene import transform  # noqa: E402
from segment import BODIES  # noqa: E402

OUT = rdir("f006") / "viz" / "3d"
EXP_DIR = rdir("experiments")
_RIG = os.environ.get("VIZ_RIGID", "R11_piecewise_tukey")
_NR = os.environ.get("VIZ_NONRIGID", "N10_ffd3d_h5_b1_m100_mu0.05")
SR, SN = _RIG.split("_")[0], _NR.split("_")[0]
if SR == SN:  # 예: Z6_R_..., Z6_N_... — 접두어가 같으면 두 토큰까지 써서 구분
    SR, SN = "_".join(_RIG.split("_")[:2]), "_".join(_NR.split("_")[:2])
_NDESC = {"N": "3D 변형장 비강체 보정", "D": "Deformation Graph 비강체 보정", "C": "CPD 비강체 보정", "Y": "부품별 FFD3D 비강체 보정"}.get(SN[0], "비강체 보정")
EXPS = {
    SR: dict(dir=_RIG, label=f"{SR} 부품별 강체 정합", mesh_label="원본 CAD"),
    SN: dict(dir=_NR, label=f"{SN} {_NDESC}", mesh_label=f"{SN} 보정 CAD"),
}
BODY_NAME = {b: n for b, (n, _) in BODIES.items()}
TAU = 0.3            # 대응점 임계값 (평가 정의와 동일)
VMAX = 0.3           # 색상표 상한
SURF_RADIUS = 0.6    # CAD 꼭짓점 주변 평가점 탐색 반경 (mm)
SURF_EDGE = 0.7      # 표면 맵 메쉬 최대 변 길이 (mm), 꼭짓점 밀도를 고르게 하기 위한 세분화
NONCORR_LABEL = "대응점 없음(>0.3mm)"
CBAR_LABEL = "오차 |point-to-plane| (mm)"
GRAY = "#c8c8c8"

plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------- 색상표 (모든 그림 공통)
ERR_NODES = [(0.0, "#1a9850"), (0.1, "#fee08b"), (0.2, "#fc8d59"), (0.3, "#d73027")]


def err_cmap():
    cm = LinearSegmentedColormap.from_list("err_0_0.3", [(v / VMAX, c) for v, c in ERR_NODES])
    cm.set_over(ERR_NODES[-1][1])
    cm.set_under(ERR_NODES[0][1])
    return cm


def err_norm():
    return Normalize(vmin=0.0, vmax=VMAX, clip=True)


def plotly_colorscale():
    return [[v / VMAX, c] for v, c in ERR_NODES]


def plotly_coloraxis():
    return dict(colorscale=plotly_colorscale(), cmin=0.0, cmax=VMAX,
                colorbar=dict(title=dict(text=CBAR_LABEL, side="right"), tickvals=[0.0, 0.1, 0.2, 0.3],
                              ticktext=["0.0", "목표 0.1", "0.2", "≥0.3 / 대응점 없음"], len=0.75, thickness=18))


def err_value(p2pl, p2s):
    """색 값: 대응점은 |p2pl|, 대응점 없음은 VMAX. [0, VMAX] 로 자름."""
    v = np.abs(np.asarray(p2pl, np.float64))
    v[np.asarray(p2s) > TAU] = VMAX
    return np.clip(v, 0.0, VMAX)


def add_mpl_colorbar(fig, cax):
    sm = plt.cm.ScalarMappable(norm=err_norm(), cmap=err_cmap())
    cb = fig.colorbar(sm, cax=cax, extend="max")
    cb.set_ticks([0.0, 0.1, 0.2, 0.3])
    cb.set_ticklabels(["0.0", "목표 0.1", "0.2", "≥0.3\n대응점 없음"])
    cb.ax.axhline(0.1, color="black", lw=1.6)
    cb.set_label(CBAR_LABEL)
    return cb


# ---------------------------------------------------------------- 데이터
def load_exp(key, P, sets):
    d = EXP_DIR / EXPS[key]["dir"]
    R = np.load(d / "residuals.npz")
    Tz = np.load(d / "transforms.npz")
    m = json.loads((d / "record.json").read_text())["metrics"]
    idx, body = R["idx"], R["body"].astype(int)
    X = np.empty((len(idx), 3))
    for b in BODIES:
        s = body == b
        X[s] = transform(Tz[f"T_WC_body{b}"], P[idx[s]])
    p2pl = R["p2pl"].astype(np.float64)
    p2s = R["p2s"].astype(np.float64)
    return dict(key=key, idx=idx, body=body, X=X, p2pl=p2pl, p2s=p2s, val=err_value(p2pl, p2s),
                corr=p2s <= TAU, rim=sets["rim"][idx], split=sets["split"][idx], metrics=m,
                T={b: Tz[f"T_WC_body{b}"] for b in BODIES})


def body_vertices(key, B):
    """body 별 메쉬 꼭짓점 (W). R11: 원본 CAD, N10: 비강체 보정 꼭짓점."""
    f = EXP_DIR / EXPS[key]["dir"] / "deformed_vertices.npz"
    if not f.exists():  # 강체 실험: 원본 CAD
        return {b: B[b].V0 for b in B}
    D = np.load(f)
    out = {}
    for b in B:
        V = np.vstack([D[f"V_body{b}_part{k}"] for k in range(len(B[b].parts))])
        assert V.shape == B[b].V0.shape
        out[b] = V
    return out


def decimate(V, T, target):
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(T))
    m.merge_close_vertices(1e-5)
    m.remove_degenerate_triangles()
    if len(m.triangles) > target:
        m = m.simplify_quadric_decimation(int(target))
    m.remove_degenerate_triangles()
    m.remove_unreferenced_vertices()
    return np.asarray(m.vertices).copy(), np.asarray(m.triangles).astype(np.int64).copy()


def refine(V, T, max_edge, max_iter=40):
    """최장변 이등분 반복으로 모든 변 <= max_edge (꼭짓점 밀도 균일화). 중점은 변 단위로 공유."""
    V = [np.asarray(V, np.float64)]
    nv = len(V[0])
    mid = {}
    big = np.int64(1) << 32
    for _ in range(max_iter):
        Va = np.vstack(V) if len(V) > 1 else V[0]
        V = [Va]
        e = np.stack([np.linalg.norm(Va[T[:, 0]] - Va[T[:, 1]], axis=1),
                      np.linalg.norm(Va[T[:, 1]] - Va[T[:, 2]], axis=1),
                      np.linalg.norm(Va[T[:, 2]] - Va[T[:, 0]], axis=1)], 1)
        sel = e.max(1) > max_edge
        if not sel.any():
            break
        Ts, ks = T[sel], e[sel].argmax(1)
        r = np.arange(len(Ts))
        p, q, o = Ts[r, ks], Ts[r, (ks + 1) % 3], Ts[r, (ks + 2) % 3]
        key = np.minimum(p, q).astype(np.int64) * big + np.maximum(p, q)
        uk, inv = np.unique(key, return_inverse=True)
        midx = np.empty(len(uk), np.int64)
        new_lo, new_hi = [], []
        for j, k in enumerate(uk.tolist()):
            if k in mid:
                midx[j] = mid[k]
            else:
                mid[k] = midx[j] = nv
                nv += 1
                new_lo.append(k >> 32)
                new_hi.append(k & 0xFFFFFFFF)
        if new_lo:
            lo, hi = np.array(new_lo), np.array(new_hi)
            V.append(0.5 * (Va[lo] + Va[hi]))
        mm = midx[inv]
        T = np.vstack([T[~sel], np.stack([p, mm, o], 1), np.stack([mm, q, o], 1)])
    return np.vstack(V), T


def num_title(m, which=("product", "rim")):
    parts = []
    if "product" in which:
        a, v = m["product_all"], m["product_val"]
        parts.append(f"제품 전체 RMSE {a['rmse_p2pl']:.4f} mm (검증 {v['rmse_p2pl']:.4f}) · "
                     f"대응점 비율 {a['ratio']:.3f} (검증 {v['ratio']:.3f}) · 최대오차 {a['max_p2s_all']:.2f} mm (검증 {v['max_p2s_all']:.2f})")
    if "rim" in which:
        a, v = m["rim_all"], m["rim_val"]
        parts.append(f"본딩 테두리 RMSE {a['rmse_p2pl']:.4f} mm (검증 {v['rmse_p2pl']:.4f}) · "
                     f"비율 {a['ratio']:.3f} (검증 {v['ratio']:.3f}) · 최대오차 {a['max_p2s_all']:.2f} mm (검증 {v['max_p2s_all']:.2f})")
    return parts


def scene_layout():
    ax = dict(showbackground=True, backgroundcolor="#f7f7f7", gridcolor="#e0e0e0", zerolinecolor="#cccccc")
    return dict(aspectmode="data",
                xaxis=dict(title="X_W 폭 (mm)", **ax), yaxis=dict(title="Y_W 높이·위 (mm)", **ax),
                zaxis=dict(title="Z_W 길이 (mm, 앞 -Z)", **ax),
                camera=dict(up=dict(x=0, y=1, z=0), eye=dict(x=0.95, y=1.25, z=-1.35), center=dict(x=0, y=-0.1, z=0)))


HELP = "마우스 드래그: 회전 · 휠: 확대/축소 · 우클릭 드래그: 이동 · 범례 클릭: 항목 표시/숨김 · 점에 마우스를 올리면 값 표시"


# ---------------------------------------------------------------- 1. 평가점 3D 산점도
def points_html(E, B, Vb):
    fig = go.Figure()
    tags = []  # (exp, view) 또는 ("mesh", exp)
    ctx_target = {1: 14000, 2: 9000, 3: 9000, 4: 5000, 5: 5000}
    for key in (SR, SN):
        Vs, Ts, off = [], [], 0
        for b in B:
            V, T = decimate(Vb[key][b], B[b].T, ctx_target[b])
            Vs.append(V); Ts.append(T + off); off += len(V)
        V, T = np.vstack(Vs).astype(np.float32), np.vstack(Ts).astype(np.int32)
        fig.add_trace(go.Mesh3d(x=V[:, 0], y=V[:, 1], z=V[:, 2], i=T[:, 0], j=T[:, 1], k=T[:, 2],
                                color=GRAY, opacity=0.22, hoverinfo="skip", flatshading=True,
                                name=f"CAD 메쉬 ({EXPS[key]['mesh_label']}, 단순화)", showlegend=True,
                                legendgroup="mesh", visible=(key == SR),
                                lighting=dict(ambient=0.8, diffuse=0.3, specular=0.0)))
        tags.append(("mesh", key))
        print(f"  context mesh {key}: {len(T)} triangles")

    for key in (SR, SN):
        e = E[key]
        for view in ("all", "rim"):
            vm = np.ones(len(e["idx"]), bool) if view == "all" else e["rim"]
            nc_total = int((vm & ~e["corr"]).sum())
            first_nc = True
            for b in B:
                for corr in (True, False):
                    s = vm & (e["body"] == b) & (e["corr"] == corr)
                    X = e["X"][s].astype(np.float32)
                    cd = np.column_stack([np.abs(e["p2pl"][s]), e["p2pl"][s], e["p2s"][s]]).astype(np.float32)
                    if corr:
                        marker = dict(size=1.5, color=e["val"][s].astype(np.float32), coloraxis="coloraxis")
                        name, group, showleg = f"{BODY_NAME[b]} 대응점 {s.sum():,}점", BODY_NAME[b], True
                        ht = (f"<b>{BODY_NAME[b]}</b><br>|p2pl| = %{{customdata[0]:.3f}} mm"
                              f"<br>p2pl(부호) = %{{customdata[1]:+.3f}} mm<br>p2s = %{{customdata[2]:.3f}} mm"
                              f"<extra>{key}</extra>")
                    else:
                        marker = dict(size=1.5, color=ERR_NODES[-1][1])
                        name, group, showleg = f"{NONCORR_LABEL} {nc_total:,}점", "noncorr", first_nc
                        first_nc = False
                        ht = (f"<b>{BODY_NAME[b]}</b> · {NONCORR_LABEL}<br>p2s = %{{customdata[2]:.3f}} mm"
                              f"<br>|p2pl| = %{{customdata[0]:.3f}} mm<br>p2pl(부호) = %{{customdata[1]:+.3f}} mm"
                              f"<extra>{key}</extra>")
                    fig.add_trace(go.Scatter3d(x=X[:, 0], y=X[:, 1], z=X[:, 2], mode="markers", marker=marker,
                                               customdata=cd, hovertemplate=ht, name=name, legendgroup=group,
                                               showlegend=showleg, visible=(key == SR and view == "all")))
                    tags.append((key, view))

    def title(key, view):
        lines = num_title(E[key]["metrics"], ("product",) if view == "all" else ("rim",))
        what = "제품 전체 평가점" if view == "all" else "본딩 테두리 평가점만"
        return f"<b>{EXPS[key]['label']}</b> — {what} 오차 3D 히트맵<br><sup>{lines[0]}</sup>"

    buttons = []
    for key in (SR, SN):
        for view, lab in (("all", "제품 전체"), ("rim", "본딩 테두리만")):
            vis = [(t == (key, view)) or (t == ("mesh", key)) for t in tags]
            buttons.append(dict(label=f"{key} {lab}", method="update",
                                args=[{"visible": vis}, {"title.text": title(key, view)}]))
    fig.update_layout(
        title=dict(text=title(SR, "all"), x=0.5, xanchor="center", y=0.97),
        coloraxis=plotly_coloraxis(), scene=scene_layout(), template="plotly_white", height=880,
        margin=dict(l=0, r=0, t=110, b=40), legend=dict(x=0.0, y=0.9, itemsizing="constant", bgcolor="rgba(255,255,255,0.7)"),
        updatemenus=[dict(type="buttons", direction="right", x=0.5, xanchor="center", y=1.0, yanchor="bottom",
                          buttons=buttons, active=0, pad=dict(t=2, b=2), showactive=True)],
        annotations=[dict(text=HELP + " · 색: 대응점은 |p2pl|, 대응점 없음(>0.3mm)은 빨강",
                          x=0.5, y=-0.03, xref="paper", yref="paper", showarrow=False, font=dict(size=12, color="#555"))])
    out = OUT / f"heatmap3d_points_{SR}_vs_{SN}.html"
    fig.write_html(out, include_plotlyjs=True, full_html=True, config=dict(displaylogo=False, responsive=True))
    return out


# ---------------------------------------------------------------- 2. CAD 표면 오차 맵
def surface_html(key, e, B, Vb):
    fig = go.Figure()
    dec_target = {1: 24000, 2: 16000, 3: 16000, 4: 9000, 5: 9000}
    stats = {}
    Vg, Tg, goff = [], [], 0
    for b in B:
        V, T = decimate(Vb[key][b], B[b].T, dec_target[b])
        V, T = refine(V, T, SURF_EDGE)
        s = e["body"] == b
        tree = cKDTree(e["X"][s])
        nb = tree.query_ball_point(V, SURF_RADIUS, workers=-1)
        cnt = np.fromiter((len(x) for x in nb), np.int64, count=len(nb))
        flat = np.fromiter(itertools.chain.from_iterable(nb), np.int64, count=int(cnt.sum()))
        owner = np.repeat(np.arange(len(nb)), cnt)
        vals = e["val"][s]
        mean = np.bincount(owner, weights=vals[flat], minlength=len(nb)) / np.maximum(cnt, 1)
        obs = cnt > 0
        tri_obs = obs[T].all(1)
        stats[BODY_NAME[b]] = dict(vertices=int(len(V)), triangles=int(len(T)), observed_tri=int(tri_obs.sum()))
        # 관측 삼각형: 사용하는 꼭짓점만 남겨 재색인
        To = T[tri_obs]
        used = np.unique(To)
        remap = np.full(len(V), -1, np.int64); remap[used] = np.arange(len(used))
        Vo, To = V[used].astype(np.float32), remap[To].astype(np.int32)
        cd = np.column_stack([mean[used], cnt[used]]).astype(np.float32)
        fig.add_trace(go.Mesh3d(
            x=Vo[:, 0], y=Vo[:, 1], z=Vo[:, 2], i=To[:, 0], j=To[:, 1], k=To[:, 2],
            intensity=mean[used].astype(np.float32), intensitymode="vertex", coloraxis="coloraxis",
            customdata=cd, name=f"{BODY_NAME[b]} (관측)", showlegend=True, legendgroup=BODY_NAME[b], flatshading=False,
            hovertemplate=(f"<b>{BODY_NAME[b]}</b><br>평균 오차 = %{{customdata[0]:.3f}} mm"
                           f"<br>반경 {SURF_RADIUS} mm 내 평가점 %{{customdata[1]:.0f}}개<extra>{key}</extra>"),
            lighting=dict(ambient=0.65, diffuse=0.55, specular=0.05, roughness=0.9, fresnel=0.05),
            lightposition=dict(x=0, y=1e5, z=-3e4)))
        Tu = T[~tri_obs]
        Vg.append(V); Tg.append(Tu + goff); goff += len(V)
    V, T = np.vstack(Vg), np.vstack(Tg)
    used = np.unique(T)
    remap = np.full(len(V), -1, np.int64); remap[used] = np.arange(len(used))
    V, T = V[used].astype(np.float32), remap[T].astype(np.int32)
    fig.add_trace(go.Mesh3d(x=V[:, 0], y=V[:, 1], z=V[:, 2], i=T[:, 0], j=T[:, 1], k=T[:, 2], color="#dedede",
                            opacity=1.0, name="미관측 (반경 0.6 mm 내 평가점 없음)", showlegend=True, hoverinfo="skip",
                            lighting=dict(ambient=0.65, diffuse=0.55, specular=0.05, roughness=0.9),
                            lightposition=dict(x=0, y=1e5, z=-3e4)))
    lines = num_title(e["metrics"])
    fig.update_layout(
        title=dict(text=(f"<b>{EXPS[key]['label']}</b> — CAD 표면 오차 맵 "
                         f"({EXPS[key]['mesh_label']} 표면, 꼭짓점 반경 {SURF_RADIUS} mm 내 평가점 평균 오차)"
                         f"<br><sup>{lines[0]}<br>{lines[1]}</sup>"), x=0.5, xanchor="center", y=0.97),
        coloraxis=plotly_coloraxis(), scene=scene_layout(), template="plotly_white", height=880,
        margin=dict(l=0, r=0, t=120, b=40), legend=dict(x=0.0, y=0.9, bgcolor="rgba(255,255,255,0.7)"),
        annotations=[dict(text=HELP + f" · 대응점 없음(>0.3mm)은 0.3 으로 평균에 포함 · 회색 = 미관측",
                          x=0.5, y=-0.03, xref="paper", yref="paper", showarrow=False, font=dict(size=12, color="#555"))])
    out = OUT / f"heatmap3d_cad_surface_{key}.html"
    fig.write_html(out, include_plotlyjs=True, full_html=True, config=dict(displaylogo=False, responsive=True))
    return out, stats


# ---------------------------------------------------------------- 3. 정적 PNG (matplotlib 3D)
VIEWS = [dict(elev=32, azim=-140, label="시점 A: 앞(프레임)·왼쪽 위에서"),
         dict(elev=32, azim=40, label="시점 B: 뒤(다리 끝)·오른쪽 위에서")]


def _mpl(X):
    """W -> matplotlib 축 (x=Z_W 길이, y=X_W 폭, z=Y_W 위). 순환 치환이므로 회전(거울상 아님)."""
    return X[:, 2], X[:, 0], X[:, 1]


def static_png(key, e, out_name, rim_only=False, n_sub=40000, s=0.9, seed=0):
    sel = np.nonzero(e["rim"])[0] if rim_only else np.arange(len(e["idx"]))
    rng = np.random.default_rng(seed)
    sub = np.sort(rng.choice(sel, n_sub, replace=False)) if len(sel) > n_sub else sel
    X, v = e["X"][sub], e["val"][sub]
    lo, hi = e["X"].min(0), e["X"].max(0)
    lo_m, hi_m = np.array(_mpl(lo[None]))[:, 0], np.array(_mpl(hi[None]))[:, 0]
    m = e["metrics"]
    fig = plt.figure(figsize=(19, 8.6), dpi=150)
    axes = [fig.add_axes([0.025 + 0.44 * i, 0.04, 0.43, 0.84], projection="3d") for i in range(2)]
    cax = fig.add_axes([0.915, 0.20, 0.012, 0.55])
    for ax, vw in zip(axes, VIEWS):
        ax.scatter(*_mpl(X), c=v, cmap=err_cmap(), norm=err_norm(), s=s, marker="o",
                   linewidths=0, depthshade=False, rasterized=True)
        ax.set_xlim(lo_m[0], hi_m[0]); ax.set_ylim(lo_m[1], hi_m[1]); ax.set_zlim(lo_m[2], hi_m[2])
        ax.set_box_aspect(tuple(hi_m - lo_m), zoom=1.0)  # 1.22 는 상자가 패널 밖으로 커져 가장자리가 잘림
        ax.view_init(elev=vw["elev"], azim=vw["azim"])
        ax.set_xlabel("Z_W 길이 (mm, 앞 프레임 = -Z)", labelpad=8)
        ax.set_ylabel("X_W 폭 (mm)", labelpad=8)
        ax.set_zlabel("Y_W 위 (mm)", labelpad=0)
        ax.set_zticks([20, 30])
        ax.tick_params(labelsize=7, pad=1)
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.pane.set_facecolor((0.97, 0.97, 0.97, 1.0))
        ax.set_title(vw["label"], fontsize=12.5, y=0.90)
    add_mpl_colorbar(fig, cax)
    nsel = len(sel)
    nc = int((~e["corr"][sel]).sum())
    region = "본딩 테두리 평가점만" if rim_only else "제품 전체 평가점"
    lines = num_title(m, ("rim",) if rim_only else ("product", "rim"))
    fig.suptitle(f"{EXPS[key]['label']} — {region} 3D 오차 히트맵", fontsize=17, y=0.985)
    fig.text(0.5, 0.93, "\n".join(lines), ha="center", va="top", fontsize=12.5)
    fig.text(0.5, 0.012,
             f"표시 {len(sub):,}점 / 평가점 {nsel:,}점" + (" (무작위 표본, seed %d)" % seed if len(sub) < nsel else " (전체)") +
             f"  ·  색 = 대응점(p2s≤0.3mm)의 |p2pl|  ·  {NONCORR_LABEL} {nc:,}점은 빨강(최댓값 색)  ·  축 비율 = 실제 치수",
             ha="center", va="bottom", fontsize=10.5, color="#444")
    out = OUT / out_name
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    return out


# ---------------------------------------------------------------- main
def main(which):
    OUT.mkdir(parents=True, exist_ok=True)
    P = load_points()  # v3: 필터 PCD (record 의 잔차와 같은 점)
    sets = dict(np.load(rdir("f002") / "eval_sets.npz"))
    E = {k: load_exp(k, P, sets) for k in EXPS}
    for k, e in E.items():
        m = e["metrics"]
        # 공식 수치 재확인 (residuals.npz 로 재계산한 값이 record.json 과 일치해야 함)
        rm = np.sqrt(np.mean(e["p2pl"][e["corr"]] ** 2))
        assert abs(rm - m["product_all"]["rmse_p2pl"]) < 1e-6, (k, rm)
        assert int(e["corr"].sum()) == m["product_all"]["n_corr"] and len(e["idx"]) == m["product_all"]["n_eval"]
        assert int((e["corr"] & e["rim"]).sum()) == m["rim_all"]["n_corr"]
        print(k, *num_title(m), sep="\n  ")
    outs = {}
    if "static" in which:
        outs[f"static_{SR}"] = static_png(SR, E[SR], f"heatmap3d_static_{SR}.png")
        outs[f"static_{SN}"] = static_png(SN, E[SN], f"heatmap3d_static_{SN}.png")
        outs[f"static_rim_{SN}"] = static_png(SN, E[SN], f"heatmap3d_static_rim_{SN}.png", rim_only=True, s=3.0)
    if "points" in which or "surface" in which:
        B = bodies()
        Vb = {k: body_vertices(k, B) for k in EXPS}
        if "points" in which:
            outs["points"] = points_html(E, B, Vb)
        if "surface" in which:
            for k in EXPS:
                outs[f"surface_{k}"], st = surface_html(k, E[k], B, Vb)
                print(f"  surface {k}:", st)
    for k, p in outs.items():
        print(f"{k}: {p.relative_to(RESULTS.parent)}  {p.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main(set(sys.argv[1:]) or {"points", "surface", "static"})
