"""오차 상위 1 % 지점 박스 표시 (사용자 요청 2026-10-28: 기존 PCD Y3, 오차가 가장 큰 1 % 점들이 있는 곳을 음영 렌더 위에 모두 박스).

이미 저장된 실험 결과(residuals.npz, transforms.npz, deformed_vertices.npz)만 읽는다. 정합·평가를 다시 하지 않는다.
 - 대상: 제품 평가 집합 전체(product_all)에서 p2s ≥ p99 인 점 (p2s = 해당 body CAD 까지 3D 최단거리, 평가 정의 그대로)
 - 묶음: 카메라 픽셀 격자에서 대상 점 마스크를 MERGE_PX 만큼 팽창 → 연결 성분 하나 = 박스 하나 (모든 성분을 표시)
 - 박스 번호: 성분의 최대 오차 내림차순
 - 박스별 특성: 부품(가장 많은 body / CAD 부품), 빈 픽셀(그림자)·센서 무효 픽셀까지 픽셀 거리 중앙값, 자석 CAD(T_jig)까지 거리,
   부호(측정이 CAD 위 + / 아래 −)
 - 배경: 측정 깊이 음영 렌더(viz_edge_extrap_v4 와 같은 방식), 보라 = 빈 픽셀, 빨강 = 상위 1 %, 주황 = 대응점 없음(0.3 mm < p2s < p99)
옵션: --abs <mm> = 백분위 대신 절대 임계(p2s > mm, 사용자 요청 2026-10-28: 2 mm 초과), --detail = 박스마다 최대점 상세 그림
      (viz_maxerr_zoom.render_detail, 단면 방향 auto) 을 <EXP>_<tag>_box<N>_detail.png 로 저장
출력: rdir("f006")/viz/top_error/<EXP>_<tag>_boxes.{png,json} (tag = top1pct 또는 gt<mm>mm)
사용 (src 에서): SG_SERIES=v4 SG_PCD_FILTER=guided1.0 ../.venv/bin/python viz_top_error_boxes.py Y3_perbody_devsel_trunc [--abs 2.0] [--detail]
"""
from __future__ import annotations

import json
import sys

import matplotlib
import numpy as np
from scipy import ndimage

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from cad_io import load_cached  # noqa: E402
from common import PCD_FILTER, PCD_PATH, SERIES, load_pcd, rdir  # noqa: E402
from nonrigid_experiments import bodies  # noqa: E402
from pixgrid import pixel_grid  # noqa: E402
from scene import CAD_CACHE, CadScene, transform  # noqa: E402
from segment import BODIES  # noqa: E402

plt.rcParams["font.family"] = ["AppleGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
ARGS = sys.argv[1:]
EXP = ARGS[0] if ARGS and not ARGS[0].startswith("--") else "Y3_perbody_devsel_trunc"
ABS = float(ARGS[ARGS.index("--abs") + 1]) if "--abs" in ARGS else None
DETAIL = "--detail" in ARGS
Q = 99.0
TAG = f"gt{ABS:g}mm" if ABS is not None else "top1pct"
MERGE_PX = 6      # 이 거리(px) 안의 상위 점은 같은 박스
PAD_PX = 5
TAU = 0.3
OUT = rdir("f006") / "viz" / "top_error"
C_SH = (0.86, 0.83, 0.96)
KOR = {"COVER_REAR": "COVER_REAR (앞판)", "TEMPLE_L": "TEMPLE_L", "TEMPLE_R": "TEMPLE_R", "SPK_R": "SPK_R", "SPK_L": "SPK_L"}


def main():
    P = load_pcd()                      # 픽셀 격자·음영은 원본 PCD (필터 PCD 와 같은 인덱스)
    row, col, info = pixel_grid(P)
    H, W = info["n_rows"], info["n_cols"]
    pix_mm = float(np.median(P[:, 2])) * 0.5 * (info["pitch_u_rad"] + info["pitch_v_rad"])
    E = np.load(rdir("f002") / "eval_sets.npz")
    lab, valid = E["label"].astype(int), E["valid"]
    ed = rdir("experiments") / EXP
    rec = json.loads((ed / "record.json").read_text())
    R = np.load(ed / "residuals.npz")
    idx, p2s, p2pl, rbody = R["idx"], R["p2s"].astype(float), R["p2pl"].astype(float), R["body"].astype(int)
    thr = ABS if ABS is not None else float(np.percentile(p2s, Q))
    top = p2s > thr if ABS is not None else p2s >= thr
    sel_txt = f"p2s > {thr:g} mm" if ABS is not None else f"오차 상위 1 % (p2s ≥ p99 = {thr:.3f} mm)"

    IDX = np.full((H, W), -1); IDX[row, col] = np.arange(len(P))
    MEAS = IDX >= 0
    INV = np.zeros((H, W), bool); INV[row[~valid], col[~valid]] = True
    d_empty = ndimage.distance_transform_edt(MEAS)          # 빈 픽셀까지 (측정 픽셀에서)
    d_inv = ndimage.distance_transform_edt(~INV)
    TOP = np.zeros((H, W), bool); TOP[row[idx[top]], col[idx[top]]] = True
    NC = np.zeros((H, W), bool); NC[row[idx[(p2s > TAU) & ~top]], col[idx[(p2s > TAU) & ~top]]] = True
    comp, ncomp = ndimage.label(ndimage.binary_dilation(TOP, iterations=MERGE_PX), structure=np.ones((3, 3)))

    # 박스별 특성용 CAD: body = 실험 자세 + 변형 정점(부품 이름 유지), 자석 = T_jig
    parts = load_cached(CAD_CACHE)
    Tz = np.load(ed / "transforms.npz")
    dvf = ed / "deformed_vertices.npz"
    Vd = np.load(dvf) if dvf.exists() else None
    bsc = {}
    for b, db in bodies().items():
        vo = None if Vd is None else [Vd[f"V_body{b}_part{k}"] for k in range(len(db.parts))]
        bsc[b] = CadScene(db.parts, groups=("product",), vertices_override=vo)
    msc = CadScene(parts, groups=("magnet",))
    Pt = P if not PCD_FILTER else __import__("common").load_points()   # 지표와 같은 좌표(필터 시리즈는 필터 PCD)

    ti = np.nonzero(top)[0]
    pr, pc = row[idx[ti]], col[idx[ti]]
    cid = comp[pr, pc]
    boxes = []
    for c in np.unique(cid):
        k = ti[cid == c]
        gi = idx[k]
        b = int(np.bincount(rbody[k]).argmax())
        X = transform(Tz[f"T_WC_body{b}"], Pt[gi])
        partn = np.array(bsc[b].names)[bsc[b].closest(X)["part"]]
        u, cnt = np.unique(partn, return_counts=True)
        dmag = float(np.median(msc.closest(transform(E["T_jig"], Pt[gi]))["dist"]))
        rr, cc = row[gi], col[gi]
        de, dv = float(np.median(d_empty[rr, cc])), float(np.median(d_inv[rr, cc]))
        main_part = str(u[cnt.argmax()])
        if dmag < 1.0:
            kind = "자석 인접"
        elif main_part.startswith("L01603F"):
            kind = "스피커 드라이버"
        elif de <= 3:
            kind = "빈 픽셀(그림자) 경계"
        elif dv <= 2:
            kind = "센서 무효점 인접"
        else:
            kind = "내부"
        boxes.append(dict(n=int(len(k)), body=BODIES[b][0], part=main_part, max_p2s=float(p2s[k].max()), mean_p2s=float(p2s[k].mean()),
                          k_max=int(gi[np.argmax(p2s[k])]),
                          sign="+" if np.median(p2pl[k]) > 0 else "−", d_empty_px=de, d_invalid_px=dv, d_magnet_mm=dmag, kind=kind,
                          r0=int(rr.min()), r1=int(rr.max()), c0=int(cc.min()), c1=int(cc.max())))
    boxes.sort(key=lambda d: -d["max_p2s"])
    for i, d in enumerate(boxes, 1):
        d["id"] = i

    if DETAIL and boxes:
        from viz_maxerr_zoom import load_context, render_detail
        ctx = load_context(EXP)
        for d in boxes:
            fd = OUT / f"{EXP}_{TAG}_box{d['id']}_detail.png"
            det = render_detail(ctx, d["k_max"], "auto", fd, f"박스 {d['id']} ({d['body']}, {d['kind']}) 상세", point_name=f"박스 {d['id']} 최대점")
            g = det["meas_minus_under_cad_mm"]
            if det["under_cad"] in ("지그", "없음"):
                verdict = f"CAD 제품 밖 (그 자리 {det['under_cad']}보다 {g:.1f} mm 위)" if g is not None else "CAD 면 없음"
            elif g is not None and g > 1.0:
                verdict = f"{det['under_cad']} CAD 면보다 {g:.1f} mm 위"
            elif g is not None and g < -1.0:
                verdict = f"{det['under_cad']} CAD 면보다 {-g:.1f} mm 아래"
            else:
                verdict = f"{det['under_cad']} CAD 면 근처 ({g:+.2f} mm)"
            d["detail"] = dict(png=str(fd.relative_to(OUT.parents[3])), cut=det["cut"], under_cad=det["under_cad"],
                               meas_minus_under_cad_mm=g, verdict=verdict)
            print("  detail", d["id"], det["cut"], fd.name)

    # 음영 렌더
    Z = np.full((H, W), np.nan); Z[row, col] = P[:, 2]
    fill = ndimage.distance_transform_edt(~MEAS, return_distances=False, return_indices=True)
    gy, gx = np.gradient(-Z[tuple(fill)], pix_mm)
    nrm = np.dstack([-gx, gy, np.ones_like(gx)]); nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    L = np.array([-0.6, 0.6, 1.0]); L /= np.linalg.norm(L)
    s = 0.25 + 0.75 * np.clip((nrm * L).sum(2), 0, 1)
    img = np.dstack([s, s, s])
    LABg = np.full((H, W), -9); LABg[row, col] = lab
    img[MEAS & (LABg >= 1)] *= np.array([1.0, 0.93, 0.82])
    img[~MEAS] = C_SH
    img[NC] = (1.0, 0.6, 0.0)
    img[ndimage.binary_dilation(TOP, iterations=1)] = (0.86, 0.1, 0.1)
    img = np.clip(img, 0, 1)

    nb = len(boxes)
    fig = plt.figure(figsize=(19, 14.5 + 0.30 * nb))
    gs = fig.add_gridspec(2, 1, height_ratios=[13.5, 1.6 + 0.30 * nb], hspace=0.08)
    ax = fig.add_subplot(gs[0])
    ax.imshow(img, interpolation="nearest")
    for d in boxes:
        x0, y0 = d["c0"] - PAD_PX - 0.5, d["r0"] - PAD_PX - 0.5
        w, h = d["c1"] - d["c0"] + 2 * PAD_PX + 1, d["r1"] - d["r0"] + 2 * PAD_PX + 1
        ax.add_patch(Rectangle((x0, y0), w, h, fill=False, ec="#1d4ed8", lw=2.0))
        ax.text(x0, y0 - 1, str(d["id"]), color="#1d4ed8", fontsize=12, fontweight="bold", va="bottom", ha="left",
                bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.5))
    for b, (nm, _) in BODIES.items():
        m = (lab == b) & valid
        if m.any():  # 소형 SPK 는 body 오른쪽 바깥에 이름표 (박스와 겹치지 않게)
            xy = (col[m].max() + 12, np.median(row[m])) if nm.startswith("SPK") else (np.median(col[m]), np.median(row[m]))
            ax.text(*xy, KOR.get(nm, nm), fontsize=12, ha="left" if nm.startswith("SPK") else "center", va="center",
                    bbox=dict(fc="white", ec="#999", alpha=0.85, pad=2))
    ax.set_xticks([]); ax.set_yticks([])
    mm = rec["metrics_rawpcd"]["product_all"] if rec.get("metrics_rawpcd") else rec["metrics"]["product_all"]
    ax.set_title(f"{PCD_PATH.name} · {EXP} — {sel_txt} 점 {int(top.sum()):,}개 위치: 파란 박스 {nb}개\n"
                 f"제품 전체: RMSE {mm['rmse_p2pl']:.4f} mm, 대응 {mm['ratio']:.3f}, 최대 {mm['max_p2s_all']:.2f} mm, "
                 f"p2s 평균 {p2s.mean():.3f} mm (박스 판정은 {'필터 좌표' if PCD_FILTER else '원본 좌표'} 잔차)", fontsize=14)
    ax.legend(handles=[Patch(color=C_SH, label="측정 없음 (빈 픽셀, 주로 구조광 그림자)"), Patch(color=(0.86, 0.1, 0.1), label=sel_txt),
                       Patch(color=(1.0, 0.6, 0.0), label=f"대응점 없음 (0.3 < p2s < {thr:.2f} mm)"), Patch(color=(0.96, 0.89, 0.78), label="제품 측정점"),
                       Patch(fill=False, ec="#1d4ed8", lw=2, label=f"대상 점 묶음 ({MERGE_PX} px 이내 병합), 번호 = 최대 오차 순")],
              loc="upper center", bbox_to_anchor=(0.5, -0.003), ncol=2, fontsize=11.5, frameon=False)

    axt = fig.add_subplot(gs[1]); axt.axis("off")
    cols = ["#", "부품", "점 수", "최대 p2s", "평균 p2s", "부호", "빈 픽셀까지", "무효점까지", "자석까지", "분류"]
    cells = [[d["id"], d["body"] if d["part"].startswith("AG_") else f"{d['body']} ({d['part']})", d["n"], f"{d['max_p2s']:.2f}", f"{d['mean_p2s']:.2f}", d["sign"],
              f"{d['d_empty_px']:.1f} px", f"{d['d_invalid_px']:.1f} px", f"{d['d_magnet_mm']:.1f} mm", d["kind"]] for d in boxes]
    widths = [0.04, 0.26, 0.06, 0.07, 0.07, 0.05, 0.09, 0.09, 0.08, 0.16]
    if all("detail" in d for d in boxes) and boxes:   # 상세 그림의 단면 판정 열 추가
        cols.append("단면: 최대점 측정 높이 vs 그 픽셀 CAD 면")
        for c_, d in zip(cells, boxes):
            c_.append(d["detail"]["verdict"])
        widths = [0.03, 0.20, 0.045, 0.055, 0.055, 0.035, 0.07, 0.07, 0.06, 0.13, 0.23]
    t = axt.table(cellText=cells, colLabels=cols, loc="lower center", cellLoc="center", colWidths=widths)
    t.auto_set_font_size(False); t.set_fontsize(10.5); t.scale(1, 1.25)
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{EXP}_{TAG}_boxes.png"
    fig.savefig(f, dpi=100, bbox_inches="tight")
    plt.close(fig)
    kinds = {}
    for d in boxes:
        kinds.setdefault(d["kind"], dict(boxes=0, points=0))
        kinds[d["kind"]]["boxes"] += 1; kinds[d["kind"]]["points"] += d["n"]
    out = dict(exp=EXP, series=SERIES, pcd=PCD_PATH.name, pcd_filter=PCD_FILTER or None, percentile=None if ABS is not None else Q,
               threshold_p2s_mm=thr, threshold_rule=sel_txt,
               n_top=int(top.sum()), n_eval=int(len(p2s)), mean_p2s=float(p2s.mean()), merge_px=MERGE_PX, pixel_mm=pix_mm,
               by_kind=kinds, boxes=boxes)
    out["boxes"] = boxes
    (OUT / f"{EXP}_{TAG}_boxes.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f, "| thr", round(thr, 4), "| n_top", int(top.sum()), "| boxes", nb, "| by kind", kinds)


if __name__ == "__main__":
    main()
