"""비조직화 Zivid PCD (organized cloud 에서 NaN 만 뺀 row-major 순서) → 카메라 픽셀 격자 (row, col) 복원.

diag_spectral.pixel_grid 의 일반화: 픽셀 피치를 데이터에서 추정(서브샘플링된 촬영 지원)하고, 점이 하나도 없는
행이 있어도 v 좌표로 행 번호를 정한다. 원본 PCD 에서는 diag_spectral.pixel_grid 와 같은 결과를 내야 한다(검증).
"""
from __future__ import annotations

import numpy as np


def pixel_grid(P):
    u = P[:, 0] / P[:, 2]
    v = P[:, 1] / P[:, 2]
    n = len(P)
    du = np.diff(u)
    newrow = np.r_[True, du < 0]
    starts = np.nonzero(newrow)[0]
    ends = np.r_[starts[1:], n]
    same = ~newrow[1:]
    pitch0 = np.median(du[same & (du > 0)])
    i = np.nonzero(same & (du < 1.1 * pitch0))[0]

    def feats(a, b, deg=3):
        return np.stack([a ** p * b ** q for p in range(deg + 1) for q in range(deg + 1 - p)], 1)

    cf, *_ = np.linalg.lstsq(feats((u[i] + u[i + 1]) / 2, (v[i] + v[i + 1]) / 2), du[i], rcond=None)
    ratio = du / (feats((u[:-1] + u[1:]) / 2, (v[:-1] + v[1:]) / 2) @ cf)
    step = np.where(same, np.rint(ratio), 0)
    cr = np.r_[0, np.cumsum(step)]
    cr = cr - np.repeat(cr[starts], ends - starts)
    col = cr.copy()
    errs = []
    # 열 오프셋: 가장 긴 행을 기준으로 위·아래 방향으로 전파. 이미 정한 가까운 행(최대 10개) 중 u 범위가 겹치는
    # 점이 min(10, 행 길이) 개 이상인 행에 맞춘다 (서브샘플링 촬영의 짧은 가장자리 행 지원).
    lens = ends - starts
    k0 = int(np.argmax(lens))
    done = {k0: (u[starts[k0]:ends[k0]], col[starts[k0]:ends[k0]])}
    order = [k for d in range(1, len(starts)) for k in (k0 - d, k0 + d) if 0 <= k < len(starts)]
    for k in order:
        s_, e_ = starts[k], ends[k]
        uk = u[s_:e_]
        near = sorted(done, key=lambda j: abs(j - k))[:10]
        for j in near:
            pu, pc = done[j]
            m = (uk >= pu[0]) & (uk <= pu[-1])
            if m.sum() >= min(10, len(uk)):
                o = np.median(np.interp(uk[m], pu, pc) - cr[s_:e_][m])
                errs.append(abs(o - np.rint(o)))
                col[s_:e_] = cr[s_:e_] + np.rint(o)
                break
        else:
            raise RuntimeError(f"row {k}: no overlap")
        done[k] = (uk, col[s_:e_])
    col = (col - col.min()).astype(int)
    vrow = np.array([np.median(v[s:e]) for s, e in zip(starts, ends)])
    pitch_v = float(np.median(np.diff(vrow)))
    # 행 번호: 행 경계 순서(렌즈 왜곡으로 행별 v 가 일정하지 않음) + 간격이 피치의 1.5배를 넘으면 빈 행으로 건너뜀
    rowid = np.r_[0, np.cumsum(np.maximum(1, np.rint(np.diff(vrow) / pitch_v)))].astype(int)
    row = np.repeat(rowid, ends - starts)
    assert len(np.unique(row.astype(np.int64) * 100000 + col)) == n, "pixel collision"
    info = dict(n_rows=int(row.max() + 1), n_cols=int(col.max() + 1), n_points=int(n), n_rows_with_points=int(len(starts)),
                fill_fraction=float(n / ((row.max() + 1) * (col.max() + 1))),
                pitch_u_rad=float(np.median(du[i])), pitch_v_rad=pitch_v,
                max_step_fraction_error=float(np.abs(ratio - np.rint(ratio))[same].max()),
                max_row_offset_fraction_error=float(np.max(errs)) if errs else 0.0,
                n_skipped_rows=int(rowid[-1] + 1 - len(starts)),
                pitch_variation_rel=float(np.ptp(du[i]) / np.median(du[i])))
    return row, col, info


def write_organized_pcd(path, P, row, col, n_rows, n_cols, frame_id="zivid_optical_frame"):
    """조직화(2D) PCD: WIDTH=열, HEIGHT=행, 빈 픽셀 NaN. binary float32 x y z."""
    G = np.full((n_rows, n_cols, 3), np.nan, np.float32)
    G[row, col] = P.astype(np.float32)
    hdr = (f"# .PCD v0.7 - Point Cloud Data file format\n# frame_id: {frame_id}\n# units: mm\n"
           f"# organized: reconstructed camera pixel grid ({n_rows} rows x {n_cols} cols), NaN = no measurement\n"
           f"VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nWIDTH {n_cols}\nHEIGHT {n_rows}\n"
           f"VIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n_rows * n_cols}\nDATA binary\n")
    with open(path, "wb") as f:
        f.write(hdr.encode("ascii"))
        f.write(G.reshape(-1, 3).astype("<f4").tobytes())
