"""새 촬영에 v8 과 같은 PCD 필터를 다시 계산한다 (사용자 지시 2026-10-29: 새 촬영을 «검증된 v8» 설정으로 정합).

v8 의 SG_PCD_FILTER=guided1.0 은 results/f002_v3/pcd_guided1.0.npz (원본 = 10-27 PCD, source_sha256 로 잠김) 를 읽으므로
새 PCD 에는 쓸 수 없다. 같은 코드 diag_preprocess.filtered_pcd(name, r) 로 이 시리즈 PCD 에서 다시 만든다.
  - 격자 복원(stage_grid)·불연속 마스크·필터는 diag_preprocess 그대로. 필터 창은 그 코드대로 k = round(r / S0) 픽셀
    (S0 = 0.2067, r = 1.0 → 5 px, v8 과 같은 창. 점 간격 0.182 mm 촬영에서는 약 0.91 mm).
  - diag_preprocess 의 캐시(SCR)와 grid.json 출력(OUT)은 예전 PCD 의 것이라 덮어쓰지 않도록 이 시리즈 폴더로 돌린다.
출력: rdir("f002")/pcd_<name><r:.1f>.npz (P, source_sha256, filter, radius_mm, note — f002_v3 판과 같은 키),
      rdir("f002")/preprocess_grid/{grid.npz, grid.json}
사용 (src 에서, SG_PCD_FILTER 는 비워 둔다): SG_SERIES=v10 ../.venv/bin/python make_filtered_pcd.py guided 1.0
"""
from __future__ import annotations

import sys

import numpy as np

import diag_preprocess as dp
from common import PCD_SHA256, rdir, sha256, PCD_PATH


def main(name="guided", r=1.0):
    assert sha256(PCD_PATH) == PCD_SHA256, "원본 PCD 해시 불일치"
    work = rdir("f002") / "preprocess_grid"
    work.mkdir(parents=True, exist_ok=True)
    dp.SCR, dp.OUT = work, work
    rep = dp.stage_grid()
    # 격자 복원이 한 픽셀에 점을 둘 넣은 곳: 그 픽셀의 앞 점은 격자에 없어 필터를 건너뛴다(원본 좌표 유지).
    # v10 은 영상 맨 윗줄(row 0, 시야 모서리 x≈−106 mm, 지그 밖) 14 점뿐이었다. 많으면 격자가 틀린 것이라 중단한다.
    n_dup = rep["n_points"] - rep["n_unique_pixels"]
    g = np.load(work / "grid.npz")
    dup_rows = sorted(set(g["row"][np.isin(g["row"] * int(g["W"]) + g["col"],
                                           np.nonzero(np.bincount(g["row"] * int(g["W"]) + g["col"]) > 1)[0])].tolist()))
    assert n_dup <= 1e-4 * rep["n_points"] and max(dup_rows, default=0) <= 5, f"격자 복원 실패: 중복 {n_dup}, 행 {dup_rows[:10]}"
    Pf = dp.filtered_pcd(name, r)
    P = dp.load_pcd()
    d = np.linalg.norm(Pf - P, axis=1)
    note = (f"diag_preprocess.filtered_pcd('{name}',{r:g}): 픽셀 격자 복원 → 깊이 불연속 마스크 → {name} filter(r={r:g}mm, "
            f"k={max(1, int(round(r / dp.S0)))} px), 광선 방향 깊이만 변경, 인덱스 동일 (make_filtered_pcd.py, 원본 {PCD_PATH.name}). "
            f"격자 중복 {n_dup} 점(행 {dup_rows}) 은 필터 없이 원본 좌표")
    out = rdir("f002") / f"pcd_{name}{r:.1f}.npz"   # v8 과 같은 이름 (guided1.0)
    np.savez_compressed(out, P=Pf.astype(np.float64), source_sha256=PCD_SHA256, filter=name, radius_mm=f"{r:g}", note=note)
    print(f"saved {out}  n={len(P)}  이동 중앙 {np.median(d):.4f} / p99 {np.percentile(d, 99):.4f} / 최대 {d.max():.3f} mm  "
          f"바뀐 점 {(d > 0).mean() * 100:.1f} %  grid {rep['H']}×{rep['W']} fill {rep['fill_ratio']:.3f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "guided", float(sys.argv[2]) if len(sys.argv) > 2 else 1.0)
