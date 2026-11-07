"""piecewise_experiments.py R12 병렬판 — 5 body × 시작점 19개(95개 ICP)를 동시에 돌린다. 계산·선택·기록은 원본 그대로 (사용자 요청 2026-11-02).

결과(transforms.npz·residuals.npz·record.json 의 지표)는 `piecewise_experiments.py R12` 와 비트 단위로 같아야 한다.
  - 교란 시작점은 원본과 같은 순서로 주 프로세스에서 먼저 만든다 (rng = default_rng(7), body 순서 → 단계 순서).
  - 작업 프로세스(fork)는 Open3D 를 쓰기 전에 만들고, 자기 body 장면을 따로 만든다. ICP·dev 목적함수는 원본과 같은 함수·식.
  - BLAS 스레드 수는 건드리지 않는다 (원본과 같은 기본값을 물려받는다). OPENBLAS_THREAD_TIMEOUT=4 로 쉬는 BLAS 스레드의 바쁜 대기만 짧게
    한다 (segment_par.py 설명 참고 — 계산은 그대로).
  - 후보 순서·선택(수렴 후보 중 dev 목적함수 최소, 같으면 앞 후보)·기록은 원본 piecewise_multistart 와 같다. fit.time_s 만 다르다.
사용 (src 에서): SG_SERIES=<s> [SG_PAR_WORKERS=8] python piecewise_par.py   (실험 ID = R12_piecewise_tukey_multistart)
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_THREAD_TIMEOUT", "4")   # numpy import 전에

import multiprocessing as mp  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

from cad_io import load_cached  # noqa: E402
from common import load_points  # noqa: E402
from scene import CAD_CACHE, CadScene, transform  # noqa: E402
from segment import BODIES  # noqa: E402

N_WORKERS = int(os.environ.get("SG_PAR_WORKERS", "8"))
_G = {}


def _w_start(b, idx, T0, kernel, kparam, sched, tau=0.3):
    """원본 루프 안 한 후보: icp(...) + dev_objective(Tb, b, idx) (같은 식)."""
    from icp import MeshTarget, icp
    key = ("bsc", b)
    if key not in _G:
        _G[key] = CadScene(_G["parts"], groups=("product",), names=BODIES[b][1])
    sc = _G[key]
    P = _G["P"]
    Tb, info = icp(P[idx], MeshTarget(sc), T0, mode="p2pl", kernel=kernel, kparam=kparam, d_schedule=sched)
    X = transform(Tb, P[idx])
    r = sc.closest(X)
    e2 = np.where(r["dist"] <= tau, r["p2pl"] ** 2, tau ** 2)
    return Tb, float(np.mean(e2)), info["converged"]


def piecewise_multistart_par(exp_id, kernel="tukey", kparam=0.3, levels=((0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (3.0, 3.0)),
                             n_per_level=6, seed=7, hypothesis=""):
    _G.update(P=load_points(), parts=load_cached(CAD_CACHE))
    pool = mp.get_context("fork").Pool(N_WORKERS)        # Open3D 를 쓰기 전에 (rigid_experiments import 가 장면을 만든다)
    try:
        import piecewise_experiments as PW
        assert np.array_equal(PW.P, _G["P"])
        rng = np.random.default_rng(seed)
        t0 = time.time()
        jobs = {}
        for b, (nm, _) in BODIES.items():
            idx = PW.DEV[PW.LAB[PW.DEV] == b]
            c = transform(PW.T_JIG, PW.P[idx]).mean(0)
            for rot, tr in levels:
                for k in range(1 if rot == 0 else n_per_level):
                    T0 = PW.T_JIG if rot == 0 else PW.perturb(PW.T_JIG, c, rot, tr, rng)
                    jobs.setdefault(b, []).append(((rot, tr), pool.apply_async(_w_start, (b, idx, T0, kernel, kparam, PW.SCHED))))
        body_T, infos = {}, {}
        conv = True
        for b, (nm, _) in BODIES.items():
            idx = PW.DEV[PW.LAB[PW.DEV] == b]
            cands = []
            for level, job in jobs[b]:
                Tb, obj, cv = job.get()
                cands.append(dict(T=Tb, obj=obj, conv=cv, level=level))
            ok = [cd for cd in cands if cd["conv"]] or cands
            best = min(ok, key=lambda cd: cd["obj"])
            body_T[b] = best["T"]
            conv &= best["conv"]
            Xb = transform(best["T"], PW.P[idx])
            disp = [float(np.sqrt(np.mean(np.sum((transform(cd["T"], PW.P[idx]) - Xb) ** 2, 1)))) for cd in cands]
            infos[nm] = dict(n_starts=len(cands), best_level=best["level"], best_dev_obj=best["obj"],
                             jig_start_dev_obj=cands[0]["obj"], jig_start_disp_from_best_mm=disp[0],
                             n_within_0p01mm=int(sum(d < 0.01 for d in disp)), n_converged=int(sum(cd["conv"] for cd in cands)),
                             disp_from_best_mm=disp, dev_obj=[cd["obj"] for cd in cands], levels=[cd["level"] for cd in cands])
    finally:
        pool.close()
        pool.join()
    fit = dict(converged=bool(conv), time_s=time.time() - t0, per_body=infos,
               selection="dev-only truncated quadratic loss mean(min(r^2, 0.3^2)); val 미사용",
               parallel=f"piecewise_par.py, {N_WORKERS} workers (계산은 원본과 같음)")
    return PW.record(exp_id, "F004/F003", f"Piecewise rigid multi-start (per body) p2pl kernel={kernel}",
                     dict(model="5 rigid bodies, multi-start", kernel=kernel, kparam=kparam, schedule=PW.SCHED,
                          levels=[list(l) for l in levels], n_per_level=n_per_level, seed=seed, selection="dev objective"),
                     PW.P, PW.SETS, body_T, PW.BSC, fit, hypothesis=hypothesis)


if __name__ == "__main__":
    t = time.time()
    rec, _ = piecewise_multistart_par("R12_piecewise_tukey_multistart",
                                      hypothesis="부품별 강체의 국소해(초기값 의존성) 점검 및 dev 기준 최선 해 선택")
    for nm, v in rec["fit"]["per_body"].items():
        print(f"  {nm}: best_level={v['best_level']} jig_start_disp={v['jig_start_disp_from_best_mm']:.4f}mm "
              f"same_sol={v['n_within_0p01mm']}/{v['n_starts']} conv={v['n_converged']}/{v['n_starts']}")
    print(f"[piecewise_par] {time.time() - t:.1f}s (workers {N_WORKERS})", flush=True)
