"""sgfast.front core: PCD -> SG-layout front outputs (f002 eval_sets/report/jig_warp, R12 transforms) in one warm process.

Stage options (Options):
  init     'sg'  SG Open3D RANSAC plane (random, as SG) + fast-exact heading (T0 bit-identical given the plane)
           'ag'  AIglass numpy RANSAC plane (rng 0) + AIglass search_inplane heading (deterministic)
  jig_icp  'sg'  SG: rng(0) 80k sample of jig0(T0), icp((1.0,40),(0.5,60)) Tukey 0.3          (segment.py:159-165)
           'det' deterministic, T0-jitter robust: stage 1 = SG schedule on C & jig0(T0), stage 2 = (0.5,60) on
                 C & jig0(T1); C = the det_n lowest-hash valid points (fixed per point index, independent of T0).
                 Labeling-ICP samples are hash-ranked too (30000 lowest-hash points of each body).
           'all2' SG, then (0.5, 30) conv 1e-4 on ALL jig0(T1) points (prof_front ALL2)
  labels   segment_fast (bit-identical given T_jig): cropped passes, part->body LUT; labeling ICPs, body distance
           passes and magnet grid fits in the pool. rim from CAD-only band masks cached per session.
  jig_warp 'exact' SG lstsq IRLS (bit-identical), 'ne' 10x10 normal equations (exact in theory, ~1e-14 mm)
  r12      'sg_par' all 19 starts x bodies in the pool, SG selection (bit-identical on the same machine)
           'lite'   only the T_jig start (k=0) per body
           'lite3'  3 starts per body chosen from SG's stored winners (LITE3)
           'none'   labeling-ICP poses
           SPK (bodies 4, 5) run only with r12_spk=True; otherwise their poses are the labeling poses (flagged).
"""
from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import sgenv

sgenv.setup()
import numpy as np  # noqa: E402

import common as SGC  # noqa: E402
import segment as SGS  # noqa: E402
from icp import MeshTarget, icp, kernel_weights, pose_diff  # noqa: E402
from scene import CadScene, transform  # noqa: E402
from cad_io import load_cached  # noqa: E402  (stub: no OCP)

from . import heading as HD  # noqa: E402
from . import pool as PL  # noqa: E402

BODIES = SGS.BODIES
HOUSING = SGS.HOUSING_BODIES
R12_EXP = "R12_piecewise_tukey_multistart"
R12_LEVELS = ((0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (3.0, 3.0))
R12_NPL = 6
# lite3: greedy cover of 'start within 0.01 mm of SG's R12 winner' over 22 stored SG R12 records (v7..v19, s*, t191648,
# ref_base t191648/s1101_170235): COVER_REAR 20/22, TEMPLE_L 19/22, TEMPLE_R 22/22 covered. SPK: k0 + 2 frequent winners.
LITE3 = {1: (0, 9, 3), 2: (7, 5, 12), 3: (0, 4, 16), 4: (0, 10, 1), 5: (1, 3, 14)}
JIG_SCHED = [(1.0, 40), (0.5, 60)]


@dataclass
class Options:
    init: str = "sg"
    jig_icp: str = "sg"
    r12: str = "sg_par"
    r12_engine: str = "embree"   # 'gpu': R12 ICP closest points on Warp with canonical ties (sgfast.front.gpu_body);
    #                              'gpu_batch': all starts of a body in lockstep on the GPU (sgfast.front.gpu_r12)
    r12_spk: bool = False
    jig_warp: str = "exact"
    heading_threads: int = 4
    det_n: int = 100000          # 'det': candidate set size (lowest-hash valid points)
    plane: tuple | None = None   # injected plane (n, d): A/B against SG with the same RANSAC plane
    write: bool = True
    metrics: bool = False        # SG record() metrics for R12 (evaluation only; slow)
    rim: bool = True
    tag: str = ""
    sg_blas_threads: int = os.cpu_count() or 12   # BLAS threads for the jig ICP (SG's default env = all cores; 1-ulp sensitive)
    lab_blas_threads: int = 0                     # BLAS threads for the labeling ICPs in the workers (0 = worker default 2)
    mag_split: bool = bool(int(os.environ.get("SGFAST_MAG_SPLIT", "1")))   # magnet grid costs in 4000-shift pool tasks (exact)

    def check(self):
        assert self.init in ("sg", "ag"), self.init
        assert self.jig_icp in ("sg", "det", "all2"), self.jig_icp
        assert self.r12 in ("sg_par", "lite", "lite3", "none"), self.r12
        assert self.jig_warp in ("exact", "ne"), self.jig_warp
        return self


# ----------------------------------------------------------------------------- timing
class Clock:
    """Per-stage wall and CPU (parent + pool workers, from /proc), with the 1-min load at the stage end."""

    def __init__(self, pids_fn, verbose=None):
        self.pids_fn = pids_fn
        self.rows = []
        self.verbose = bool(int(os.environ.get("SGFAST_VERBOSE", "0"))) if verbose is None else verbose
        self.t0_epoch = time.time()
        self.t = time.perf_counter()
        self.c = self._cpu()

    def _cpu(self):
        return PL.proc_cpu([os.getpid()] + list(self.pids_fn()))

    def __call__(self, name, **kw):
        t, c = time.perf_counter(), self._cpu()
        self.rows.append(dict(stage=name, wall_s=round(t - self.t, 4), cpu_s=round(c - self.c, 3),
                              load1=round(os.getloadavg()[0], 2), t_end_epoch=round(time.time(), 3), **kw))
        self.t, self.c = t, c
        if self.verbose:
            r = self.rows[-1]
            print(f"  [front] {name:<24s} wall {r['wall_s']:8.3f}  cpu {r['cpu_s']:8.2f}  load {r['load1']}", flush=True)

    def total(self):
        return dict(wall_s=round(sum(r["wall_s"] for r in self.rows), 3), cpu_s=round(sum(r["cpu_s"] for r in self.rows), 3))


# ----------------------------------------------------------------------------- deterministic point keys
def point_keys(n):
    """splitmix64(i) per point index: a fixed pseudo-random key that does not depend on the data."""
    x = np.arange(n, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    with np.errstate(over="ignore"):
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return x


def lowest_keys(idx, keys, k):
    """The k indices of idx with the smallest keys, returned sorted ascending (stable under small set changes)."""
    if len(idx) <= k:
        return np.sort(idx)
    sel = np.argpartition(keys[idx], k - 1)[:k]
    return np.sort(idx[sel])


# ----------------------------------------------------------------------------- session (warm state)
class Session:
    def __init__(self, workers=None, warm_workers=True, rim=True, log=print):
        self.log = log
        clk = []
        t0 = time.perf_counter()
        c0 = time.process_time()
        self.cad_cache = sgenv.IMPORT_ROOT / "results" / "f001_v4"
        self.parts = load_cached(self.cad_cache)
        self.tv = dict(np.load(self.cad_cache / "cad_topview_0.25.npz"))
        clk.append(("load_cad", time.perf_counter() - t0))
        if workers is None:
            workers = int(os.environ.get("SGFAST_WORKERS", "10"))
        self.workers = workers
        t1 = time.perf_counter()
        # fork BEFORE any Open3D/Embree/OpenMP work in this process
        self.pool = PL.FrontPool(workers, self.parts, warm=("body", "mag") if warm_workers else ())
        clk.append(("fork_pool", time.perf_counter() - t1))
        t1 = time.perf_counter()
        PL._W["parts"] = self.parts
        self.full = CadScene(self.parts)
        self.SJ = CadScene(self.parts, groups=("jig",))
        self.bsc = SGS.body_scenes(self.parts)
        self.mag_names = [self.full.names[k] for k in np.nonzero(self.full.groups == "magnet")[0]]
        self.msc = {nm: CadScene(self.parts, groups=("magnet",), names=(nm,)) for nm in self.mag_names}
        z = np.zeros((1, 3))
        for sc in [self.full, self.SJ] + list(self.bsc.values()) + list(self.msc.values()):
            sc.closest(z)                                   # BVH build happens at the first query
        clk.append(("parent_scenes_bvh", time.perf_counter() - t1))
        name2body = {n: b for b, (_, ns) in BODIES.items() for n in ns}
        self.lut = np.array([name2body.get(self.full.names[k], 0) if self.full.groups[k] == "product" else 0
                             for k in range(len(self.full.names))])
        Vp = np.vstack([p["vertices"] for p in self.full.parts if p["group"] == "product"])
        self.prod_box = (Vp.min(0) - SGS.SEG_DMAX, Vp.max(0) + SGS.SEG_DMAX)
        self.body_box = {}
        for b in BODIES:
            Vb = np.vstack([p["vertices"] for p in self.bsc[b].parts])
            self.body_box[b] = (Vb.min(0) - SGS.SEG_DMAX, Vb.max(0) + SGS.SEG_DMAX)
        self.mag_V = {nm: self.msc[nm].parts[0]["vertices"] for nm in self.mag_names}
        t1 = time.perf_counter()
        self.rim_info = SGS.rim_band_masks(self.parts) if rim else None   # CAD-only
        clk.append(("rim_band_masks", time.perf_counter() - t1))
        t1 = time.perf_counter()
        self.agmap = HD.AgCadMap(self.tv)
        HD.ag_module()
        clk.append(("ag_cad_map", time.perf_counter() - t1))
        self._sha = {}
        self.keys = point_keys(1 << 21)
        t1 = time.perf_counter()
        if warm_workers and workers:
            self.pool.wait_ready()                        # all initializers (scene builds + BVH warm-up) done
        clk.append(("workers_warm_wait", time.perf_counter() - t1))
        self.preload = dict(stages={k: round(v, 3) for k, v in clk}, wall_s=round(time.perf_counter() - t0, 3),
                            cpu_parent_s=round(time.process_time() - c0, 3),
                            cpu_tree_s=round(PL.proc_cpu([os.getpid()] + self.pool.pids()), 3), workers=workers,
                            load1=round(os.getloadavg()[0], 2))

    def cad_sha(self, path):
        if path not in self._sha:
            self._sha[path] = sgenv.sha256_file(path)
        return self._sha[path]

    def close(self):
        self.pool.close()


_SESSION = {}


def preload(workers=None, warm_workers=True, rim=True):
    """Create (once) the warm session: imports, CAD, scenes + BVHs (parent and pool), rim band masks, AG CAD map."""
    if "S" not in _SESSION:
        _SESSION["S"] = Session(workers=workers, warm_workers=warm_workers, rim=rim)
    return _SESSION["S"]


# ----------------------------------------------------------------------------- stages
def jig_mask(S, T, P, valid, idx=None):
    """segment.py:160-161 jig0 mask at pose T, on all points (idx=None) or on a subset (returned for idx)."""
    X = transform(T, P if idx is None else P[idx])
    r0 = S.full.closest(X)
    m = (S.full.groups[r0["part"]] == "jig") & (r0["dist"] < 1.0)
    return m & (valid if idx is None else valid[idx])


def run_jig_icp(S, o, P, valid, T0, rng, clk, flags):
    info = {}
    if o.jig_icp in ("sg", "all2"):
        jig0 = jig_mask(S, T0, P, valid)
        clk("jig0_closest_full", n_jig0=int(jig0.sum()))
        Jidx = rng.choice(np.nonzero(jig0)[0], min(80000, int(jig0.sum())), replace=False)
        with sgenv.blas_threads(o.sg_blas_threads):
            T_jig, ij = icp(P[Jidx], MeshTarget(S.SJ), T0, mode="p2pl", d_schedule=JIG_SCHED, kernel="tukey", kparam=0.3)
        info = {k: v for k, v in ij.items() if k != "history"}
        clk("jig_icp", iterations=ij["iterations"])
        if o.jig_icp == "all2":
            T1 = T_jig
            m1 = jig_mask(S, T1, P, valid)
            idx = np.nonzero(m1)[0]
            with sgenv.blas_threads(o.sg_blas_threads):
                T_jig, i2 = icp(P[idx], MeshTarget(S.SJ), T1, mode="p2pl", d_schedule=[(0.5, 30)], kernel="tukey", kparam=0.3,
                                conv_disp=1e-4)
            info = dict(stage1={k: v for k, v in info.items()}, all2={k: v for k, v in i2.items() if k != "history"},
                        n_all=int(len(idx)), T1=T1.tolist(), method="SG + ALL2 (0.5, 30) conv 1e-4 on all jig0(T1) points")
            clk("jig_icp_all2", iterations=i2["iterations"], n=int(len(idx)))
            flags.append("jig_icp=all2 (approximate: not SG's estimator)")
        return T_jig, info
    # 'det'
    keys = S.keys[:len(P)] if len(P) <= len(S.keys) else point_keys(len(P))
    cand = lowest_keys(np.nonzero(valid)[0], keys, o.det_n)
    m0 = jig_mask(S, T0, P, valid, cand)
    s1 = cand[m0]
    clk("jig0_closest_cand", n_cand=int(len(cand)), n_s1=int(len(s1)))
    with sgenv.blas_threads(o.sg_blas_threads):
        T1, i1 = icp(P[s1], MeshTarget(S.SJ), T0, mode="p2pl", d_schedule=JIG_SCHED, kernel="tukey", kparam=0.3)
    m1 = jig_mask(S, T1, P, valid, cand)
    s2 = cand[m1]
    with sgenv.blas_threads(o.sg_blas_threads):
        T_jig, i2 = icp(P[s2], MeshTarget(S.SJ), T1, mode="p2pl", d_schedule=[(0.5, 60)], kernel="tukey", kparam=0.3)
    info = dict(stage1={k: v for k, v in i1.items() if k != "history"}, stage2={k: v for k, v in i2.items() if k != "history"},
                n_cand=int(len(cand)), n_s1=int(len(s1)), n_s2=int(len(s2)), T1=T1.tolist(),
                method="det: C = lowest-splitmix64 valid points; SG schedule on C&jig0(T0), then (0.5,60) on C&jig0(T1)",
                iterations=int(i1["iterations"] + i2["iterations"]), converged=bool(i2["converged"]),
                final=i2["final"], kernel="tukey", kparam=0.3, mode="p2pl")
    clk("jig_icp_det", it1=i1["iterations"], it2=i2["iterations"])
    flags.append("jig_icp=det (deterministic variant, not SG's random sample)")
    return T_jig, info


def segment_after_tjig(S, o, P, valid, T_jig, rng, clk, flags, keys=None):
    """segment.py steps 3-7 (labels, labeling ICP, magnets, split, rim); same arithmetic as segment_fast."""
    rep = {}
    X = transform(T_jig, P)
    # pass 1 (cropped to the product bbox + SEG_DMAX: exact)
    sel = np.nonzero(np.all((X >= S.prod_box[0]) & (X <= S.prod_box[1]), axis=1))[0]
    rf = S.full.closest(X[sel])
    grp = S.full.groups[rf["part"]]
    pm = (grp == "product") & (rf["dist"] < SGS.SEG_DMAX)
    lab1 = np.full(len(P), -1)
    lab1[sel[pm]] = S.lut[rf["part"][pm]]
    clk("pass1_closest_crop", n=int(len(sel)))
    # labeling ICP samples: rng draws in body order exactly as segment.py ('det': hash-ranked)
    jobs = {}
    for b in BODIES:
        idx = np.nonzero((lab1 == b) & valid)[0]
        if len(idx) > 30000:
            idx = lowest_keys(idx, keys, 30000) if (o.jig_icp == "det" and keys is not None) else rng.choice(idx, 30000, replace=False)
        jobs[b] = idx
    futs = [S.pool.submit(PL.t_labeling_icp, b, P[jobs[b]], T_jig, o.lab_blas_threads) for b in sorted(BODIES, key=lambda b: -len(jobs[b]))]
    # parent meanwhile: D0 jig pass over all points (also the jig_warp correspondences)
    D = np.full((len(P), 7 if o._magnets else 6), np.inf)
    rj = S.SJ.closest(X)
    D[:, 0] = rj["dist"]
    clk("D0_closest_jig_full")
    T_body, body_icp = {}, {}
    for f in futs:
        (b, Tb, ib), tm = f.get()
        retries = 0
        while not np.all(np.isfinite(Tb)) and retries < 3:   # segment.py NaN retry (serial, rare)
            retries += 1
            all_idx = np.nonzero((lab1 == b) & valid)[0]
            idx = np.random.default_rng(1000 + retries).choice(all_idx, min(30000, len(all_idx)), replace=False)
            with sgenv.blas_threads(o.lab_blas_threads):
                Tb, ib = _labeling_icp_parent(S, b, P[idx], T_jig)
            ib = {k: v for k, v in ib.items() if k != "history"}
            jobs[b] = idx
        if not np.all(np.isfinite(Tb)):
            raise RuntimeError(f"{BODIES[b][0]} labeling ICP diverged (NaN) after retries")
        T_body[b] = Tb
        body_icp[BODIES[b][0]] = dict(ib, n_src=int(len(jobs[b])), nan_retries=retries, task=tm)
    rep["body_icp"] = {BODIES[b][0]: body_icp[BODIES[b][0]] for b in BODIES}
    clk("labeling_icp_pool_wait")
    # D bodies (cropped to body bbox + SEG_DMAX in the body frame: exact)
    tasks = []
    for b in BODIES:
        Xb = transform(T_body[b], P)
        sb = np.nonzero(np.all((Xb >= S.body_box[b][0]) & (Xb <= S.body_box[b][1]), axis=1))[0]
        tasks.append((b, sb, S.pool.submit(PL.t_body_dist, b, Xb[sb])))
    for b, sb, f in tasks:
        (_, d), _tm = f.get()
        D[sb, b] = d
    clk("D_bodies_pool")
    T_mag = {}
    if o._magnets:
        rep["magnet_fit"] = {}
        Dmin6 = D[:, :6].min(1)
        boxes = [(S.mag_V[nm][:, [0, 2]].min(0) - SGS.MAG_TOP_XZ, S.mag_V[nm][:, [0, 2]].max(0) + SGS.MAG_TOP_XZ) for nm in S.mag_names]
        lo = np.min([b_[0] for b_ in boxes], 0)
        hi = np.max([b_[1] for b_ in boxes], 0)
        cand = np.nonzero(valid & np.all((X[:, [0, 2]] >= lo) & (X[:, [0, 2]] <= hi), axis=1))[0]
        Xc = X[cand]
        mfuts = []
        for nm in S.mag_names:
            V = S.mag_V[nm]
            ytop = float(V[:, 1].max())
            inxz = np.all((Xc[:, [0, 2]] >= V[:, [0, 2]].min(0) - SGS.MAG_TOP_XZ) & (Xc[:, [0, 2]] <= V[:, [0, 2]].max(0) + SGS.MAG_TOP_XZ), axis=1)
            near = cand[inxz]
            top = near[(X[near, 1] >= ytop + SGS.MAG_TOP_BAND[0]) & (X[near, 1] <= ytop + SGS.MAG_TOP_BAND[1]) & (Dmin6[near] > SGS.MAG_UNEXPL)]
            info_m = dict(n_near=int(len(near)), n_top_band_unexplained=int(len(top)), y_top_cad=ytop,
                          y_meas_max=float(X[near, 1].max()) if len(near) else None, present=bool(len(top) >= SGS.MAG_MIN_TOP))
            if not info_m["present"]:
                rep["magnet_fit"][nm] = dict(info_m, fitted=False)
                continue
            mfuts.append((nm, info_m, None if o.mag_split else S.pool.submit(PL.t_magnet_fit, nm, X[top]), X[top]))
        clk("magnet_presence")
        if o.mag_split:
            fits = magnet_fits_split(S, [(nm, Xt) for nm, _, _, Xt in mfuts])
        for nm, info_m, f, _ in mfuts:                    # CAD part order, as segment.py
            if o.mag_split:
                shift, im = fits[nm]
            else:
                (_, shift, im), _tm = f.get()
            ok = bool(im["median_dist_best"] <= SGS.MAG_FIT_MAXMED and not im["at_grid_edge"])
            if ok:
                Tm = T_jig.copy()
                Tm[:3, 3] = T_jig[:3, 3] + shift
                T_mag[nm] = Tm
            rep["magnet_fit"][nm] = dict(info_m, **im, fitted=True, accepted=ok)
        rep["magnet_fit"] = {nm: rep["magnet_fit"][nm] for nm in S.mag_names}
        clk("magnet_fit_pool_wait", n_fit=len(mfuts))
        for nm, Tm in T_mag.items():
            V = S.mag_V[nm]
            Xm = transform(Tm, P)
            near = np.all((Xm >= V.min(0) - SGS.SEG_DMAX - 1) & (Xm <= V.max(0) + SGS.SEG_DMAX + 1), axis=1)
            if near.any():
                r = S.msc[nm].closest(Xm[near])
                d = np.where(SGS.magnet_valid_corr(r, Tm[:3, 3]), r["dist"], np.inf)
                D[near, 6] = np.minimum(D[near, 6], d)
        clk("magnet_D")
    amin = D[:, :6].argmin(1)
    dmin = D[np.arange(len(P)), amin]
    label = np.where(dmin < SGS.SEG_DMAX, amin, -1)
    if o._magnets:
        mag = (D[:, 6] < SGS.SEG_DMAX) & (D[:, 6] + SGS.MAG_MARGIN < dmin)
        label[mag] = SGS.MAG_LABEL
        was = lambda b: (amin == b) & (dmin < SGS.SEG_DMAX) & mag  # noqa: E731
        rep["magnet_relabel_from_v6_rule"] = {BODIES[b][0]: int(was(b).sum()) for b in BODIES}
        rep["magnet_relabel_valid_good_corr"] = {BODIES[b][0]: int((was(b) & valid & (D[:, b] <= 0.3)).sum()) for b in BODIES}
        rep["magnet_rule"] = dict(min_top=SGS.MAG_MIN_TOP, top_band=SGS.MAG_TOP_BAND, top_xz=SGS.MAG_TOP_XZ, inside=SGS.MAG_INSIDE,
                                  margin=SGS.MAG_MARGIN, fit_max_median=SGS.MAG_FIT_MAXMED,
                                  present=[nm for nm, v in rep["magnet_fit"].items() if v.get("present")], accepted=list(T_mag))
    split = np.full(len(P), -1)
    for b in BODIES:
        m = label == b
        Xb = transform(T_body[b], P[m])
        split[m] = (np.floor(Xb[:, 0] / SGS.SPLIT_BLOCK) + np.floor(Xb[:, 2] / SGS.SPLIT_BLOCK)).astype(int) % 2
    rim = np.zeros(len(P), bool)
    if S.rim_info is not None and o.rim:
        for b in HOUSING:
            m = label == b
            Xb = transform(T_body[b], P[m])
            rim[np.nonzero(m)[0][SGS.lookup(S.rim_info[b], Xb)]] = True
    else:
        flags.append("rim not computed (all False)")
    clk("labels_split_rim")
    return dict(label=label, split=split, rim=rim, T_body=T_body, T_mag=T_mag, rj=rj, X=X), rep


def magnet_fits_split(S, items, block=4000):
    """segment.fit_magnet_grid for several magnets with the grid costs spread over the pool: each grid level is cut into blocks at
    multiples of 4000 shifts (fit_magnet_grid's own chunks, so every cost is computed from the same query batch), the blocks of all
    magnets run as separate tasks, the argmin is taken over the concatenation in order. Same shift and info as fit_magnet_grid.
    items: [(name, Xt)] -> {name: (shift, info)}."""
    st = {}
    for nm, Xt in items:
        if len(Xt) > SGS.MAG_FIT_NMAX:
            Xt = Xt[np.random.default_rng(0).choice(len(Xt), SGS.MAG_FIT_NMAX, replace=False)]
        st[nm] = dict(Xt=Xt, c=np.zeros(3))

    def costs(jobs):                                   # jobs: {key: (nm, S)} -> {key: cost array}
        futs = {k: [S.pool.submit(PL.t_magnet_cost, nm, st[nm]["Xt"], Sg[i:i + block]) for i in range(0, len(Sg), block)]
                for k, (nm, Sg) in jobs.items()}
        return {k: np.concatenate([f.get()[0] for f in fs]) for k, fs in futs.items()}

    zero = {("z", nm): (nm, v["c"][None]) for nm, v in st.items()}
    for li, (sxz, hxz, sy, hy) in enumerate(SGS.MAG_GRID):
        lev = {}
        for nm, v in st.items():
            gxz, gy = np.arange(-hxz, hxz + 1e-9, sxz), np.arange(-hy, hy + 1e-9, sy)
            v["S"] = v["c"] + np.stack(np.meshgrid(gxz, gy, gxz, indexing="ij"), -1).reshape(-1, 3)
            lev[("g", nm)] = (nm, v["S"])
        got = costs({**zero, **lev} if li == 0 else lev)
        for nm, v in st.items():
            if li == 0:
                v["c_zero"] = float(got[("z", nm)][0])
            v["c"] = v["S"][int(np.argmin(got[("g", nm)]))]
    best = costs({("b", nm): (nm, v["c"][None]) for nm, v in st.items()})
    out = {}
    for nm, v in st.items():
        Xt, c, sc = v["Xt"], v["c"], S.msc[nm]
        d = sc.closest(Xt + c)["dist"]
        out[nm] = (c, dict(n_fit=int(len(Xt)), shift_mm=c.tolist(), shift_norm_mm=float(np.linalg.norm(c)), cost_zero=v["c_zero"],
                           cost_best=float(best[("b", nm)][0]), median_dist_zero=float(np.median(sc.closest(Xt)["dist"])),
                           median_dist_best=float(np.median(d)),
                           at_grid_edge=bool(np.any(np.abs(c[[0, 2]]) >= SGS.MAG_GRID[0][1] - 1e-9) or abs(c[1]) >= SGS.MAG_GRID[0][3] - 1e-9)))
    return out


def _labeling_icp_parent(S, b, Psrc, T_jig):
    return icp(Psrc, MeshTarget(S.bsc[b]), T_jig, mode="p2pl", d_schedule=[(SGS.SEG_DMAX, 30), (1.5, 30), (0.75, 60)],
               kernel="tukey", kparam=0.5, tol_rot=1e-6, tol_trans=1e-4)


def jig_warp_fit(X, label, valid, rj, mode="exact", deg=3):
    """jig_warp.py main fit, reusing the D0 jig closest pass (same q/n/dist: Phase 1)."""
    import jig_warp as JW
    msk = (label == 0) & valid
    Yj = X[msk]
    q, n = rj["q"][msk], rj["n"][msk]
    r = ((Yj - q) * n).sum(1)
    up = (n[:, 1] > 0.9) & (np.abs(r) < 0.6)
    Xu, R = Yj[up], r[up]
    A = JW.poly_terms(Xu[:, 0], Xu[:, 2], deg)
    coef = np.zeros(A.shape[1])
    for _ in range(20):
        res = R - A @ coef
        w = kernel_weights(res, "tukey", 0.3)
        if mode == "exact":
            coef = np.linalg.lstsq(A * np.sqrt(w)[:, None], R * np.sqrt(w), rcond=None)[0]
        else:
            Aw = A * w[:, None]
            coef = np.linalg.solve(Aw.T @ A, Aw.T @ R)
    res = R - A @ coef
    xs, zs = np.meshgrid(np.linspace(-85, 85, 35), np.linspace(-115, 115, 47))
    fgrid = JW.poly_terms(xs.ravel(), zs.ravel(), deg) @ coef
    rep = dict(degree=deg, n_jig_pts=int(up.sum()), coef=coef.tolist(), mode=mode,
               jig_up_resid_before=dict(rmse=float(np.sqrt(np.mean(R ** 2))), mad=float(np.median(np.abs(R)))),
               jig_up_resid_after=dict(rmse=float(np.sqrt(np.mean(res ** 2))), mad=float(np.median(np.abs(res)))),
               warp_range_mm=dict(min=float(fgrid.min()), max=float(fgrid.max()), p2v=float(fgrid.max() - fgrid.min())))
    return coef, deg, JW.SCALE, rep


def perturb(T, c, rot_deg, trans_mm, rng):
    """== piecewise_experiments.perturb"""
    from scipy.spatial.transform import Rotation
    ax = rng.normal(size=3); ax /= np.linalg.norm(ax)
    D = np.eye(4); D[:3, :3] = Rotation.from_rotvec(ax * np.radians(rot_deg)).as_matrix()
    dv = rng.normal(size=3); dv = dv / np.linalg.norm(dv) * trans_mm
    D[:3, 3] = c - D[:3, :3] @ c + dv
    return D @ T


def r12_tasks(P, DEV, LAB, T_jig):
    """All (b, k, level, T0) in piecewise_multistart's order; rng(7) consumed exactly as SG for every body."""
    rng = np.random.default_rng(7)
    out = []
    for b in BODIES:
        idx = DEV[LAB[DEV] == b]
        c = transform(T_jig, P[idx]).mean(0)
        k = 0
        for rot, tr in R12_LEVELS:
            for _ in range(1 if rot == 0 else R12_NPL):
                T0 = T_jig if rot == 0 else perturb(T_jig, c, rot, tr, rng)
                out.append((b, k, (rot, tr), T0))
                k += 1
    return out


def _select_r12(cands):
    """SG's R12 rule: converged starts first (all if none), then the lowest dev objective; ties -> lowest start index."""
    cands = sorted(cands, key=lambda r: r["k"])
    ok = [cd for cd in cands if cd["conv"]] or cands
    return min(ok, key=lambda cd: cd["obj"])


def run_r12(S, o, P, sets, T_body_lab, clk, flags, hooks=None):
    LAB, VALID, SPLIT, T_jig = sets["label"], sets["valid"], sets["split"], sets["T_jig"]
    DEV = np.nonzero((LAB >= 1) & VALID & (SPLIT == 0))[0]
    body_T, per_body = {}, {}
    if o.r12 == "none":
        for b in BODIES:
            body_T[b] = T_body_lab[b]
        flags.append("R12=none: all body poses are the labeling-ICP poses")
        clk("r12_none")
        if hooks is not None:
            for b in (1, 2, 3):
                hooks.r12_body(b, body_T[b])
        return body_T, dict(mode="none", per_body={}), []
    run_bodies = [1, 2, 3] + ([4, 5] if o.r12_spk else [])
    allt = r12_tasks(P, DEV, LAB, T_jig)
    src = {b: P[DEV[LAB[DEV] == b]] for b in run_bodies}
    screen = None
    if o.r12.startswith("screen"):
        # 'screen<F>[x<N>]': all 19 starts of SG's multistart run SG's icp() on every F-th dev point, end poses scored with SG's
        # selection objective on all dev points; SG's exact R12 (all points, from the same T0) then runs only for the top-N starts
        # per body (N default 2), and SG's rule picks among those (cloud.progress.md section 22).
        spec = o.r12[len("screen"):]
        F, N = (int(x) for x in spec.split("x")) if "x" in spec else (int(spec or 8), 2)
        st = [t for t in allt if t[0] in run_bodies]
        order_s = sorted(st, key=lambda t: (-len(src[t[0]]), -t[1]))
        outs_s = S.pool.map(PL.t_r12_screen, [(b, k, lev, src[b], T0, F) for b, k, lev, T0 in order_s])
        scr = [dict(o_, task=tm) for o_, tm in outs_s]
        want = {}
        for b in run_bodies:
            rb = sorted([r for r in scr if r["b"] == b], key=lambda r: (not r["conv"], r["obj"], r["k"]))
            want[b] = tuple(r["k"] for r in rb[:N])
        screen = dict(F=F, N=N, picks={BODIES[b][0]: list(want[b]) for b in run_bodies},
                      screen_obj={BODIES[b][0]: {r["k"]: r["obj"] for r in scr if r["b"] == b} for b in run_bodies},
                      screen_task_wall_s=round(sum(r["task"]["wall_s"] for r in scr), 3),
                      screen_max_task_wall_s=round(max(r["task"]["wall_s"] for r in scr), 3))
        clk("r12_screen_pool", n_tasks=len(st), F=F, N=N)
    else:
        want = {b: (range(19) if o.r12 == "sg_par" else (0,) if o.r12 == "lite" else LITE3[b]) for b in run_bodies}
    tasks = [t for t in allt if t[0] in want and t[1] in want[t[0]]]
    # longest-first: bigger bodies first, then later (perturbed, usually longer) starts
    order = sorted(tasks, key=lambda t: (-len(src[t[0]]), -t[1]))
    if o.r12_engine == "gpu_batch":
        # all starts of a body in lockstep, one GPU launch per ICP iteration (sgfast.front.gpu_r12), in this process
        # (bodies interleaved, one CUDA stream each)
        from sgfast.front import gpu_r12
        t0, c0 = time.time(), time.process_time()
        lines = []
        on_done = None
        if hooks is not None:
            def on_done(b, rs):
                if b in (1, 2, 3):
                    hooks.r12_body(b, _select_r12(rs)["T"])
        got = gpu_r12.run_bodies([(b, PL.gpu_body_scene(b, "warp"), src[b], [(k, T0) for bb, k, _, T0 in tasks if bb == b])
                                  for b in run_bodies], PL.R12_SCHED, log=lines.append, on_done=on_done,
                                 priority=getattr(hooks, "r12_priority", None))
        flags.extend(lines)
        nt = max(len(tasks), 1)
        tm = dict(wall_s=(time.time() - t0) / nt, cpu_s=(time.process_time() - c0) / nt)
        lev = {(b, k): lv for b, k, lv, _ in tasks}
        res = [dict(b=b, k=r["k"], level=lev[(b, r["k"])], T=r["T"], obj=r["obj"], conv=r["conv"], iterations=r["iterations"], task=tm,
                    abandon=r.get("abandon")) for b in run_bodies for r in got[b]]
        if gpu_r12.ABANDON == "on":
            flags.append("R12 abandon=on (heuristic, NOT exact: starts dropped mid-run may include SG's pick): "
                         + str({b: [r["k"] for r in got[b] if r.get("abandon")] for b in run_bodies}))
    else:
        outs = S.pool.map(PL.t_r12_start, [(b, k, lev, src[b], T0, o.r12_engine) for b, k, lev, T0 in order])
        res = [dict(o_, task=tm) for o_, tm in outs]
        if hooks is not None:
            for b in (1, 2, 3):
                if b in run_bodies:
                    hooks.r12_body(b, _select_r12([r for r in res if r["b"] == b])["T"])
    res.sort(key=lambda r: (r["b"], r["k"]))
    for b in BODIES:
        if b not in run_bodies:
            body_T[b] = T_body_lab[b]
            continue
        cands = [r for r in res if r["b"] == b]
        best = _select_r12(cands)
        body_T[b] = best["T"]
        Xb = transform(best["T"], src[b])
        disp = [float(np.sqrt(np.mean(np.sum((transform(cd["T"], src[b]) - Xb) ** 2, 1)))) for cd in cands]
        j0 = next((i for i, cd in enumerate(cands) if cd["k"] == 0), None)
        per_body[BODIES[b][0]] = dict(n_starts=len(cands), starts=[cd["k"] for cd in cands], best_k=best["k"], best_level=best["level"],
                                      best_dev_obj=best["obj"], jig_start_dev_obj=cands[j0]["obj"] if j0 is not None else None,
                                      jig_start_disp_from_best_mm=disp[j0] if j0 is not None else None,
                                      n_within_0p01mm=int(sum(d < 0.01 for d in disp)), n_converged=int(sum(cd["conv"] for cd in cands)),
                                      disp_from_best_mm=disp, dev_obj=[cd["obj"] for cd in cands], levels=[cd["level"] for cd in cands],
                                      iterations=[cd["iterations"] for cd in cands],
                                      task_wall_s=[round(cd["task"]["wall_s"], 3) for cd in cands],
                                      task_cpu_s=[round(cd["task"]["cpu_s"], 3) for cd in cands], n_src=int(len(src[b])))
    if not o.r12_spk:
        flags.append("R12 SPK (bodies 4,5) not fitted: their poses are the labeling-ICP poses")
    if o.r12 != "sg_par":
        flags.append(f"R12={o.r12}: starts {dict((BODIES[b][0], list(want[b])) for b in run_bodies)} (approximate)")
    clk("r12_pool", n_tasks=len(tasks), max_task_wall_s=round(max(r["task"]["wall_s"] for r in res), 3),
        sum_task_wall_s=round(sum(r["task"]["wall_s"] for r in res), 3))
    return body_T, dict(mode=o.r12, per_body=per_body, run_bodies=run_bodies, screen=screen), res


# ----------------------------------------------------------------------------- writers (SG layout)
def _json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=_jdef))


def _jdef(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def _savez(path, compressed=True, **arrays):
    """np.savez(_compressed) to a temporary file + os.replace: readers in other processes (the pipelined server's R15 workers) never
    see a partly written file."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        (np.savez_compressed if compressed else np.savez)(f, **arrays)
    os.replace(tmp, path)


def write_f002(res_dir, series, sets, rep):
    d = Path(res_dir) / f"f002_{series}"
    d.mkdir(parents=True, exist_ok=True)
    _savez(d / "eval_sets.npz", **sets)
    if rep is not None:
        _json(rep, d / "f002_report.json")
    return d


def write_jig_warp(res_dir, series, coef, deg, scale, rep):
    d = Path(res_dir) / f"f002_{series}"
    d.mkdir(parents=True, exist_ok=True)
    _savez(d / "jig_warp.npz", compressed=False, coef=coef, degree=deg, scale=scale)
    _json(rep, d / "jig_warp.json")


def write_r12(res_dir, series, body_T, record):
    d = Path(res_dir) / f"experiments_{series}" / R12_EXP
    d.mkdir(parents=True, exist_ok=True)
    _savez(d / "transforms.npz", **{f"T_WC_body{b}": T for b, T in body_T.items()})
    if record is not None:
        _json(record, d / "record.json")
    return d


# ----------------------------------------------------------------------------- main entry
def run_front(pcd, series, out_root, opts=None, session=None, hooks=None, **kw):
    """PCD -> SG-layout front outputs. Returns dict(timings, outputs, info).
    outputs: in-memory arrays (eval sets, T_jig, T_body, R12 poses, jig_warp coef) + written file paths.
    hooks (pipelined server; None = serial): hooks.sets_ready(series, sets, T_body, res_dir) in this thread once the eval sets and the
    labeling poses exist (before jig_warp / R12 start); hooks.jig_warp(series, coef, deg, scale, rep, res_dir) from the jig_warp
    thread; hooks.r12_body(b, T) per body 1-3 as soon as its R12 pose is selected (SG's rule); hooks.r12_priority: optional
    {body: CUDA stream priority} for the GPU R12. The front's own outputs and files are the same with or without hooks."""
    o = opts if isinstance(opts, Options) else Options(**(opts or {}), **kw)
    o.check()
    S = session or preload()
    t_start = time.perf_counter()
    clk = Clock(S.pool.pids)
    flags = []
    cfg = sgenv.series_config(series)
    o._magnets = bool(cfg["magnet_bodies"])
    pcd = str(pcd)
    # ---- load + inputs
    sha_box = {}
    th_sha = threading.Thread(target=lambda: sha_box.update(pcd=sgenv.sha256_file(pcd), cad=S.cad_sha(cfg["cad_path"])))
    th_sha.start()
    P = SGC.load_pcd(pcd)
    clk("load_pcd", n=int(len(P)))
    # ---- sensor validity in a worker, concurrently with plane + heading here
    fut_valid = S.pool.submit(PL.t_sensor_valid, P, cfg["sensor_radius_mm"])
    plane = o.plane
    if o.init == "sg":
        if plane is None:
            plane = HD.sg_plane(P)
        else:
            flags.append("plane injected (A/B)")
        clk("plane_sg")
        T0, init_info = HD.fast_heightmap_init(P, S.tv, plane, threads=o.heading_threads)
        clk("heading_fastexact", theta=init_info["theta_deg"])
    else:
        if plane is None:
            n_, d_, pinfo = HD.ag_plane(P)
            plane = (n_, d_)
        else:
            pinfo = dict(injected=True)
            flags.append("plane injected (A/B)")
        clk("plane_ag")
        T0, init_info = HD.ag_heading(P, plane, S.agmap, threads=o.heading_threads)
        init_info["plane_info"] = pinfo
        clk("heading_ag", theta=init_info["theta_deg"])
        flags.append("init=ag (AIglass plane + heading; T0 differs from SG's)")
    (valid, sv_info), sv_t = fut_valid.get()
    clk("sensor_valid_wait", task_wall_s=round(sv_t["wall_s"], 3), task_cpu_s=round(sv_t["cpu_s"], 3))
    # ---- jig ICP
    rng = np.random.default_rng(0)
    T_jig, jig_info = run_jig_icp(S, o, P, valid, T0, rng, clk, flags)
    keys = S.keys[:len(P)] if len(P) <= len(S.keys) else point_keys(len(P))
    # ---- labels etc.
    seg, rep_seg = segment_after_tjig(S, o, P, valid, T_jig, rng, clk, flags, keys=keys)
    label, split, rim, T_body, T_mag = seg["label"], seg["split"], seg["rim"], seg["T_body"], seg["T_mag"]
    sets = dict(valid=valid, label=label.astype(np.int8), rim=rim, split=split.astype(np.int8), T_jig=T_jig,
                **{f"T_body{b}": T_body[b] for b in BODIES})
    if o._magnets:
        sets.update(magnet_names=np.array(list(T_mag), dtype=str), T_mag=np.stack(list(T_mag.values())) if T_mag else np.zeros((0, 4, 4)))
    if hooks is not None:
        th_sha.join()                  # the CAD guard before any file of this series is replaced (it runs after R12 otherwise)
        if cfg["cad_sha256"] != sha_box["cad"]:
            raise RuntimeError(f"CAD sha256 mismatch: {sha_box['cad']}")
        hooks.sets_ready(series, sets, T_body, sgenv.results_dir(out_root))
    # ---- jig_warp in a thread (parent) while R12 runs in the pool
    jw_box = {}

    def _jw():
        try:
            t0, c0 = time.perf_counter(), time.thread_time()
            jw_box["out"] = jig_warp_fit(seg["X"], label, valid, seg["rj"], mode=o.jig_warp)
            jw_box["wall_s"], jw_box["cpu_s"] = time.perf_counter() - t0, time.thread_time() - c0
            if hooks is not None:
                hooks.jig_warp(series, *jw_box["out"], sgenv.results_dir(out_root))
        except BaseException as e:  # noqa: BLE001  (re-raised in the main thread)
            jw_box["error"] = e
            raise
    th_jw = threading.Thread(target=_jw)
    th_jw.start()
    clk("sets_ready")
    try:
        body_T, r12_fit, r12_res = run_r12(S, o, P, sets, T_body, clk, flags, hooks=hooks)
    finally:
        th_jw.join()                   # never leave the jig_warp thread (and its hook) running past a failed R12
    if "error" in jw_box:
        raise jw_box["error"]
    coef, deg, scale, jw_rep = jw_box["out"]
    clk("jig_warp_join", jw_wall_s=round(jw_box["wall_s"], 3), jw_cpu_s=round(jw_box["cpu_s"], 3))
    th_sha.join()
    inputs = dict(cad=sgenv.rel_to_sg_root(cfg["cad_path"]), cad_sha256=sha_box["cad"], pcd=sgenv.rel_to_sg_root(pcd),
                  pcd_sha256=sha_box["pcd"])
    if cfg["pcd_sha256_sg"] and cfg["pcd_sha256_sg"] != inputs["pcd_sha256"]:
        flags.append("PCD differs from SG's PCD for this series name (SG scripts would read another file)")
    if cfg["cad_sha256"] != inputs["cad_sha256"]:
        raise RuntimeError(f"CAD sha256 mismatch: {inputs['cad_sha256']}")
    t_core = time.perf_counter() - t_start
    # ---- reports + files
    lab_name = lambda k: "magnet" if k == SGS.MAG_LABEL else ("unknown" if k < 0 else ("jig" if k == 0 else BODIES[k][0]))  # noqa: E731
    codes = ([SGS.MAG_LABEL] if o._magnets else []) + list(range(-1, 6))
    prod = (label >= 1) & valid
    unk = label == -1
    X = seg["X"]
    rep = dict(inputs=inputs, sensor_validity=sv_info, init=init_info, jig_icp=jig_info, **rep_seg)
    rep["label_counts"] = {lab_name(k): int((label == k).sum()) for k in codes}
    rep["label_counts_valid"] = {lab_name(k): int(((label == k) & valid).sum()) for k in codes}
    rep["unknown_height_stats"] = dict(n=int(unk.sum()), y_W_pct=np.percentile(X[unk, 1], [5, 50, 95]).round(2).tolist() if unk.any() else None)
    rep["rim_definition"] = dict(bodies=[BODIES[b][0] for b in HOUSING], width_mm=SGS.RIM_WIDTH,
                                 rule="CAD 상면(+Y) 직교투영 footprint 의 외곽 윤곽선(구멍 채움)으로부터 RIM_WIDTH 이내 band, 해당 하우징 body 표면")
    if S.rim_info is not None:
        rep["rim_band_area_mm2"] = {BODIES[b][0]: float(S.rim_info[b]["band"].sum() * 0.01) for b in HOUSING}
        rep["rim_band_visible_area_mm2"] = {BODIES[b][0]: float(S.rim_info[b]["band_visible"].sum() * 0.01) for b in HOUSING}
    rep["eval_sets"] = dict(
        product_all=int(prod.sum()), product_dev=int((prod & (split == 0)).sum()), product_val=int((prod & (split == 1)).sum()),
        rim_all=int((prod & rim).sum()), rim_dev=int((prod & rim & (split == 0)).sum()), rim_val=int((prod & rim & (split == 1)).sum()),
        jig=int(((label == 0) & valid).sum()),
        per_body={BODIES[b][0]: dict(all=int(((label == b) & valid).sum()), rim=int(((label == b) & valid & rim).sum())) for b in BODIES})
    rep["bodies"] = {b: dict(name=n, parts=list(ns)) for b, (n, ns) in BODIES.items()}
    opts_rec = {k: v for k, v in asdict(o).items() if k != "plane"}
    opts_rec["plane"] = None if o.plane is None else [np.asarray(o.plane[0]).tolist(), float(o.plane[1])]
    rep["sgfast"] = dict(options=opts_rec, flags=flags, series_config=cfg, label_pass1_counts="not computed (cropped pass 1)")
    files = {}
    res_dir = sgenv.results_dir(out_root)
    if o.write:
        d = write_f002(res_dir, series, sets, rep)
        rep["files"] = dict(eval_sets=str(d / "eval_sets.npz"))
        _json(rep, d / "f002_report.json")
        write_jig_warp(res_dir, series, coef, deg, scale, jw_rep)
        files.update(eval_sets=str(d / "eval_sets.npz"), f002_report=str(d / "f002_report.json"), jig_warp=str(d / "jig_warp.npz"))
        rec = dict(exp_id=R12_EXP, feature="F004/F003", algorithm=f"sgfast.front R12 mode={o.r12}",
                   params=dict(model="5 rigid bodies, multi-start", kernel="tukey", kparam=0.3, schedule=PL.R12_SCHED,
                               levels=[list(x) for x in R12_LEVELS], n_per_level=R12_NPL, seed=7, selection="dev objective",
                               mode=o.r12, lite3_starts={BODIES[b][0]: list(v) for b, v in LITE3.items()} if o.r12 == "lite3" else None),
                   series=series, inputs=inputs, fit=dict(converged=None, per_body=r12_fit.get("per_body", {}), mode=o.r12,
                                                          selection="dev-only truncated quadratic loss mean(min(r^2, 0.3^2)); val unused"),
                   timestamp=time.strftime("%Y-%m-%d %H:%M:%S"), result_path=f"results/experiments_{series}/{R12_EXP}",
                   sgfast=dict(options=opts_rec, flags=flags, spk_from_labeling=not o.r12_spk or o.r12 == "none",
                               body_pose_source={BODIES[b][0]: ("labeling_icp" if (o.r12 == "none" or (b > 3 and not o.r12_spk)) else f"R12_{o.r12}")
                                                 for b in BODIES}))
        if o.metrics:
            import evaluate as EV
            m, _ = EV.metrics(P, sets, body_T, S.bsc, {b: n for b, (n, _) in BODIES.items()})
            rec["metrics"] = m
        d2 = write_r12(res_dir, series, body_T, rec)
        files.update(r12_transforms=str(d2 / "transforms.npz"), r12_record=str(d2 / "record.json"))
        clk("write_outputs")
    timings = dict(stages=clk.rows, total=clk.total(), core_wall_s=round(t_core, 3), wall_s=round(time.perf_counter() - t_start, 3),
                   preload=S.preload, workers=S.workers, t_start_epoch=round(clk.t0_epoch, 3), t_end_epoch=round(time.time(), 3),
                   load1_end=round(os.getloadavg()[0], 2))
    r12_starts = [dict(b=r["b"], k=r["k"], level=r["level"], T=r["T"], obj=r["obj"], conv=r["conv"], iterations=r["iterations"],
                       wall_s=r["task"]["wall_s"], cpu_s=r["task"]["cpu_s"]) for r in r12_res]
    outputs = dict(sets=sets, T0=T0, T_jig=T_jig, T_body=T_body, T_mag=T_mag, r12=body_T, r12_fit=r12_fit, r12_starts=r12_starts,
                   jig_warp=dict(coef=coef, degree=deg, scale=scale),
                   files=files, plane=(np.asarray(plane[0]).tolist(), float(plane[1])), report=rep, flags=flags)
    return dict(timings=timings, outputs=outputs, info=dict(series=series, options=opts_rec, flags=flags))
