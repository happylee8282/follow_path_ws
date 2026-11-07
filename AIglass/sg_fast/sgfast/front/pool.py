"""Fork process pool for sgfast.front, plus CPU accounting.

The pool is forked once per session, BEFORE the parent runs any Open3D/Embree/OpenMP work (fork after those thread
pools exist is unsafe). Workers inherit the imported modules and the CAD parts (copy-on-write) and build their own
Embree scenes (lazily, or eagerly in the initializer for a warm session). Workers inherit OPENBLAS_NUM_THREADS=2.
Embree results are identical across scene instances and processes on the same machine (Phase 1), so per-task results
equal the serial ones.
"""
from __future__ import annotations

import functools
import multiprocessing as mp
import os
import time

import numpy as np

from . import sgenv

sgenv.setup()

_W = {}           # per-process state: parts, scenes (set in the parent before fork; scenes built per worker)
_CLK = os.sysconf("SC_CLK_TCK")


def proc_cpu(pids):
    """utime + stime (s) of the given processes (all threads), from /proc."""
    tot = 0.0
    for pid in pids:
        try:
            with open(f"/proc/{pid}/stat") as f:
                fs = f.read().rsplit(")", 1)[1].split()
            tot += (int(fs[11]) + int(fs[12])) / _CLK
        except (OSError, IndexError, ValueError):
            pass
    return tot


# ----------------------------------------------------------------------------- worker-side scenes
def _parts():
    return _W["parts"]


def gpu_body_scene(b, engine="warp"):
    """canonical-tie twin of body_scene(b) for the R12 ICP (sgfast.front.gpu_body; one per worker and engine, built at first use,
    after the fork). engine 'warp' (GPU) or 'embree' (CPU query + the same canonical ties)."""
    key = ("gbody", b, engine)
    if key not in _W:
        import segment as SGS
        from sgfast.front.gpu_body import GpuBodyScene
        names = SGS.BODIES[b][1]
        _W[key] = GpuBodyScene([p for p in _parts() if p["group"] == "product" and p["name"] in names], engine=engine)
    return _W[key]


def body_scene(b):
    key = ("body", b)
    if key not in _W:
        import segment as SGS
        from scene import CadScene
        _W[key] = CadScene(_parts(), groups=("product",), names=SGS.BODIES[b][1])
    return _W[key]


def magnet_scene(nm):
    key = ("mag", nm)
    if key not in _W:
        from scene import CadScene
        _W[key] = CadScene(_parts(), groups=("magnet",), names=(nm,))
    return _W[key]


def jig_scene():
    if ("jig",) not in _W:
        from scene import CadScene
        _W[("jig",)] = CadScene(_parts(), groups=("jig",))
    return _W[("jig",)]


def full_scene():
    if ("full",) not in _W:
        from scene import CadScene
        _W[("full",)] = CadScene(_parts())
    return _W[("full",)]


def _winit(warm, ready):
    os.environ["SGFAST_WORKER"] = "1"
    if warm:
        t_warm(warm)
    with ready.get_lock():
        ready.value += 1


def t_warm(what=("body",)):
    t0 = time.perf_counter()
    z = np.zeros((1, 3))
    if "body" in what:
        for b in (1, 2, 3, 4, 5):
            body_scene(b).closest(z)
    if "mag" in what:                              # magnet grid fit tasks (split across workers): every worker may get any magnet
        for nm in [p["name"] for p in _parts() if p["group"] == "magnet"]:
            magnet_scene(nm).closest(z)
    if "jig" in what:
        jig_scene().closest(z)
    if "full" in what:
        full_scene().closest(z)
    return os.getpid(), time.perf_counter() - t0


# ----------------------------------------------------------------------------- tasks
def _timed(fn):
    @functools.wraps(fn)
    def w(*a, **k):
        t0, c0 = time.perf_counter(), time.process_time()
        out = fn(*a, **k)
        return out, dict(wall_s=time.perf_counter() - t0, cpu_s=time.process_time() - c0, pid=os.getpid())
    return w


def sensor_valid(P, radius):
    """== segment.sensor_valid with the series radius passed explicitly (segment reads a module global)."""
    import open3d as o3d
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    _, i1 = pc.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    m1 = np.zeros(len(P), bool); m1[i1] = True
    _, i2 = pc.remove_radius_outlier(nb_points=8, radius=radius)
    m2 = np.zeros(len(P), bool); m2[i2] = True
    return m1 & m2, dict(sor_removed=int((~m1).sum()), radius_removed=int((~m2).sum()), valid=int((m1 & m2).sum()),
                         radius_mm=radius)


@_timed
def t_sensor_valid(P, radius):
    return sensor_valid(P, radius)


def labeling_icp(b, Psrc, T_jig):
    import segment as SGS
    from icp import MeshTarget, icp
    return icp(Psrc, MeshTarget(body_scene(b)), T_jig, mode="p2pl",
               d_schedule=[(SGS.SEG_DMAX, 30), (1.5, 30), (0.75, 60)], kernel="tukey", kparam=0.5,
               tol_rot=1e-6, tol_trans=1e-4)


@_timed
def t_labeling_icp(b, Psrc, T_jig, blas=0):
    with sgenv.blas_threads(blas):
        Tb, ib = labeling_icp(b, Psrc, T_jig)
    return b, Tb, {k: v for k, v in ib.items() if k != "history"}


@_timed
def t_magnet_fit(nm, Xt):
    import segment as SGS
    shift, im = SGS.fit_magnet_grid(Xt, magnet_scene(nm))
    return nm, shift, im


@_timed
def t_magnet_cost(nm, Xt, S):
    """== segment.fit_magnet_grid's cost() on a block of grid shifts S (same 4000-row chunks; the caller cuts S at multiples of 4000)."""
    import segment as SGS
    sc = magnet_scene(nm)
    out = []
    for i in range(0, len(S), 4000):
        Y = (Xt[None] + S[i:i + 4000, None]).reshape(-1, 3)
        d = sc.closest(Y)["dist"].reshape(-1, len(Xt))
        out.append(np.mean(np.minimum(d, SGS.MAG_FIT_TAU) ** 2, axis=1))
    return np.concatenate(out)


@_timed
def t_body_dist(b, X):
    return b, body_scene(b).closest(X)["dist"]


R12_SCHED = [(3.0, 30), (1.5, 30), (0.75, 80), (0.5, 150)]   # == rigid_experiments.SCHED


def r12_start(b, Psrc, T0, kernel="tukey", kparam=0.3, sched=R12_SCHED, tau=0.3, engine="embree"):
    """One R12 start: icp() + piecewise_experiments.dev_objective (same arithmetic). engine 'gpu': the closest-point queries of the
    ICP and of the objective go to gpu_body_scene(b) (Warp + canonical ties) instead of SG's Embree CadScene."""
    from icp import MeshTarget, icp
    from scene import transform
    sc = body_scene(b) if engine == "embree" else gpu_body_scene(b, "embree" if engine == "ctie" else "warp")
    Tb, info = icp(Psrc, MeshTarget(sc), T0, mode="p2pl", kernel=kernel, kparam=kparam, d_schedule=sched)
    X = transform(Tb, Psrc)
    r = sc.closest(X)
    e2 = np.where(r["dist"] <= tau, r["p2pl"] ** 2, tau ** 2)
    return Tb, float(np.mean(e2)), bool(info["converged"]), int(info["iterations"])


def r12_screen_start(b, Psrc, T0, F, kernel="tukey", kparam=0.3, sched=R12_SCHED, tau=0.3):
    """screening run of one R12 start: SG's icp() on every F-th dev point; the end pose is scored with SG's selection objective
    (dev_objective) on ALL dev points (work_cloud/r12/r12_screen.py, cloud.progress.md section 22)."""
    from icp import MeshTarget, icp
    from scene import transform
    sc = body_scene(b)
    Tb, info = icp(Psrc[::F], MeshTarget(sc), T0, mode="p2pl", kernel=kernel, kparam=kparam, d_schedule=sched)
    r = sc.closest(transform(Tb, Psrc))
    e2 = np.where(r["dist"] <= tau, r["p2pl"] ** 2, tau ** 2)
    return Tb, float(np.mean(e2)), bool(info["converged"]), int(info["iterations"])


@_timed
def t_r12_screen(b, k, level, Psrc, T0, F):
    Tb, obj, conv, it = r12_screen_start(b, Psrc, T0, F)
    return dict(b=b, k=k, level=level, T=Tb, obj=obj, conv=conv, iterations=it)


@_timed
def t_r12_start(b, k, level, Psrc, T0, engine="embree"):
    Tb, obj, conv, it = r12_start(b, Psrc, T0, engine=engine)
    return dict(b=b, k=k, level=level, T=Tb, obj=obj, conv=conv, iterations=it)


@_timed
def t_jig_closest_chunk(X):
    r = jig_scene().closest(X)
    return {k: r[k] for k in ("q", "n", "dist", "p2pl")}


# ----------------------------------------------------------------------------- pool
class FrontPool:
    def __init__(self, n, parts, warm=("body",)):
        _W["parts"] = parts
        self.n = int(n)
        self.ctx = mp.get_context("fork")
        t0 = time.perf_counter()
        self.ready = self.ctx.Value("i", 0)
        self.pool = self.ctx.Pool(self.n, initializer=_winit, initargs=(warm, self.ready)) if self.n > 0 else None
        self.fork_s = time.perf_counter() - t0

    def wait_ready(self, timeout=900):
        t0 = time.perf_counter()
        while self.pool and self.ready.value < self.n and time.perf_counter() - t0 < timeout:
            time.sleep(0.02)
        return self.ready.value

    def pids(self):
        return [p.pid for p in self.pool._pool] if self.pool else []

    def map(self, fn, items):
        """Ordered results; items are tuples of args. Falls back to serial in-process when the pool is empty."""
        if not self.pool:
            return [fn(*it) for it in items]
        return self.pool.starmap(fn, items, chunksize=1)

    def submit(self, fn, *args):
        if not self.pool:
            class _R:
                def __init__(s, v):
                    s.v = v

                def get(s, timeout=None):
                    return s.v
            return _R(fn(*args))
        return self.pool.apply_async(fn, args)

    def imap_unordered(self, fn, items):
        if not self.pool:
            return (fn(*it) for it in items)
        return self.pool.imap_unordered(_star, [(fn, it) for it in items], chunksize=1)

    def broadcast_warm(self, what=("body",), timeout=600):
        """Best effort: ask every worker to build scenes (initializer already does it when warm)."""
        if not self.pool:
            return []
        return [r.get(timeout) for r in [self.pool.apply_async(t_warm, (what,)) for _ in range(self.n)]]

    def close(self):
        if self.pool:
            self.pool.terminate()
            self.pool.join()
            self.pool = None


def _star(a):
    fn, it = a
    return fn(*it)
