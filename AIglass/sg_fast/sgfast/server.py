"""sgfast.server -- resident (warm) pipeline: start once, then turn captures into path CSVs without per-stage process starts.

    python -m sgfast.server --combo C8 --root ROOT --run t191648 [--run s1101_170235 ...] [--repeat 2] [--json OUT]
    python -m sgfast.server --combo C8 --root ROOT --watch DIR        (new <series>.pcd files -> run; series = file stem)

Process layout (fork order matters):
  1. this process pre-imports the third-party stack (numpy, scipy, open3d, matplotlib, OCP), no SG module;
  2. it forks N persistent R15 workers (default 9 = 3 bodies x 3 starts). Each worker keeps its interpreter, the third-party imports,
     the numba kernels of ctie and of the NNLS port (flag nnb) and (with GPU flags) its CUDA/Warp context for its whole life. Per job it purges every module it
     imported for the previous job (SG modules are configured by env vars at import time: SG_SERIES, SG_LIFT_BODY, R15A, ...),
     sets the env for the new (series, body), imports SG R15 fresh and runs exactly sgfast.r15a.fast's per-start code;
  3. only then it imports the front (SG front modules, fork pool) and builds the PathSet (paths 1/4/5, design correspondences).
Per capture: front in-process (sgfast.front.run_front, the cold CLI's code) -> 9 R15 jobs -> SG's selection rule per body ->
minimal SG-layout outputs (transforms.npz, deformed_vertices.npz, <EXP>_lift_coef.npz, as r15a.api.write_sg(record=False)) ->
paths in-process (sgfast.front.paths.run_paths, inputs = SG's verify_inputs() as record.json holds them) = the critical path.
SG's record() (metrics, record.json) then runs as a background job per body (off the critical path; --sync-record waits).
--r15-mode fork: instead of persistent workers, fork one child per start from this process before the front is imported
(identical to sgfast.r15a.fast; no GPU warmth). Identity check: the path CSV data rows must equal the cold pipeline's
(python -m sgfast.run --combo C) for the same capture and code (only the 'created' comment differs).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

# idle OpenBLAS helper threads sleep after ~2^4 cycles instead of spinning a core each (9 workers x 2 threads); read when numpy
# loads, so it must be set before step 1's pre-imports. Results unchanged, scan -> CSV -4..-14 s (Jetson J-9 (c) allto4 vs all/base)
os.environ.setdefault("OPENBLAS_THREAD_TIMEOUT", "4")

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))
T_PROC0 = time.time()
STARTS = ("R12", "design", "R12_pert1")
BASE = "R12_piecewise_tukey_multistart"
P1_EXACT = "init,avc,sdq,da,fs,cons,lp0,prune,skipfull,lsskip"
KEEP_PREFIX = ("sgfast.r15a.ctie", "sgfast.r15a.gpu", "sgfast.r15a.nnls_nb", "warp", "numba", "llvmlite")


def _cpu():
    t = os.times()
    return t.user + t.system + t.children_user + t.children_system


def _threads_cpu():
    """{tid: (name, cpu_s)} of every live thread of this process, from /proc/self/task (utime + stime); {} where /proc is missing."""
    out = {}
    try:
        tick = os.sysconf("SC_CLK_TCK")
        tids = os.listdir("/proc/self/task")
    except (OSError, ValueError, AttributeError):
        return out
    for t in tids:
        try:
            with open(f"/proc/self/task/{t}/stat") as f:
                s = f.read()
            i0, i1 = s.index("("), s.rindex(")")
            fl = s[i1 + 1:].split()
            out[int(t)] = (s[i0 + 1:i1], (int(fl[11]) + int(fl[12])) / tick)
        except (OSError, ValueError, IndexError):                     # thread ended while reading
            pass
    return out


def threads_cpu_delta(a, b, job_tid=None):
    """per-thread CPU-s between two _threads_cpu() snapshots (threads that ended in between are not counted), busiest first:
    [dict(tid, name, cpu_s, job), ...]; job = the thread that ran the job."""
    rows = [dict(tid=tid, name=nm, cpu_s=round(c - a.get(tid, ("", 0.0))[1], 2), job=tid == job_tid) for tid, (nm, c) in b.items()]
    return sorted(rows, key=lambda r: -r["cpu_s"])


def preimport():
    t = time.time()
    os.environ.setdefault("MPLBACKEND", "Agg")
    import numpy  # noqa: F401
    import scipy.linalg, scipy.optimize, scipy.sparse, scipy.spatial, scipy.signal, scipy.stats  # noqa: F401,E401
    import open3d  # noqa: F401
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot  # noqa: F401
    try:
        import OCP.BRep  # noqa: F401
    except Exception:
        pass
    return time.time() - t


# ============================================================================= R15 worker (persistent)
class _Worker:
    """state of one persistent worker process."""

    def __init__(self, gpu_flags, r15_flags=None):
        self.n_jobs = 0
        self.base_modules = set(sys.modules)
        self.src = None
        self.gpu_warm_s = None
        self.pre_fit = None              # test harness only (work_cloud/r15ex/run1.py): fn(core, body) right before fit_start
        if gpu_flags and os.environ.get("SGFAST_GPU_WARM", "1") != "0":
            t = time.time()
            try:
                from sgfast.r15a import gpu
                gpu.wp()                     # imports warp (via the Jetson's pylib path, as the jobs do), initializes CUDA once for this worker
            except Exception as e:                                     # no GPU (cloud): the job will fail loudly if it needs one
                self.gpu_warm_error = repr(e)
            self.gpu_warm_s = time.time() - t
            self.base_modules = set(sys.modules)
        # R15A kernel warm-ups (the server's R15A flags; each behind its own flag, nothing without them): compile (or load from numba's
        # cache) the kernels the jobs will run, so a worker's first job does not pay for it. {kernel: s, total_s}, None = none ran.
        self.r15_warm = None
        fl = [x for x in (r15_flags or "").split(",") if x]
        t = time.time()
        if "csph" in fl and "ctie" in fl:                              # ctie kernels (canon5 + the csph sphere kernel)
            self._r15_warm_one("sgfast.r15a.ctie", lambda m: m.warm(fl))
        if "nnb" in fl:                                                # NNLS port: compile (ctypes pointers: never on numba's disk
            self._r15_warm_one("sgfast.r15a.nnls_nb", lambda m: m.warm())  # cache, ~4 s) + the self-test core.install_nnls reuses
        if self.r15_warm is not None:
            self.r15_warm["total_s"] = time.time() - t
            self.base_modules = set(sys.modules)

    def _r15_warm_one(self, module, fn):
        """one R15A warm-up: fn(imported module) -> {kernel: s}, merged into r15_warm; an exception is kept in r15_warm_error (the job
        then compiles the kernels itself, or fails loudly)."""
        import importlib
        if self.r15_warm is None:
            self.r15_warm = {}
        try:
            self.r15_warm.update(fn(importlib.import_module(module)))
        except Exception as e:  # noqa: BLE001
            prev = getattr(self, "r15_warm_error", None)
            self.r15_warm_error = (prev + "; " if prev else "") + f"{module}: {e!r}"

    def purge(self):
        """drop every module imported by the previous job (SG + sgfast.r15a.core/api ...), keep the warm ones. A purged submodule is
        also removed from its (kept) parent package: otherwise `from sgfast.r15a import core` returns the parent's attribute -- the
        FIRST job's module, with its body (contact_lift.B_CR), its SG module references and its solver state (found in J-7: record()
        of b2/b3 failed, body-1 results depended on the worker's history, a body-3 start ran as body 2 when pipelining reassigned it)."""
        for m in list(sys.modules):
            if m not in self.base_modules and not m.startswith(KEEP_PREFIX):
                mod = sys.modules.pop(m)
                parent, _, child = m.rpartition(".")
                if parent and parent in sys.modules and getattr(sys.modules[parent], child, None) is mod:
                    delattr(sys.modules[parent], child)
        if self.src and self.src in sys.path:
            sys.path.remove(self.src)
        self.src = None

    def run_start(self, j):
        import numpy as np
        import resource
        import threading
        self.purge()
        t0, c0 = time.time(), time.process_time()
        th0 = _threads_cpu()
        series, b, tag, root, d, flags = j["series"], j["body"], j["tag"], Path(j["root"]), Path(j["dir"]), j["flags"]
        os.environ.update(SG_SERIES=series, SG_LIFT_BODY=str(b), SG_LIFT_BASE=BASE, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1",
                          R15A_SRC=str(root / "src"), R15A=flags, R15_FAST=j.get("r15_fast", P1_EXACT))
        os.environ.setdefault("WARP_CACHE_PATH", str(PKG_ROOT / "work_r15a" / "warpcache"))
        self.src = str(root / "src")
        sys.path.insert(0, self.src)
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob(f"start_{tag}.*"):
            f.unlink()
        os.environ["R15A_PROGRESS"] = str(d / f"start_{tag}.progress")
        os.environ["R15A_STOP"] = str(d / f"start_{tag}.stop")
        import importlib
        core = importlib.import_module("sgfast.r15a.core")       # fresh (purged): never a parent-package attribute of an earlier job
        _assert_fresh(core, b)
        core.configure(flags)
        t1 = time.time()
        core.cr._init()
        if j.get("T12") is not None:            # pipelined server: this body's R12 pose (== transforms.npz of a serial run, bit for bit)
            core.cr._W["Tz"] = dict(core.cr._W["Tz"])
            core.cr._W["Tz"][f"T_WC_body{b}"] = np.array(j["T12"], dtype=np.float64)
        t2 = time.time()
        if core.F_GJIG:
            core.install_gpu_jig()
        if getattr(core, "F_GCONS", False):
            core.install_gpu_cons()
        if core.F_GDATA:
            core.install_gpu_data()
        else:
            core.install_scene_timer()
        if getattr(core, "F_CTIE", False):
            from sgfast.r15a import ctie
            ctie.STATS.clear()
            core.install_ctie()
        core.install_nnls()                     # every start: flag nnb installs the NNLS port (guarded), else scipy's own nnls stays
        body = core.cl.LiftBody()
        if core.F_GDATA:
            body.scene(np.zeros(body.n)).closest(body.src[:2])
        t3 = time.time()
        self.n_jobs += 1
        diag = _start_diag(core, body, b, self.n_jobs)
        if diag["B_CR"] != b:
            raise RuntimeError(f"worker body mismatch: job body {b}, SG module body {diag['B_CR']} ({diag})")
        if self.pre_fit is not None:
            self.pre_fit(core, body)
        tag_, T, c, ev, hist = core.fit_start(tag, body)
        t4 = time.time()
        if getattr(core, "F_CTIE", False):
            from sgfast.r15a import ctie
            ev["ctie_stats"] = dict(ctie.STATS)
        ru = resource.getrusage(resource.RUSAGE_SELF)
        tim = dict(wall_total=t4 - t0, import_s=t1 - t0, cr_init_s=t2 - t1, gpu_body_setup_s=t3 - t2, fit_s=t4 - t3,
                   cpu_s=time.process_time() - c0, maxrss_mb=ru.ru_maxrss / 1024, phases=dict(core.TIM), counts=dict(core.CNT),
                   load=os.getloadavg(), worker_pid=os.getpid(), gpu_warm_s=self.gpu_warm_s,
                   threads_cpu=threads_cpu_delta(th0, _threads_cpu(), threading.get_native_id()))
        if self.r15_warm is not None:
            tim["r15_warm"] = self.r15_warm
        if core.NNB:                            # flag nnb: install_nnls outcome (installed, reason, self-test summary)
            tim["nnb"] = dict(core.NNB)
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / f"start_{tag}.npz", T=T, c=c)
        V = body.deformed(c)
        np.save(d / f"start_{tag}_V.npy", V)
        diag["V_shape"] = list(V.shape)
        (d / f"start_{tag}.json").write_text(json.dumps(dict(ev=ev, hist=hist, timing=tim, flags=core.flags_str(),
                                                              r15_fast=sorted(core.r15fast.FAST), body=b, series=series, diag=diag),
                                                         default=float))
        import common
        inputs = dict(common.verify_inputs(), pcd_filter=getattr(common, "PCD_FILTER", None) or None)
        lift = dict(h=core.cl.H_LIFT, x0=body.ffd.x0, z0=body.ffd.z0, nx=body.ffd.nx, nz=body.ffd.nz)
        return dict(ok=True, body=b, tag=tag, diag=diag,
                    ev={k: ev.get(k) for k in ("trunc_l2", "feasible", "converged", "stop_reason", "iterations")},
                    timing={k: v for k, v in tim.items() if k not in ("phases", "counts", "threads_cpu", "nnb")}, inputs=inputs,
                    lift=lift)

    def record(self, j):
        """SG's record() for one body from the per-start files (as r15a.fast._write_child)."""
        import numpy as np
        self.purge()
        series, b, root, d, flags = j["series"], j["body"], Path(j["root"]), Path(j["dir"]), j["flags"]
        os.environ.update(SG_SERIES=series, SG_LIFT_BODY=str(b), SG_LIFT_BASE=BASE, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1",
                          R15A_SRC=str(root / "src"), R15A="", R15_FAST=j.get("r15_fast", P1_EXACT))
        self.src = str(root / "src")
        sys.path.insert(0, self.src)
        t0 = time.time()
        import importlib
        core = importlib.import_module("sgfast.r15a.core")
        api = importlib.import_module("sgfast.r15a.api")
        _assert_fresh(core, b)
        core.configure("")
        core.install_nnls()                     # R15A "": scipy's own nnls again if an earlier job of this worker installed the port
        core.cr._init()
        res = {}
        for tag in j["starts"]:
            f = d / f"start_{tag}.json"
            if not f.exists():
                continue
            jj = json.loads(f.read_text())
            z = np.load(d / f"start_{tag}.npz")
            ev = jj["ev"]
            ev["r15a_flags"] = jj["flags"]
            res[tag] = dict(T=z["T"], c=z["c"], ev=ev, timing=jj["timing"])
        e = api.write_sg(res, exp=j["exp"], record=True, solver=f"sgfast.server r15a ({flags})")
        return dict(ok=True, body=b, exp=j["exp"], dir=str(e), wall_s=time.time() - t0)


def _body_names(b):
    from sgfast.front.paths import BODIES
    return BODIES[b][1]


def _assert_fresh(core, b):
    """the job's SG / r15a modules are this job's imports, for this body, with cold solver state (no history from earlier jobs)."""
    assert core is sys.modules["sgfast.r15a.core"] and core.cl is sys.modules["contact_lift"], "stale r15a core / contact_lift"
    assert int(core.cl.B_CR) == int(b) == int(os.environ["SG_LIFT_BODY"]), (core.cl.B_CR, b, os.environ.get("SG_LIFT_BODY"))
    assert not core.CNT and core._ACT == dict(qp=None, lp=None) and core._LAST_TAU["t"] == 1.0 and not core._SURF \
        and not core.r15fast._R_PREV, "r15a solver state not cold"


def _h(*arrs):
    import hashlib
    import numpy as np
    m = hashlib.sha1()
    for a in arrs:
        a = np.ascontiguousarray(a)
        m.update(str(a.dtype).encode() + str(a.shape).encode())
        m.update(a.tobytes())
    return m.hexdigest()[:16]


def _start_diag(core, body, b, n_job):
    """what a start sees at fit time (pipelined vs serial checks): hashes of every input array, its body, its R12 poses, env."""
    W = core.cr._W
    sets = W.get("SETS", {})
    return dict(pid=os.getpid(), job_no=n_job, B_CR=int(core.cl.B_CR), nV0=int(len(body.V0)), n_coef=int(body.n), n_src=int(len(body.src)),
                sets=_h(*[sets[k] for k in sorted(sets)]), P=_h(W["P"]), coef=_h(W["coef"]), deg=int(W["deg"]), T_jig=_h(body.T_jig),
                T12=_h(body.T12), Tz={k: _h(v) for k, v in sorted(W["Tz"].items())}, a_v=_h(body.a_v), R=_h(body.R),
                sparse=str(getattr(core.cl, "SPARSE", "")), src=_h(body.src),
                env={k: os.environ.get(k) for k in ("SG_SERIES", "SG_LIFT_BODY", "SG_LIFT_BASE", "SG_LIFT_SPARSE", "SG_PCD_FILTER",
                                                    "SG_RIGID_INIT", "SG_LIFT_H", "SG_LIFT_LAMB", "R15A", "R15_FAST", "R15_CACHE")},
                files=dict(contact_lift=core.cl.__file__, common=getattr(sys.modules.get("common"), "__file__", None)))


def _worker_loop(conn, gpu_flags, r15_flags=None):
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    w = _Worker(gpu_flags, r15_flags)
    msg = dict(ready=True, pid=os.getpid(), gpu_warm_s=w.gpu_warm_s)
    if w.r15_warm is not None:
        msg.update(r15_warm=w.r15_warm, r15_warm_error=getattr(w, "r15_warm_error", None))
    conn.send(msg)
    while True:
        try:
            j = conn.recv()
        except EOFError:
            return
        if j is None:
            return
        try:
            out = w.record(j) if j.get("kind") == "record" else w.run_start(j)
        except BaseException as e:  # noqa: BLE001
            out = dict(ok=False, error=repr(e), tb=traceback.format_exc(), job=j)
        conn.send(out)


class Pool:
    def __init__(self, n, gpu_flags, r15_flags=None):
        import multiprocessing as mp
        import threading
        ctx = mp.get_context("fork")
        self.ws = []
        for _ in range(n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker_loop, args=(b, gpu_flags, r15_flags), daemon=True)
            p.start()
            self.ws.append((p, a))
        self.ready = [a.recv() for _, a in self.ws]
        self._lock = threading.Lock()
        self._reset_async()

    # ---- asynchronous jobs (pipelined server): submit() from any thread while the front runs, then wait_all()
    def _reset_async(self):
        self.jobs, self.out, self.todo, self.busy = [], [], [], {}
        self.idle = [a for _, a in self.ws]
        self.t_sub, self.t_start, self.t_end = [], [], []

    @staticmethod
    def _clear_stale(j):
        """remove the previous pass's progress / stop files of this start before it is sent, so the abandonment poll never reads them
        (the worker removes start_<tag>.* itself, but only once it has started)"""
        if j.get("kind") == "record" or "dir" not in j:
            return
        for ext in ("progress", "stop"):
            try:
                (Path(j["dir"]) / f"start_{j['tag']}.{ext}").unlink()
            except FileNotFoundError:
                pass

    def _pick(self, j):
        """with >= 9 workers each (body, start) goes to the worker the serial map() gives it (worker 3 (b - 1) + start index), so the
        kept modules (warp, numba, ctie, gpu) have the same history as in a serial run; else (or if it is busy) the first idle one."""
        if j.get("kind") != "record" and len(self.ws) >= 3 * len(STARTS) and j.get("tag") in STARTS:
            a = self.ws[3 * (int(j["body"]) - 1) + STARTS.index(j["tag"])][1]
            if a in self.idle:
                self.idle.remove(a)
                return a
        return self.idle.pop(0)

    def _dispatch(self):
        while self.todo and self.idle:
            i = self.todo.pop(0)
            a = self._pick(self.jobs[i])
            self._clear_stale(self.jobs[i])
            a.send(self.jobs[i])
            self.busy[a] = i
            self.t_start[i] = time.time()

    def submit(self, job):
        """queue one job (thread-safe); it starts at once if a worker is idle. Returns its index."""
        with self._lock:
            i = len(self.jobs)
            self.jobs.append(job)
            self.out.append(None)
            self.t_sub.append(time.time())
            self.t_start.append(None)
            self.t_end.append(None)
            self.todo.append(i)
            self._dispatch()
            return i

    def wait_all(self, on_poll=None, poll=0.2):
        """results of every submitted job (job order); on_poll(out, running_and_queued_indices, jobs) as in map(). Resets."""
        from multiprocessing.connection import wait
        while True:
            with self._lock:
                if not self.todo and not self.busy:
                    break
                busy = list(self.busy)
            for a in (wait(busy, timeout=poll if on_poll else None) if busy else []):
                r = a.recv()
                with self._lock:
                    i = self.busy.pop(a)
                    self.out[i] = r
                    self.t_end[i] = time.time()
                    self.idle.append(a)
                    self._dispatch()
            if on_poll:
                with self._lock:
                    running = sorted(self.busy.values()) + list(self.todo)
                on_poll(self.out, running, self.jobs)
        with self._lock:
            res = (self.jobs, self.out, dict(sub=self.t_sub, start=self.t_start, end=self.t_end))
            self._reset_async()
        return res

    def map(self, jobs, on_poll=None, poll=0.2):
        """run jobs on the workers (one job per idle worker), return results in job order.
        on_poll(out, running_job_indices) is called at least every `poll` s while jobs run (e.g. the abandonment rule)."""
        from multiprocessing.connection import wait
        out = [None] * len(jobs)
        todo = list(enumerate(jobs))
        busy = {}
        idle = [a for _, a in self.ws]
        while todo or busy:
            while todo and idle:
                i, j = todo.pop(0)
                a = idle.pop(0)
                self._clear_stale(j)
                a.send(j)
                busy[a] = i
            for a in wait(list(busy), timeout=poll if on_poll else None):
                out[busy.pop(a)] = a.recv()
                idle.append(a)
            if on_poll:
                on_poll(out, sorted(busy.values()) + [i for i, _ in todo])
        return out

    def close(self):
        for p, a in self.ws:
            try:
                a.send(None)
            except Exception:
                pass
        for p, _ in self.ws:
            p.join(timeout=5)


# ============================================================================= pipelined server: front hooks
def rot_deg(T1, T2):
    """== contact_rigid.rot_deg (SG; same numpy expression)"""
    import numpy as np
    D = np.linalg.inv(T1) @ T2
    return float(np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1))))


class Cancelled(RuntimeError):
    """the client withdrew the capture (sgfast.server --queue: DIR/<series>.cancel, e.g. the dashboard's own check rejected the scan)"""


class _PipeHooks:
    """front hooks of the pipelined server (sgfast.front.core.run_front(hooks=...)): the R15 inputs are written as soon as they exist
    and the starts are submitted to the persistent workers at once. Inputs per start are the serial run's:
    - eval_sets.npz at sets_ready, jig_warp.npz when the jig warp is fitted (same arrays as the front writes at its end; atomic writes);
    - transforms.npz: provisional (labeling poses) at sets_ready, the final file at the front's end. A start reads only its own body's
      R12 pose from it (contact_lift.LiftBody: T12 = Tz[T_WC_body<b>]); R12 / R12_pert1 starts get the selected pose in the job (T12)
      and override it after _init; the design start (T0 = T_jig) uses T12 only for ev['rot_vs_R12_deg'], recomputed here from the
      final pose and written back into start_design.json."""

    r12_priority = {1: -1}       # body 1 (largest R15 tail on 4 of 6 captures) first on the GPU

    def __init__(self, srv, series, rdir, t0):
        import threading
        self.srv, self.series, self.rdir, self.t0 = srv, series, rdir, t0
        self.T12, self.ev = {}, {}
        self._lk = threading.Lock()
        self.jw_done, self.pending = False, []        # every start needs jig_warp.npz: R12 starts wait for it
        self.cancelled = False

    def cancel(self):
        """failed capture: submit nothing more (jobs already submitted are drained by the caller)"""
        with self._lk:
            self.cancelled = True
            self.pending = []

    def _t(self, name):
        self.ev[name] = round(time.time() - self.t0, 3)

    def _job(self, b, tag, T12=None):
        return dict(series=self.series, body=b, tag=tag, root=str(self.srv.root), dir=str(self.rdir / f"b{b}"), flags=self.srv.flags,
                    T12=T12)

    def withdrawn(self):
        """the client withdrew the capture: submit nothing more (checked at every hook)"""
        if self.srv.cancel_fn is not None and self.srv.cancel_fn():
            self.cancel()
        return self.cancelled

    def sets_ready(self, series, sets, T_body, res_dir):
        from sgfast.front.core import write_f002, write_r12
        if self.withdrawn():            # main thread, before jig_warp / R12 start: safe to stop the front here
            raise Cancelled(f"{series}: withdrawn by the client before R12")
        write_f002(res_dir, series, sets, None)
        write_r12(res_dir, series, T_body, None)
        self._t("sets_ready")

    def jig_warp(self, series, coef, deg, scale, rep, res_dir):
        from sgfast.front.core import write_jig_warp
        write_jig_warp(res_dir, series, coef, deg, scale, rep)
        self._t("jig_warp")
        gone = self.withdrawn()             # (outside the lock: cancel() takes it)
        with self._lk:
            if gone or self.cancelled:
                return
            self.jw_done = True
            pend, self.pending = self.pending, []
            for b in (1, 2, 3):
                self.srv.pool.submit(self._job(b, "design"))
            for j in pend:
                self.srv.pool.submit(j)

    def r12_body(self, b, T):
        import numpy as np
        self.T12[b] = np.array(T, dtype=np.float64)
        self._t(f"r12_b{b}")
        js = [self._job(b, tag, T12=self.T12[b]) for tag in ("R12", "R12_pert1")]
        gone = self.withdrawn()             # (no raise here: the GPU R12 of the other bodies may still run on their streams)
        with self._lk:
            if gone or self.cancelled:
                return
            if not self.jw_done:
                self.pending += js
                return
            for j in js:
                self.srv.pool.submit(j)

    def patch_design(self, jobs, res):
        import numpy as np
        for j, r in zip(jobs, res):
            if j["tag"] != "design" or not r or not r.get("ok"):
                continue
            f = Path(j["dir"]) / "start_design.json"
            jj = json.loads(f.read_text())
            jj["ev"]["rot_vs_R12_deg"] = rot_deg(self.T12[j["body"]], np.load(Path(j["dir"]) / "start_design.npz")["T"])
            f.write_text(json.dumps(jj, default=float))

    def timeline(self, jobs, tj):
        rel = lambda x: None if x is None else round(x - self.t0, 2)  # noqa: E731
        return dict(self.ev, starts={f"b{j['body']}_{j['tag']}": dict(sub=rel(a), start=rel(b_), end=rel(c))
                                     for j, a, b_, c in zip(jobs, tj["sub"], tj["start"], tj["end"])})


# ============================================================================= server
def select(evs):
    """SG's rule (contact_lift.run / r15a.api.select): feasible and converged -> min trunc_l2; fallback feasible."""
    feas = [t for t, e in evs.items() if e["feasible"]]
    pool = [t for t in feas if evs[t]["converged"]] or feas
    return min(pool, key=lambda t: evs[t]["trunc_l2"]) if pool else None


class Server:
    def __init__(self, combo, root, r15_flags=None, workers=None, front_workers=None, r15_mode="persist", log=print, abandon=False,
                 pipeline=False):
        from sgfast.pipeline import COMBOS
        self.log = log
        self.combo_name = combo
        self.combo = COMBOS[combo]
        if self.combo["r15"] != "exact":
            raise SystemExit("sgfast.server runs the SG R15 dynamics ('exact' combos: C1 C1t C2 C8)")
        self.flags = r15_flags or self.combo.get("r15_flags", "qpcg,lpcg")
        self.root = Path(root)
        self.r15_mode = r15_mode
        self.abandon = abandon
        self.pipeline = bool(pipeline)
        if self.pipeline and r15_mode != "persist":
            raise SystemExit("--pipeline needs the persistent R15 workers")
        self.t = {}
        self.cancel_fn = None            # run(cancel=...): the current capture's withdrawn() test (read by _PipeHooks)
        self._dps = {}                   # dashboard path sets by (csv sha256[:12], path no.)
        t0 = time.time()
        self.t["preimport_s"] = preimport()
        gpu = any(f in self.flags.split(",") for f in ("gjig", "gdata", "gsd"))
        t1 = time.time()
        self.pool = Pool(workers or 3 * len(STARTS), gpu, self.flags) if r15_mode == "persist" else None
        self.t["r15_workers_s"] = time.time() - t1
        warm = [r for r in (self.pool.ready if self.pool else []) if r.get("r15_warm") is not None]
        if warm:                                                       # R15A kernel warm-ups ran in the worker inits (flag csph ...)
            self.t["r15_warm_s"] = max(r["r15_warm"].get("total_s", 0.0) for r in warm)
            err = sorted({r["r15_warm_error"] for r in warm if r.get("r15_warm_error")})
            log(f"[sgfast.server] R15 worker warm-ups ({len(warm)} workers): max {self.t['r15_warm_s']:.1f} s, worker 0 "
                f"{ {k: round(v, 2) for k, v in warm[0]['r15_warm'].items()} }" + (f" ERRORS {err}" if err else ""))
        t2 = time.time()
        from sgfast.pipeline import make_root
        make_root(self.root)
        from sgfast.front import preload
        self.S = preload(workers=front_workers)
        from sgfast.front.paths import preload_paths
        self.ps = preload_paths(self.S.parts)
        self.t["front_paths_preload_s"] = time.time() - t2
        if self.combo["front"].get("r12_engine") == "gpu_batch":
            # batched GPU R12: body scenes (weld, rings, spheres, BVH), device arrays and kernel modules once, in this process
            t3 = time.time()
            from sgfast.front import gpu_r12
            from sgfast.front import pool as PL
            PL._W.setdefault("parts", self.S.parts)
            for b in (1, 2, 3):
                sc = PL.gpu_body_scene(b, "warp")
                gpu_r12.run_body(sc, sc.V[:64], [(0, __import__("numpy").eye(4))], [(3.0, 1)])
            self.t["gpu_r12_preload_s"] = time.time() - t3
        self.t["startup_s"] = time.time() - t0
        log(f"[sgfast.server] ready in {self.t['startup_s']:.1f} s {self.t} flags={self.flags} mode={r15_mode}")

    # --------------------------------------------------------------------- dashboard paths (sgfast.front.paths, = SG's script)
    def dash_pathset(self, csv, n):
        """PathSet of one path CSV given by the client (copied to <root>/dash_paths/<sha12>/path<n>.csv, cached by content)."""
        import hashlib
        import shutil
        from sgfast.front.paths import PathSet
        sh = hashlib.sha256(Path(csv).read_bytes()).hexdigest()[:12]
        if (sh, n) not in self._dps:
            d = self.root / "dash_paths" / sh
            d.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(csv, d / f"path{n}.csv")
            self._dps[(sh, n)] = PathSet(self.S.parts, src=d, paths=(n,))
        return self._dps[(sh, n)]

    def dash_needle(self, series):
        """SG's needle-clearance fields (warped jig + accepted magnets) of a capture from its f002 outputs."""
        import numpy as np
        from sgfast.front.paths import needle_sds
        f2 = self.root / "results" / f"f002_{series}"
        wz = np.load(f2 / "jig_warp.npz")
        return needle_sds(self.S.parts, dict(coef=wz["coef"], degree=wz["degree"]), json.loads((f2 / "f002_report.json").read_text()))

    def dash_paths(self, series, paths, exp=None, per_body=None, T_jig=None, inputs=None, prep=None):
        """the client's path CSVs {n: csv} corrected with this capture's registration, as SG's path_from_registration.py with the
        needle report: {n: dict(csv, report, ok, body)}. per_body / T_jig / inputs from run(); without them from the stored results.
        Bead points field-adjusted off the CAD surface are held to SGFAST_DASH_OFF_CAD mm (default 0.05) on the registered-surface
        gate instead of SG's 1e-3 (user decision 2026-11-03; 'none' = SG's gate)."""
        from sgfast.front.paths import from_results, run_paths
        exp = exp or f"R15{self.combo_name}"
        oc = os.environ.get("SGFAST_DASH_OFF_CAD", "0.05")
        oc = None if oc.lower() == "none" else float(oc)
        out = {}
        for n, csv in sorted((int(k), v) for k, v in paths.items()):
            ps = (prep or {}).get("ps", {}).get(n) or self.dash_pathset(csv, n)
            b = int(ps.nom[n]["b"])
            if per_body is None:
                e = f"{exp}_lift_CR_h15_lb1" + ("" if b == 1 else f"_b{b}")
                r = from_results(ps, self.root / "results", series, exps={n: e}, paths=(n,), needle=True, off_cad=oc)[n]
            else:
                nd = (prep or {}).get("needle") or self.dash_needle(series)
                pb = per_body[b]
                per = {n: dict(exp=pb["exp"], T_WC_b=pb["T"], Dz={f"V_body{b}_part0": pb["V"]})}
                r = run_paths(ps, series, self.root / "results", T_jig, per, inputs, needle=nd, off_cad=oc)[n]
            out[n] = dict(csv=r["file"], report=str(Path(r["out_dir"]) / "report.json"), ok=bool(r["ok"]), body=b)
        return out

    # --------------------------------------------------------------------- one capture
    def run(self, series, pcd=None, exp=None, sync_record=False, cancel=None, dash=None, on_paths=None):
        """cancel: fn() -> True when the client withdrew the capture (stops the front at sets_ready, submits nothing more, stops the
        running starts; raises Cancelled). dash: {n: csv} the client's paths, corrected instead of the nominal 1/4/5 (needle report
        included); on_paths(result) is called as soon as the paths are written (before SG's record())."""
        import numpy as np
        from sgfast.front import Options, run_front
        from sgfast.front.paths import run_paths
        from sgfast.pipeline import default_pcd
        pcd = str(pcd or default_pcd(series))
        exp = exp or f"R15{self.combo_name}"
        rows, t0, c0 = [], time.time(), _cpu()
        self.cancel_fn = cancel

        def mark(stage, ts, cs, **kw):
            rows.append(dict(stage=stage, wall_s=round(time.time() - ts, 3), cpu_s=round(_cpu() - cs, 2), load1=round(os.getloadavg()[0], 2), **kw))
            self.log(f"[sgfast.server] {series} {stage:<10s} wall {rows[-1]['wall_s']:7.2f} s cpu {rows[-1]['cpu_s']:7.1f} s")

        # front (pipelined: the R15 starts are submitted from the front's hooks -- design starts once jig_warp is written, a body's
        # R12 / R12_pert1 starts once its R12 pose is selected -- and run while the front continues)
        ts, cs = time.time(), _cpu()
        f = self.combo["front"]
        rdir = self.root / "server_runs" / series
        hk = _PipeHooks(self, series, rdir, t0) if self.pipeline else None
        try:
            fr = run_front(pcd, series, self.root, Options(init=f["init"], jig_icp=f["jig_icp"], r12=f["r12"], jig_warp=f["jig_warp"],
                                                           r12_engine=f.get("r12_engine", "embree")),
                           session=self.S, hooks=hk)
        except BaseException as e:
            if hk is not None:             # stop submitting, let the submitted starts finish (withdrawn: stop them): the pool is clean
                hk.cancel()
                self.pool.wait_all(self._stopper(rdir) if isinstance(e, Cancelled) else None)
            raise
        mark("front", ts, cs, front_wall_s=fr["timings"]["wall_s"])
        for fl in fr["outputs"].get("flags", []):
            if isinstance(fl, str) and fl.startswith("[gpu_r12]"):
                self.log(f"[sgfast.server] {series} {fl}")
        self.log(f"[sgfast.server] {series} front stages: " + " ".join(f"{r['stage']} {r['wall_s']:.2f}" for r in fr["timings"]["stages"]))
        # R15
        ts, cs = time.time(), _cpu()
        jobs = [dict(series=series, body=b, tag=t, root=str(self.root), dir=str(rdir / f"b{b}"), flags=self.flags)
                for b in (1, 2, 3) for t in STARTS]
        abandoned = {}

        def on_poll(out, running, jobs_=None):
            """sgfast.r15a.abandon: stop a body's last running start once it cannot be selected."""
            from sgfast.r15a import abandon
            jobs = jobs_ if jobs_ is not None else jobs_serial
            for b in (1, 2, 3):
                idx = [i for i, j in enumerate(jobs) if j["body"] == b]
                run_b = [i for i in idx if i in running]
                if len(run_b) != 1 or run_b[0] in abandoned:
                    continue
                d = Path(jobs[run_b[0]]["dir"])
                done = {}
                for i in idx:
                    if out[i] and out[i].get("ok"):
                        jj = json.loads((d / f"start_{out[i]['tag']}.json").read_text())
                        done[out[i]["tag"]] = dict(ev=jj["ev"], hist=jj["hist"])
                tag = jobs[run_b[0]]["tag"]
                ab, why = abandon.decide(done, abandon.read_progress(d / f"start_{tag}.progress"))
                if ab:
                    (d / f"start_{tag}.stop").write_text(why)
                    abandoned[run_b[0]] = why
                    self.log(f"[sgfast.server] {series} abandon b{b} {tag}: {why}")

        jobs_serial = jobs
        timeline = None
        gone = [False]

        def poll(out, running, jobs_=None):
            if not gone[0] and cancel is not None and cancel():
                gone[0] = True
                if hk is not None:
                    hk.cancel()
                self.log(f"[sgfast.server] {series} withdrawn by the client: stopping its R15 starts")
            if gone[0]:
                self._stopper(rdir)(out, running, jobs_)
            elif self.abandon:
                on_poll(out, running, jobs_)

        prep, th_prep = {}, None
        if dash:                           # the client's path sets + needle fields while R15 runs (needs only the front's outputs)
            import threading

            def _prep():
                try:
                    prep["ps"] = {int(k): self.dash_pathset(v, int(k)) for k, v in dash.items()}
                    prep["needle"] = self.dash_needle(series)
                except Exception as e:  # noqa: BLE001  (done again on the critical path, where the error shows)
                    prep["error"] = repr(e)
            th_prep = threading.Thread(target=_prep, daemon=True)
            th_prep.start()
        use_poll = poll if (self.abandon or cancel is not None) else None
        if hk is not None:
            jobs, res, tj = self.pool.wait_all(use_poll)
            hk.patch_design(jobs, res)
            timeline = hk.timeline(jobs, tj)
            order = sorted(range(len(jobs)), key=lambda i: (jobs[i]["body"], STARTS.index(jobs[i]["tag"])))
            jobs, res = [jobs[i] for i in order], [res[i] for i in order]      # serial order: select()'s ties as in SG
        else:
            res = (self.pool.map(jobs, use_poll) if self.pool else self._fork_map(jobs))
        if gone[0]:
            raise Cancelled(f"{series}: withdrawn by the client during R15")
        bad = [r for r in res if not r or not r.get("ok")]
        if bad:
            raise RuntimeError(f"R15 job(s) failed: {[(b.get('job', {}).get('body'), b.get('job', {}).get('tag'), b.get('error')) for b in bad]}"
                               f"\n{bad[0].get('tb', '')}")
        mark("r15_fit", ts, cs, starts={f"b{r['body']}_{r['tag']}": dict(r["ev"], **{k: round(v, 2) for k, v in r["timing"].items()
                                                                                      if isinstance(v, float)}) for r in res})
        # every start ran as its own body (worker diag): never write a wrong-body pose / mesh into the SG layout
        wrong = [(r["body"], r["tag"], (r.get("diag") or {}).get("B_CR")) for r in res
                 if r.get("diag") and int(r["diag"]["B_CR"]) != int(r["body"])]
        if wrong:
            raise RuntimeError(f"R15 start(s) fitted the wrong body (job body, tag, fitted body): {wrong}")
        # SG selection + minimal SG-layout outputs
        ts, cs = time.time(), _cpu()
        exp_dir = self.root / "results" / f"experiments_{series}"
        Tb = np.load(exp_dir / BASE / "transforms.npz")
        sel, per_body = {}, {}
        for b in (1, 2, 3):
            evs = {r["tag"]: r["ev"] for r in res if r["body"] == b}
            best = select(evs)
            sel[b] = best
            if best is None:
                raise RuntimeError(f"body {b}: no feasible start {evs}")
            z = np.load(rdir / f"b{b}" / f"start_{best}.npz")
            V = np.load(rdir / f"b{b}" / f"start_{best}_V.npy")
            nv = sum(len(p["vertices"]) for p in self.ps.parts if p["name"] in _body_names(b))
            if V.shape != (nv, 3):
                raise RuntimeError(f"body {b} start {best}: deformed vertices {V.shape} != body mesh ({nv}, 3)")
            lift = next(r["lift"] for r in res if r["body"] == b and r["tag"] == best)
            e = f"{exp}_lift_CR_h15_lb1" + ("" if b == 1 else f"_b{b}")
            body_T = {k: Tb[k] for k in Tb.files}
            body_T[f"T_WC_body{b}"] = z["T"]
            (exp_dir / e).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(exp_dir / e / "transforms.npz", **body_T)
            np.savez_compressed(exp_dir / e / "deformed_vertices.npz", **{f"V_body{b}_part0": V})
            np.savez(exp_dir / f"{e}_lift_coef.npz", c=z["c"], h=lift["h"], x0=lift["x0"], z0=lift["z0"], nx=lift["nx"], nz=lift["nz"])
            per_body[b] = dict(exp=e, T=z["T"], V=V)
        inputs = res[0]["inputs"]
        mark("select", ts, cs, selected={f"b{b}": t for b, t in sel.items()})
        # paths (in-process)
        ts, cs = time.time(), _cpu()
        T_jig = np.load(self.root / "results" / f"f002_{series}" / "eval_sets.npz")["T_jig"]
        dp = None
        if dash:
            th_prep.join()
            if "error" in prep:
                self.log(f"[sgfast.server] {series} dashboard path prep failed ({prep['error']}): again on the critical path")
            dp = self.dash_paths(series, dash, exp=exp, per_body=per_body, T_jig=T_jig, inputs=inputs,
                                 prep=None if "error" in prep else prep)
            ok = all(r["ok"] for r in dp.values())
            mark("paths", ts, cs, dash={n: r["csv"] for n, r in dp.items()}, all_ok=ok)
            crit_wall, crit_cpu = time.time() - t0, _cpu() - c0
            self.log(f"[sgfast.server] {series}: scan -> CSVs {crit_wall:.2f} s (cpu {crit_cpu:.1f} s), selected {sel}, dashboard paths "
                     f"{sorted(dp)} ok {ok}")
            if on_paths is not None:
                on_paths(dict(ok=True, early=True, series=series, combo=self.combo_name, dash=dp, selected=sel,
                              critical_wall_s=round(crit_wall, 3), stages=rows))
        per = {}
        for i in (1, 4, 5) if dp is None else ():
            b = self.ps.nom[i]["b"]
            per[i] = dict(exp=per_body[b]["exp"], T_WC_b=per_body[b]["T"], Dz={f"V_body{b}_part0": per_body[b]["V"]})
        try:
            pr = run_paths(self.ps, series, self.root / "results", T_jig, per, inputs) if dp is None else {}
        except AssertionError:
            self.log(f"[sgfast.server] {series} paths input check failed: " + "; ".join(
                f"b{b} {sel[b]} V {per_body[b]['V'].shape} diag {next((r.get('diag') for r in res if r['body'] == b and r['tag'] == sel[b]), None)}"
                for b in (1, 2, 3)))
            raise
        if dp is None:
            ok = all(r["ok"] for r in pr.values())
            mark("paths", ts, cs, files={i: r["file"] for i, r in pr.items()}, all_ok=ok)
            crit_wall, crit_cpu = time.time() - t0, _cpu() - c0
            self.log(f"[sgfast.server] {series}: scan -> CSVs {crit_wall:.2f} s (cpu {crit_cpu:.1f} s), selected {sel}, paths ok {ok}")
        # SG record() per body (off the critical path)
        ts, cs = time.time(), _cpu()
        rec = None
        if self.pool:
            rec_jobs = [dict(kind="record", series=series, body=b, root=str(self.root), dir=str(rdir / f"b{b}"), flags=self.flags,
                             exp=per_body[b]["exp"], starts=list(STARTS)) for b in (1, 2, 3)]
            rec = self.pool.map(rec_jobs)
            mark("record", ts, cs, ok=[r.get("ok") for r in rec])
            for r in rec:
                if not r.get("ok"):
                    self.log(f"[sgfast.server] {series} RECORD FAILED b{(r.get('job') or {}).get('body')}: {r.get('error')}")
        if timeline is not None:
            timeline["csv_s"] = round(crit_wall, 3)
            self.log(f"[sgfast.server] {series} timeline (s from scan): " + ", ".join(
                f"{k} {v}" for k, v in timeline.items() if not isinstance(v, dict)) + "; starts (submit/start/end): " + ", ".join(
                f"{k} {v['sub']}/{v['start']}/{v['end']}" for k, v in timeline["starts"].items()))
        return dict(series=series, combo=self.combo_name, flags=self.flags, pcd=pcd, pipeline=self.pipeline, timeline=timeline,
                    critical_wall_s=round(crit_wall, 3),
                    critical_cpu_s=round(crit_cpu, 1), stages=rows, selected=sel, paths_ok=ok, exps={b: per_body[b]["exp"] for b in per_body},
                    dash=dp,
                    record=[{k: v for k, v in (r or {}).items() if k != "tb"} for r in (rec or [])])

    def _stopper(self, rdir):
        """on_poll of a withdrawn capture: (re)write every start's stop file (a start deletes its own when it begins) until all ended."""
        def poll(out, running, jobs=None):
            for b in (1, 2, 3):
                d = rdir / f"b{b}"
                d.mkdir(parents=True, exist_ok=True)
                for t in STARTS:
                    (d / f"start_{t}.stop").write_text("withdrawn by the client")
        return poll

    def _fork_map(self, jobs):
        raise SystemExit("--r15-mode fork is not implemented yet: use the cold pipeline (python -m sgfast.run) for that comparison")

    def close(self):
        if self.pool:
            self.pool.close()


def serve_queue(srv, q, out=None, json_out=None):
    """--queue DIR: requests DIR/<series>.req.json = {series, pcd, paths: {n: csv}, paths_only, client_pid}, oldest first, one at a
    time; answer DIR/<series>.res.json = Server.run's dict + ok (ok=False + error/tb when the capture fails; the server keeps serving).
    With paths, the answer is written as soon as those paths exist (dash: {n: {csv, report, ok, body}}; SG's record() follows);
    paths_only: the paths for a capture registered earlier. DIR/<series>.cancel withdraws a request (queued: skipped; running: stopped,
    answer ok=False cancelled). A request whose client process is gone is skipped. DIR/server.json = {pid, state idle|busy, t, ...},
    rewritten every 0.5 s while idle (client: AIglass error_compensator/c8_correct.py). Requests are written atomically (tmp + rename)."""
    q = Path(q)
    q.mkdir(parents=True, exist_ok=True)
    info = dict(pid=os.getpid(), combo=srv.combo_name, flags=srv.flags, root=str(srv.root), started=time.time(), startup=srv.t)

    def put(p, d):
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(d, indent=1, default=str))
        tmp.replace(p)

    def alive(pid):
        try:
            os.kill(int(pid), 0)
            return True
        except (OSError, TypeError, ValueError):
            return False

    while True:
        reqs = sorted(q.glob("*.req.json"), key=lambda p: p.stat().st_mtime)
        if not reqs:
            put(q / "server.json", dict(info, state="idle", t=time.time()))
            time.sleep(0.5)
            continue
        f = reqs[0]
        req = json.loads(f.read_text())
        f.unlink()
        s = str(req["series"])
        cf = q / f"{s}.cancel"
        withdrawn = lambda: cf.exists() or (req.get("client_pid") is not None and not alive(req["client_pid"]))  # noqa: E731
        if withdrawn():
            srv.log(f"[sgfast.server] {s} request withdrawn before it started: skipped")
            cf.unlink(missing_ok=True)
            continue
        put(q / "server.json", dict(info, state="busy", series=s, t=time.time()))
        sent = []

        def early(r, s=s):
            put(q / f"{s}.res.json", r)
            sent.append(1)
        t0 = time.time()
        try:
            if req.get("paths_only"):
                r = dict(ok=True, series=s, dash=srv.dash_paths(s, req["paths"]), critical_wall_s=round(time.time() - t0, 3))
                srv.log(f"[sgfast.server] {s}: dashboard paths {sorted(req['paths'])} from the stored registration in {time.time() - t0:.2f} s")
            else:
                r = dict(srv.run(s, req.get("pcd"), cancel=withdrawn, dash=req.get("paths"), on_paths=early), ok=True)
        except Cancelled as e:
            r = dict(ok=False, cancelled=True, series=s, error=str(e))
            srv.log(f"[sgfast.server] {s} withdrawn: stopped after {time.time() - t0:.1f} s")
        except Exception as e:  # noqa: BLE001  (one bad capture must not take the dashboard's server down)
            r = dict(ok=False, series=s, error=repr(e), tb=traceback.format_exc())
            srv.log(f"[sgfast.server] {s} FAILED: {e!r}")
        finally:
            srv.cancel_fn = None
        cf.unlink(missing_ok=True)
        if not sent:
            put(q / f"{s}.res.json", r)
        if out is not None:
            out["runs"].append(r)
            if json_out:
                Path(json_out).write_text(json.dumps(out, indent=1, default=str))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--combo", default="C8")
    ap.add_argument("--root", required=True, help="SG root used for all captures (results/<...>_<series>)")
    ap.add_argument("--run", action="append", default=[], help="series[:pcd] (repeatable)")
    ap.add_argument("--repeat", type=int, default=1, help="process the --run list this many times (warm timing)")
    ap.add_argument("--watch", help="directory: process new <series>.pcd files as they appear")
    ap.add_argument("--r15-flags")
    ap.add_argument("--workers", type=int, help="persistent R15 workers (default 9)")
    ap.add_argument("--front-workers", type=int)
    ap.add_argument("--abandon", action="store_true", help="stop R15 starts that can no longer be selected (sgfast.r15a.abandon)")
    ap.add_argument("--pipeline", type=int, default=0, help="1: R15 starts submitted from the front's hooks (same per-start results as "
                    "serial; with --abandon the start that gets stopped can differ, since it depends on which start runs last)")
    ap.add_argument("--queue", help="directory: serve <name>.req.json requests, answer <series>.res.json (see serve_queue)")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    srv = Server(a.combo, a.root, a.r15_flags, a.workers, a.front_workers, abandon=a.abandon, pipeline=bool(a.pipeline))
    out = dict(startup=srv.t, runs=[])
    try:
        for k in range(a.repeat):
            for spec in a.run:
                s, _, p = spec.partition(":")
                r = srv.run(s, p or None)
                r["repeat"] = k
                out["runs"].append(r)
                if a.json:
                    Path(a.json).write_text(json.dumps(out, indent=1, default=str))
        if a.queue:
            serve_queue(srv, a.queue, out, a.json)
        if a.watch:
            seen = set()
            while True:
                for f in sorted(Path(a.watch).glob("*.pcd")):
                    if f.name in seen:
                        continue
                    seen.add(f.name)
                    out["runs"].append(srv.run(f.stem, f))
                    if a.json:
                        Path(a.json).write_text(json.dumps(out, indent=1, default=str))
                time.sleep(1.0)
    finally:
        srv.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
