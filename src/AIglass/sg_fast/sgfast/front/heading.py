"""Jig plane + in-plane heading (initial pose T0 for the jig ICP).

init 'sg': SG's Open3D RANSAC plane (align_init.fit_jig_plane; random run to run, as in SG) + the fast-exact
           height-map NCC search. Given the same plane, T0 is bit-identical to align_init.jig_heightmap_init:
             - same arithmetic and operand order as scipy.signal.fftconvolve (rfftn/irfftn, same fshape, FI * FT);
             - CAD image spectra rfftn(I), rfftn(I*I) memoised per (pad, fshape) instead of recomputed per angle;
             - scipy.fft workers (pocketfft splits independent 1-D transforms -> same values);
             - the np.maximum.at raster replaced by a numba loop (max is exact and order-independent);
             - angles evaluated in a thread pool; results kept in angle order before the (stable) sort.
init 'ag': AIglass scanreg (vendored copy of /home/jet/aiglass_ws/src/AIglass/error_compensator/scanreg.py):
           ransac_plane (numpy, 500 it, rng(0), 2 mm voxels, 3 LSQ refits) + search_inplane on 1 mm voxels with
           'features > 1 mm above the plate'. Deterministic. The search loop is threaded with identical arithmetic.
"""
from __future__ import annotations

import importlib.util
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.fft as sfft

from . import sgenv

sgenv.setup()
import align_init as AI  # noqa: E402  (SG)
from align_init import JIG_TOP_Y, Ry, rot_a_to_b  # noqa: E402

try:
    from numba import njit

    @njit(cache=True, nogil=True)
    def _raster_core(x, z, h, x0, z0, nx, nz, res):
        img = np.full((nx, nz), -np.inf)
        for k in range(x.shape[0]):
            i = int(np.floor((x[k] - x0) / res))
            j = int(np.floor((z[k] - z0) / res))
            if i >= 0 and i < nx and j >= 0 and j < nz:
                v = h[k]
                if v > img[i, j]:
                    img[i, j] = v
        return img
    HAVE_NUMBA = True
except Exception:  # noqa: BLE001
    HAVE_NUMBA = False


def raster(x, z, h, x0, z0, nx, nz, res):
    """== align_init._raster (bit-identical; verified in tests)."""
    if not HAVE_NUMBA:
        return AI._raster(x, z, h, x0, z0, nx, nz, res)
    img = _raster_core(x, z, h, float(x0), float(z0), int(nx), int(nz), float(res))
    m = np.isfinite(img)
    img[~m] = 0
    return img, m.astype(float)


class SpecCache:
    """CAD height-image spectra per (pad, fshape); CAD-only, so it is reused across captures in a warm session."""

    def __init__(self, maxn=96):
        self.d, self.maxn = {}, maxn

    def get(self, key, fn):
        v = self.d.get(key)
        if v is None:
            v = fn()
            if len(self.d) >= self.maxn:
                self.d.pop(next(iter(self.d)))
            self.d[key] = v
        return v


_SPEC = SpecCache()


def sg_plane(P):
    """SG's own plane (Open3D RANSAC, seed 0; not reproducible run to run)."""
    n, d = AI.fit_jig_plane(P)
    return np.asarray(n, float), float(d)


def fast_heightmap_init(P, cad_topview, plane, res=1.0, thetas=None, refine=True, h_cap=30.0, threads=4, workers=-1,
                        spec_cache=None):
    """align_init.jig_heightmap_init with a given plane (n, d); identical arithmetic (see module doc)."""
    t0 = time.perf_counter()
    cache = spec_cache or _SPEC
    n, d = plane
    R0 = rot_a_to_b(n, np.array([0, 1.0, 0]))
    Q = P @ R0.T
    ty = d + JIG_TOP_Y
    xs, zs, H = cad_topview["xs"], cad_topview["zs"], cad_topview["H"]
    cres = xs[1] - xs[0]
    step = max(1, int(round(res / cres)))
    Hc = np.nan_to_num(H[::step, ::step], nan=JIG_TOP_Y - 5)
    Hc = np.minimum(Hc, h_cap + JIG_TOP_Y)
    pad = int(60 / res)
    c = (Q[:, [0, 2]].min(0) + Q[:, [0, 2]].max(0)) / 2
    span = int(2 * np.linalg.norm(Q[:, [0, 2]] - c, axis=1).max() / res) + 3
    pad = max(pad, -(-(span - min(Hc.shape)) // 2))
    Hc = np.pad(Hc, pad, constant_values=JIG_TOP_Y)
    x0c, z0c = xs[0] - pad * res, zs[0] - pad * res
    yq = np.minimum(Q[:, 1] + ty, h_cap + JIG_TOP_Y)
    I = Hc
    I2 = I * I
    ckey = (id(cad_topview["H"]), float(res), float(h_cap), int(pad))

    def spec(fshape):
        return cache.get(ckey + (fshape,), lambda: (sfft.rfftn(I, fshape, axes=(0, 1), workers=workers),
                                                    sfft.rfftn(I2, fshape, axes=(0, 1), workers=workers)))

    def conv_valid(FI, tpl, fshape, shape, vshape):
        ret = sfft.irfftn(FI * sfft.rfftn(tpl, fshape, axes=(0, 1), workers=workers), fshape, axes=(0, 1), workers=workers)
        ret = ret[tuple(slice(sz) for sz in shape)]
        st = [(ret.shape[i] - vshape[i]) // 2 for i in range(2)]
        return ret[st[0]:st[0] + vshape[0], st[1]:st[1] + vshape[1]].copy()

    def ncc(T, M):
        n_ = M.sum()
        Tm = (T * M).sum() / n_
        Tz = (T - Tm) * M
        Tf, Mf = Tz[::-1, ::-1], M[::-1, ::-1]
        shape = [I.shape[i] + Tf.shape[i] - 1 for i in range(2)]
        fshape = tuple(sfft.next_fast_len(shape[i], True) for i in range(2))
        vshape = [I.shape[i] - Tf.shape[i] + 1 for i in range(2)]
        FI, FI2 = spec(fshape)
        num = conv_valid(FI, Tf, fshape, shape, vshape)
        s1 = conv_valid(FI, Mf, fshape, shape, vshape)
        s2 = conv_valid(FI2, Mf, fshape, shape, vshape)
        var_i = np.maximum(s2 - s1 * s1 / n_, 1e-9)
        return num / np.sqrt(var_i * (Tz ** 2).sum())

    def one(th, r):
        X = Q @ Ry(th).T
        x, z = X[:, 0], X[:, 2]
        x0, z0 = x.min(), z.min()
        nx, nz = int((x.max() - x0) / r) + 1, int((z.max() - z0) / r) + 1
        T, M = raster(x, z, yq, x0, z0, nx, nz, r)
        T[M == 0] = 0
        cc = ncc(T, M)
        k = np.unravel_index(np.argmax(cc), cc.shape)
        return (cc[k], th, x0c + k[0] * r - x0, z0c + k[1] * r - z0)

    def search(ths, r):
        if threads > 1:
            with ThreadPoolExecutor(threads) as ex:
                return list(ex.map(lambda th: one(th, r), ths))
        return [one(th, r) for th in ths]

    if thetas is None:
        thetas = np.radians(np.arange(0, 360, 2.0))
    res_all = search(thetas, res)
    res_all.sort(key=lambda r: -r[0])
    score, th, tx, tz = res_all[0]
    second = next((r for r in res_all[1:] if abs(np.degrees(r[1] - th) + 180) % 360 - 180 > 10), None)
    if refine:
        r2 = search(th + np.radians(np.arange(-3, 3.01, 0.25)), res)
        r2.sort(key=lambda r: -r[0])
        score, th, tx, tz = r2[0]
    T = np.eye(4)
    T[:3, :3] = Ry(th) @ R0
    T[:3, 3] = [tx, ty, tz]
    return T, dict(method="jig_plane+heightmap_NCC", impl="sgfast fast-exact", score=float(score), theta_deg=float(np.degrees(th)),
                   second_peak_score=float(second[0]) if second else None,
                   second_peak_theta_deg=float(np.degrees(second[1])) if second else None,
                   plane_normal=np.asarray(n).tolist(), plane_d=float(d), time_s=time.perf_counter() - t0, threads=threads, pad=int(pad))


# ----------------------------------------------------------------------------- AG (AIglass scanreg)
_AG = {}


def ag_module():
    if "sr" not in _AG:
        path = sgenv.PKG_DIR / "_vendor" / "ag_scanreg.py"
        spec = importlib.util.spec_from_file_location("sgfast_front_ag_scanreg", str(path))
        sr = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sr)
        _AG["sr"] = sr
    return _AG["sr"]


def ag_plane(P):
    """AIglass register_jig plane: numpy RANSAC (500 it, thr 0.8, rng(0)) on 2 mm voxels + 3 LSQ refits, in SG's (n, d)
    convention (n . x + d = 0 on the plate, n towards the camera: n_z < 0)."""
    sr = ag_module()
    S2 = sr.voxel_down(P, 2.0)
    n_s, p_s, inl = sr.ransac_plane(S2, 0.8, np.random.default_rng(0))
    n = np.asarray(n_s, float)
    d = -float(n @ p_s)
    if n[2] > 0:
        n, d = -n, -d
    return n, d, dict(inlier_ratio=float(inl.mean()), n_vox2=int(len(S2)))


class AgCadMap:
    """CAD side of search_inplane: plate-frame (x, z) of the CAD top view and 'feature' heights. CAD-only."""

    def __init__(self, tv):
        xs, zs, H = tv["xs"], tv["zs"], tv["H"]
        Xc, Zc = np.meshgrid(xs, zs, indexing="ij")
        m = np.isfinite(H)
        self.Qc = np.c_[Xc[m], Zc[m]]
        self.hc = H[m] - JIG_TOP_Y
        self.fc = np.where(self.hc > 1.0, self.hc, 0.0)
        self.by_G = {}


def search_inplane_threaded(sr, Qs, hs, Qc, hc, res=1.0, step=2.0, threads=4, cad_cache=None):
    """== scanreg.search_inplane (same arithmetic per angle), angles evaluated in a thread pool."""
    c0 = (Qc.min(0) + Qc.max(0)) / 2
    ext = max(np.ptp(Qc, 0).max(), np.ptp(Qs, 0).max())
    G = sfft.next_fast_len(int(np.ceil(2 * ext / res + 8)), real=True)
    key = (G, float(res))
    if cad_cache is not None and key in cad_cache:
        Fc, nc = cad_cache[key]
    else:
        Hc = sr.height_map(Qc, hc, c0, res, G)
        Fc, nc = sfft.rfft2(Hc, workers=-1), np.linalg.norm(Hc)
        if cad_cache is not None:
            cad_cache[key] = (Fc, nc)
    m = Qs.mean(0)

    def score(th):
        Hs = sr.height_map((Qs - m) @ sr.rot2(th).T + c0, hs, c0, res, G)
        C = sfft.irfft2(Fc * np.conj(sfft.rfft2(Hs, workers=-1)), s=(G, G), workers=-1)
        k = np.argmax(C)
        d = (np.array(np.unravel_index(k, C.shape)) + G // 2) % G - G // 2
        return C.flat[k] / (nc * np.linalg.norm(Hs) + 1e-12), d

    def smap(ths):
        if threads > 1:
            with ThreadPoolExecutor(threads) as ex:
                return list(ex.map(score, ths))
        return [score(t) for t in ths]

    coarse = np.deg2rad(np.arange(0, 360, step))
    sc = np.array([r[0] for r in smap(coarse)])
    b = int(np.argmax(sc))
    fine = coarse[b] + np.deg2rad(np.arange(-step, step + 1e-9, step / 8))
    res_f = smap(fine)
    i = int(np.argmax([r[0] for r in res_f]))
    th, (corr, d) = fine[i], res_f[i]
    far = np.abs((coarse - coarse[b] + np.pi) % (2 * np.pi) - np.pi) > np.deg2rad(20)
    return th, c0 + d * res - sr.rot2(th) @ m, corr, sc[b] / max(sc[far].max(), 1e-12)


def ag_heading(P, plane, cadmap, res=1.0, step=2.0, threads=4):
    """AG in-plane heading on 1 mm voxels, mapped to SG's T0 convention (prof_front exp_jig.ag_init)."""
    t0 = time.perf_counter()
    sr = ag_module()
    n, d = plane
    R0 = rot_a_to_b(n, np.array([0, 1.0, 0]))
    ty = d + JIG_TOP_Y
    S1 = sr.voxel_down(P, 1.0) @ R0.T
    hs = S1[:, 1] + ty - JIG_TOP_Y
    feat = np.where(hs > 1.0, hs, 0.0)
    th, t2, corr, peak = search_inplane_threaded(sr, S1[:, [0, 2]], feat, cadmap.Qc, cadmap.fc, res=res, step=step,
                                                 threads=threads, cad_cache=cadmap.by_G)
    R2 = sr.rot2(th)
    T = np.eye(4)
    Rin = np.eye(3)
    Rin[np.ix_([0, 2], [0, 2])] = R2
    T[:3, :3] = Rin @ R0
    T[:3, 3] = [t2[0], ty, t2[1]]
    return T, dict(method="AG plane + search_inplane (1 mm voxels)", theta_deg=float(np.degrees(th)), corr=float(corr),
                   peak_ratio=float(peak), plane_normal=np.asarray(n).tolist(), plane_d=float(d), n_vox1=int(len(S1)),
                   time_s=time.perf_counter() - t0, threads=threads)
