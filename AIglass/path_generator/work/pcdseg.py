# -*- coding: utf-8 -*-
"""PCD face segmentation for CAD-sampled point clouds (pure numpy).
Pipeline: voxelize -> voxel graph -> smooth+curvature region growing (union-find)
          -> primitive fitting (plane/cylinder/cone/sphere) -> co-primitive merge
"""
import numpy as np, time, sys

def log(*a):
    print('[%s]' % time.strftime('%H:%M:%S'), *a, flush=True)

# ---------------- IO ----------------
def read_pcd(path):
    with open(path, 'rb') as f:
        fields = cnt = None; n = None; data = None; typ = None; size = None
        while True:
            line = f.readline()
            if not line: raise ValueError('bad pcd header')
            t = line.decode('ascii', 'replace').split()
            if not t: continue
            k = t[0].upper()
            if k == 'FIELDS': fields = t[1:]
            elif k == 'SIZE': size = [int(x) for x in t[1:]]
            elif k == 'TYPE': typ = t[1:]
            elif k == 'COUNT': cnt = [int(x) for x in t[1:]]
            elif k == 'POINTS': n = int(t[1])
            elif k == 'DATA': data = t[1].lower(); break
        off = f.tell()
    if data != 'binary':
        raise ValueError('only DATA binary supported, got: %s' % data)
    if not all(s == 4 and tt == 'F' for s, tt in zip(size, typ)):
        raise ValueError('only float32 fields supported')
    ncol = int(sum(cnt))
    arr = np.memmap(path, dtype='<f4', mode='r', offset=off, shape=(n, ncol))
    return arr, fields

# ---------------- voxel grid ----------------
class Grid:
    pass

def voxelize(xyz, v):
    g = Grid()
    g.v = v
    g.org = xyz.min(0) - v * 0.5
    ijk = np.floor((xyz - g.org) / v).astype(np.int64)
    g.dims = ijk.max(0) + 2
    d1, d2 = int(g.dims[1]), int(g.dims[2])
    key = (ijk[:, 0] * d1 + ijk[:, 1]) * d2 + ijk[:, 2]
    del ijk
    order = np.argsort(key, kind='stable')
    ks = key[order]
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    g.ukey = ks[starts].copy()
    del ks
    nv = len(starts)
    g.count = np.diff(np.r_[starts, len(key)]).astype(np.int32)
    g.pid_sorted = order              # point ids grouped by voxel
    g.starts = starts
    vid_sorted = np.repeat(np.arange(nv, dtype=np.int32), g.count)
    g.vid = np.empty(len(key), np.int32)
    g.vid[order] = vid_sorted
    del key, vid_sorted
    g.nv = nv
    # decode ijk of each voxel
    i = g.ukey // (d1 * d2)
    rem = g.ukey - i * (d1 * d2)
    j = rem // d2
    k = rem - j * d2
    g.vijk = np.stack([i, j, k], 1).astype(np.int32)
    return g

def voxel_mean(g, arr):
    s = np.add.reduceat(arr[g.pid_sorted], g.starts, axis=0)
    return s / g.count[:, None]

OFFS = np.array([(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,-1,0),(1,0,1),(1,0,-1),
                 (0,1,1),(0,1,-1),(1,1,1),(1,1,-1),(1,-1,1),(1,-1,-1)], np.int64)

def voxel_edges(g):
    d1, d2 = int(g.dims[1]), int(g.dims[2])
    ea, eb = [], []
    base = np.arange(g.nv, dtype=np.int32)
    vi = g.vijk.astype(np.int64)
    for off in OFFS:
        nij = vi + off
        ok = np.all((nij >= 0) & (nij < g.dims[None, :]), axis=1)
        nkey = (nij[:, 0] * d1 + nij[:, 1]) * d2 + nij[:, 2]
        nkey = np.where(ok, nkey, -1)
        idx = np.searchsorted(g.ukey, nkey)
        idx = np.clip(idx, 0, g.nv - 1)
        hit = ok & (g.ukey[idx] == nkey)
        ea.append(base[hit]); eb.append(idx[hit].astype(np.int32))
    return np.concatenate(ea), np.concatenate(eb)

# ---------------- connected components (label propagation) ----------------
def connected_components(nv, ea, eb):
    lab = np.arange(nv, dtype=np.int32)
    idx = np.concatenate([ea, eb])
    o = np.argsort(idx, kind='stable')
    idx_s = idx[o]
    bounds = np.flatnonzero(np.r_[True, idx_s[1:] != idx_s[:-1]])
    targets = idx_s[bounds]
    del idx_s
    for it in range(200):
        m = np.minimum(lab[ea], lab[eb])
        val = np.concatenate([m, m])[o]
        seg = np.minimum.reduceat(val, bounds)
        new = lab.copy()
        new[targets] = np.minimum(lab[targets], seg)
        # pointer jumping
        for _ in range(64):
            nn = new[new]
            if np.array_equal(nn, new): break
            new = nn
        if np.array_equal(new, lab):
            break
        lab = new
    return lab

def relabel(lab):
    u, inv = np.unique(lab, return_inverse=True)
    return inv.astype(np.int32), len(u)

# ---------------- primitive fitting ----------------
def fit_plane(P, w):
    c = (P * w[:, None]).sum(0) / w.sum()
    Q = (P - c) * np.sqrt(w)[:, None]
    _, s, vt = np.linalg.svd(Q, full_matrices=False)
    n = vt[2]
    d = np.abs((P - c) @ n)
    return dict(type='plane', center=c, normal=n), d

def fit_cylinder(P, N, w):
    W = N * np.sqrt(w)[:, None]
    _, s, vt = np.linalg.svd(W, full_matrices=False)
    a = vt[2]                      # axis = direction least present in normals
    e1 = vt[0] - (vt[0] @ a) * a; e1 /= np.linalg.norm(e1) + 1e-12
    e2 = np.cross(a, e1)
    c0 = (P * w[:, None]).sum(0) / w.sum()
    u = (P - c0) @ e1; v = (P - c0) @ e2
    # algebraic circle fit (Kasa, weighted)
    A = np.stack([u, v, np.ones_like(u)], 1) * np.sqrt(w)[:, None]
    b = (u * u + v * v) * np.sqrt(w)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cu, cv = sol[0] / 2, sol[1] / 2
    r = np.sqrt(max(sol[2] + cu * cu + cv * cv, 1e-12))
    d = np.abs(np.sqrt((u - cu) ** 2 + (v - cv) ** 2) - r)
    axis_pt = c0 + cu * e1 + cv * e2
    return dict(type='cylinder', axis=a, point=axis_pt, radius=float(r)), d

def fit_sphere(P, w):
    A = np.concatenate([2 * P, np.ones((len(P), 1))], 1) * np.sqrt(w)[:, None]
    b = (P * P).sum(1) * np.sqrt(w)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = sol[:3]
    r2 = sol[3] + c @ c
    r = np.sqrt(max(r2, 1e-12))
    d = np.abs(np.linalg.norm(P - c, axis=1) - r)
    return dict(type='sphere', center=c, radius=float(r)), d

def fit_cone(P, N, w):
    # normals of a cone lie on a plane offset from origin: n . a = sin(alpha)
    sw = np.sqrt(w)[:, None]
    A = np.concatenate([N, -np.ones((len(N), 1))], 1) * sw
    _, s, vt = np.linalg.svd(A, full_matrices=False)
    sol = vt[-1]
    a = sol[:3]; na = np.linalg.norm(a)
    if na < 1e-9: return None, None
    sin_a = sol[3] / na; a = a / na
    sin_a = float(np.clip(sin_a, -0.999, 0.999))
    if abs(sin_a) < 0.02 or abs(sin_a) > 0.998: return None, None
    cos_a = np.sqrt(1 - sin_a * sin_a)
    # apex: (p - q).a * tan? solve least squares for apex q:
    # for cone, distance from axis = (axial coord) * tan(alpha)
    c0 = (P * w[:, None]).sum(0) / w.sum()
    t = (P - c0) @ a
    rad = np.linalg.norm((P - c0) - t[:, None] * a[None, :], axis=1)
    tanA = abs(sin_a / cos_a)
    # rad = tanA * (t - t0)  -> solve t0 (weighted)
    denom = w.sum() * tanA
    t0 = (w * (t - rad / tanA)).sum() / w.sum() if tanA > 1e-6 else 0.0
    d = np.abs(rad - tanA * (t - t0))
    apex = c0 + t0 * a
    return dict(type='cone', axis=a, apex=apex, half_angle=float(np.arcsin(abs(sin_a)))), d

def classify(P, N, w, tol):
    best = None
    m, d = fit_plane(P, w)
    cands = [(m, d)]
    if len(P) >= 8:
        try: cands.append(fit_cylinder(P, N, w))
        except Exception: pass
        try: cands.append(fit_sphere(P, w))
        except Exception: pass
        try:
            mc, dc = fit_cone(P, N, w)
            if mc is not None: cands.append((mc, dc))
        except Exception: pass
    order = {'plane': 0, 'cylinder': 1, 'cone': 2, 'sphere': 3}
    scored = []
    for m, d in cands:
        if d is None: continue
        rms = float(np.sqrt((w * d * d).sum() / w.sum()))
        p95 = float(np.percentile(d, 95))
        scored.append((rms, p95, m))
    scored.sort(key=lambda x: (x[0], order.get(x[2]['type'], 9)))
    # prefer simplest primitive that is within tolerance
    within = [s for s in scored if s[0] <= tol]
    if within:
        within.sort(key=lambda x: (order.get(x[2]['type'], 9), x[0]))
        rms, p95, m = within[0]
    else:
        rms, p95, m = scored[0]
        m = dict(m); m['type'] = m['type'] + '?' if rms > tol * 5 else m['type']
    return m, rms, p95
