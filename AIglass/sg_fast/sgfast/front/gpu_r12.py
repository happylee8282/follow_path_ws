"""gpu_r12 -- SG's R12 multistart (piecewise Tukey p2pl ICP from 19 starts per body) with all live starts of a body batched into ONE
GPU launch per ICP iteration (Warp), canonical closest points computed on the GPU; the bodies run interleaved (one CUDA stream each).

Per iteration and body: kernel k_icp (thread = (start, chunk of CHUNK dev points)): X = R_s p + t_s (float64), Warp closest triangle
(float32 query) as the seed, canonical face on the GPU (ctie-style: 1-ring descent to the exact float64 fixed point, then the lowest
triangle id among the fixed point's ring triangles with d <= dmin + band; the multi-hop cluster of ctie v4/v5 is NOT searched), exact
float64 closest point / face normal, p2pl residual; points with dist < d_max of the start's current stage add w a a^T and -w r a to
6x6 / 6 partial sums (a = [X x n, n], Tukey w, kparam 0.3), one partial per (start, chunk) -> summed on the device in chunk order
(k_red, deterministic; 29 numbers per start = upper triangle of AtA, Atb, objective sum, count reach the host).
float32 pre-filter (SGFAST_R12_F32=1, default): a ring triangle is evaluated in float64 only if float32 bounds cannot prove that it
loses (bounding sphere, and for well-conditioned triangles the float32 point-triangle distance in body-centred coordinates, with an
error margin 1e-4 + 1e-4 * (longest edge + |p - a|) mm, >= 15x the float32 error estimate). It only skips exact evaluations whose
outcome is already decided, so the chosen faces are the float64 ones (checked: work_cloud/gpu_r12/t_f32.py).
Warm start (SGFAST_R12_WARM=1, default): the BVH search of a point is bounded by its distance to the face the same start chose for it
in the previous iteration (the closest triangle cannot be farther), which makes the search local; canonicalization then gives the same
face as from an unbounded seed (the canonical face does not depend on the seed beyond float32-resolution ties).
SGFAST_R12_CANON=0: seed face only (no canonicalization; timing reference, NOT for use).
v4 (cloud.progress.md section 29; every switch exact -- same faces and the same sums, so the same T bit for bit given the device):
SGFAST_R12_BOX=1 float32 box bound for sliver triangles (non-well-conditioned: only the sphere test before); SGFAST_R12_TWOPHASE=1 filter
mask then compacted float64 per ring round; SGFAST_R12_DIET=15 (1 float32 filter compares, 2 the seed's exact distance taken from the
warm bound when the seed is last iteration's face, 4 its closest point reused when the face is unchanged, 8 face-normal table built by a
kernel with the in-kernel expression); the 6x6 normal matrix accumulates its 21 distinct entries only; SGFAST_R12_MAP=cm chunk-major
threads (default since J-6); SGFAST_R12_HOSTB=1 stacked host step; SGFAST_R12_OVERLAP=1 per-body stream waits instead of a global barrier per round;
SGFAST_R12_ABANDON=off|shadow|on (heuristic, see run_bodies). SAH is the default BVH of the R12 body meshes (gpu_body.py).
Host: SG's icp() step and stopping rule per start (solve(AtA + 1e-12 I, Atb), T <- se3(xi) T, RMS move of all source points from first
and second moments, converged = 5 consecutive moves < 1 um within a stage, stage schedule R12_SCHED); the selection objective (mean of
min(p2pl^2, tau^2) for dist <= tau, tau 0.3) at the end with the same kernel (mode 1); SG's rule (converged first, then min objective)
is applied by the caller (front.core.run_r12).
Device: env SGFAST_WARP_DEVICE (cuda:0 default; 'cpu' for cloud tests). This is NOT SG's arithmetic (GPU float32 seeds, canonical ties,
chunked sums): judge it like any other engine (same basins / objective as SG, cloud.progress.md sections 26-27).
"""
from __future__ import annotations

import os
import time

import numpy as np

CHUNK = int(os.environ.get("SGFAST_R12_CHUNK", "2"))     # dev points per thread (Jetson J-4: 2 fastest of 2 / 4 / 8)
F32 = int(os.environ.get("SGFAST_R12_F32", "1"))         # float32 pre-filter of the exact float64 canonical face
CANON = int(os.environ.get("SGFAST_R12_CANON", "1"))     # 0 = Warp's face as is (timing reference only)
WARM = int(os.environ.get("SGFAST_R12_WARM", "1"))       # BVH search bounded by the distance to the start's previous face
RING = int(os.environ.get("SGFAST_R12_RING", "1"))       # 1: deduplicated 1-ring lists + band pick in the descent's last round; 0: v2
PROFILE = int(os.environ.get("SGFAST_R12_PROFILE", "0"))  # 1: synchronize after each kernel and time k_icp / k_red (no overlap)
# v4 (all exact: same faces, same sums; work_cloud/gpu_r12/t_box.py, cloud.progress.md section 29)
BOX = int(os.environ.get("SGFAST_R12_BOX", "1"))         # float32 oriented-box lower bound for ill-conditioned (sliver) triangles
TWOPHASE = int(os.environ.get("SGFAST_R12_TWOPHASE", "1"))  # ring round: float32 filter mask per 32 entries, then compacted float64
DIET = int(os.environ.get("SGFAST_R12_DIET", "15"))      # bits: 1 float32 filter compares, 2 seed distance reused from the warm bound,
#                                                          4 closest point reused when the face is unchanged, 8 face-normal table
CMAJ = int(os.environ.get("SGFAST_R12_MAP", "cm") == "cm")  # thread mapping: cm = chunk-major (default since J-6: 20.3 vs 22.0 s,
#                                                          bit-identical); pm = (start, chunk) start-major
HOSTB = int(os.environ.get("SGFAST_R12_HOSTB", "1"))     # host step: one stacked solve + one from_rotvec per body and round
SPLIT = int(os.environ.get("SGFAST_R12_SPLIT", "1"))     # 1 (default since J-8: 18.8 vs 20.3 s, bit-identical): k_face (canonical face +
#                                                          closest point, no accumulators) then k_acc; 0: the single kernel k_icp
#                                                          then k_acc (accumulation, same threads / order as k_icp) -> same sums
MORTON = int(os.environ.get("SGFAST_R12_MORTON", "1"))   # with SPLIT: k_face threads walk the dev points in Morton order
OVERLAP = int(os.environ.get("SGFAST_R12_OVERLAP", "1"))  # CUDA: per-body stream wait -> step -> relaunch (no global barrier)
FIRST = int(os.environ.get("SGFAST_R12_FIRST", "0"))     # 1: bodies with priority < 0 run alone first, the others start when they finish
#                                                          (their R15 starts can begin earlier; the per-body results are the same)
ABANDON = os.environ.get("SGFAST_R12_ABANDON", "off")    # off | shadow (log would-abandon) | on (HEURISTIC: drop starts unlikely to
#                                                          be picked; may drop SG's pick -> not exact; run_r12 flags it)
AB_RULES = ((3, 10, 1.25), (2, 40, 1.5))                 # (stage, min iterations in the stage, objective / best converged objective)
OPT_BOX, OPT_2PH, OPT_F32C, OPT_RBD, OPT_RQ, OPT_NRM, OPT_CMAJ, OPT_OBJ0 = 1, 2, 4, 8, 16, 32, 64, 128
KAPPA_MAX = 100.0                                         # |ab|^2 |ac|^2 / |ab x ac|^2 <= this -> float32 distance trusted
NCOL = 29                                                 # 21 (upper AtA) + 6 (Atb) + objective sum + count
_IU = np.triu_indices(6)
_K = {}


def _kernels():
    if _K:
        return _K
    from sgfast.r15a import gpu
    w = gpu.wp()

    @w.func
    def tri_closest(p: w.vec3d, a: w.vec3d, b: w.vec3d, c: w.vec3d):
        ab = b - a
        ac = c - a
        ap = p - a
        d1 = w.dot(ab, ap)
        d2 = w.dot(ac, ap)
        bp = p - b
        d3 = w.dot(ab, bp)
        d4 = w.dot(ac, bp)
        cp = p - c
        d5 = w.dot(ab, cp)
        d6 = w.dot(ac, cp)
        va = d3 * d6 - d5 * d4
        vb = d5 * d2 - d1 * d6
        vc = d1 * d4 - d3 * d2
        den = va + vb + vc
        if den == w.float64(0.0):
            den = w.float64(1.0)
        w1 = vb / den
        w2 = vc / den
        if d1 <= w.float64(0.0) and d2 <= w.float64(0.0):
            w1 = w.float64(0.0)
            w2 = w.float64(0.0)
        elif d3 >= w.float64(0.0) and d4 <= d3:
            w1 = w.float64(1.0)
            w2 = w.float64(0.0)
        elif d6 >= w.float64(0.0) and d5 <= d6:
            w1 = w.float64(0.0)
            w2 = w.float64(1.0)
        elif vc <= w.float64(0.0) and d1 >= w.float64(0.0) and d3 <= w.float64(0.0):
            q = d1 - d3
            if q == w.float64(0.0):
                q = w.float64(1.0)
            w1 = d1 / q
            w2 = w.float64(0.0)
        elif vb <= w.float64(0.0) and d2 >= w.float64(0.0) and d6 <= w.float64(0.0):
            q = d2 - d6
            if q == w.float64(0.0):
                q = w.float64(1.0)
            w1 = w.float64(0.0)
            w2 = d2 / q
        elif va <= w.float64(0.0) and (d4 - d3) >= w.float64(0.0) and (d5 - d6) >= w.float64(0.0):
            q = (d4 - d3) + (d5 - d6)
            if q == w.float64(0.0):
                q = w.float64(1.0)
            tt = (d4 - d3) / q
            w1 = w.float64(1.0) - tt
            w2 = tt
        return a + ab * w1 + ac * w2

    @w.func
    def tdist(p: w.vec3d, t: int, V: w.array(dtype=w.vec3d), Tri: w.array2d(dtype=w.int32)):
        q = tri_closest(p, V[Tri[t, 0]], V[Tri[t, 1]], V[Tri[t, 2]])
        return w.length(p - q)

    @w.func
    def tdist32(ap: w.vec3, ab: w.vec3, ac: w.vec3):
        """float32 point-triangle distance (Ericson, same regions); ap = p - a, ab, ac in body-centred float32."""
        d1 = w.dot(ab, ap)
        d2 = w.dot(ac, ap)
        bp = ap - ab
        d3 = w.dot(ab, bp)
        d4 = w.dot(ac, bp)
        cp = ap - ac
        d5 = w.dot(ab, cp)
        d6 = w.dot(ac, cp)
        va = d3 * d6 - d5 * d4
        vb = d5 * d2 - d1 * d6
        vc = d1 * d4 - d3 * d2
        den = va + vb + vc
        if den == 0.0:
            den = 1.0
        w1 = vb / den
        w2 = vc / den
        if d1 <= 0.0 and d2 <= 0.0:
            w1 = 0.0
            w2 = 0.0
        elif d3 >= 0.0 and d4 <= d3:
            w1 = 1.0
            w2 = 0.0
        elif d6 >= 0.0 and d5 <= d6:
            w1 = 0.0
            w2 = 1.0
        elif vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
            q = d1 - d3
            if q == 0.0:
                q = 1.0
            w1 = d1 / q
            w2 = 0.0
        elif vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
            q = d2 - d6
            if q == 0.0:
                q = 1.0
            w1 = 0.0
            w2 = d2 / q
        elif va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
            q = (d4 - d3) + (d5 - d6)
            if q == 0.0:
                q = 1.0
            tt = (d4 - d3) / q
            w1 = 1.0 - tt
            w2 = tt
        return w.length(ap - (ab * w1 + ac * w2))

    @w.func
    def may_win(Xq: w.vec3d, pr: w.vec3, u: int, thr: w.float64, thr32: w.float32, f32: int, opt: int, CEN: w.array(dtype=w.vec3d),
                RAD: w.array(dtype=w.float64), A32: w.array(dtype=w.vec3), AB32: w.array(dtype=w.vec3), AC32: w.array(dtype=w.vec3),
                CEN32: w.array(dtype=w.vec3), RAD32: w.array(dtype=w.float32), LEN32: w.array(dtype=w.float32), WC: w.array(dtype=w.int32),
                BO: w.array(dtype=w.vec3), BE: w.array(dtype=w.mat33), BLO: w.array(dtype=w.vec3), BHI: w.array(dtype=w.vec3)):
        """False only if triangle u's exact float64 distance is provably > thr (thr32 = float32 value >= thr).
        Bounds: sphere; well-conditioned triangles: float32 distance; others (opt & OPT_BOX): float32 distance to a box that contains the
        triangle (frame BE rows, origin BO, extents BLO..BHI measured from the vertices in float64 and rounded outward, so the box contains
        the triangle whatever the frame's accuracy). Margins 1e-4 + 1e-4 (longest edge + |p - a|) mm (box / triangle) and 1e-4 + 2e-5 dc
        (sphere), >= 5x the float32 error at body-centred coordinates up to 256 mm. opt & OPT_F32C: margin and compare in float32."""
        ok = int(1)
        if f32 != 0:
            dc = w.length(pr - CEN32[u])
            if (opt & 4) != 0:
                if dc - RAD32[u] - (w.float32(1.0e-4) + w.float32(2.0e-5) * dc) > thr32:
                    ok = 0
            elif w.float64(dc - RAD32[u]) - w.float64(1.0e-4) - w.float64(1.0e-5) * w.float64(dc) > thr:
                ok = 0
            if ok != 0:
                if WC[u] != 0:
                    ap = pr - A32[u]
                    d32 = tdist32(ap, AB32[u], AC32[u])
                    if (opt & 4) != 0:
                        if d32 - (w.float32(1.0e-4) + w.float32(1.0e-4) * (LEN32[u] + w.length(ap))) > thr32:
                            ok = 0
                    else:
                        m = w.float64(1.0e-4) + w.float64(1.0e-4) * w.float64(LEN32[u] + w.length(ap))
                        if w.float64(d32) - m > thr:
                            ok = 0
                elif (opt & 1) != 0:
                    ap = pr - BO[u]
                    xb = BE[u] * ap
                    lo = BLO[u]
                    hi = BHI[u]
                    dx = w.max(w.max(lo[0] - xb[0], xb[0] - hi[0]), w.float32(0.0))
                    dy = w.max(w.max(lo[1] - xb[1], xb[1] - hi[1]), w.float32(0.0))
                    dz = w.max(w.max(lo[2] - xb[2], xb[2] - hi[2]), w.float32(0.0))
                    lb = w.sqrt(dx * dx + dy * dy + dz * dz)
                    if (opt & 4) != 0:
                        if lb - (w.float32(1.0e-4) + w.float32(1.0e-4) * (LEN32[u] + w.length(ap))) > thr32:
                            ok = 0
                    else:
                        m = w.float64(1.0e-4) + w.float64(1.0e-4) * w.float64(LEN32[u] + w.length(ap))
                        if w.float64(lb) - m > thr:
                            ok = 0
        else:
            if w.length(Xq - CEN[u]) - RAD[u] - w.float64(1.0e-9) > thr:
                ok = 0
        return ok

    @w.func
    def lowbit(low: w.uint32):
        """index of the single set bit of low (masks < 2^31, so the constants are valid int32 literals)"""
        k = int(0)
        if (low & w.uint32(0x0000FFFF)) == w.uint32(0):
            k = k + 16
        if (low & w.uint32(0x00FF00FF)) == w.uint32(0):
            k = k + 8
        if (low & w.uint32(0x0F0F0F0F)) == w.uint32(0):
            k = k + 4
        if (low & w.uint32(0x33333333)) == w.uint32(0):
            k = k + 2
        if (low & w.uint32(0x55555555)) == w.uint32(0):
            k = k + 1
        return k

    @w.func
    def canon_ring(Xq: w.vec3d, pr: w.vec3, t0: int, bd0: w.float64, V: w.array(dtype=w.vec3d), Tri: w.array2d(dtype=w.int32),
                   CEN: w.array(dtype=w.vec3d), RAD: w.array(dtype=w.float64), A32: w.array(dtype=w.vec3), AB32: w.array(dtype=w.vec3),
                   AC32: w.array(dtype=w.vec3), CEN32: w.array(dtype=w.vec3), RAD32: w.array(dtype=w.float32),
                   LEN32: w.array(dtype=w.float32), WC: w.array(dtype=w.int32), BO: w.array(dtype=w.vec3), BE: w.array(dtype=w.mat33),
                   BLO: w.array(dtype=w.vec3), BHI: w.array(dtype=w.vec3), band: w.float64, f32: int, opt: int,
                   TRP: w.array(dtype=w.int32), TRI: w.array(dtype=w.int32)):
        """== the vertex-ring descent + band pass (ringmode 0), on deduplicated 1-ring lists (CSR TRP/TRI, t excluded), with the band
        candidate collected in the descent's last round: in a round without a move bd is constant, so the lowest id with
        d <= bd + band seen there is the band pass's answer (candidates pruned at bd + band cannot qualify). bd0 = exact distance of t0.
        opt & OPT_2PH: per 32 ring entries first the filter mask (thr is fixed within a round, so the filter does not depend on the
        round's updates), then the float64 distances of the surviving entries in ascending order -- the same evaluations in the same
        order, but the lanes of a warp evaluate their own candidates together instead of one ring position at a time."""
        t = t0
        bd = bd0
        fixed = int(0)
        bb = t
        for it in range(16):
            bt = t
            thr = bd + band
            thr32 = w.float32(thr * w.float64(1.000001))       # float32 value >= thr (rounding error <= 6e-8 relative)
            bb = t
            k0 = TRP[t]
            k1 = TRP[t + 1]
            if (opt & 2) != 0:
                s0 = k0
                while s0 < k1:
                    ne = w.min(32, k1 - s0)
                    mask = w.uint32(0)
                    for jj in range(ne):
                        if may_win(Xq, pr, TRI[s0 + jj], thr, thr32, f32, opt, CEN, RAD, A32, AB32, AC32, CEN32, RAD32, LEN32, WC,
                                   BO, BE, BLO, BHI) != 0:
                            mask = mask | (w.uint32(1) << w.uint32(jj))
                    while mask != w.uint32(0):
                        low = mask & (~mask + w.uint32(1))
                        u = TRI[s0 + lowbit(low)]
                        d = tdist(Xq, u, V, Tri)
                        if d < bd or (d == bd and u < bt):
                            bd = d
                            bt = u
                        if d <= thr and u < bb:
                            bb = u
                        mask = mask ^ low
                    s0 = s0 + 32
            else:
                for kk in range(k0, k1):
                    u = TRI[kk]
                    if may_win(Xq, pr, u, thr, thr32, f32, opt, CEN, RAD, A32, AB32, AC32, CEN32, RAD32, LEN32, WC, BO, BE, BLO, BHI) != 0:
                        d = tdist(Xq, u, V, Tri)
                        if d < bd or (d == bd and u < bt):
                            bd = d
                            bt = u
                        if d <= thr and u < bb:
                            bb = u
            if bt == t:
                fixed = 1
                break
            t = bt
        if band > w.float64(0.0):
            if fixed == 0:                     # no fixed point within 16 rounds (rare): separate band pass on the last face
                bb = t
                thb = bd + band
                thb32 = w.float32(thb * w.float64(1.000001))
                for kk in range(TRP[t], TRP[t + 1]):
                    u = TRI[kk]
                    if u < bb:
                        if may_win(Xq, pr, u, thb, thb32, f32, opt, CEN, RAD, A32, AB32, AC32, CEN32, RAD32, LEN32, WC, BO, BE, BLO,
                                   BHI) != 0:
                            if tdist(Xq, u, V, Tri) <= thb:
                                bb = u
            t = bb
        return t

    @w.func
    def canon_face(mesh: w.uint64, x32: w.vec3, Xq: w.vec3d, pr: w.vec3, V: w.array(dtype=w.vec3d), Tri: w.array2d(dtype=w.int32),
                   TriW: w.array2d(dtype=w.int32), VR: w.array2d(dtype=w.int32), CEN: w.array(dtype=w.vec3d), RAD: w.array(dtype=w.float64),
                   A32: w.array(dtype=w.vec3), AB32: w.array(dtype=w.vec3), AC32: w.array(dtype=w.vec3), CEN32: w.array(dtype=w.vec3),
                   RAD32: w.array(dtype=w.float32), LEN32: w.array(dtype=w.float32), WC: w.array(dtype=w.int32),
                   BO: w.array(dtype=w.vec3), BE: w.array(dtype=w.mat33), BLO: w.array(dtype=w.vec3), BHI: w.array(dtype=w.vec3),
                   band: w.float64, f32: int, canon: int, opt: int, maxd: w.float32, tfb: int, tk: int, dk: w.float64,
                   TRP: w.array(dtype=w.int32), TRI: w.array(dtype=w.int32), ringmode: int):
        """engine seed (closest within maxd; tfb if none) -> 1-ring descent to the float64 fixed point (exact; pruned) -> lowest id
        within dmin + band in its ring. tk >= 0: face whose exact distance dk is already known (reused if it is the seed)."""
        r = w.mesh_query_point_no_sign(mesh, x32, maxd)
        t = tfb
        if r.result:
            t = r.face
        if canon != 0 and ringmode != 0:
            bd0 = dk
            if t != tk:
                bd0 = tdist(Xq, t, V, Tri)
            t = canon_ring(Xq, pr, t, bd0, V, Tri, CEN, RAD, A32, AB32, AC32, CEN32, RAD32, LEN32, WC, BO, BE, BLO, BHI, band, f32, opt,
                           TRP, TRI)
        elif canon != 0:
            bd = tdist(Xq, t, V, Tri)
            for it in range(16):
                bt = t
                for jj in range(3):
                    v = TriW[t, jj]
                    for kk in range(VR.shape[1]):
                        u = VR[v, kk]
                        if u < 0:
                            break
                        if u != t:
                            if may_win(Xq, pr, u, bd, w.float32(bd * w.float64(1.000001)), f32, opt, CEN, RAD, A32, AB32, AC32, CEN32,
                                       RAD32, LEN32, WC, BO, BE, BLO, BHI) != 0:
                                d = tdist(Xq, u, V, Tri)
                                if d < bd or (d == bd and u < bt):
                                    bd = d
                                    bt = u
                if bt == t:
                    break
                t = bt
            if band > w.float64(0.0):
                best = t
                thb = bd + band
                for jj in range(3):
                    v = TriW[t, jj]
                    for kk in range(VR.shape[1]):
                        u = VR[v, kk]
                        if u < 0:
                            break
                        if u < best:
                            if may_win(Xq, pr, u, thb, w.float32(thb * w.float64(1.000001)), f32, opt, CEN, RAD, A32, AB32, AC32, CEN32,
                                       RAD32, LEN32, WC, BO, BE, BLO, BHI) != 0:
                                if tdist(Xq, u, V, Tri) <= thb:
                                    best = u
                t = best
        return t

    @w.kernel
    def k_canon(mesh: w.uint64, X: w.array(dtype=w.vec3d), c0: w.vec3d, V: w.array(dtype=w.vec3d), Tri: w.array2d(dtype=w.int32),
                TriW: w.array2d(dtype=w.int32), VR: w.array2d(dtype=w.int32), CEN: w.array(dtype=w.vec3d), RAD: w.array(dtype=w.float64),
                A32: w.array(dtype=w.vec3), AB32: w.array(dtype=w.vec3), AC32: w.array(dtype=w.vec3), CEN32: w.array(dtype=w.vec3),
                RAD32: w.array(dtype=w.float32), LEN32: w.array(dtype=w.float32), WC: w.array(dtype=w.int32),
                BO: w.array(dtype=w.vec3), BE: w.array(dtype=w.mat33), BLO: w.array(dtype=w.vec3), BHI: w.array(dtype=w.vec3),
                band: w.float64, f32: int, canon: int, opt: int, TRP: w.array(dtype=w.int32), TRI: w.array(dtype=w.int32), ringmode: int,
                out: w.array(dtype=w.int32)):
        i = w.tid()
        x = X[i]
        x32 = w.vec3(w.float32(x[0]), w.float32(x[1]), w.float32(x[2]))
        Xq = w.vec3d(w.float64(x32[0]), w.float64(x32[1]), w.float64(x32[2]))
        dp = Xq - c0
        pr = w.vec3(w.float32(dp[0]), w.float32(dp[1]), w.float32(dp[2]))
        out[i] = canon_face(mesh, x32, Xq, pr, V, Tri, TriW, VR, CEN, RAD, A32, AB32, AC32, CEN32, RAD32, LEN32, WC, BO, BE, BLO, BHI,
                            band, f32, canon, opt, w.float32(1.0e6), 0, -1, w.float64(0.0), TRP, TRI, ringmode)

    @w.kernel
    def k_nrm(V: w.array(dtype=w.vec3d), Tri: w.array2d(dtype=w.int32), NRM: w.array(dtype=w.vec3d)):
        """face normals with the same expression as k_icp's in-kernel normal (OPT_NRM table)"""
        t = w.tid()
        a = V[Tri[t, 0]]
        b = V[Tri[t, 1]]
        c = V[Tri[t, 2]]
        NRM[t] = w.normalize(w.cross(b - a, c - a))

    @w.kernel
    def k_icp(mesh: w.uint64, src: w.array(dtype=w.vec3d), n: int, nchunk: int, chunk: int, m: int, R: w.array(dtype=w.mat33d),
              tv: w.array(dtype=w.vec3d), dmax: w.array(dtype=w.float64), c0: w.vec3d, V: w.array(dtype=w.vec3d),
              Tri: w.array2d(dtype=w.int32), TriW: w.array2d(dtype=w.int32), VR: w.array2d(dtype=w.int32), CEN: w.array(dtype=w.vec3d),
              RAD: w.array(dtype=w.float64), A32: w.array(dtype=w.vec3), AB32: w.array(dtype=w.vec3), AC32: w.array(dtype=w.vec3),
              CEN32: w.array(dtype=w.vec3), RAD32: w.array(dtype=w.float32), LEN32: w.array(dtype=w.float32), WC: w.array(dtype=w.int32),
              BO: w.array(dtype=w.vec3), BE: w.array(dtype=w.mat33), BLO: w.array(dtype=w.vec3), BHI: w.array(dtype=w.vec3),
              NRM: w.array(dtype=w.vec3d), band: w.float64, f32: int, canon: int, opt: int, kparam: w.float64, tau: w.float64, mode: int,
              SIDX: w.array(dtype=w.int32), FPREV: w.array2d(dtype=w.int32), warm: int, TRP: w.array(dtype=w.int32),
              TRI: w.array(dtype=w.int32), ringmode: int, PART: w.array2d(dtype=w.float64)):
        tid = w.tid()
        s = tid // nchunk
        ch = tid - s * nchunk
        if (opt & 64) != 0:                    # chunk-major: neighbouring threads = the same points under different starts
            ch = tid // m
            s = tid - ch * m
        row = s * nchunk + ch
        Rs = R[s]
        ts = tv[s]
        dm = dmax[s]
        sg = SIDX[s]
        # upper triangle of sum w a a^T as 21 scalars (== H + w outer(a, a) element by element, without the 15 redundant products)
        h00 = w.float64(0.0)
        h01 = w.float64(0.0)
        h02 = w.float64(0.0)
        h03 = w.float64(0.0)
        h04 = w.float64(0.0)
        h05 = w.float64(0.0)
        h11 = w.float64(0.0)
        h12 = w.float64(0.0)
        h13 = w.float64(0.0)
        h14 = w.float64(0.0)
        h15 = w.float64(0.0)
        h22 = w.float64(0.0)
        h23 = w.float64(0.0)
        h24 = w.float64(0.0)
        h25 = w.float64(0.0)
        h33 = w.float64(0.0)
        h34 = w.float64(0.0)
        h35 = w.float64(0.0)
        h44 = w.float64(0.0)
        h45 = w.float64(0.0)
        h55 = w.float64(0.0)
        g = w.spatial_vectord()
        e2 = w.float64(0.0)
        nval = int(0)
        j0 = ch * chunk
        j1 = w.min(j0 + chunk, n)
        for j in range(j0, j1):
            X = Rs * src[j] + ts
            x32 = w.vec3(w.float32(X[0]), w.float32(X[1]), w.float32(X[2]))
            Xq = w.vec3d(w.float64(x32[0]), w.float64(x32[1]), w.float64(x32[2]))
            dp = Xq - c0
            pr = w.vec3(w.float32(dp[0]), w.float32(dp[1]), w.float32(dp[2]))
            # warm start: the closest triangle is no farther than last iteration's face -> bounded (cheap) BVH search, same answer
            tp = FPREV[sg, j]
            maxd = w.float32(1.0e6)
            tfb = int(0)
            tk = int(-1)
            qp = w.vec3d()
            dpv = w.float64(0.0)
            if warm != 0 and tp >= 0:
                qp = tri_closest(Xq, V[Tri[tp, 0]], V[Tri[tp, 1]], V[Tri[tp, 2]])
                dpv = w.length(Xq - qp)                                 # == tdist(Xq, tp)
                if dpv < w.float64(1.0e5):
                    maxd = w.float32(dpv * w.float64(1.0001) + w.float64(1.0e-3))
                tfb = tp
                if (opt & 8) != 0:
                    tk = tp
            t = canon_face(mesh, x32, Xq, pr, V, Tri, TriW, VR, CEN, RAD, A32, AB32, AC32, CEN32, RAD32, LEN32, WC, BO, BE, BLO, BHI,
                           band, f32, canon, opt, maxd, tfb, tk, dpv, TRP, TRI, ringmode)
            FPREV[sg, j] = t
            reuse = int(0)
            if (opt & 16) != 0 and warm != 0 and tp >= 0 and t == tp:
                reuse = 1
            q = qp
            nrm = w.vec3d()
            if (opt & 32) != 0:
                nrm = NRM[t]
                if reuse == 0:
                    q = tri_closest(Xq, V[Tri[t, 0]], V[Tri[t, 1]], V[Tri[t, 2]])
            else:
                a = V[Tri[t, 0]]
                b = V[Tri[t, 1]]
                c = V[Tri[t, 2]]
                nrm = w.normalize(w.cross(b - a, c - a))
                if reuse == 0:
                    q = tri_closest(Xq, a, b, c)
            dvec = X - q
            dist = w.length(dvec)
            res = w.dot(dvec, nrm)
            if mode == 0:
                if dist < dm:
                    ar = w.abs(res)
                    wt = w.float64(0.0)
                    if ar <= kparam:
                        z = w.float64(1.0) - (ar / kparam) * (ar / kparam)
                        wt = z * z
                    cx = w.cross(X, nrm)
                    a0 = cx[0]
                    a1 = cx[1]
                    a2 = cx[2]
                    a3 = nrm[0]
                    a4 = nrm[1]
                    a5 = nrm[2]
                    h00 = h00 + wt * (a0 * a0)
                    h01 = h01 + wt * (a0 * a1)
                    h02 = h02 + wt * (a0 * a2)
                    h03 = h03 + wt * (a0 * a3)
                    h04 = h04 + wt * (a0 * a4)
                    h05 = h05 + wt * (a0 * a5)
                    h11 = h11 + wt * (a1 * a1)
                    h12 = h12 + wt * (a1 * a2)
                    h13 = h13 + wt * (a1 * a3)
                    h14 = h14 + wt * (a1 * a4)
                    h15 = h15 + wt * (a1 * a5)
                    h22 = h22 + wt * (a2 * a2)
                    h23 = h23 + wt * (a2 * a3)
                    h24 = h24 + wt * (a2 * a4)
                    h25 = h25 + wt * (a2 * a5)
                    h33 = h33 + wt * (a3 * a3)
                    h34 = h34 + wt * (a3 * a4)
                    h35 = h35 + wt * (a3 * a5)
                    h44 = h44 + wt * (a4 * a4)
                    h45 = h45 + wt * (a4 * a5)
                    h55 = h55 + wt * (a5 * a5)
                    av = w.spatial_vectord(a0, a1, a2, a3, a4, a5)
                    g = g + (-wt * res) * av
                    nval = nval + 1
                if (opt & 128) != 0:           # selection objective at the launch pose (abandonment)
                    if dist <= tau:
                        e2 = e2 + res * res
                    else:
                        e2 = e2 + tau * tau
            else:
                if dist <= tau:
                    e2 = e2 + res * res
                else:
                    e2 = e2 + tau * tau
        PART[row, 0] = h00
        PART[row, 1] = h01
        PART[row, 2] = h02
        PART[row, 3] = h03
        PART[row, 4] = h04
        PART[row, 5] = h05
        PART[row, 6] = h11
        PART[row, 7] = h12
        PART[row, 8] = h13
        PART[row, 9] = h14
        PART[row, 10] = h15
        PART[row, 11] = h22
        PART[row, 12] = h23
        PART[row, 13] = h24
        PART[row, 14] = h25
        PART[row, 15] = h33
        PART[row, 16] = h34
        PART[row, 17] = h35
        PART[row, 18] = h44
        PART[row, 19] = h45
        PART[row, 20] = h55
        for r in range(6):
            PART[row, 21 + r] = g[r]
        PART[row, 27] = e2
        PART[row, 28] = w.float64(nval)

    @w.kernel
    def k_face(mesh: w.uint64, src: w.array(dtype=w.vec3d), n: int, PERM: w.array(dtype=w.int32), R: w.array(dtype=w.mat33d),
               tv: w.array(dtype=w.vec3d), c0: w.vec3d, V: w.array(dtype=w.vec3d), Tri: w.array2d(dtype=w.int32),
               TriW: w.array2d(dtype=w.int32), VR: w.array2d(dtype=w.int32), CEN: w.array(dtype=w.vec3d), RAD: w.array(dtype=w.float64),
               A32: w.array(dtype=w.vec3), AB32: w.array(dtype=w.vec3), AC32: w.array(dtype=w.vec3), CEN32: w.array(dtype=w.vec3),
               RAD32: w.array(dtype=w.float32), LEN32: w.array(dtype=w.float32), WC: w.array(dtype=w.int32),
               BO: w.array(dtype=w.vec3), BE: w.array(dtype=w.mat33), BLO: w.array(dtype=w.vec3), BHI: w.array(dtype=w.vec3),
               band: w.float64, f32: int, canon: int, opt: int, SIDX: w.array(dtype=w.int32), FPREV: w.array2d(dtype=w.int32), warm: int,
               TRP: w.array(dtype=w.int32), TRI: w.array(dtype=w.int32), ringmode: int, Q: w.array2d(dtype=w.vec3d)):
        """split kernel, part 1 (SGFAST_R12_SPLIT): thread = (start, point in PERM order: neighbouring threads = neighbouring points of
        the same start); the canonical face (FPREV) and its exact closest point Q -- the same expressions as k_icp, no accumulators."""
        tid = w.tid()
        s = tid // n
        j = PERM[tid - s * n]
        X = R[s] * src[j] + tv[s]
        x32 = w.vec3(w.float32(X[0]), w.float32(X[1]), w.float32(X[2]))
        Xq = w.vec3d(w.float64(x32[0]), w.float64(x32[1]), w.float64(x32[2]))
        dp = Xq - c0
        pr = w.vec3(w.float32(dp[0]), w.float32(dp[1]), w.float32(dp[2]))
        sg = SIDX[s]
        tp = FPREV[sg, j]
        maxd = w.float32(1.0e6)
        tfb = int(0)
        tk = int(-1)
        qp = w.vec3d()
        dpv = w.float64(0.0)
        if warm != 0 and tp >= 0:
            qp = tri_closest(Xq, V[Tri[tp, 0]], V[Tri[tp, 1]], V[Tri[tp, 2]])
            dpv = w.length(Xq - qp)
            if dpv < w.float64(1.0e5):
                maxd = w.float32(dpv * w.float64(1.0001) + w.float64(1.0e-3))
            tfb = tp
            if (opt & 8) != 0:
                tk = tp
        t = canon_face(mesh, x32, Xq, pr, V, Tri, TriW, VR, CEN, RAD, A32, AB32, AC32, CEN32, RAD32, LEN32, WC, BO, BE, BLO, BHI,
                       band, f32, canon, opt, maxd, tfb, tk, dpv, TRP, TRI, ringmode)
        FPREV[sg, j] = t
        reuse = int(0)
        if (opt & 16) != 0 and warm != 0 and tp >= 0 and t == tp:
            reuse = 1
        q = qp
        if reuse == 0:
            q = tri_closest(Xq, V[Tri[t, 0]], V[Tri[t, 1]], V[Tri[t, 2]])
        Q[s, j] = q

    @w.kernel
    def k_acc(src: w.array(dtype=w.vec3d), n: int, nchunk: int, chunk: int, m: int, R: w.array(dtype=w.mat33d),
              tv: w.array(dtype=w.vec3d), dmax: w.array(dtype=w.float64), V: w.array(dtype=w.vec3d), Tri: w.array2d(dtype=w.int32),
              NRM: w.array(dtype=w.vec3d), opt: int, kparam: w.float64, tau: w.float64, mode: int, SIDX: w.array(dtype=w.int32),
              FPREV: w.array2d(dtype=w.int32), Q: w.array2d(dtype=w.vec3d), PART: w.array2d(dtype=w.float64)):
        """split kernel, part 2: k_icp's accumulation, same (start, chunk) threads and point order, from k_face's faces and points."""
        tid = w.tid()
        s = tid // nchunk
        ch = tid - s * nchunk
        if (opt & 64) != 0:
            ch = tid // m
            s = tid - ch * m
        row = s * nchunk + ch
        Rs = R[s]
        ts = tv[s]
        dm = dmax[s]
        sg = SIDX[s]
        h00 = w.float64(0.0)
        h01 = w.float64(0.0)
        h02 = w.float64(0.0)
        h03 = w.float64(0.0)
        h04 = w.float64(0.0)
        h05 = w.float64(0.0)
        h11 = w.float64(0.0)
        h12 = w.float64(0.0)
        h13 = w.float64(0.0)
        h14 = w.float64(0.0)
        h15 = w.float64(0.0)
        h22 = w.float64(0.0)
        h23 = w.float64(0.0)
        h24 = w.float64(0.0)
        h25 = w.float64(0.0)
        h33 = w.float64(0.0)
        h34 = w.float64(0.0)
        h35 = w.float64(0.0)
        h44 = w.float64(0.0)
        h45 = w.float64(0.0)
        h55 = w.float64(0.0)
        g = w.spatial_vectord()
        e2 = w.float64(0.0)
        nval = int(0)
        j0 = ch * chunk
        j1 = w.min(j0 + chunk, n)
        for j in range(j0, j1):
            X = Rs * src[j] + ts
            t = FPREV[sg, j]
            q = Q[s, j]
            nrm = w.vec3d()
            if (opt & 32) != 0:
                nrm = NRM[t]
            else:
                a = V[Tri[t, 0]]
                b = V[Tri[t, 1]]
                c = V[Tri[t, 2]]
                nrm = w.normalize(w.cross(b - a, c - a))
            dvec = X - q
            dist = w.length(dvec)
            res = w.dot(dvec, nrm)
            if mode == 0:
                if dist < dm:
                    ar = w.abs(res)
                    wt = w.float64(0.0)
                    if ar <= kparam:
                        z = w.float64(1.0) - (ar / kparam) * (ar / kparam)
                        wt = z * z
                    cx = w.cross(X, nrm)
                    a0 = cx[0]
                    a1 = cx[1]
                    a2 = cx[2]
                    a3 = nrm[0]
                    a4 = nrm[1]
                    a5 = nrm[2]
                    h00 = h00 + wt * (a0 * a0)
                    h01 = h01 + wt * (a0 * a1)
                    h02 = h02 + wt * (a0 * a2)
                    h03 = h03 + wt * (a0 * a3)
                    h04 = h04 + wt * (a0 * a4)
                    h05 = h05 + wt * (a0 * a5)
                    h11 = h11 + wt * (a1 * a1)
                    h12 = h12 + wt * (a1 * a2)
                    h13 = h13 + wt * (a1 * a3)
                    h14 = h14 + wt * (a1 * a4)
                    h15 = h15 + wt * (a1 * a5)
                    h22 = h22 + wt * (a2 * a2)
                    h23 = h23 + wt * (a2 * a3)
                    h24 = h24 + wt * (a2 * a4)
                    h25 = h25 + wt * (a2 * a5)
                    h33 = h33 + wt * (a3 * a3)
                    h34 = h34 + wt * (a3 * a4)
                    h35 = h35 + wt * (a3 * a5)
                    h44 = h44 + wt * (a4 * a4)
                    h45 = h45 + wt * (a4 * a5)
                    h55 = h55 + wt * (a5 * a5)
                    av = w.spatial_vectord(a0, a1, a2, a3, a4, a5)
                    g = g + (-wt * res) * av
                    nval = nval + 1
                if (opt & 128) != 0:
                    if dist <= tau:
                        e2 = e2 + res * res
                    else:
                        e2 = e2 + tau * tau
            else:
                if dist <= tau:
                    e2 = e2 + res * res
                else:
                    e2 = e2 + tau * tau
        PART[row, 0] = h00
        PART[row, 1] = h01
        PART[row, 2] = h02
        PART[row, 3] = h03
        PART[row, 4] = h04
        PART[row, 5] = h05
        PART[row, 6] = h11
        PART[row, 7] = h12
        PART[row, 8] = h13
        PART[row, 9] = h14
        PART[row, 10] = h15
        PART[row, 11] = h22
        PART[row, 12] = h23
        PART[row, 13] = h24
        PART[row, 14] = h25
        PART[row, 15] = h33
        PART[row, 16] = h34
        PART[row, 17] = h35
        PART[row, 18] = h44
        PART[row, 19] = h45
        PART[row, 20] = h55
        for r in range(6):
            PART[row, 21 + r] = g[r]
        PART[row, 27] = e2
        PART[row, 28] = w.float64(nval)

    @w.kernel
    def k_red(PART: w.array2d(dtype=w.float64), nchunk: int, OUT: w.array2d(dtype=w.float64)):
        """thread (start, column): sum of the start's chunk partials in chunk order (deterministic)"""
        s, c = w.tid()
        acc = w.float64(0.0)
        for ch in range(nchunk):
            acc = acc + PART[s * nchunk + ch, c]
        OUT[s, c] = acc

    @w.func
    def bchk_one(Xq: w.vec3d, pr: w.vec3, u: int, thr: w.float64, V: w.array(dtype=w.vec3d), Tri: w.array2d(dtype=w.int32),
                 A32: w.array(dtype=w.vec3), AB32: w.array(dtype=w.vec3), AC32: w.array(dtype=w.vec3), CEN32: w.array(dtype=w.vec3),
                 RAD32: w.array(dtype=w.float32), LEN32: w.array(dtype=w.float32), WC: w.array(dtype=w.int32), BO: w.array(dtype=w.vec3),
                 BE: w.array(dtype=w.mat33), BLO: w.array(dtype=w.vec3), BHI: w.array(dtype=w.vec3), i: int,
                 CNT: w.array2d(dtype=w.int32), MX: w.array2d(dtype=w.float64)):
        """the float32 bounds of may_win (same expressions) against the exact distance of triangle u"""
        d = tdist(Xq, u, V, Tri)
        dc = w.length(pr - CEN32[u])
        b0 = w.float64(dc - RAD32[u] - (w.float32(1.0e-4) + w.float32(2.0e-5) * dc)) - d            # sphere, float32 compare
        b1 = w.float64(dc - RAD32[u]) - w.float64(1.0e-4) - w.float64(1.0e-5) * w.float64(dc) - d   # sphere, float64 compare
        CNT[i, 0] = CNT[i, 0] + 1
        MX[i, 0] = w.max(MX[i, 0], w.max(b0, b1))
        if b0 > w.float64(0.0) or b1 > w.float64(0.0):
            CNT[i, 1] = CNT[i, 1] + 1
        sph = int(1)
        if w.float64(dc - RAD32[u]) - w.float64(1.0e-4) - w.float64(1.0e-5) * w.float64(dc) > thr:
            sph = 0
        if WC[u] != 0:
            ap = pr - A32[u]
            d32 = tdist32(ap, AB32[u], AC32[u])
            m32 = w.float32(1.0e-4) + w.float32(1.0e-4) * (LEN32[u] + w.length(ap))
            c0 = w.float64(d32 - m32) - d
            c1 = w.float64(d32) - (w.float64(1.0e-4) + w.float64(1.0e-4) * w.float64(LEN32[u] + w.length(ap))) - d
            MX[i, 1] = w.max(MX[i, 1], w.max(c0, c1))
            if c0 > w.float64(0.0) or c1 > w.float64(0.0):
                CNT[i, 2] = CNT[i, 2] + 1
        else:
            CNT[i, 3] = CNT[i, 3] + 1
            ap = pr - BO[u]
            xb = BE[u] * ap
            lo = BLO[u]
            hi = BHI[u]
            dx = w.max(w.max(lo[0] - xb[0], xb[0] - hi[0]), w.float32(0.0))
            dy = w.max(w.max(lo[1] - xb[1], xb[1] - hi[1]), w.float32(0.0))
            dz = w.max(w.max(lo[2] - xb[2], xb[2] - hi[2]), w.float32(0.0))
            lb = w.sqrt(dx * dx + dy * dy + dz * dz)
            m32 = w.float32(1.0e-4) + w.float32(1.0e-4) * (LEN32[u] + w.length(ap))
            c0 = w.float64(lb - m32) - d
            c1 = w.float64(lb) - (w.float64(1.0e-4) + w.float64(1.0e-4) * w.float64(LEN32[u] + w.length(ap))) - d
            MX[i, 2] = w.max(MX[i, 2], w.max(c0, c1))
            if c0 > w.float64(0.0) or c1 > w.float64(0.0):
                CNT[i, 4] = CNT[i, 4] + 1
            if sph != 0 and thr >= w.float64(0.0):
                CNT[i, 5] = CNT[i, 5] + 1                       # sliver evaluated in float64 by v3 at this threshold
                if w.float64(lb) - (w.float64(1.0e-4) + w.float64(1.0e-4) * w.float64(LEN32[u] + w.length(ap))) <= thr:
                    CNT[i, 6] = CNT[i, 6] + 1                   # ... and still by v4 (box bound cannot prune it)
            MX[i, 3] = w.max(MX[i, 3], w.float64(lb) - d)       # box bound before margin minus exact distance (tightness)

    @w.kernel
    def k_bchk(X: w.array(dtype=w.vec3d), F: w.array(dtype=w.int32), c0: w.vec3d, band: w.float64, V: w.array(dtype=w.vec3d),
               Tri: w.array2d(dtype=w.int32), A32: w.array(dtype=w.vec3), AB32: w.array(dtype=w.vec3), AC32: w.array(dtype=w.vec3),
               CEN32: w.array(dtype=w.vec3), RAD32: w.array(dtype=w.float32), LEN32: w.array(dtype=w.float32), WC: w.array(dtype=w.int32),
               BO: w.array(dtype=w.vec3), BE: w.array(dtype=w.mat33), BLO: w.array(dtype=w.vec3), BHI: w.array(dtype=w.vec3),
               TRP: w.array(dtype=w.int32), TRI: w.array(dtype=w.int32), CNT: w.array2d(dtype=w.int32), MX: w.array2d(dtype=w.float64)):
        """per query: every triangle of the 2-ring of its face F: bound - margin <= exact distance (counts of violations), and how many
        sliver triangles of the 1-ring v3 / v4 evaluate in float64 at thr = d(F) + band"""
        i = w.tid()
        x = X[i]
        x32 = w.vec3(w.float32(x[0]), w.float32(x[1]), w.float32(x[2]))
        Xq = w.vec3d(w.float64(x32[0]), w.float64(x32[1]), w.float64(x32[2]))
        dp = Xq - c0
        pr = w.vec3(w.float32(dp[0]), w.float32(dp[1]), w.float32(dp[2]))
        f = F[i]
        thr = tdist(Xq, f, V, Tri) + band
        for k1 in range(TRP[f], TRP[f + 1]):
            u1 = TRI[k1]
            bchk_one(Xq, pr, u1, thr, V, Tri, A32, AB32, AC32, CEN32, RAD32, LEN32, WC, BO, BE, BLO, BHI, i, CNT, MX)
            for k2 in range(TRP[u1], TRP[u1 + 1]):
                bchk_one(Xq, pr, TRI[k2], w.float64(-1.0), V, Tri, A32, AB32, AC32, CEN32, RAD32, LEN32, WC, BO, BE, BLO, BHI, i, CNT, MX)

    @w.kernel
    def k_nchk(V: w.array(dtype=w.vec3d), Tri: w.array2d(dtype=w.int32), NRM: w.array(dtype=w.vec3d), out: w.array(dtype=w.int32)):
        t = w.tid()
        a = V[Tri[t, 0]]
        b = V[Tri[t, 1]]
        c = V[Tri[t, 2]]
        nrm = w.normalize(w.cross(b - a, c - a))
        o = NRM[t]
        if nrm[0] != o[0] or nrm[1] != o[1] or nrm[2] != o[2]:
            out[t] = 1

    _K.update(k_icp=k_icp, k_canon=k_canon, k_red=k_red, k_nrm=k_nrm, k_bchk=k_bchk, k_nchk=k_nchk, k_face=k_face, k_acc=k_acc, w=w)
    return _K


def _mesh_dev(scene):
    """static per-body device data (cached on the scene: the resident server uploads once)."""
    if getattr(scene, "_r12dev", None) is not None:
        return scene._r12dev
    from sgfast.r15a import gpu
    w = _kernels()["w"]
    dev = gpu.DEV
    V, T = np.asarray(scene.V, np.float64), np.asarray(scene.T, np.int64)
    c0 = V[np.unique(T)].mean(0)
    A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    ab, ac = B - A, C - A
    cr = np.cross(ab, ac)
    kappa = (ab * ab).sum(1) * (ac * ac).sum(1) / np.maximum((cr * cr).sum(1), 1e-300)
    L = np.sqrt(np.maximum.reduce([(ab * ab).sum(1), (ac * ac).sum(1), ((C - B) ** 2).sum(1)]))
    cen, rad = scene.spheres
    f3 = lambda a: w.array(np.ascontiguousarray(a, np.float32), dtype=w.vec3, device=dev)   # noqa: E731
    trp, tri = ring_csr(np.asarray(scene.adj[2]), np.asarray(scene.adj[3]))
    bo, be, blo, bhi = tri_boxes(V, T, c0)
    scene._r12dev = dict(
        c0=c0, n_wc=int((kappa <= KAPPA_MAX).sum()),
        V=w.array(V, dtype=w.vec3d, device=dev), Tri=w.array(T.astype(np.int32), dtype=w.int32, device=dev),
        TriW=w.array(np.ascontiguousarray(scene.adj[2], np.int32), dtype=w.int32, device=dev),
        VR=w.array(np.ascontiguousarray(scene.adj[3], np.int32), dtype=w.int32, device=dev),
        CEN=w.array(cen, dtype=w.vec3d, device=dev), RAD=w.array(rad, dtype=w.float64, device=dev),
        A32=f3(A - c0), AB32=f3(ab), AC32=f3(ac), CEN32=f3(cen - c0),
        RAD32=w.array(np.nextafter(rad.astype(np.float32), np.float32(np.inf)), dtype=w.float32, device=dev),
        LEN32=w.array(L.astype(np.float32), dtype=w.float32, device=dev),
        WC=w.array((kappa <= KAPPA_MAX).astype(np.int32), dtype=w.int32, device=dev),
        TRP=w.array(trp, dtype=w.int32, device=dev), TRI=w.array(tri, dtype=w.int32, device=dev), ring_max=int(np.diff(trp).max()),
        BO=f3(bo), BE=w.array(np.ascontiguousarray(be, np.float32), dtype=w.mat33, device=dev), BLO=f3(blo), BHI=f3(bhi))
    d = scene._r12dev
    d["NRM"] = w.zeros(len(T), dtype=w.vec3d, device=dev)
    w.launch(_kernels()["k_nrm"], dim=len(T), inputs=[d["V"], d["Tri"]], outputs=[d["NRM"]], device=dev)
    w.synchronize_device(dev)      # uploads + normal table (device's current stream) complete before any body stream reads them
    return d


def tri_boxes(V, T, c0, slack=1e-9, norm_tol=1e-6):
    """per triangle a float32 box that contains it, in body-centred coordinates: rows of BE = frame (e1 along the longest edge,
    e3 = normal made orthogonal to e1, e2 = e3 x e1), BO = float32 origin (first vertex of the longest edge), BLO / BHI = min / max of
    the vertices' coordinates E (v - BO) computed in float64 with the float32 frame and origin as given, rounded outward (+- slack, then
    one float32 step), so the box {x: BLO <= BE (x - BO) <= BHI} contains the triangle's vertices and hence the triangle, whatever the
    frame. As a DISTANCE bound (dist(p, box) >= |clamp residual of BE (p - BO)| / ||BE||_2) it also needs ||BE||_2 ~ 1: checked per
    triangle (float32 rows orthonormal to ~1e-7; measured max 5.1e-8 on the 5 body meshes); a triangle failing ||BE||_2 <= 1 + norm_tol
    gets an unbounded box (never prunes: sphere test only)."""
    P = [V[T[:, k]] - c0 for k in range(3)]
    E = [P[1] - P[0], P[2] - P[1], P[0] - P[2]]
    L2 = np.stack([(e * e).sum(1) for e in E], 1)
    k = L2.argmax(1)                                                   # longest edge P[k] -> P[k+1]
    idx = np.arange(len(T))
    Ps = np.stack(P, 1)                                                 # (n, 3 vertices, 3)
    p0 = Ps[idx, k]
    p1 = Ps[idx, (k + 1) % 3]
    p2 = Ps[idx, (k + 2) % 3]
    e1 = p1 - p0
    e1 /= np.maximum(np.linalg.norm(e1, axis=1), 1e-300)[:, None]
    e3 = np.cross(p1 - p0, p2 - p0)
    e3 -= (e3 * e1).sum(1)[:, None] * e1                               # Gram-Schmidt: exactly orthogonal up to rounding
    n3 = np.linalg.norm(e3, axis=1)
    e3 = np.where(n3[:, None] > 0, e3 / np.maximum(n3, 1e-300)[:, None], 0.0)
    e2 = np.cross(e3, e1)
    n2 = np.linalg.norm(e2, axis=1)
    e2 = np.where(n2[:, None] > 0, e2 / np.maximum(n2, 1e-300)[:, None], 0.0)
    BE = np.stack([e1, e2, e3], 1).astype(np.float32)                  # (n, 3, 3) rows
    BO = p0.astype(np.float32)
    rel = Ps - BO.astype(np.float64)[:, None, :]                        # (n, 3, 3) vertices relative to the float32 origin
    C = np.einsum("nij,nvj->nvi", BE.astype(np.float64), rel)          # (n, vertex, axis)
    lo = (C.min(1) - slack).astype(np.float32)
    hi = (C.max(1) + slack).astype(np.float32)
    lo = np.nextafter(lo, np.float32(-np.inf))
    hi = np.nextafter(hi, np.float32(np.inf))
    bad = np.linalg.norm(BE.astype(np.float64), ord=2, axis=(1, 2)) > 1.0 + norm_tol
    lo[bad], hi[bad] = -np.inf, np.inf
    return BO, BE, lo, hi


def morton_order(P, bits=10):
    """permutation of the points P (n,3) by their 3-D Morton code on a 2^bits grid over the bounding box (stable for equal codes)."""
    P = np.asarray(P, np.float64)
    lo, hi = P.min(0), P.max(0)
    g = np.floor((P - lo) / np.maximum(hi - lo, 1e-12) * ((1 << bits) - 1) + 0.5).astype(np.int64)
    code = np.zeros(len(P), np.int64)
    for b in range(bits):
        for a in range(3):
            code |= ((g[:, a] >> b) & 1) << (3 * b + a)
    return np.argsort(code, kind="stable")


def ring_csr(TriW, VR, block=20000):
    """per triangle: sorted unique triangles sharing a (welded) vertex with it, itself excluded (CSR int32 ptr, idx)."""
    nT = len(TriW)
    cnt = np.zeros(nT, np.int64)
    parts = []
    for a in range(0, nT, block):
        b = min(nT, a + block)
        R = VR[TriW[a:b]].reshape(b - a, -1).astype(np.int64)            # (m, 3K), -1 padded
        R = np.where(R < 0, np.iinfo(np.int64).max, R)
        R[R == np.arange(a, b)[:, None]] = np.iinfo(np.int64).max         # drop the triangle itself
        R.sort(1)
        dup = np.zeros_like(R, bool)
        dup[:, 1:] = R[:, 1:] == R[:, :-1]
        R[dup] = np.iinfo(np.int64).max
        R.sort(1)
        keep = R != np.iinfo(np.int64).max
        cnt[a:b] = keep.sum(1)
        parts.append(R[keep])                                              # row-major: rows stay in order, ids ascending per row
    ptr = np.zeros(nT + 1, np.int64)
    np.cumsum(cnt, out=ptr[1:])
    return ptr.astype(np.int32), np.concatenate(parts).astype(np.int32)


def opt_bits(box=None, twophase=None, diet=None, cmaj=None):
    """kernel option bits from the env switches (or the given values)"""
    box = BOX if box is None else box
    twophase = TWOPHASE if twophase is None else twophase
    diet = DIET if diet is None else diet
    cmaj = CMAJ if cmaj is None else cmaj
    return ((OPT_BOX if box else 0) | (OPT_2PH if twophase else 0) | (OPT_F32C if diet & 1 else 0) | (OPT_RBD if diet & 2 else 0)
            | (OPT_RQ if diet & 4 else 0) | (OPT_NRM if diet & 8 else 0) | (OPT_CMAJ if cmaj else 0))


class BodyGPU:
    """one body's device data: the scene's static mesh arrays + this capture's dev points and preallocated launch buffers."""

    def __init__(self, scene, src, nmax=None, stream=None):
        from sgfast.r15a import gpu
        w = _kernels()["w"]
        dev = gpu.DEV
        self.scene = scene
        self.m = _mesh_dev(scene)
        self.mesh = scene.gm.mesh.id
        self.n = len(src)
        self.src_np = np.asarray(src, np.float64)
        self.mu = self.src_np.mean(0)
        self.S = (self.src_np.T @ self.src_np) / self.n
        self.src = w.array(self.src_np, dtype=w.vec3d, device=dev)
        self.chunk = CHUNK
        self.nchunk = (self.n + CHUNK - 1) // CHUNK
        nmax = nmax or 19
        self.nmax = nmax
        self.R = w.empty(nmax, dtype=w.mat33d, device=dev)
        self.tv = w.empty(nmax, dtype=w.vec3d, device=dev)
        self.dm = w.empty(nmax, dtype=w.float64, device=dev)
        self.PART = w.empty((nmax * self.nchunk, NCOL), dtype=w.float64, device=dev)
        self.OUT = w.empty((nmax, NCOL), dtype=w.float64, device=dev)
        self.SIDX = w.empty(nmax, dtype=w.int32, device=dev)
        self.FPREV = w.full((nmax, self.n), -1, dtype=w.int32, device=dev)
        if SPLIT:
            self.Q = w.empty((nmax, self.n), dtype=w.vec3d, device=dev)
            perm = morton_order(self.src_np) if MORTON else np.arange(self.n)
            self.PERM = w.array(perm.astype(np.int32), dtype=w.int32, device=dev)
        pinned = dev != "cpu"
        self.h_R = w.empty(nmax, dtype=w.mat33d, device="cpu", pinned=pinned)
        self.h_tv = w.empty(nmax, dtype=w.vec3d, device="cpu", pinned=pinned)
        self.h_dm = w.empty(nmax, dtype=w.float64, device="cpu", pinned=pinned)
        self.h_sidx = w.empty(nmax, dtype=w.int32, device="cpu", pinned=pinned)
        self.h_out = w.empty((nmax, NCOL), dtype=w.float64, device="cpu", pinned=pinned)
        self.stream = stream
        self.opt = opt_bits()
        self.prof = dict(k_icp_s=0.0, k_red_s=0.0, d2h_s=0.0, queries=0) if not SPLIT else \
            dict(k_face_s=0.0, k_acc_s=0.0, k_red_s=0.0, d2h_s=0.0, queries=0)

    def launch(self, Rs, ts, dms, band, mode, kparam=0.3, tau=0.3, sidx=None, obj0=False):
        """enqueue one iteration for len(Rs) starts (asynchronous on self.stream); fetch() returns its sums."""
        from sgfast.r15a import gpu
        K = _kernels()
        w = K["w"]
        dev = gpu.DEV
        m = len(Rs)
        self.m_last = m
        self.h_R.numpy()[:m] = Rs
        self.h_tv.numpy()[:m] = ts
        self.h_dm.numpy()[:m] = dms
        self.h_sidx.numpy()[:m] = np.arange(m) if sidx is None else sidx
        kw = dict(stream=self.stream) if self.stream is not None else {}
        w.copy(self.R, self.h_R, count=m, **kw)            # pinned host -> device, ordered on this body's stream
        w.copy(self.tv, self.h_tv, count=m, **kw)
        w.copy(self.dm, self.h_dm, count=m, **kw)
        w.copy(self.SIDX, self.h_sidx, count=m, **kw)
        d = self.m
        if PROFILE:
            w.synchronize_device(dev)
            tp0 = time.perf_counter()
        opt = self.opt | (OPT_OBJ0 if obj0 else 0)
        if SPLIT:
            w.launch(K["k_face"], dim=m * self.n,
                     inputs=[self.mesh, self.src, self.n, self.PERM, self.R, self.tv, w.vec3d(*d["c0"]), d["V"], d["Tri"], d["TriW"],
                             d["VR"], d["CEN"], d["RAD"], d["A32"], d["AB32"], d["AC32"], d["CEN32"], d["RAD32"], d["LEN32"], d["WC"],
                             d["BO"], d["BE"], d["BLO"], d["BHI"], float(band), F32, CANON, opt, self.SIDX, self.FPREV, WARM, d["TRP"],
                             d["TRI"], RING],
                     outputs=[self.Q], device=dev, **kw)
            if PROFILE:
                w.synchronize_device(dev)
                tpf = time.perf_counter()
                self.prof["k_face_s"] += tpf - tp0
                tp0 = tpf
            w.launch(K["k_acc"], dim=m * self.nchunk,
                     inputs=[self.src, self.n, self.nchunk, self.chunk, m, self.R, self.tv, self.dm, d["V"], d["Tri"], d["NRM"], opt,
                             float(kparam), float(tau), int(mode), self.SIDX, self.FPREV, self.Q],
                     outputs=[self.PART], device=dev, **kw)
        else:
            w.launch(K["k_icp"], dim=m * self.nchunk,
                     inputs=[self.mesh, self.src, self.n, self.nchunk, self.chunk, m, self.R, self.tv, self.dm, w.vec3d(*d["c0"]), d["V"],
                             d["Tri"], d["TriW"], d["VR"], d["CEN"], d["RAD"], d["A32"], d["AB32"], d["AC32"], d["CEN32"], d["RAD32"],
                             d["LEN32"], d["WC"], d["BO"], d["BE"], d["BLO"], d["BHI"], d["NRM"], float(band), F32, CANON,
                             opt, float(kparam), float(tau), int(mode), self.SIDX, self.FPREV, WARM, d["TRP"], d["TRI"], RING],
                     outputs=[self.PART], device=dev, **kw)
        if PROFILE:
            w.synchronize_device(dev)
            tp1 = time.perf_counter()
        w.launch(K["k_red"], dim=(m, NCOL), inputs=[self.PART, self.nchunk], outputs=[self.OUT], device=dev, **kw)
        if PROFILE:
            w.synchronize_device(dev)
            tp2 = time.perf_counter()
        w.copy(self.h_out, self.OUT, count=m * NCOL, **kw)
        if PROFILE:
            w.synchronize_device(dev)
            tp3 = time.perf_counter()
            pr = self.prof
            pr["k_acc_s" if SPLIT else "k_icp_s"] += tp1 - tp0
            pr["k_red_s"] += tp2 - tp1
            pr["d2h_s"] += tp3 - tp2
            pr["queries"] += m * self.n

    def fetch(self):
        """after synchronization: (H (m,6,6), g (m,6), objective sums (m,), counts (m,))"""
        m = self.m_last
        o = self.h_out.numpy()[:m].copy()
        H = np.zeros((m, 6, 6))
        H[:, _IU[0], _IU[1]] = o[:, :21]
        H[:, _IU[1], _IU[0]] = o[:, :21]
        return H, o[:, 21:27], o[:, 27], o[:, 28].astype(np.int64)


def _se3(xi):
    from scipy.spatial.transform import Rotation
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(xi[:3]).as_matrix()
    T[:3, 3] = xi[3:]
    return T


class _State:
    """SG's icp() bookkeeping for all starts of one body."""

    def __init__(self, B, starts, sched, abandon="off"):
        self.B, self.sched = B, sched
        self.keys = [k for k, _ in starts]
        ns = len(starts)
        self.T = np.array([np.asarray(T0, np.float64).copy() for _, T0 in starts])
        self.si = np.zeros(ns, int)
        self.it_stage = np.zeros(ns, int)
        self.small = np.zeros(ns, int)
        self.conv = np.zeros(ns, bool)
        self.done = np.zeros(ns, bool)
        self.iters = np.zeros(ns, int)
        self.n_launch = 0
        self.act = None
        self.pending = False
        self.abandon = abandon
        self.obj = np.full(ns, np.nan)          # selection objective at each start's latest launch pose (abandon != off)
        self.fbest = np.inf                     # lowest such objective among starts that finished converged
        self.would = [None] * ns                # first would-abandon event per start (round, stage, iterations in stage, obj / fbest)
        self.t_launch = self.t_step = 0.0       # host seconds spent enqueueing launches / in SG's icp step (profiling the host side)

    def launch(self, band, kparam, tau):
        t0 = time.perf_counter()
        self._launch(band, kparam, tau)
        self.t_launch += time.perf_counter() - t0

    def _launch(self, band, kparam, tau):
        self.act = np.nonzero(~self.done)[0]
        dms = np.array([self.sched[self.si[i]][0] for i in self.act])
        self.B.launch(self.T[self.act, :3, :3], self.T[self.act, :3, 3], dms, band, 0, kparam, tau, sidx=self.act,
                      obj0=self.abandon != "off")
        self.n_launch += 1
        self.pending = True

    def step(self, conv_disp, conv_window):
        t0 = time.perf_counter()
        self._step(conv_disp, conv_window)
        self.t_step += time.perf_counter() - t0

    def _step(self, conv_disp, conv_window):
        B, sched = self.B, self.sched
        H, g, E, _ = B.fetch()
        self.pending = False
        if HOSTB:          # one stacked solve / from_rotvec: the same LAPACK call and the same per-row formulas as per start
            from scipy.spatial.transform import Rotation
            XI = np.linalg.solve(H + 1e-12 * np.eye(6), g[..., None])[..., 0]
            RM = Rotation.from_rotvec(XI[:, :3]).as_matrix()
        for jj, i in enumerate(self.act):
            if HOSTB:
                dT = np.eye(4)
                dT[:3, :3] = RM[jj]
                dT[:3, 3] = XI[jj, 3:]
            else:
                xi = np.linalg.solve(H[jj] + 1e-12 * np.eye(6), g[jj])
                dT = _se3(xi)
            Rm, tm = self.T[i, :3, :3], self.T[i, :3, 3]
            m1 = Rm @ B.mu + tm                                   # mean of X
            S2 = Rm @ B.S @ Rm.T + np.outer(Rm @ B.mu, tm) + np.outer(tm, Rm @ B.mu) + np.outer(tm, tm)   # mean of X X^T
            M = dT[:3, :3] - np.eye(3)
            dt = dT[:3, 3]
            disp = float(np.sqrt(max(0.0, np.trace(M.T @ M @ S2) + 2.0 * dt @ (M @ m1) + dt @ dt)))
            si0, it0 = self.si[i], self.it_stage[i]
            self.T[i] = dT @ self.T[i]
            self.iters[i] += 1
            if not np.isfinite(self.T[i]).all():    # SG's b3 k9/k10 run into NaN poses: SG keeps iterating NaNs, never converges
                self.conv[i] = False
                self.done[i] = True
                continue
            self.it_stage[i] += 1
            self.small[i] = self.small[i] + 1 if disp < conv_disp else 0
            if self.small[i] >= conv_window:
                self.conv[i] = True
                stage_end = True
            else:
                stage_end = self.it_stage[i] >= sched[self.si[i]][1]
            if stage_end:
                if self.si[i] + 1 < len(sched):
                    self.si[i] += 1
                    self.it_stage[i] = 0
                    self.small[i] = 0
                    self.conv[i] = False
                else:
                    self.done[i] = True
            if self.abandon != "off":
                self.obj[i] = E[jj] / B.n
                if self.done[i] and self.conv[i]:
                    self.fbest = min(self.fbest, self.obj[i])
                elif not self.done[i] and self.would[i] is None and np.isfinite(self.fbest):
                    for st, nit, fac in AB_RULES:
                        if si0 == st and it0 >= nit and self.obj[i] > fac * self.fbest:
                            self.would[i] = dict(round=self.n_launch, stage=int(si0), it=int(it0), ratio=float(self.obj[i] / self.fbest))
                            if self.abandon == "on":
                                self.conv[i] = False
                                self.done[i] = True
                            break


def run_bodies(jobs, sched, band=1e-4, conv_disp=1e-3, conv_window=5, kparam=0.3, tau=0.3, log=None, streams=None, abandon=None,
               on_done=None, priority=None):
    """SG's icp() for all starts of several bodies, interleaved on the device (one CUDA stream each). jobs: list of (key, scene, src,
    starts=[(k, T0), ...]). OVERLAP (CUDA, streams): every body waits only for its own stream, steps and relaunches at once (the others
    keep the device busy meanwhile); otherwise rounds: all launch, one device synchronization, all step. Per body the launches and
    their results are the same either way. abandon: off | shadow | on (default env SGFAST_R12_ABANDON): a live start whose objective at
    its launch pose exceeds 1.25 x (stage 3, >= 10 iterations in the stage) or 1.5 x (stage 2, >= 40) the lowest objective of the
    body's starts that finished converged is logged (shadow) or dropped as not converged (on).
    on_done(key, results): called as soon as a body's results are final (with OVERLAP: right after its own last launch, while the other
    bodies still run; else at the end, in job order). priority: {key: CUDA stream priority} (-1 = high; e.g. the body whose R15 is
    longest first); scheduling only, the results do not depend on it.
    Returns {key: [dict(k, T, obj, conv, iterations, abandon), ...]}."""
    from sgfast.r15a import gpu
    w = _kernels()["w"]
    cuda = gpu.DEV != "cpu"
    abandon = ABANDON if abandon is None else abandon
    if streams is None:
        streams = cuda and os.environ.get("SGFAST_R12_STREAMS", "1") != "0"     # one CUDA stream per body (0: default stream)
    overlap = bool(OVERLAP and cuda and streams and not PROFILE)
    t0 = time.time()
    st = {}
    priority = priority or {}
    for key, scene, src, starts in jobs:
        B = BodyGPU(scene, src, nmax=len(starts), stream=w.Stream(gpu.DEV, priority=int(priority.get(key, 0))) if streams else None)
        st[key] = _State(B, starts, sched, abandon)
    if cuda:
        w.synchronize_device(gpu.DEV)  # buffers set up on the device's current stream (FPREV = -1, src) before the body streams start
    t_up = time.time() - t0
    t_wait = 0.0
    rounds = 0
    out = {}
    t_done = {}

    def final_launch(s):                    # selection objective at the end poses (mode 1), all starts
        ns = len(s.keys)
        s.B.launch(s.T[:, :3, :3], s.T[:, :3, 3], np.full(ns, 1e30), band, 1, kparam, tau)
        s.final = True
        s.pending = True

    def collect(key, s):
        _, _, E, _ = s.B.fetch()
        obj = E / s.B.n
        out[key] = [dict(k=k, T=s.T[i].copy(), obj=float(obj[i]), conv=bool(s.conv[i]), iterations=int(s.iters[i]), abandon=s.would[i])
                    for i, k in enumerate(s.keys)]
        t_done[key] = time.time() - t0
        if on_done:
            on_done(key, out[key])

    for s in st.values():
        s.final = False
    first = {k for k in st if int(priority.get(k, 0)) < 0} if FIRST else set()
    held = [k for k in st if first and k not in first]          # FIRST: started once every high-priority body is collected
    if overlap:
        # every body whose stream has finished is stepped and relaunched at once (priority order first), so a fast or high-priority
        # body runs ahead of the others; when none is ready, poll (stream query) instead of blocking on one body in a fixed order
        order = sorted(st, key=lambda k: (int(priority.get(k, 0)), list(st).index(k)))
        for k in order:
            if k not in held:
                st[k].launch(band, kparam, tau)
        while any(s.pending for s in st.values()) or held:
            if held and all(k in out for k in first):
                for k in held:
                    st[k].launch(band, kparam, tau)
                held = []
                continue
            ready = [k for k in order if st[k].pending and st[k].B.stream.is_complete]
            if not ready:
                tw = time.time()
                while not ready:
                    time.sleep(1e-4)
                    ready = [k for k in order if st[k].pending and st[k].B.stream.is_complete]
                t_wait += time.time() - tw
            for key in ready:
                s = st[key]
                w.synchronize_stream(s.B.stream)          # complete already; also orders the host after the stream's copies
                if s.final:
                    s.pending = False
                    collect(key, s)
                    continue
                s.step(conv_disp, conv_window)
                if not s.done.all():
                    s.launch(band, kparam, tau)
                else:
                    final_launch(s)
        rounds = max(s.n_launch for s in st.values())
    else:
        while True:
            live = [s for k, s in st.items() if not s.done.all() and k not in held]
            if not live and held:
                for k in first:                  # FIRST: collect the high-priority bodies before the others start
                    final_launch(st[k])
                    w.synchronize_device(gpu.DEV) if cuda else None
                    st[k].pending = False
                    collect(k, st[k])
                held = []
                continue
            if not live:
                break
            for s in live:
                s.launch(band, kparam, tau)
            tw = time.time()
            w.synchronize_device(gpu.DEV) if cuda else None
            t_wait += time.time() - tw
            for s in live:
                s.step(conv_disp, conv_window)
            rounds += 1
        for k, s in st.items():
            if k not in out:
                final_launch(s)
        w.synchronize_device(gpu.DEV) if cuda else None
        for key, s in st.items():
            if key not in out:
                s.pending = False
                collect(key, s)
    ab = []
    for key, s in st.items():
        if abandon != "off":
            rs = out[key]
            ok = [r for r in rs if r["conv"]] or rs
            pick = min(ok, key=lambda r: r["obj"])["k"]
            wl = [r for r in rs if r["abandon"]]
            ab.append(f"{key}: {len(wl)} [" + " ".join(f"k{r['k']}@s{r['abandon']['stage']}i{r['abandon']['it']}x{r['abandon']['ratio']:.2f}"
                                                        for r in wl) + f"] pick k{pick}" + (" ABANDONED" if any(r["k"] == pick for r in wl) else ""))
    if log:
        log(f"[gpu_r12] {len(st)} bodies interleaved: {rounds} rounds, {time.time() - t0:.2f} s (setup {t_up:.2f}, waiting on the device "
            f"{t_wait:.2f}); per body (starts x pts, launches, start-iterations, converged): "
            + "; ".join(f"{k}: {len(s.keys)}x{s.B.n}, {s.n_launch}, {s.iters.sum()}, {int(s.conv.sum())}" for k, s in st.items())
            + f"; chunk {CHUNK} f32 {F32} canon {CANON} warm {WARM} ring {RING} box {BOX} 2ph {TWOPHASE} diet {DIET} split {SPLIT}"
            + (f" morton {MORTON}" if SPLIT else "") + " map "
            + ("cm" if CMAJ else "pm") + f" hostb {HOSTB} overlap {int(overlap)} streams {bool(streams)} bvh "
            + os.environ.get("SGFAST_R12_BVH", "sah")
            + "; done at " + ", ".join(f"{k} {v:.2f} s" for k, v in t_done.items())
            + "; host launch / step s " + ", ".join(f"{k} {s.t_launch:.2f} / {s.t_step:.2f}" for k, s in st.items())
            + (f"; priority {priority}" + (" first" if first else "") if priority else "")
            + (f"; abandon {abandon}: " + "; ".join(ab) if abandon != "off" else "")
            + ("; profile " + "; ".join(f"{k}: " + ", ".join(f"{a} {v:.3f}" if isinstance(v, float) else f"{a} {v}" for a, v in s.B.prof.items())
                                         for k, s in st.items()) if PROFILE else ""))
    return out


def run_body(scene, src, starts, sched, band=1e-4, conv_disp=1e-3, conv_window=5, kparam=0.3, tau=0.3, log=None):
    """one body (see run_bodies)."""
    return run_bodies([(0, scene, src, starts)], sched, band, conv_disp, conv_window, kparam, tau, log)[0]


def canon(scene, X, band=1e-4, f32=None, canon_=None, ringmode=None, opt=None):
    """canonical face ids of points X (n,3) on a body scene (test hook; the same canon_face as k_icp). opt: kernel option bits
    (default opt_bits() from the env)."""
    from sgfast.r15a import gpu
    K = _kernels()
    w = K["w"]
    d = _mesh_dev(scene)
    Xd = w.array(np.ascontiguousarray(X, np.float64), dtype=w.vec3d, device=gpu.DEV)
    out = w.zeros(len(X), dtype=w.int32, device=gpu.DEV)
    w.launch(K["k_canon"], dim=len(X), inputs=[scene.gm.mesh.id, Xd, w.vec3d(*d["c0"]), d["V"], d["Tri"], d["TriW"], d["VR"], d["CEN"],
                                                d["RAD"], d["A32"], d["AB32"], d["AC32"], d["CEN32"], d["RAD32"], d["LEN32"], d["WC"],
                                                d["BO"], d["BE"], d["BLO"], d["BHI"],
                                                float(band), F32 if f32 is None else int(f32), CANON if canon_ is None else int(canon_),
                                                opt_bits() if opt is None else int(opt), d["TRP"], d["TRI"],
                                                RING if ringmode is None else int(ringmode)],
             outputs=[out], device=gpu.DEV)
    return out.numpy().astype(np.int64)


def bound_check(scene, X, F, band=1e-4):
    """test hook: the float32 filter bounds vs exact distances on the 2-rings of faces F (k_bchk) and the normal table vs the in-kernel
    normal. Returns dict of totals."""
    from sgfast.r15a import gpu
    K = _kernels()
    w = K["w"]
    d = _mesh_dev(scene)
    dev = gpu.DEV
    n = len(X)
    CNT = w.zeros((n, 7), dtype=w.int32, device=dev)
    MX = w.full((n, 4), -1e30, dtype=w.float64, device=dev)
    w.launch(K["k_bchk"], dim=n, inputs=[w.array(np.ascontiguousarray(X, np.float64), dtype=w.vec3d, device=dev),
                                         w.array(np.asarray(F, np.int32), dtype=w.int32, device=dev), w.vec3d(*d["c0"]), float(band),
                                         d["V"], d["Tri"], d["A32"], d["AB32"], d["AC32"], d["CEN32"], d["RAD32"], d["LEN32"], d["WC"],
                                         d["BO"], d["BE"], d["BLO"], d["BHI"], d["TRP"], d["TRI"]], outputs=[CNT, MX], device=dev)
    nT = d["Tri"].shape[0]
    bad = w.zeros(nT, dtype=w.int32, device=dev)
    w.launch(K["k_nchk"], dim=nT, inputs=[d["V"], d["Tri"], d["NRM"]], outputs=[bad], device=dev)
    c = CNT.numpy().sum(0)
    mx = MX.numpy().max(0)
    return dict(pairs=int(c[0]), sphere_viol=int(c[1]), wc_viol=int(c[2]), sliver_pairs=int(c[3]), box_viol=int(c[4]),
                sliver_f64_v3=int(c[5]), sliver_f64_v4=int(c[6]), max_sphere=float(mx[0]), max_wc=float(mx[1]), max_box=float(mx[2]),
                max_box_raw=float(mx[3]), nrm_mismatch=int(bad.numpy().sum()), queries=n)
