# -*- coding: utf-8 -*-
"""Assign every PCD point to the exact STP BRep face (nearest triangle + normal agreement)."""
import numpy as np, time, sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pcdseg import read_pcd, log

MESH = sys.argv[1]; PCD = sys.argv[2]; OUT = sys.argv[3]
CELL = float(os.environ.get('CELL', 0.6))
MAXE = float(os.environ.get('MAXE', 1.8))     # subdivide triangles longer than this
LAM  = float(os.environ.get('LAM', 0.02))     # normal-mismatch penalty (mm^2)
CHUNK= int(os.environ.get('CHUNK', 120000))

t0 = time.time()
m = np.load(MESH)
VP = m['VP'].astype(np.float64); VN = m['VN'].astype(np.float64)
VF = m['VF']; TRI = m['TRI'].astype(np.int64)
log('mesh verts', len(VP), 'tris', len(TRI))

# ---- subdivide long triangles (keeps grid buckets small) ----
def subdivide(VP, VN, VF, TRI, maxe):
    for it in range(12):
        A, B, C = VP[TRI[:,0]], VP[TRI[:,1]], VP[TRI[:,2]]
        e = np.stack([np.linalg.norm(B-A,axis=1), np.linalg.norm(C-B,axis=1),
                      np.linalg.norm(A-C,axis=1)], 1)
        long = e.max(1) > maxe
        if not long.any(): break
        idx = np.flatnonzero(long)
        which = e[idx].argmax(1)
        i0 = TRI[idx, which]; i1 = TRI[idx, (which+1) % 3]; i2 = TRI[idx, (which+2) % 3]
        newP = 0.5*(VP[i0]+VP[i1]); newN = VN[i0]+VN[i1]
        newN /= np.maximum(np.linalg.norm(newN,axis=1,keepdims=True),1e-20)
        base = len(VP)
        VP = np.concatenate([VP, newP]); VN = np.concatenate([VN, newN])
        VF = np.concatenate([VF, VF[i0]])
        mid = np.arange(base, base+len(idx))
        t1 = np.stack([i0, mid, i2], 1); t2 = np.stack([mid, i1, i2], 1)
        TRI = np.concatenate([np.delete(TRI, idx, axis=0), t1, t2])
    return VP, VN, VF, TRI

VP, VN, VF, TRI = subdivide(VP, VN, VF, TRI, MAXE)
log('after subdivide: verts', len(VP), 'tris', len(TRI), round(time.time()-t0,1))

A = VP[TRI[:,0]]; B = VP[TRI[:,1]]; C = VP[TRI[:,2]]
FN = np.cross(B-A, C-A); FN /= np.maximum(np.linalg.norm(FN,axis=1,keepdims=True),1e-20)
TFACE = VF[TRI[:,0]].astype(np.int32)

org = np.minimum(VP.min(0), 0) - 2.0
tmin = np.minimum(np.minimum(A,B),C); tmax = np.maximum(np.maximum(A,B),C)
lo = np.floor((tmin-org)/CELL).astype(np.int64)
hi = np.floor((tmax-org)/CELL).astype(np.int64)
dims = (np.floor((VP.max(0)-org)/CELL)+3).astype(np.int64)
span = hi-lo+1
ncell_per = span.prod(1)
log('grid dims', dims, 'insertions', int(ncell_per.sum()))
rep = np.repeat(np.arange(len(TRI)), ncell_per)
offs = np.arange(ncell_per.sum()) - np.repeat(np.r_[0, np.cumsum(ncell_per)[:-1]], ncell_per)
sx, sy, sz = span[rep,0], span[rep,1], span[rep,2]
cz = offs % sz; t = offs // sz
cy = t % sy; cx = t // sy
ci = lo[rep,0]+cx; cj = lo[rep,1]+cy; ck = lo[rep,2]+cz
ckey = (ci*dims[1]+cj)*dims[2]+ck
o = np.argsort(ckey, kind='stable')
ckey_s = ckey[o]; tri_s = rep[o].astype(np.int32)
cstart = np.flatnonzero(np.r_[True, ckey_s[1:]!=ckey_s[:-1]])
cell_keys = ckey_s[cstart]
cell_end = np.r_[cstart[1:], len(ckey_s)]
del ckey, o, rep, offs, ci, cj, ck, cx, cy, cz, t, sx, sy, sz
log('grid built, cells', len(cell_keys), round(time.time()-t0,1))

def closest_dist2(P, a, b, c):
    ab = b-a; ac = c-a; ap = P-a
    d1 = np.einsum('ij,ij->i', ab, ap); d2 = np.einsum('ij,ij->i', ac, ap)
    bp = P-b; d3 = np.einsum('ij,ij->i', ab, bp); d4 = np.einsum('ij,ij->i', ac, bp)
    cp = P-c; d5 = np.einsum('ij,ij->i', ab, cp); d6 = np.einsum('ij,ij->i', ac, cp)
    va = d3*d6 - d5*d4; vb = d5*d2 - d1*d6; vc = d1*d4 - d3*d2
    denom = va+vb+vc
    safe = np.abs(denom) > 1e-20
    inv = np.where(safe, 1.0/np.where(safe, denom, 1.0), 0.0)
    v = vb*inv; w = vc*inv
    q = a + ab*v[:,None] + ac*w[:,None]
    # region overrides
    mA = (d1<=0)&(d2<=0);                     q = np.where(mA[:,None], a, q)
    mB = (d3>=0)&(d4<=d3);                    q = np.where(mB[:,None], b, q)
    mC = (d6>=0)&(d5<=d6);                    q = np.where(mC[:,None], c, q)
    mAB = (vc<=0)&(d1>=0)&(d3<=0)&~mA&~mB
    tt = np.where(np.abs(d1-d3)>1e-20, d1/np.where(np.abs(d1-d3)>1e-20,d1-d3,1.0), 0.0)
    q = np.where(mAB[:,None], a+ab*np.clip(tt,0,1)[:,None], q)
    mAC = (vb<=0)&(d2>=0)&(d6<=0)&~mA&~mC
    tt = np.where(np.abs(d2-d6)>1e-20, d2/np.where(np.abs(d2-d6)>1e-20,d2-d6,1.0), 0.0)
    q = np.where(mAC[:,None], a+ac*np.clip(tt,0,1)[:,None], q)
    mBC = (va<=0)&((d4-d3)>=0)&((d5-d6)>=0)&~mB&~mC
    den = (d4-d3)+(d5-d6)
    tt = np.where(np.abs(den)>1e-20, (d4-d3)/np.where(np.abs(den)>1e-20,den,1.0), 0.0)
    q = np.where(mBC[:,None], b+(c-b)*np.clip(tt,0,1)[:,None], q)
    d = P-q
    return np.einsum('ij,ij->i', d, d)

arr, fields = read_pcd(PCD)
n = arr.shape[0]
LAB = OUT + '.lab.i16'
DST = OUT + '.dst.f32'
CUR = OUT + '.cursor'
if not os.path.exists(LAB):
    np.memmap(LAB, dtype=np.int16, mode='w+', shape=(n,)).flush()
    np.memmap(DST, dtype=np.float32, mode='w+', shape=(n,)).flush()
    open(CUR, 'w').write('0')
cur = int(open(CUR).read().strip())
labels = np.memmap(LAB, dtype=np.int16, mode='r+', shape=(n,))
dbest = np.memmap(DST, dtype=np.float32, mode='r+', shape=(n,))
log('points', n, 'resume from', cur)
BUDGET = float(os.environ.get('BUDGET', 34))
NB = np.array([(i,j,k) for i in (-1,0,1) for j in (-1,0,1) for k in (-1,0,1)], np.int64)
nmiss = 0
tstart = time.time()
while cur < n:
    if time.time() - tstart > BUDGET:
        break
    s0 = cur; e = min(n, s0 + CHUNK)
    blk = np.asarray(arr[s0:e], dtype=np.float64)
    P = blk[:, :3]; NP_ = blk[:, 3:6]
    pc = np.floor((P-org)/CELL).astype(np.int64)
    pkey = (pc[:,0]*dims[1]+pc[:,1])*dims[2]+pc[:,2]
    idx = np.clip(np.searchsorted(cell_keys, pkey), 0, len(cell_keys)-1)
    hit = cell_keys[idx] == pkey
    cnt = np.where(hit, cell_end[idx]-cstart[idx], 0).astype(np.int64)
    miss = np.flatnonzero(cnt == 0)
    extra_pt = []; extra_tri = []
    if len(miss):
        nmiss += len(miss)
        for d in NB:
            k2 = ((pc[miss,0]+d[0])*dims[1]+(pc[miss,1]+d[1]))*dims[2]+(pc[miss,2]+d[2])
            j2 = np.clip(np.searchsorted(cell_keys, k2), 0, len(cell_keys)-1)
            h2 = cell_keys[j2] == k2
            if not h2.any(): continue
            mm = miss[h2]; j3 = j2[h2]
            c3 = (cell_end[j3]-cstart[j3]).astype(np.int64)
            if c3.sum() == 0: continue
            wi = np.arange(c3.sum()) - np.repeat(np.cumsum(c3)-c3, c3)
            extra_pt.append(np.repeat(mm, c3))
            extra_tri.append(tri_s[np.repeat(cstart[j3], c3) + wi])
    pidx = np.repeat(np.arange(e-s0), cnt)
    if cnt.sum():
        wi = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt)-cnt, cnt)
        segs = tri_s[np.repeat(cstart[idx], cnt) + wi]
    else:
        segs = np.empty(0, np.int32)
    if extra_pt:
        pidx = np.concatenate([pidx]+extra_pt); segs = np.concatenate([segs]+extra_tri)
    lb = np.full(e-s0, -1, np.int16); db = np.full(e-s0, 1e9, np.float32)
    if len(pidx):
        d2 = closest_dist2(P[pidx], A[segs], B[segs], C[segs])
        dot = np.einsum('ij,ij->i', NP_[pidx], FN[segs])
        score = d2 + LAM*(1.0-dot)
        o2 = np.lexsort((score, pidx))
        ps = pidx[o2]
        first = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]])
        bp = ps[first]; bt = segs[o2][first]
        lb[bp] = TFACE[bt].astype(np.int16)
        db[bp] = np.sqrt(d2[o2][first]).astype(np.float32)
    labels[s0:e] = lb; dbest[s0:e] = db
    cur = e
labels.flush(); dbest.flush()
open(CUR, 'w').write(str(cur))
log('progress %d/%d (%.1f%%) miss %d  %.1fs' % (cur, n, 100.0*cur/n, nmiss, time.time()-t0))
if cur >= n:
    lab = np.asarray(labels); dd = np.asarray(dbest)
    ok = lab >= 0
    log('DONE. unassigned', int((~ok).sum()))
    log('dist to surface: mean %.5f p99 %.5f max %.5f mm' % (
        dd[ok].mean(), np.percentile(dd[ok],99), dd[ok].max()))
    cf = np.bincount(lab[ok].astype(np.int64), minlength=1397)
    log('faces with points', int((cf>0).sum()), '/1397  empty', int((cf==0).sum()))
    nz = cf[cf>0]
    log('pts/face min %d med %d max %d' % (nz.min(), int(np.median(nz)), cf.max()))
    np.savez_compressed(OUT, labels=lab, dist=dd, count=cf.astype(np.int32))
    log('saved', OUT)
