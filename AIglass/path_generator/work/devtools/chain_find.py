# -*- coding: utf-8 -*-
"""시드 면에서 «공유 에지 + 이면각 한계»로 번져 나가는 연속면 체인을 찾는다.
   python chain_find.py <seed face> [max dihedral deg=25] [max face width mm=1.2]"""
import numpy as np, json, sys, os
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # path_generator/work
z = np.load(os.path.join(W, 'brep_mesh_jig.npz'))
VP, VF, TRI, FA = z['VP'].astype(np.float64), z['VF'], z['TRI'], z['face_area']
meta = json.load(open(os.path.join(W, 'brep_meta_jig.json'), encoding='utf-8'))
NF = len(FA)
seed = int(sys.argv[1]); DMAX = float(sys.argv[2]) if len(sys.argv) > 2 else 25.0
WMAX = float(sys.argv[3]) if len(sys.argv) > 3 else 1.2
key = np.round(VP / 2e-3).astype(np.int64)
_, wid = np.unique(key, axis=0, return_inverse=True); wid = wid.ravel()
T = wid[TRI]; tf = VF[TRI[:, 0]]
A, B, C = VP[TRI[:, 0]], VP[TRI[:, 1]], VP[TRI[:, 2]]
cr = np.cross(B - A, C - A); tn = cr / np.maximum(np.linalg.norm(cr, axis=1, keepdims=True), 1e-12)
E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); Ef = np.concatenate([tf, tf, tf])
Et = np.concatenate([np.arange(len(T))] * 3)
Ev = np.concatenate([TRI[:, [0, 1]], TRI[:, [1, 2]], TRI[:, [2, 0]]])
Es = np.sort(E, axis=1); ek = Es[:, 0] * (wid.max() + 1) + Es[:, 1]
order = np.argsort(ek, kind='stable'); eks = ek[order]
st = np.flatnonzero(np.r_[True, eks[1:] != eks[:-1]]); en = np.r_[st[1:], len(eks)]
elen = np.linalg.norm(VP[Ev[:, 0]] - VP[Ev[:, 1]], axis=1)
per = np.zeros(NF); adj = {}
for a, b in zip(st, en):
    idx = order[a:b]; fs = Ef[idx]
    uf = np.unique(fs)
    if len(idx) == 1: per[fs[0]] += elen[idx[0]]; continue
    if len(uf) < 2: continue
    for i in idx:
        for j in idx:
            if Ef[i] >= Ef[j]: continue
            ang = np.degrees(np.arccos(np.clip(np.dot(tn[Et[i]], tn[Et[j]]), -1, 1)))
            d = adj.setdefault((int(Ef[i]), int(Ef[j])), [0.0, 0.0]); d[0] += elen[i]; d[1] = max(d[1], ang)
    for f in uf: per[f] += elen[idx[0]]
nb = {}
for (f, g), (L, ang) in adj.items():
    nb.setdefault(f, []).append((g, L, ang)); nb.setdefault(g, []).append((f, L, ang))
width = 2 * FA / np.maximum(per, 1e-9)
fnm = np.zeros((NF,3)); np.add.at(fnm, tf, cr*0.5); fnu = fnm[:,1]/np.maximum(np.linalg.norm(fnm,axis=1),1e-12)
rej = []
seen = {seed}; stk = [seed]
while stk:
    u = stk.pop()
    for g, L, ang in nb.get(u, []):
        if g in seen: continue
        if ang > DMAX or width[g] > WMAX:
            if fnu[g] > 0.5: rej.append((u, g, round(float(ang),1), round(float(width[g]),2), round(float(L),2), meta[str(g)]['type'], [round(v,1) for v in meta[str(g)]['center']]))
            continue
        seen.add(g); stk.append(g)
c = sorted(seen)
P = VP[np.isin(VF, c)]; lo, hi = P.min(0), P.max(0)
print('seed %d (%s): chain %d faces  area %.1f mm2  mean width %.2f  length~%.0f mm  bbox x[%.1f,%.1f] y[%.1f,%.1f] z[%.1f,%.1f]'
      % (seed, meta[str(seed)]['part'], len(c), FA[c].sum(), np.average(width[c], weights=FA[c]), FA[c].sum() / np.average(width[c], weights=FA[c]),
         lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]))
ws = width[c]
print('  width percentiles (by face): min %.2f  p25 %.2f  med %.2f  p75 %.2f  max %.2f' % (ws.min(), np.percentile(ws, 25), np.median(ws), np.percentile(ws, 75), ws.max()))
print('IDS=' + ','.join(map(str, c)))

print('rejected up-facing neighbours (from, to, max dihedral, width, shared len, type, center):')
for r in rej: print('  ', r)
