# -*- coding: utf-8 -*-
"""부품을 평면으로 잘라 단면 프로파일을 면별로 출력.  python xsec.py <part> <axis 0|1|2> <value> [ymin]"""
import numpy as np, json, sys, os
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # path_generator/work
z = np.load(os.path.join(W, 'brep_mesh_jig.npz'))
VP, VF, TRI, FA = z['VP'].astype(np.float64), z['VF'], z['TRI'], z['face_area']
meta = json.load(open(os.path.join(W, 'brep_meta_jig.json'), encoding='utf-8'))
part, ax, val = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
ymin = float(sys.argv[4]) if len(sys.argv) > 4 else -1e9
NF = len(FA)
pm = np.array([meta[str(i)]['part'] == part for i in range(NF)])
tf = VF[TRI[:, 0]]; T = TRI[pm[tf]]; tfp = tf[pm[tf]]
A, B, C = VP[T[:, 0]], VP[T[:, 1]], VP[T[:, 2]]
cr = np.cross(B - A, C - A); tn = cr / np.maximum(np.linalg.norm(cr, axis=1, keepdims=True), 1e-12)
d = np.stack([A[:, ax], B[:, ax], C[:, ax]], 1) - val
cross = (d.min(1) < 0) & (d.max(1) > 0)
o = [k for k in range(3) if k != ax]          # 남는 두 축
rows = {}
for t in np.flatnonzero(cross):
    P = [A[t], B[t], C[t]]; pts = []
    for i in range(3):
        p, q = P[i], P[(i + 1) % 3]; dp, dq = p[ax] - val, q[ax] - val
        if dp * dq < 0:
            s = dp / (dp - dq); pts.append(p + s * (q - p))
    if len(pts) == 2:
        f = int(tfp[t]); r = rows.setdefault(f, dict(pts=[], n=np.zeros(3), L=0.0))
        r['pts'] += pts; L = np.linalg.norm(pts[0] - pts[1]); r['L'] += L; r['n'] += tn[t] * L
names = 'xyz'
out = []
for f, r in rows.items():
    P = np.array(r['pts']); n = r['n'] / max(np.linalg.norm(r['n']), 1e-12)
    if P[:, 1].max() < ymin: continue
    out.append((P[:, o[0]].mean(), f, meta[str(f)]['type'], r['L'], P[:, o[0]].min(), P[:, o[0]].max(), P[:, 1].min(), P[:, 1].max(), n))
out.sort()
print('section %s=%.2f of %s : %d faces  (cols: face type len | %s-range | y-range | normal)' % (names[ax], val, part, len(out), names[o[0]]))
for c, f, ty, L, a0, a1, y0, y1, n in out:
    print(' face %4d %-9s len %5.2f | %s [%8.3f,%8.3f] | y [%7.3f,%7.3f] | n (%5.2f,%5.2f,%5.2f)' % (f, ty, L, names[o[0]], a0, a1, y0, y1, n[0], n[1], n[2]))
