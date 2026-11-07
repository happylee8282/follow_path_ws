# -*- coding: utf-8 -*-
"""BRep 삼각메시 -> 합성 포인트 클라우드(PCD) + 면 라벨(assign npz)

스캔 PCD 가 없는 모델(지그 등)용. 면별 삼각형 위에 면적 비례로 균일 샘플링하므로
라벨은 정의상 100% 정확하고 면까지의 거리는 0 이다.
점은 면(face) 순서로 정렬되어 저장되며, 메모리는 점 수와 무관하게 청크 단위로만 쓴다.

  python mesh_pcd.py <brep_mesh.npz> <out.pcd> <out_assign.npz>
  env: SPACING=점 간격 mm (기본 0.2)   SEED=난수 시드 (기본 0)   CHUNK=청크당 점 수 (기본 2,000,000)
       EXCLUDE=뺄 부품 이름, 쉼표로 (예: MAGNET_3X5). 면 번호는 그대로이고 그 부품 면에만 점이 없다
       META=부품 이름을 읽을 면 메타 JSON (기본: brep_mesh_<tag>.npz 옆의 brep_meta_<tag>.json)

점 수 ≈ 총 면적 / SPACING²  (0.2mm: 25 pts/mm², 0.1mm: 100 pts/mm², 0.05mm: 400 pts/mm²)
"""
import os, sys, time, json
import numpy as np

MESH, OUTPCD, OUTASSIGN = sys.argv[1:4]
SP = float(os.environ.get('SPACING', 0.2))
CHUNK = int(os.environ.get('CHUNK', 2_000_000))
EXCLUDE = [s.strip() for s in os.environ.get('EXCLUDE', '').split(',') if s.strip()]
rng = np.random.default_rng(int(os.environ.get('SEED', 0)))
t0 = time.time()

z = np.load(MESH)
VP, VN, VF, TRI = z['VP'].astype(np.float64), z['VN'].astype(np.float64), z['VF'], z['TRI']
NF = len(z['face_area'])
tf = VF[TRI[:, 0]]
if EXCLUDE:
    meta_fn = os.environ.get('META') or os.path.join(
        os.path.dirname(MESH), os.path.basename(MESH).replace('brep_mesh_', 'brep_meta_').replace('.npz', '.json'))
    meta = json.load(open(meta_fn, encoding='utf-8'))
    part = np.array([meta[str(i)]['part'] for i in range(NF)])
    missing = sorted(set(EXCLUDE) - set(part))
    if missing:
        raise SystemExit('EXCLUDE 의 부품이 %s 에 없다: %s (있는 부품: %s)' % (meta_fn, missing, sorted(set(part))))
    drop = np.isin(part, EXCLUDE)
    keep = ~drop[tf]
    print('[pcd] exclude %s: faces %d, tris %d' % (','.join(EXCLUDE), drop.sum(), (~keep).sum()), flush=True)
    TRI, tf = TRI[keep], tf[keep]
# 면 순서로 삼각형 정렬 -> 출력 점도 면 순서가 된다 (export 가 빠르고 라벨 블록이 연속)
order = np.argsort(tf, kind='stable')
TRI, tf = TRI[order], tf[order]
A, B, C = VP[TRI[:, 0]], VP[TRI[:, 1]], VP[TRI[:, 2]]
cr = np.cross(B - A, C - A)
area = 0.5 * np.linalg.norm(cr, axis=1)

# 삼각형별 점 수: 면적/간격² 을 확률 반올림
x = area / (SP * SP)
n = np.floor(x).astype(np.int64)
n += (rng.random(len(x)) < (x - n)).astype(np.int64)
# 점이 하나도 안 생긴 면에는 가장 큰 삼각형에 1점 보장
got = np.zeros(NF, np.int64); np.add.at(got, tf, n)
for fi in np.flatnonzero(got == 0):
    ts = np.flatnonzero(tf == fi)
    if len(ts): n[ts[np.argmax(area[ts])]] = 1
tot = int(n.sum())
print('[pcd] tris %d  spacing %g mm  -> points %s  (%.0f pts/mm², area %.0f mm²)'
      % (len(TRI), SP, format(tot, ','), 1 / (SP * SP), area.sum()), flush=True)

hdr = ('# .PCD v0.7 - Point Cloud Data file format\n'
       '# synthetic: sampled from STP triangulation (%s), spacing %g mm%s\n'
       'VERSION 0.7\nFIELDS x y z normal_x normal_y normal_z\nSIZE 4 4 4 4 4 4\n'
       'TYPE F F F F F F\nCOUNT 1 1 1 1 1 1\nWIDTH %d\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\n'
       'POINTS %d\nDATA binary\n') % (os.path.basename(MESH), SP,
                                     ', excluded parts: ' + ','.join(EXCLUDE) if EXCLUDE else '', tot, tot)

# 청크 경계: 누적 점 수가 CHUNK 를 넘을 때마다 자른다
cum = np.cumsum(n)
cuts = np.searchsorted(cum, np.arange(CHUNK, tot, CHUNK), side='right')
bounds = np.r_[0, cuts, len(TRI)]
labels = np.empty(tot, np.int16)
written = 0
with open(OUTPCD, 'wb') as f:
    f.write(hdr.encode('ascii'))
    for t_a, t_b in zip(bounds[:-1], bounds[1:]):
        nn = n[t_a:t_b]; m = int(nn.sum())
        if m == 0: continue
        ti = np.repeat(np.arange(t_a, t_b), nn)
        r1 = np.sqrt(rng.random(m)); r2 = rng.random(m)
        w0 = 1.0 - r1; w1 = r1 * (1.0 - r2); w2 = r1 * r2
        P = w0[:, None] * A[ti] + w1[:, None] * B[ti] + w2[:, None] * C[ti]
        N = w0[:, None] * VN[TRI[ti, 0]] + w1[:, None] * VN[TRI[ti, 1]] + w2[:, None] * VN[TRI[ti, 2]]
        ln = np.linalg.norm(N, axis=1, keepdims=True)
        bad = ln[:, 0] < 1e-9                   # 정점 법선이 상쇄된 곳은 삼각형 법선으로
        if bad.any():
            fn = cr[ti[bad]]; N[bad] = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
            ln = np.linalg.norm(N, axis=1, keepdims=True)
        N /= np.maximum(ln, 1e-12)
        f.write(np.hstack([P, N]).astype('<f4').tobytes())
        labels[written:written + m] = tf[ti]
        written += m
        print('[pcd]   %s / %s  %.0fs' % (format(written, ','), format(tot, ','), time.time() - t0), flush=True)
assert written == tot
count = np.bincount(labels.astype(np.int64), minlength=NF).astype(np.int32)
np.savez_compressed(OUTASSIGN, labels=labels, dist=np.zeros(tot, np.float32), count=count)
print('[pcd] wrote', OUTPCD, '%.1f MB' % (os.path.getsize(OUTPCD) / 1e6), '|', OUTASSIGN,
      '| faces with points %d/%d' % ((count > 0).sum(), NF), '| %.1fs' % (time.time() - t0), flush=True)
