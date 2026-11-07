# -*- coding: utf-8 -*-
"""선택한 면들의 포인트를 원본 해상도로 추출한다.

사용법:
  python export_faces.py selected_faces.json                    # PCD·라벨은 JSON 에 적힌 것을 쓴다
  python export_faces.py selected_faces.json --ids 12,300,451   # JSON 없이 ID 직접 지정
  python export_faces.py selected_faces.json --split            # 면별로 파일 분리
  python export_faces.py selected_faces.json --format csv       # pcd | csv | xyz
  python export_faces.py selected_faces.json --pcd <다른 PCD> --labels <다른 라벨 npz>
"""
import numpy as np, json, sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pcdseg import read_pcd

W = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('selection', nargs='?', help='대시보드에서 내려받은 selected_faces.json')
ap.add_argument('--ids', default='', help='쉼표로 구분한 면 ID (selection 대신)')
ap.add_argument('--pcd', default=None)
ap.add_argument('--labels', default=None, help='면 라벨 npz (기본: JSON의 labels 항목, 없으면 assign_jig005.npz)')
ap.add_argument('--out', default='exported')
ap.add_argument('--split', action='store_true', help='면별로 개별 파일 생성')
ap.add_argument('--format', default='pcd', choices=['pcd', 'csv', 'xyz'])
a = ap.parse_args()

j = None
if a.selection:
    j = json.load(open(a.selection, encoding='utf-8'))
if a.ids:
    ids = [int(x) for x in a.ids.split(',') if x.strip()]
else:
    if j is None: ap.error('selection JSON 또는 --ids 가 필요합니다')
    ids = j['selected_face_ids']
# 대시보드가 JSON에 적어 둔 PCD/라벨 파일명을 기본값으로 쓴다 (지그처럼 다른 모델도 옵션 없이 동작)
if a.labels is None:
    a.labels = os.path.join(W, j['labels']) if (j and j.get('labels')) else os.path.join(W, 'assign_jig005.npz')
if not a.pcd and j and j.get('source'):
    for base in (os.path.dirname(W), W):
        cand = os.path.join(base, 'pcd', j['source'])
        if os.path.exists(cand): a.pcd = cand; break
    else:   # 대시보드가 쓴 PCD 가 이 PC 에 없다 (0.05mm PCD 는 1.1GB 라 저장소에 없음) — 다른 PCD 로 대신하지 않는다
        raise SystemExit('대시보드가 쓴 PCD(%s)가 path_generator/pcd 에 없습니다.\n'
                         '0.05mm PCD 는 path_generator/README_STP_PCD.md «0.05mm PCD» 의 두 줄로 만들거나, --pcd/--labels 로 다른 PCD 를 지정하세요.'
                         % j['source'])
print('면 %d개: %s%s' % (len(ids), ids[:20], ' ...' if len(ids) > 20 else ''))

d = np.load(a.labels)
labels = d['labels']
pcd = a.pcd or os.environ.get('PCD')
if not pcd:
    import glob
    cands = []
    for base in (os.path.dirname(W), W, os.path.dirname(os.path.dirname(W))):
        cands += sorted(glob.glob(os.path.join(base, 'pcd', '*.pcd')))
        cands += sorted(glob.glob(os.path.join(base, '*.pcd')))
    pref = [c for c in cands if '0.050' in os.path.basename(c)] or cands
    if not pref:
        raise SystemExit('PCD 파일을 찾지 못했습니다. --pcd 로 경로를 지정하세요.')
    pcd = pref[0]
print('PCD:', pcd)
arr, fields = read_pcd(pcd)
if arr.shape[0] != len(labels):
    raise SystemExit('포인트 수(%d)와 라벨 수(%d)가 다릅니다. --labels 를 확인하세요.'
                     % (arr.shape[0], len(labels)))

def write(path, P, N):
    if a.format == 'pcd':
        hdr = ('# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n'
               'FIELDS x y z normal_x normal_y normal_z\nSIZE 4 4 4 4 4 4\n'
               'TYPE F F F F F F\nCOUNT 1 1 1 1 1 1\n'
               'WIDTH %d\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS %d\nDATA binary\n' % (len(P), len(P)))
        with open(path, 'wb') as f:
            f.write(hdr.encode('ascii'))
            np.concatenate([P, N], 1).astype('<f4').tofile(f)
    elif a.format == 'csv':
        with open(path, 'w') as f:
            f.write('x,y,z,nx,ny,nz\n')
            np.savetxt(f, np.concatenate([P, N], 1), fmt='%.6f', delimiter=',')
    else:
        np.savetxt(path, P, fmt='%.6f')
    print('  ->', path, len(P), 'pts')

ext = {'pcd': '.pcd', 'csv': '.csv', 'xyz': '.xyz'}[a.format]
if a.split:
    os.makedirs(a.out, exist_ok=True)
    for i in ids:
        m = np.flatnonzero(labels == i)
        if len(m) == 0: print('  face %d: 포인트 없음' % i); continue
        blk = np.asarray(arr[m])
        write(os.path.join(a.out, 'face_%04d%s' % (i, ext)), blk[:, :3], blk[:, 3:6])
else:
    m = np.flatnonzero(np.isin(labels, np.asarray(ids, np.int16)))
    if len(m) == 0: raise SystemExit('선택한 면에 포인트가 없습니다.')
    blk = np.asarray(arr[m])
    write(a.out + ext, blk[:, :3], blk[:, 3:6])
    lab = labels[m]
    np.savetxt(a.out + '_face_id.txt', lab, fmt='%d')
    print('  면 ID 목록 ->', a.out + '_face_id.txt')
