# -*- coding: utf-8 -*-
"""보정 모드 비교 — 휨 모델(bend) · 경로 이웃(path) · 면 보간(surface) · 강체만(rigid). scan_correct.py --dump 로 남긴 정합 결과로 돌린다.

  python3 -s error_compensator/scan_correct.py --scan … --path … --dump d185139.npz      # 스캔마다 한 번 (정합 약 40초)
  python3 -s error_compensator/bend_eval.py d185139.npz d184424.npz … --pair d184424 d185139 [--sweep]

가리기 시험 — 실측이 있는 경로 자리 둘레(반경 --hide 3mm)의 실측을 지우고(카메라 그늘 흉내) 각 모드가 그 자리 높이(법선 방향 보정량)를 얼마나 맞히는지:
  구간  경로를 따라 10mm 토막을 4번에 나눠 가림 (긴 경로 중간의 그늘)
  라벨  홀수·짝수 라벨의 실측을 통째로 가림 (label 1·2·5·7 처럼 경로 하나에 실측이 하나도 없는 경우)
  정답 = 실측을 다 썼을 때 잰 자기 측정 h_raw — 그것도 스캔 잡음이 있다 (같은 배치 두 스캔 차이 중앙 0.04mm, 2026-10-29)
        «긴 파장» 정답 = 그 h_raw 를 경로를 따라 σ --truth-sigma(5mm) 로 매끈하게 한 것 — h_raw 변동의 대부분은 3mm 안에서 바뀌는
        짧은 파장(같은 배치에서 반복됨: 모서리 근처 카메라 효과나 국소 형상 차이로 보임)이고, 휨·들뜸은 긴 파장이라 이것으로 따로 잰다
반복성 — 같은 배치를 두 번 찍은 스캔 쌍(--pair)에서 최종 보정 경로점이 얼마나 같은지 (자기 측정이 없는 점 포함)
--sweep: bend 의 격자 간격·휨 벌점·성분을 바꿔 가며 가리기 시험 (고를 값 찾기)
"""
import os, sys, json, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import scanreg as sr

ap = argparse.ArgumentParser(description='보정 모드 비교 (가리기 시험·반복성)')
ap.add_argument('dumps', nargs='+', help='scan_correct.py --dump 결과 .npz')
ap.add_argument('--path', default=None, help='경로 CSV (기본: dump 에 적힌 것)')
ap.add_argument('--pair', nargs=2, action='append', default=[], metavar=('A', 'B'), help='같은 배치 스캔 쌍 (dump 파일 이름 앞부분)')
ap.add_argument('--hide', type=float, default=3.0, help='가릴 반경 mm')
ap.add_argument('--block', type=float, default=10.0, help='구간 가리기 토막 길이 mm')
ap.add_argument('--sweep', action='store_true', help='bend 설정을 바꿔 가며')
ap.add_argument('--truth-sigma', type=float, default=5.0, help='«긴 파장» 정답: h_raw 를 경로를 따라 이 σ(mm)로 매끈하게')
ap.add_argument('--json', default=None, help='결과를 이 파일로')
ap.add_argument('--no-holdout', action='store_true', help='가리기 시험 없이 반복성만 (빠름)')
args = ap.parse_args()

cad = sr.load_cad(os.path.join(ROOT, 'path_generator', 'pcd', 'BONDING_FIXING_JIG_1015_mesh_0.1mm_no_magnet.pcd'),
                  os.path.join(ROOT, 'path_generator', 'work', 'assign_jig1015_01_nomag.npz'),
                  os.path.join(ROOT, 'path_generator', 'work', 'brep_meta_jig1015_lin025.json'))


def load(fn):
    z = np.load(fn, allow_pickle=False)
    M = [sr.IDENT if idn else sr.from_mat(m) for m, idn in zip(z['M'], z['M_ident'])]
    res = dict(r=z['r'].astype(float), zone=z['zone'].astype(np.int32), face=z['face'], n=z['n'].astype(float), ok=z['ok'])
    return dict(name=os.path.basename(fn).rsplit('.', 1)[0], X=z['X'].astype(float), res=res, M=M, path=str(z['path']))


MODES = [dict(name='rigid', local=False, mode='path'), dict(name='path', mode='path'), dict(name='surface', mode='surface'),
         dict(name='bend', mode='bend', bend=dict(detail=False)), dict(name='bend_local', mode='bend', bend=dict(detail=True))]
if args.sweep:
    MODES = [dict(name='rigid', local=False, mode='path'), dict(name='path', mode='path'), dict(name='surface', mode='surface')] + [
        dict(name='bend_%s_%g_%g%s' % (c, sp_, sm, '' if de else '_field'), mode='bend', bend=dict(spacing=sp_, smooth=sm, comps=c, detail=de))
        for c in ('z', 'xyz') for sp_ in (6.0, 10.0, 15.0) for sm in (0.1, 1.0, 10.0) for de in (False,)] + [
        dict(name='bend_z_10_1', mode='bend', bend=dict(spacing=10.0, smooth=1.0, comps='z', detail=True))]


def run(d, path, m, keep=None):
    cor = sr.correct_path(cad, path, d['M'], d['X'], d['res'], local=m.get('local', True), mode=m['mode'], bend=m.get('bend'), keep=keep)
    P1 = cor['P0'] + cor['rigid']
    return cor, np.einsum('ij,ij->i', cor['P'] - P1, cor['N'])      # 법선 방향 보정량 (강체 뒤)


def holdouts(d, path, base):
    """[(이름, 가릴 경로점 마스크)] — 구간 4번 + 라벨 2번. 가린 자리 둘레 실측을 지우는 keep 도 함께."""
    P1 = base['P0'] + base['rigid']
    disp, lab = path['disp'], path['label']
    s = sr.arc_s(P1, lab, disp)
    blk = np.full(len(P1), -1)
    b0 = 0
    for L in np.unique(lab):
        idx = np.flatnonzero((lab == L) & disp)
        if not len(idx): continue
        blk[idx] = b0 + np.floor(s[idx] / args.block).astype(int)
        b0 = blk[idx].max() + 1
    out = [('구간%d' % r, disp & (blk >= 0) & (blk % 4 == r)) for r in range(4)]
    out += [('라벨%s' % ('홀' if r else '짝'), disp & (lab % 2 == r)) for r in (1, 0)]
    tree = sr.cKDTree(d['X'])
    res = []
    for nm, hm in out:
        gone = np.zeros(len(d['X']), bool)
        for lst in tree.query_ball_point(P1[hm], args.hide):
            gone[lst] = True
        res.append((nm, hm, ~gone))
    return res


def stats(e):
    e = np.asarray(e)
    e = e[np.isfinite(e)]
    if not len(e): return dict(n=0)
    a = np.abs(e)
    return dict(n=int(len(e)), bias=float(e.mean()), med=float(np.median(a)), p95=float(np.percentile(a, 95)), rmse=float(np.sqrt((e ** 2).mean())))


D = [load(f) for f in args.dumps]
paths = {}
report = dict(holdout={}, pairs={})
for d in D:
    pfn = args.path or d['path']
    path = paths.setdefault(pfn, sr.read_path_csv(pfn))
    base, _ = run(d, path, MODES[1])
    truth, own = base['h_raw'], np.isfinite(base['h_raw'])
    # 긴 파장 정답: 경로마다 자기 측정을 σ 로 가우시안 평균 (주변 자기 측정 가중이 모자라면 NaN)
    P1b, disp_, lab_ = base['P0'] + base['rigid'], path['disp'], path['label']
    s_ = sr.arc_s(P1b, lab_, disp_)
    truth_s = np.full(len(truth), np.nan)
    for L in np.unique(lab_):
        idx = np.flatnonzero((lab_ == L) & disp_)
        if not len(idx): continue
        K = np.exp(-0.5 * ((s_[idx][:, None] - s_[idx][None, :]) / args.truth_sigma) ** 2) * own[idx][None, :]
        W = K.sum(1)
        v = (K @ np.nan_to_num(truth[idx])) / np.maximum(W, 1e-9)
        truth_s[idx] = np.where(W > 2.0, v, np.nan)
    sr.log('%s: 자기 측정 %d / 토출 %d 점' % (d['name'], int((own & path['disp']).sum()), int(path['disp'].sum())))
    for nm, hm, keep in ([] if args.no_holdout else holdouts(d, path, base)):
        tgt = hm & own
        for m in MODES:
            _, pn = run(d, path, m, keep)
            kind = nm[:2]
            report['holdout'].setdefault(m['name'], {}).setdefault(kind, []).extend((pn[tgt] - truth[tgt]).tolist())
            report['holdout'][m['name']].setdefault(kind + '긴', []).extend((pn[tgt] - truth_s[tgt]).tolist())
    d['full'] = {m['name']: run(d, path, m)[0]['P'] for m in MODES}
    d['own'] = own & path['disp']
    d['disp'] = path['disp']

print('\n가리기 시험 — 가린 자리의 법선 방향 보정량 − 정답, mm  (|차| 중앙 / 95%, bias = 평균 차)')
print('%-26s %-24s %-24s %-24s %-24s' % ('모드', '구간 · 자기측정', '구간 · 긴 파장', '라벨 · 자기측정', '라벨 · 긴 파장'))
summ = {}
for name, kinds in report['holdout'].items():
    ss = [stats(kinds.get(k, [])) for k in ('구간', '구간긴', '라벨', '라벨긴')]
    summ[name] = dict(segment=ss[0], segment_long=ss[1], label=ss[2], label_long=ss[3])
    f = lambda s: '%.3f / %.3f  %+.3f' % (s['med'], s['p95'], s['bias']) if s['n'] else '-'
    print('%-26s %-24s %-24s %-24s %-24s' % (name, *[f(x) for x in ss]))
report['holdout_summary'] = summ

for a, b in args.pair:
    da = next(d for d in D if d['name'].startswith(a))
    db = next(d for d in D if d['name'].startswith(b))
    print('\n반복성 %s vs %s — 최종 보정 경로점 차 mm (전체 토출 점 / 둘 다 자기 측정 없는 점)' % (da['name'], db['name']))
    m_all = da['disp']
    m_none = da['disp'] & ~da['own'] & ~db['own']
    rp = {}
    for name in da['full']:
        dist = np.linalg.norm(da['full'][name] - db['full'][name], axis=1)
        rp[name] = dict(all=stats(dist[m_all]), unmeasured=stats(dist[m_none]))
        print('  %-24s 전체 med %.3f p95 %.3f  | 측정 없음(%d점) med %.3f p95 %.3f'
              % (name, rp[name]['all']['med'], rp[name]['all']['p95'], rp[name]['unmeasured']['n'], rp[name]['unmeasured']['med'], rp[name]['unmeasured']['p95']))
    report['pairs']['%s~%s' % (da['name'], db['name'])] = rp

if args.json:
    report.pop('holdout')
    json.dump(report, open(args.json, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
