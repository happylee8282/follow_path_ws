"""export.py — 작업 리포트 ZIP (serve.py GET /api/report).

engine.export_runs (예전 오차보정 대시보드 «기록» 내려받기와 같은 것, 사진·PCD 포함) 로 만든 ZIP 에 report.md 를 더한다. ZIP 안:
  <이름>/report.md              이 대시보드 리포트 (작업 · 날짜 · 시각 · 부품 · 구분(성공·중단·실패) · 정합 · 노즐 · 압력 · 본딩 시간 · 결과 · 경로 오차 · 사진 · PCD · 폴더)
  <이름>/runs.csv · runs.json   토출 기록 표 (옛 «기록» 화면 /ec/log 내려받기와 같음)
  <이름>/<일시>_path<N>/         실행마다: approval.json · 승인본 CSV · labels/ (label YAML = 속도·TCP) · result.json · run.log · 2D 사진(.png) · 스캔 PCD
ZIP 은 기록 SSD 의 exports/ 에서 잠깐 만들고 보낸 뒤 지운다 (eMMC 에는 쓰지 않음).
"""
import os
import time
import zipfile

import engine as E
from ctl import CtlError, log
from live import PARTS, kpa

SSD_ROOT = '/media/jet/data/AIglass_dashboard'
# 부품 이름 = 화면과 같은 짧은 이름 (2026-11-05 — js/live.js STP. 지그 STEP 어셈블리 원래 이름: AG_COVER_REAR · AG_SPEAKER_MODULE_LEFT_ASM ·
# AG_SPEAKER_MODULE_RIGHT_ASM · AG_TEMPLE_LOWER_LEFT · AG_TEMPLE_LOWER_RIGHT)
NAMES = {'frame': 'Cover_Rear', 'speakerL': 'Speaker_Left', 'speakerR': 'Speaker_Right', 'templeL': 'Temple_Left', 'templeR': 'Temple_Right'}


def folder(r):
    """engine.export_runs 의 실행 폴더 이름과 같게."""
    return '%s_path%s' % (time.strftime('%Y%m%d_%H%M%S', time.localtime(r['started'])), r['part'])


def dur(s):
    if s is None:
        return '—'
    s = max(0.0, s)
    if s < 60:
        return '%.1f초' % s
    m = int(s // 60)
    return '%d분 %.1f초' % (m, s - m * 60)


def result_kind(r):
    """로봇 실행 결과 → 구분 (작업자 화면 노즐·압력 기록 · 리포트와 같게): 성공 · 중단(작업자가 멈춤 / 실행 중 멈춤) · 실패."""
    if r.get('state') == 'done':
        return '성공'
    if r.get('status') == 'INTERRUPTED' or r.get('state') in ('stopped', 'canceled'):
        return '중단'
    return '실패'


def stats_md(rows, kinds):
    """부품별 본딩 시간 표 (작업자 화면 리포트 [본딩 시간 통계] 를 켜고 저장하면 — 평균·최소·최대는 성공한 본딩만, 중단·실패는 횟수에만)."""
    by = {}
    for r, k in zip(rows, kinds):
        b = by.setdefault(r.get('part'), {'n': 0, 'ok': []})
        b['n'] += 1
        if k == '성공' and r.get('ended') and r.get('started'):
            b['ok'].append(r['ended'] - r['started'])
    out = ['', '## 부품별 본딩 시간 (성공한 본딩 기준)', '', '| 부품 | 성공 / 전체 | 평균 | 최소 | 최대 |', '| --- | ---: | ---: | ---: | ---: |']
    for part in sorted(p for p in by if p is not None):
        a = by[part]['ok']
        out.append('| %s | %d / %d | %s | %s | %s |' % (NAMES.get(PARTS.get(part), '?'), len(a), by[part]['n'],
                                                       dur(sum(a) / len(a)) if a else '—', dur(min(a)) if a else '—', dur(max(a)) if a else '—'))
    return out


def report_md(rows, stats=False):
    rows = sorted(rows, key=lambda r: r.get('started') or 0)
    days = sorted({time.strftime('%Y-%m-%d', time.localtime(r['started'])) for r in rows if r.get('started')})
    multi = len(days) > 1
    kinds = [result_kind(r) for r in rows]
    esc = lambda x: str(x).replace('|', '\\|')
    out = ['# 본딩 리포트 · ' + (' ~ '.join([days[0], days[-1]]) if multi else days[0] if days else time.strftime('%Y-%m-%d')), '',
           '작업 %d건 · 성공 %d · 중단 %d · 실패 %d' % (len(rows), kinds.count('성공'), kinds.count('중단'), kinds.count('실패')), '',   # 본딩 시간 합계는 뺌 (2026-11-05 사용자)
           # 2026-11-05 사용자 요청: 날짜 칸 따로 · 구분(성공 · 중단 · 실패) 칸 — 작업자 화면 리포트 표와 같은 순서 (자세한 결과는 «결과» 칸)
           '| # | 날짜 | 시각 | 부품 (경로) | 정합 | 노즐 | 압력 | 본딩 시간 | 구분 | 결과 | 경로 오차 p95 / 최대 | 사진 | PCD | 폴더 |',
           '|---:|---|---|---|---|---|---:|---:|---|---|---|---|---|---|']
    for i, r in enumerate(rows, 1):
        t = time.localtime(r['started'])
        e = r.get('error_mm') or {}
        p = kpa(r.get('pressure'), r.get('pressure_unit'))
        res = '완료' if r.get('state') == 'done' else (r.get('status') or r.get('state') or '') + (' · %s' % r['detail'] if r.get('detail') else '')
        if r.get('dispense') is False:
            res += ' (토출 끔)'
        cells = [i, time.strftime('%Y-%m-%d', t), time.strftime('%H:%M:%S', t),
                 '%s (path%s)' % (NAMES.get(PARTS.get(r.get('part')), '?'), r.get('part')), r.get('align') or '—',     # 정합 모드 Origin · Swift · Precise (engine.runs)
                 r.get('nozzle') or '—', '%g kPa' % p if p is not None else '—',
                 dur(r['ended'] - r['started']) if r.get('ended') else '—', kinds[i - 1], res,                    # 구분은 본딩 시간 바로 옆 (화면 리포트와 같게)
                 '%.2f / %.2f mm' % (e['p95_abs'], e['max_abs']) if e.get('p95_abs') is not None else '—',
                 os.path.basename(r['image2d']) if r.get('has_image2d') and r.get('image2d') else '—',
                 os.path.basename(r['scan']) if r.get('has_scan') and r.get('scan') else '—',
                 folder(r) + '/']
        out.append('| ' + ' | '.join(esc(c) for c in cells) + ' |')
    if stats and rows:
        out += stats_md(rows, kinds)
    out += ['', '폴더마다: approval.json · 승인본 CSV · labels/ (label YAML = 속도·TCP) · result.json (실행 결과) · run.log · 2D 사진(.png) · 스캔 PCD(.pcd)',
            '표 전체: runs.csv · runs.json (옛 «기록» 화면 내려받기와 같은 구성)', '',
            '만든 때: %s · 스마트 글라스 본딩 대시보드' % time.strftime('%Y-%m-%d %H:%M:%S'), '']
    return '\n'.join(out)


def check(ids):
    """ZIP 크기 미리 보기 → {n, mb, image2d, scan}."""
    return E.jcopy(E.export_check(ids, pcd=True))


def build(ids, stats=False):
    """→ (임시 ZIP 경로, 실행 수). ZIP 은 기록 SSD 의 exports/ 에 (engine.EXPORT_DIR). 보낸 뒤 지우는 것은 부르는 쪽.
    stats: report.md 맨 아래에 부품별 본딩 시간 표 (화면 [본딩 시간 통계])."""
    if not os.path.isdir(SSD_ROOT):
        raise CtlError('기록 SSD(/media/jet/data)가 안 붙어 있어 ZIP 을 만들 수 없어요')
    t0 = time.time()
    tmp = None
    try:
        tmp = E.export_runs(ids, pcd=True)
        want = set(ids)
        rows = [r for r in E.runs() if r.get('rid') in want]
        with zipfile.ZipFile(tmp, 'a', allowZip64=True) as z:
            names = z.namelist()
            top = names[0].split('/')[0] + '/' if names and '/' in names[0] else ''
            z.writestr(top + 'report.md', report_md(rows, stats))
    except ValueError as e:                          # 고른 실행 기록이 없다 등
        _rm(tmp)
        raise CtlError(str(e))
    except (OSError, zipfile.BadZipFile) as e:
        _rm(tmp)
        raise CtlError('ZIP 을 못 만들었어요: %s' % e)
    log('[export] 리포트 ZIP: 실행 %d개 · %.1f MB · %.0f초' % (len(rows), os.path.getsize(tmp) / 1e6, time.time() - t0))
    return tmp, len(rows)


def _rm(fn):
    if not fn:
        return
    for f in (fn, fn + '.tmp'):
        try:
            os.remove(f)
        except OSError:
            pass
