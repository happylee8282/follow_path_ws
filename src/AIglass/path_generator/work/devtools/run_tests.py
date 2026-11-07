# -*- coding: utf-8 -*-
"""테스트 케이스를 한 번에 하나씩(timeout 포함) 실행하고 기대값과 비교한다.

  cd path_generator/work
  python3 devtools/run_tests.py                       # 전부
  python3 devtools/run_tests.py cover_rear modes_jig  # 일부만
환경변수: TIMEOUT=케이스당 제한 초(기본 420), CHROME=브라우저 실행 파일
산출물(로그·테스트 HTML·스크린샷)은 devtools/out/ 에 남는다 (gitignore 대상).
"""
import json, os, re, signal, subprocess, sys, time

D = os.path.dirname(os.path.abspath(__file__))
W = os.path.dirname(D)                                   # path_generator/work
BUILT = os.path.join(os.path.dirname(W), 'BONDING_FIXING_JIG_ASM_면선택_대시보드.html')
OUT = os.path.join(D, 'out')
TIMEOUT = int(os.environ.get('TIMEOUT', 420))

# 기대값 (HANDOFF.md 8절). total 은 비드 길이 mm 범위, cov 는 면 전체 커버리지 하한.
# needle='none' : 니들 회피 후 니들이 벽에 닿는 점이 없어야 한다 (사용자 요구: 액은 벽에 묻어도 되지만 니들 충돌은 안 됨)
EXPECT = {
    'rim_left_tongue': dict(chains=1, total=(291, 293.5), bias=1, needle='none'),
    'rim_left_ledge':  dict(chains=1, total=(294, 296), needle='none'),     # 노즐 이격 0.6 (텅 벽 0.56mm 위)
    'rim_right_chain': dict(chains=1, total=(291, 293.5), selected=29, needle='none'),
    # 2026-10-20: 면 그룹 사이 끝점 잇기(joinAcross 전 모드) + 니들 축 기울이기로 27 → 24 개 (커버리지·간섭 그대로)
    'cover_rear':      dict(chains=22, cov=0.90, needle='none'),   # 2026-10-22 스무딩을 급한 곳만 → 24 → 23 (커버리지 93 → 94%), 좌우 대칭 → 24 (가운데 짧은 조각 1), 2026-10-25 잇기 넓힘 → 22
    'unit_cylinder':   dict(unit_ok=11),
    'modes_jig':       dict(modes=6),
    'csv_labels':      dict(chains=22, csv_labels=True),    # 경로 CSV 의 label 열 = 1..경로 수, 화면 번호도 같은 수
    'on_faces':        dict(chains=22, on_faces=0.05),
    # 경로 CSV 좌표계: 기본 = 로봇 베이스 A 배치, 현장 지그 원점 (−640,0,10) (로봇 = Rz(180°)·R_A·CAD + t, CAD Y-up → 로봇 Z-up), «CAD 그대로» 면 CAD 값
    'csv_frame':       dict(chains=22, frame=1e-4),      # 경로 점이 선택 면 위에 있다 (넘침 치우침 경로 제외, mm)
    # 고객 빨간 면(커버 리어 84면) · 기본 설정(니들 0.6/0.91, 비드 0.75×0.30): 넓은 면에 섞인 좁은 띠(윗변·노즈패드 다리)에도 경로가 있어야 한다
    'cover_red_default': dict(total=(700, 860), cov=0.70, needle='none', labels=True),
    # 같은 면을 «중심선» 모드로: 고른 선이 닿지 않는 띠(윗변 가장자리 등)도 중심선으로 보충돼야 한다 (보충 전 295mm·40%)
    'cover_red_center': dict(total=(450, 560), cov=0.52, needle='none'),
    # 같은 면 · 중심선 · 해상도 0.15 (큰 선택에서 해상도가 자동으로 거칠어진 경우): 벽 뒤 0.7mm 띠가 넓은 띠와 한 줄로 이어져도
    # 넓은 랜드 문턱에 잘리지 않고 남아야 한다 (수정 전 0%)
    'cover_red_coarse': dict(total=(380, 470), back_strip=0.9, needle='none'),
    # 지그 1015 우 템플 (사용자 1016 part5 선택 32면): 접힌 곳(면 그룹 경계·골)에서 끊기던 바깥 둘레가 한 줄로 이어져야 한다.
    # 자석(MAGNET_3X5) 옆 4점은 실제 간섭이라 끊기는 게 맞다 → 가장 긴 경로 ≥ 190mm (수정 전 115mm)
    'temple_r_1015':   dict(maxlen=190, needle='none'),
    # 지그 1015 커버 리어 (사용자 2026-10-20 선택 55면, «외곽 오프셋», 이격 0.4): 양 끝 아래로 내려가는 띠에도 경로가 있어야 한다 (수정 전 오른쪽 0점)
    # + 노즈패드 다리 끝 고리 2개 → 한 줄 (hairpin=2), 니들 회피 뒤 120° 넘게 되돌아가는 매듭 ≤ 3 (수정 전 이 선택에서 13)
    # + 브리지 옆·아래 호 바깥 줄이 가장자리에서 오프셋(0.4)만큼 — 중앙값 ≥ 0.25mm (수정 전 스무딩이 끌어당겨 0.06mm)
    # 2026-10-22 밑면 4개 제외·턱 미포함 후: 왼쪽 다리 끝은 원래 한 줄, 오른쪽 끝 고리(폭 2~4mm)만 한 줄로 바꿈 → 1
    'cover_sel_1015':  dict(lowstrip=5, needle='none', hairpin=7, knots=3, bridge=0.25),   # 좌우 대칭 → 고리 한 줄 1 → 2 (거울 쪽도), 2026-10-25 좁은 고리·다리 끝 중심선 → 6, 작은 고리도 → 8, 올가미 나누기 → 7
    # 브라우저에 저장한 선택 part1(55면)이 목록에서 불러와지고(기본 선택은 0개), «니들 게이지» 25G 가 외경·내경·비드를 채운다
    'preset_gauge_1015': dict(preset='preset part1 55 builtin 0 | gauge25 0.51 0.25 0.31 0.13'),
    # 2026-10-30 «U자·ㄱ자 코너 가운데서 끊기» (부품 4·5): 우 템플은 사용자 part5 선택 32면, 좌 템플은 그 거울 32면.
    # 긴 바깥 둘레의 U자 1곳 + ㄱ자 1곳에서만 끊는다 (U = 90° 두 번을 한 코너로, 띠 끝 6~7mm 작은 갈고리는 안 끊음)
    'temple_r_1015_ccut': dict(ccut=2, needle='none'),
    'temple_l_1015_ccut': dict(ccut=2, needle='none'),
}


def run(case):
    """cdp_test.py 를 따로 띄워 돌린다. 시간이 넘으면 브라우저까지 프로세스 그룹째 종료."""
    cf = os.path.join(D, 'cases', case + '.json')
    built = json.load(open(cf, encoding='utf-8')).get('built')              # 케이스가 다른 대시보드(예: 지그 1015)를 쓰면
    built = os.path.join(os.path.dirname(W), built) if built else BUILT
    cmd = [sys.executable, os.path.join(D, 'cdp_test.py'), built, cf, os.path.join(OUT, case)]
    p = subprocess.Popen(cmd, cwd=W, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                         start_new_session=(os.name != 'nt'))
    try:
        out, _ = p.communicate(timeout=TIMEOUT)
        return out, None
    except subprocess.TimeoutExpired:
        if os.name == 'nt':
            subprocess.call(['taskkill', '/F', '/T', '/PID', str(p.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            os.killpg(p.pid, signal.SIGKILL)
        out, _ = p.communicate()
        return out, '%d초 안에 끝나지 않음' % TIMEOUT


def check(case, out):
    """(문제 목록, 요약 문자열)"""
    exp, bad, info = EXPECT.get(case, {}), [], []
    for pat, msg in ((r'^\[(EVAL )?EXCEPTION\]', '브라우저 예외'), (r'^Traceback', '파이썬 예외'), (r'cannot connect to browser', '브라우저 연결 실패'),
                     (r'page not ready', '페이지 로딩 실패'), (r'run did not finish', '경로 계산이 끝나지 않음')):
        if re.search(pat, out, re.M): bad.append(msg)
    m = re.search(r'^STATS (\{.*\})$', out, re.M)
    st = json.loads(m.group(1)) if m else None
    if st: info.append('경로 %d개 · %.1fmm · 커버리지 %.0f%%' % (st['nChains'], st['total'], st['cov'] * 100))
    if 'ccut' in exp:
        m = re.search(r'after: ccut (\d+) skipped (\d+)', out)
        if not m: bad.append('코너 끊기 결과 없음')
        else:
            info.append('코너 끊기 %s곳 (안 끊음 %s)' % m.groups())
            if int(m.group(1)) != exp['ccut']: bad.append('코너 끊기 %s곳 (기대 %d)' % (m.group(1), exp['ccut']))
    if 'chains' in exp and (not st or st['nChains'] != exp['chains']): bad.append('경로 수 %s (기대 %d)' % (st and st['nChains'], exp['chains']))
    if 'total' in exp and (not st or not exp['total'][0] <= st['total'] <= exp['total'][1]): bad.append('길이 %s (기대 %g~%g)' % ((st and st['total'],) + exp['total']))
    if 'cov' in exp and (not st or st['cov'] < exp['cov']): bad.append('커버리지 %s (기대 ≥ %g)' % (st and st['cov'], exp['cov']))
    if 'bias' in exp and (not st or st.get('nBias') != exp['bias']): bad.append('치우침 %s (기대 %d)' % (st and st.get('nBias'), exp['bias']))
    if 'selected' in exp:
        m = re.search(r'^start: selected (\d+)', out, re.M)
        if not m or int(m.group(1)) != exp['selected']: bad.append('선택 면 %s개 (기대 %d)' % (m and m.group(1), exp['selected']))
    if exp.get('needle') == 'none':
        m = re.search(r'니들 간섭 (\d+) / (\d+) 점', out)
        if m: bad.append('니들이 벽에 닿는 점 %s / %s' % m.groups())
        elif '니들 간섭 없음' not in out: bad.append('니들 간섭 결과 없음')
        else:
            info.append('니들 간섭 없음')
            m = re.search(r'니들 회피: (\d+)점을 옆으로 최대 ([\d.]+) mm', out)
            if m: info.append('회피 %s점·최대 %smm' % m.groups())
            m = re.search(r'도포에서 뺀 구간 약 ([\d.]+) mm', out)
            if m: info.append('뺀 구간 %smm' % m.group(1))
    if 'unit_ok' in exp:
        m = re.search(r'^after: (.*)$', out, re.M)
        n_ok = len(re.findall(r':ok\b', m.group(1))) if m else 0
        info.append('단위 테스트 ok %d개' % n_ok)
        if n_ok != exp['unit_ok'] or (m and 'FAIL' in m.group(1)): bad.append('단위 테스트 ok %d개 (기대 %d)' % (n_ok, exp['unit_ok']))
    if exp.get('csv_labels'):
        m = re.search(r'^after: header (\S+) \| rows (\d+) \| labels (\d+)\.\.(\d+) of (\d+) paths \| contiguous (\w+) \| monotonic (\w+) \| structOk (\w+) \| screen labels (\d+)', out, re.M)
        if not m: bad.append('CSV label 검사 결과 없음')
        else:
            hdr, rows, lo, hi, n, contig, mono, struct, spr = m.groups()
            info.append('CSV %s행 · label %s~%s · 화면 번호 %s개' % (rows, lo, hi, spr))
            if not hdr.startswith('seq,label,type,x,y,z'): bad.append('CSV 머리행이 다름: ' + hdr)
            if contig != 'true': bad.append('label 이 1..경로 수로 이어지지 않음')
            if mono != 'true': bad.append('label 이 행 순서대로 늘지 않음')
            if struct != 'true': bad.append('경로마다 approach→start→path…→end→retract 순서가 아님')
            if spr != n: bad.append('화면 번호 %s개 (경로 %s개)' % (spr, n))
    if 'on_faces' in exp:
        m = re.search(r'^after: onfaces max ([\d.]+) n (\d+) over (\d+) \| biased max ([\d.]+)', out, re.M)
        if not m: bad.append('면 위 검사 결과 없음')
        else:
            mx, n, over, bmx = m.groups()
            info.append('선택 면에서 최대 %s mm (점 %s개)' % (mx, n))
            if float(mx) > exp['on_faces']: bad.append('경로 점 %s개가 선택 면에서 %g mm 넘게 벗어남 (최대 %s mm)' % (over, exp['on_faces'], mx))
    if exp.get('labels'):
        m = re.search(r'^after: labels on (\d+)/(\d+) off (\d+)/\d+ on (\d+)/\d+', out, re.M)
        if not m: bad.append('번호 표시 검사 결과 없음')
        elif not (m.group(1) == m.group(2) == m.group(4) and m.group(3) == '0'): bad.append('«번호» 체크로 번호가 켜지고 꺼지지 않음 ' + str(m.groups()))
        else: info.append('번호 %s개 켜기/끄기 ok' % m.group(2))
    if 'frame' in exp:
        m = re.search(r'^after: frame A err (\S+) \| cad err (\S+) \| zmin (\S+) \| nzUp (\S+) \| x (\S+) \| noteA (.*?) \| noteC (.*?) \| ui (.*)$', out, re.M)
        if not m: bad.append('좌표계 검사 결과 없음')
        else:
            eA, eC, zmin, nzUp, xr, nA, nC, ui = m.groups()
            info.append('A 오차 %s · CAD 오차 %s · 로봇 z ≥ %s · 법선 위쪽 %s · x %s' % (eA, eC, zmin, nzUp, xr))
            if float(eA) > exp['frame'] or float(eC) > exp['frame']: bad.append('좌표 변환 오차 A %s / CAD %s' % (eA, eC))
            if float(zmin) < 0: bad.append('로봇 z 가 테이블 아래 (%s)' % zmin)
            if not nA.startswith('# frame=robot_base A') or not nC.startswith('# frame=CAD'): bad.append('CSV 첫 줄에 좌표계 표기가 없음')
            if '로봇 베이스 A' not in ui: bad.append('화면 좌표계 안내가 다름: ' + ui)
    if 'maxlen' in exp:
        m = re.search(r'^after: lens ([\d. ]+)$', out, re.M)
        if not m: bad.append('경로 길이 결과 없음')
        else:
            L = sorted((float(v) for v in m.group(1).split()), reverse=True)
            info.append('가장 긴 경로 %.1fmm' % L[0])
            if L[0] < exp['maxlen']: bad.append('가장 긴 경로 %.1fmm (기대 ≥ %g)' % (L[0], exp['maxlen']))
    if 'preset' in exp:
        m = re.search(r'^after: (preset .*)$', out, re.M)
        got = m.group(1).strip() if m else None
        info.append(got or '결과 없음')
        if got != exp['preset']: bad.append('저장한 선택/게이지 결과 %r (기대 %r)' % (got, exp['preset']))
    if 'bridge' in exp:
        m = re.search(r'^after: bridge offset med ([\d.-]+) p10 ([\d.-]+)', out, re.M)
        if not m: bad.append('브리지 오프셋 검사 결과 없음')
        else:
            md, p10 = float(m.group(1)), float(m.group(2)); info.append('브리지 줄 가장자리까지 중앙 %.2f · 하위10%% %.2f mm' % (md, p10))
            if md < exp['bridge']: bad.append('브리지 줄 가장자리까지 중앙값 %.2fmm (기대 ≥ %g)' % (md, exp['bridge']))
    if 'knots' in exp:
        m = re.search(r'^after: knots rev120 (\d+) hairpin (\d+)', out, re.M)
        if not m: bad.append('매듭 검사 결과 없음')
        else:
            kn, hp = int(m.group(1)), int(m.group(2)); info.append('매듭 %d · 한 줄로 바꾼 고리 %d' % (kn, hp))
            if kn > exp['knots']: bad.append('120° 넘게 되돌아가는 곳 %d (기대 ≤ %d)' % (kn, exp['knots']))
            if hp != exp.get('hairpin', hp): bad.append('한 줄로 바꾼 고리 %d (기대 %d)' % (hp, exp['hairpin']))
    if 'lowstrip' in exp:
        m = re.search(r'^after: lowstrip R (\d+) L (\d+)', out, re.M)
        if not m: bad.append('끝 아래 띠 검사 결과 없음')
        else:
            r, l = int(m.group(1)), int(m.group(2)); info.append('끝 아래 띠 경로점 오른쪽 %d · 왼쪽 %d' % (r, l))
            if min(r, l) < exp['lowstrip']: bad.append('끝 아래 띠 경로점 오른쪽 %d · 왼쪽 %d (기대 각 ≥ %d)' % (r, l, exp['lowstrip']))
    if 'back_strip' in exp:
        m = re.search(r'^after: backstrip samples (\d+) covered (\d+) \| res ([\d.]+)', out, re.M)
        if not m or int(m.group(1)) == 0: bad.append('벽 뒤 띠 검사 결과 없음')
        else:
            n, k, r = int(m.group(1)), int(m.group(2)), m.group(3)
            info.append('벽 뒤 띠 %d/%d점 덮임 @%smm' % (k, n, r))
            if k < exp['back_strip'] * n: bad.append('벽 뒤 띠 커버 %d/%d (기대 ≥ %.0f%%)' % (k, n, exp['back_strip'] * 100))
    if 'modes' in exp:
        i = out.find('after: ')
        lines = out[i + 7:].splitlines() if i >= 0 else []
        modes = [l for l in lines if re.match(r'^(center|medial|inset|fill|serp|auto): ', l)]
        info.append('모드 %d개 · 내보내기 %d개' % (len(modes), sum(1 for l in lines if l.endswith(' ok'))))
        if len(modes) != exp['modes']: bad.append('모드 결과 %d개 (기대 %d)' % (len(modes), exp['modes']))
        bad += ['%s' % l[:90] for l in lines if ' !! ' in l or ' EXC ' in l or 'no result' in l]
    return bad, ' · '.join(info)


def main():
    cases = sys.argv[1:] or list(EXPECT)
    if not os.path.exists(BUILT): raise SystemExit('대시보드가 없습니다: ' + BUILT)
    os.makedirs(OUT, exist_ok=True)
    nfail = 0
    for c in cases:
        t0 = time.time()
        out, err = run(c)
        open(os.path.join(OUT, c + '.log'), 'w', encoding='utf-8').write(out)
        bad, info = check(c, out)
        if err: bad.insert(0, err)
        nfail += bool(bad)
        print('%-4s %-16s %5.1fs  %s' % ('FAIL' if bad else 'ok', c, time.time() - t0, info), flush=True)
        for b in bad: print('       - ' + b, flush=True)
    print('%d개 중 %d개 실패' % (len(cases), nfail) if nfail else '%d개 모두 통과' % len(cases))
    sys.exit(1 if nfail else 0)


if __name__ == '__main__':
    main()
