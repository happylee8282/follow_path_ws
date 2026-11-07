#!/usr/bin/env python3
"""화면 점검 — js/live.js 가 dc 화면(캔버스에서 내보낸 dc/*.dc.html)에 덧붙인 것들이 아직 먹는지 본다.

live.js 의 다듬기 상당수는 dc 의 인라인 스타일 글자(예: 'minmax(min(300px, 100%)', 'min-width: 108px; height: 62px')나
aria-label 을 실마리로 CSS 를 건다. 캔버스에서 dc 파일을 다시 내보내 그 글자가 조금만 바뀌어도 소리 없이 안 먹으므로,
dc 파일을 바꾼 뒤에는 이것을 한 번 돌린다:

    python3 tools/check_ui.py            # 서버(serve.py, 8080)가 떠 있어야 한다 — 장비에는 아무것도 보내지 않음 (POST 막음)
    python3 tools/check_ui.py --port 8090

작업자 화면은 시연 데이터(demo · 작업 준비 완료)로, 장비 상태 · 개발자 모드는 실데이터로 연다. 실패가 하나라도 있으면 종료 코드 1.
화면 열기는 헤드리스 Chromium(snap chromium)으로 — 점검용 임시 파일 _ui_check.html 을 이 폴더에 잠깐 만들고 지운다.
"""
import argparse
import html
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROBE = '_ui_check.html'

# 페이지마다 [이름, 자바스크립트 식(참이면 통과), 필수 여부]
CHECKS = {
    'Main?demo=1&scenario=%EC%9E%91%EC%97%85%20%EC%A4%80%EB%B9%84%20%EC%99%84%EB%A3%8C': [
        ('위 네 카드 격자', "q('#app div[style*=\"minmax(min(300px, 100%)\"]').length === 1 && q('#app div[style*=\"minmax(min(300px, 100%)\"] > *').length === 4", True),
        ('카드 제목 줄 한 줄 (nowrap)', "cs(q('#app div[style*=\"minmax(min(300px, 100%)\"] > * > div:nth-child(2) > div:first-child')[0]).flexWrap === 'nowrap'", True),
        ('PC 카드 링크 (#/Status) · 한 줄 «CPU · 메모리»', "(function () { var a = q('#app div[style*=\"minmax(min(300px, 100%)\"] > a[href=\"#/Status\"]')[0];"
         " return !!a && /CPU/.test(cs(a.querySelector(':scope > div:nth-child(2) > div:last-child'), '::before').content || ''); })()", True),
        ('머리 칸 (작업 진행)', "q('#app section[aria-label=\"작업 진행\"]').length === 1", True),
        ('단계 4칸', "q('#app div[style*=\"min-width: 108px; height: 62px\"]').length === 4", True),
        ('본딩 순서 칸 5개 · 같은 기준 폭', "q('#app [data-sched] > div').length === 5 && cs(q('#app [data-sched] > div')[0]).flexBasis === '200px'", True),
        ('본딩 순서 블록 부품 그림', "q('#app [data-slot] > button').length > 0 && cs(q('#app [data-slot] > button > span:first-child')[0], '::after').content !== 'none'", True),
        ('노즐·압력 기록 6칸 (본딩 시간)', "(function () { var r = q('#app div[style*=\"grid-template-columns: 96px 112px minmax(150px, 1fr)\"]'); return r.length >= 2 && cs(r[0]).gridTemplateColumns.split(' ').length === 6; })()", True),
        ('작업 화면 그림 (StageView)', "q('#app [data-slot]').length > 0 && q('#app svg').length > 3", True),
        ('다듬기 CSS 들어감', "!!document.getElementById('live-polish-style') && !!document.getElementById('live-stp-style')", True),
    ],
    'Status': [
        ('장비 카드 3개의 «장비 제어» 칸', "q('#app section[aria-label$=\" 상태\"] > div:last-child').length === 3", True),
        ('카메라 · 로봇팔 조작 칸 (실데이터)', "q('#app .live-slot').length === 2", False),
    ],
    'Debug': [
        ('개발자 모드 열림', "q('#app main, #app section').length > 0", True),
        ('로그 카드 시각 칸 (74px 62px 72px)', "q('#app div[style*=\"grid-template-columns: 74px 62px 72px\"]').length > 0", False),
    ],
}

PROBE_JS = r'''<script>
window.__errs = [];
window.addEventListener('error', function (e) { window.__errs.push(e.message + ' @' + (e.filename || '').split('/').pop() + ':' + e.lineno); });
window.addEventListener('unhandledrejection', function (e) { window.__errs.push('promise: ' + (e.reason && e.reason.message || e.reason)); });
var _f = window.fetch;
window.fetch = function (u, o) { if (o && String(o.method || '').toUpperCase() === 'POST') return Promise.reject(new Error('blocked')); return _f.apply(this, arguments); };
</script>
'''
RUN_JS = r'''<script>
setTimeout(function () {
  function q(s) { return document.querySelectorAll(s); }
  function cs(el, pe) { return el ? getComputedStyle(el, pe || null) : {}; }
  var checks = %s, out = [];
  checks.forEach(function (c) { var ok = false, err = ''; try { ok = !!eval(c[1]); } catch (e) { err = e.message; } out.push({ name: c[0], ok: ok, must: c[2], err: err }); });
  var pre = document.createElement('pre'); pre.id = 'ui-check'; pre.textContent = JSON.stringify({ errs: window.__errs, checks: out });
  document.body.appendChild(pre);
}, 6000);
</script>
'''


def chromium():
    for c in ('chromium', 'chromium-browser', 'google-chrome'):
        p = shutil.which(c)
        if p:
            return p
    sys.exit('chromium 을 찾지 못했어요')


def run(port):
    src = open(os.path.join(ROOT, 'index.html'), encoding='utf-8').read()
    fails = 0
    try:
        for page, checks in CHECKS.items():
            body = PROBE_JS + '<script src="vendor/preact.min.js"></script>'
            doc = src.replace('<script src="vendor/preact.min.js"></script>', body, 1)
            doc = doc.replace('</body>', RUN_JS % json.dumps([[n, js, must] for n, js, must in checks], ensure_ascii=False) + '</body>')
            with open(os.path.join(ROOT, PROBE), 'w', encoding='utf-8') as f:
                f.write(doc)
            url = 'http://localhost:%d/%s#/%s' % (port, PROBE, page)
            try:
                dom = subprocess.run([chromium(), '--headless=new', '--disable-gpu', '--no-sandbox', '--window-size=1440,1400',
                                      '--virtual-time-budget=9000', '--dump-dom', url], capture_output=True, text=True, timeout=120).stdout
            except subprocess.TimeoutExpired:
                dom = ''
            m = re.search(r'<pre id="ui-check">(.*?)</pre>', dom, re.S)
            name = page.split('?')[0]
            if not m:
                print('[FAIL] %-8s 화면을 열지 못했어요 (서버가 %d 에 떠 있나요?)' % (name, port))
                fails += 1
                continue
            res = json.loads(html.unescape(m.group(1)))
            for e in res['errs']:
                print('[FAIL] %-8s JS 오류: %s' % (name, e))
                fails += 1
            for c in res['checks']:
                tag = 'PASS' if c['ok'] else ('FAIL' if c['must'] else 'WARN')
                print('[%s] %-8s %s%s' % (tag, name, c['name'], ' — ' + c['err'] if c['err'] else ''))
                if not c['ok'] and c['must']:
                    fails += 1
    finally:
        try:
            os.remove(os.path.join(ROOT, PROBE))
        except OSError:
            pass
    print('\n%s' % ('모두 통과' if not fails else '실패 %d개 — live.js 가 기대하는 dc 화면 모양이 바뀌었는지 확인해 주세요' % fails))
    return 1 if fails else 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--port', type=int, default=8080)
    sys.exit(run(ap.parse_args().port))
