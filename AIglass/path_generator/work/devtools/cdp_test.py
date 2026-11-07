# -*- coding: utf-8 -*-
"""현재 template.html + 이미 빌드된 대시보드의 데이터로 테스트 HTML 을 조립하고,
헤드리스 Chrome/Chromium/Edge(CDP)로 면 선택 → 옵션 설정 → 경로 추출을 실행해 결과를 출력한다.

  python3 cdp_test.py <built.html> <case.json> <out_prefix>
case.json: {"ids":[...], "set":{"#poverflow":"in", ...}, "shots":["name"], "timeout":240}
브라우저는 PATH 에서 찾는다 (우분투: google-chrome / chromium). 다른 것을 쓰려면 CHROME=<실행 파일 경로>.
"""
import asyncio, aiohttp, json, sys, subprocess, time, base64, os, io, re, shutil, signal, pathlib

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # path_generator/work
def find_browser():
    env = os.environ.get('CHROME') or os.environ.get('EDGE')       # EDGE 는 예전 이름 (호환용)
    if env: return env
    for name in ('google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser', 'microsoft-edge', 'microsoft-edge-stable', 'msedge'):
        p = shutil.which(name)
        if p: return p
    for p in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe"):
        if os.path.exists(p): return p
    raise SystemExit('Chrome/Chromium/Edge 를 찾지 못했습니다. CHROME=<실행 파일 경로> 로 지정하세요.')
EDGE = find_browser()
built, casef, outp = sys.argv[1], sys.argv[2], os.path.abspath(sys.argv[3])
case = json.load(io.open(casef, encoding='utf-8'))
PORT = int(case.get('port', 9333))
SCR = os.path.dirname(outp)
os.makedirs(SCR, exist_ok=True)

# ---------- 조립 ----------
b = io.open(built, encoding='utf-8').read()
m1 = re.search(r'<script id="payload" type="application/octet-stream">(.*?)</script>', b, re.S)
i0 = b.index('<script>const META = ') + len('<script>')
i1 = b.index('</script>', i0)
metaLine = b[i0:i1]
title = re.search(r'<title>(.*?)</title>', b, re.S).group(1)
tpl = io.open(case.get('template') or os.path.join(W, 'template.html'), encoding='utf-8').read()
if 'run, ' not in tpl.split('window.__pathDebug = {')[1].split('};')[0]:      # 예전 템플릿: 디버그 훅 주입
    tpl = tpl.replace('generate, readOpts};', 'generate, readOpts, run, LAST:()=>LAST, BUSY:()=>BUSY};')
for _old, _new in case.get('patch', []):
    assert tpl.count(_old) == 1, ('test patch anchor', tpl.count(_old), _old[:60])
    tpl = tpl.replace(_old, _new)
three = io.open(os.path.join(W, 'three.min.js'), encoding='utf-8').read()
orbit = io.open(os.path.join(W, 'OrbitControls.js'), encoding='utf-8').read()
html = (tpl.replace('__TITLE__', title).replace('__THREE__', three).replace('__ORBIT__', orbit)
           .replace('__DATA__', m1.group(1)).replace('__META__', metaLine))
test_html = outp + '.html'
io.open(test_html, 'w', encoding='utf-8').write(html)

JS_READY = "(typeof MESH!=='undefined' && !!MESH && !!window.__pathDebug && typeof setSel==='function')"
JS_START = """
(function(){
  const C = %s;
  for(const i of C.ids) setSel(i,true);
  afterSel();
  for(const k in (C.set||{})){ const el=document.querySelector(k); if(!el){ console.log('TEST: no element '+k); continue; }
    if(el.type==='checkbox') el.checked=!!C.set[k]; else el.value=C.set[k];
    el.dispatchEvent(new Event('input')); el.dispatchEvent(new Event('change')); }
  for(const k of (C.click||[])){ const el=document.querySelector(k); if(el) el.click(); else console.log('TEST: no button '+k); }
  window.__T0=performance.now();
  if(!C.norun) window.__pathDebug.run();
  return 'selected '+selected.size+' | dcalc: '+((document.querySelector('#dcalc')||{}).innerText||'-').replace(/\\s+/g,' ');
})()
""" % json.dumps(case, ensure_ascii=False)
JS_DONE = "(!window.__pathDebug.BUSY())"
JS_RESULT = """
(function(){
  const L=window.__pathDebug.LAST();
  const out={sec:+((performance.now()-window.__T0)/1000).toFixed(1), pstat:document.querySelector('#pstat').innerText.replace(/[ \\t]+/g,' ')};
  if(L){ const s=L.res.stats;
    out.stats={nChains:s.nChains,nClosed:s.nClosed,total:+s.total.toFixed(2),minR:+s.minR.toFixed(3),nBias:s.nBias,nBiasFail:s.nBiasFail,
      landMin:s.landMin,landMed:s.landMed,overMax:s.overMax,narrowReduced:s.narrowReduced,tooNarrow:s.tooNarrow,
      cov:+s.cov.toFixed(3),covCore:+(s.covCore||0).toFixed(3),wallClear:s.wallClear,hows:s.hows,resUsed:s.resUsed};
    out.chains=L.res.chains.map(c=>({closed:c.closed,len:+c.len.toFixed(1),R:+c.R.toFixed(2),biased:!!c.biased,n:c.pts.length,p0:c.pts[0].map(v=>+v.toFixed(2)),p1:c.pts[c.pts.length-1].map(v=>+v.toFixed(2))}));
    out.ginfo=(window.__ginfo||[]).map(g=>({nf:g.faces.length,n:g.n,err:g.err}));
  }
  return JSON.stringify(out);
})()
"""

async def main():
    prof = os.path.join(SCR, 'prof_cdp_%d' % PORT)
    args = [EDGE, '--headless=new', '--disable-gpu', '--use-angle=swiftshader', '--enable-unsafe-swiftshader',
            '--remote-debugging-port=%d' % PORT, '--remote-allow-origins=*', '--user-data-dir=' + prof,
            '--window-size=1700,1050', '--no-first-run', '--no-default-browser-check', 'about:blank']
    if hasattr(os, 'geteuid') and os.geteuid() == 0: args.insert(1, '--no-sandbox')      # root(도커 등)에서는 샌드박스를 쓸 수 없다
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=(os.name != 'nt'))                          # POSIX: 끝낼 때 프로세스 그룹째 종료
    try:
        async with aiohttp.ClientSession() as ses:
            ws_url = None
            for _ in range(60):
                try:
                    async with ses.put('http://127.0.0.1:%d/json/new?about:blank' % PORT) as r:
                        ws_url = (await r.json())['webSocketDebuggerUrl']; break
                except Exception:
                    await asyncio.sleep(0.5)
            if not ws_url: print('cannot connect to browser', EDGE); return
            async with ses.ws_connect(ws_url, max_msg_size=0) as ws:
                mid = [0]; pending = {}
                async def reader():
                    async for msg in ws:
                        if msg.type != aiohttp.WSMsgType.TEXT: continue
                        d = json.loads(msg.data)
                        if 'id' in d and d['id'] in pending:
                            pending.pop(d['id']).set_result(d)
                        elif d.get('method') == 'Runtime.consoleAPICalled':
                            a = ' '.join(str(x.get('value', x.get('description', ''))) for x in d['params']['args'])
                            if 'GL Driver Message' not in a: print('[console.%s] %s' % (d['params']['type'], a[:1500]), flush=True)
                        elif d.get('method') == 'Runtime.exceptionThrown':
                            ex = d['params']['exceptionDetails']
                            print('[EXCEPTION] %s :: %s' % (ex.get('text'), json.dumps(ex.get('exception', {}), ensure_ascii=False)[:1500]), flush=True)
                async def call(method, **params):
                    mid[0] += 1; fut = asyncio.get_event_loop().create_future(); pending[mid[0]] = fut
                    await ws.send_str(json.dumps(dict(id=mid[0], method=method, params=params)))
                    return await fut
                async def ev(expr):
                    r = await call('Runtime.evaluate', expression=expr, returnByValue=True, awaitPromise=True)
                    res = r.get('result', {})
                    if 'exceptionDetails' in res:
                        print('[EVAL EXCEPTION]', json.dumps(res['exceptionDetails'], ensure_ascii=False)[:2000], flush=True); return None
                    return res.get('result', {}).get('value')
                async def shot(name):
                    r = await call('Page.captureScreenshot', format='png')
                    open(outp + '_' + name + '.png', 'wb').write(base64.b64decode(r['result']['data']))
                    print('screenshot', outp + '_' + name + '.png', flush=True)
                rt = asyncio.ensure_future(reader())
                await call('Runtime.enable'); await call('Page.enable')
                # 테스트가 경로 CSV·JSON 을 내보내면 사용자 ~/Downloads 에 쌓였다(2026-10-25) → devtools/out/downloads 로
                _dl = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', 'downloads'); os.makedirs(_dl, exist_ok=True)
                await call('Page.setDownloadBehavior', behavior='allow', downloadPath=_dl)
                await call('Page.navigate', url=pathlib.Path(test_html).as_uri())
                t0 = time.time()
                while time.time() - t0 < 120:
                    if await ev(JS_READY): break
                    await asyncio.sleep(1)
                else:
                    print('page not ready in 120s'); await shot('notready'); return
                print('ready in %.1fs' % (time.time() - t0), flush=True)
                print('start:', await ev(JS_START), flush=True)
                t0 = time.time(); to = case.get('timeout', 300)
                await asyncio.sleep(0.5)
                while time.time() - t0 < to:
                    if await ev(JS_DONE): break
                    await asyncio.sleep(1)
                else:
                    print('run did not finish in %ds' % to)
                res = await ev(JS_RESULT)
                if res:
                    r = json.loads(res)
                    print('RESULT sec', r['sec']); print('STATS', json.dumps(r.get('stats'), ensure_ascii=False))
                    print('CHAINS', json.dumps(r.get('chains'), ensure_ascii=False)); print('GINFO', json.dumps(r.get('ginfo'), ensure_ascii=False)[:1500])
                    print('PSTAT', r['pstat'][:3000])
                if not case.get('nofocus'):
                    await ev("document.querySelector('#bFocus').click()")
                    await asyncio.sleep(1.5); await shot('focus')
                for it in case.get('after', []):
                    js, nm = (it, None) if isinstance(it, str) else (it[0], it[1])
                    print('after:', await ev(js)); await asyncio.sleep(1.2)
                    if nm: await shot(nm)
                rt.cancel()
    finally:
        if os.name == 'nt':
            proc.kill()
            subprocess.call(['taskkill', '/F', '/T', '/PID', str(proc.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            try: os.killpg(proc.pid, signal.SIGKILL)        # 브라우저가 띄운 보조 프로세스까지 함께 종료
            except ProcessLookupError: pass
            proc.wait()
        # 헤드리스 브라우저 프로필(케이스마다 수십~100MB)은 남겨 두면 쌓인다 (2026-10-29 정리 때 1.3GB) → 끝나면 지운다
        time.sleep(0.3); shutil.rmtree(prof, ignore_errors=True)

asyncio.run(main())
