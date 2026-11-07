# -*- coding: utf-8 -*-
"""Rebuild a built dashboard HTML with the current template.html, keeping its embedded data.

make_dash.py needs the 0.05 mm PCD (1.1~1.2 GB, not in the repository). When only the template
changed, this puts the new template around the data, META and title already inside the built
HTML (the same assembly cdp_test.py uses) and stamps META.tpl with the new template hash, so the
exported CSV's «build=» names the template version as make_dash.py would.

  cd path_generator/work
  python3 devtools/retemplate.py "../BONDING_FIXING_JIG_1015_면선택_대시보드.html" [more.html ...]
"""
import hashlib
import io
import json
import os
import re
import sys

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def retemplate(built):
    b = io.open(built, encoding='utf-8').read()
    m1 = re.search(r'<script id="payload" type="application/octet-stream">(.*?)</script>', b, re.S)
    i0 = b.index('<script>const META = ') + len('<script>')
    i1 = b.index('</script>', i0)
    meta_line = b[i0:i1]
    title = re.search(r'<title>(.*?)</title>', b, re.S).group(1)
    tpl = io.open(os.path.join(W, 'template.html'), encoding='utf-8').read()
    m2 = re.match(r'const META = (\{.*\});?\s*$', meta_line.strip(), re.S)
    if not (m1 and m2):
        raise SystemExit(f'{built}: payload or META not found')
    meta = json.loads(m2.group(1))
    old = meta.get('tpl')
    meta['tpl'] = hashlib.md5(tpl.encode('utf-8')).hexdigest()[:8]
    meta_line = 'const META = ' + json.dumps(meta, ensure_ascii=False, separators=(',', ':')) + ';'
    three = io.open(os.path.join(W, 'three.min.js'), encoding='utf-8').read()
    orbit = io.open(os.path.join(W, 'OrbitControls.js'), encoding='utf-8').read()
    html = (tpl.replace('__TITLE__', title).replace('__THREE__', three).replace('__ORBIT__', orbit)
               .replace('__DATA__', m1.group(1)).replace('__META__', meta_line))
    tmp = built + '.tmp'
    io.open(tmp, 'w', encoding='utf-8').write(html)
    os.replace(tmp, built)
    print(f'{built}: template {old} -> {meta["tpl"]}, {len(html) / 1e6:.1f} MB')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for path in sys.argv[1:]:
        retemplate(path)
