# -*- coding: utf-8 -*-
"""template.html 에 (old,new) 치환을 적용한다.  edits 는 JSON 파일: [[old,new,count], ...]"""
import io, sys, json
import os
P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'template.html')
s = io.open(P, encoding='utf-8').read()
edits = json.load(io.open(sys.argv[1], encoding='utf-8'))
for e in edits:
    old, new = e[0], e[1]
    cnt = e[2] if len(e) > 2 else 1
    n = s.count(old)
    if n != cnt:
        print('ANCHOR MISMATCH: found %d expected %d :: %s' % (n, cnt, old[:100].replace('\n', '\\n')))
        sys.exit(1)
    s = s.replace(old, new)
io.open(P, 'w', encoding='utf-8', newline='').write(s)
print('applied', len(edits), 'edits')
