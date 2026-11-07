"""logbook.py — 서버 기록: 화면(tmux 창)과 기록 SSD 파일에 «날짜 시각 내용» 한 줄씩 (SSD 가 없으면 화면에만).
마지막 800줄은 메모리에도 두어 옛 «기록» 화면(/ec/log)의 서버 기록으로 보낸다 (engine.history)."""
import collections
import os
import threading
import time

LOG_DIR = '/media/jet/data/AIglass_dashboard/logs'
LOG_FILE = os.path.join(LOG_DIR, 'bonding_dashboard.log')
_lines = collections.deque(maxlen=800)
_lock = threading.Lock()
listeners = []        # 줄마다 부를 함수 (시각, 내용) — events.py 가 개발자 «로그»용 이벤트로 (2026-11-05)


def log(msg):
    t = time.time()
    line = '%s %s' % (time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t)), msg)
    print(line, flush=True)
    with _lock:
        _lines.append((t, msg))
        if os.path.isdir(LOG_DIR):
            try:
                with open(LOG_FILE, 'a', encoding='utf-8') as f:
                    f.write(line + '\n')
            except OSError:
                pass
    for fn in list(listeners):
        try:
            fn(t, msg)
        except Exception as e:                 # 기록 받는 쪽 오류로 서버 기록이 멈추지 않게
            print('logbook listener 오류: %s: %s' % (type(e).__name__, e), flush=True)


def recent():
    """[(시각, 내용)] 오래된 것부터."""
    with _lock:
        return list(_lines)
