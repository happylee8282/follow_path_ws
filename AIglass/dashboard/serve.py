#!/usr/bin/env python3
"""Serve the bonding dashboard — 화면 + 실데이터 + 장비 조작 + 장비 서버(engine.py)를 한 프로세스로 (2026-11-05: 8770 서버 없이).

    python3 -s -u serve.py             # http://<이 PC>:8080 (IPv4·IPv6, 같은 네트워크에서 온 연결만)
    python3 -s -u serve.py --port 8090 # another port
    python3 -s -u serve.py --host 127.0.0.1
    python3 -s -u serve.py --passive   # 시험: 장비에 닿는 것(촬영 도우미·FR5 다리·카메라 기록·로봇 작업 이어받기·C11) 없이 읽기만, 조작(POST) 모두 거절
    python3 serve.py --no-live         # 실데이터 없이 시연 화면만 (조작도 끔)
    python3 serve.py --allow-host 이름  # 이 이름으로 열 때도 조작을 받기 (여러 번 가능)
-s: 사용자 site 의 numpy 와 시스템 scipy 충돌 회피 (보정 도구 scan_correct.py·c8_correct.py 에도 그대로 넘긴다). autostart.sh bonding 이 이렇게 띄운다.
예전 오차보정 대시보드(error_compensator/dashboard.py, 8770)가 떠 있으면 시작하지 않는다 (engine.start).

GET  /api/live            장비 상태(engine.py)와 이 PC 상태를 모은 한 덩어리 (live.py) + 조작 진행 (ctl.py)
POST /api/ctl/restart     {"dev": "camera"|"robot"} 드라이버 다시 시작
POST /api/ctl/robot-mode {"mode": "auto"|"manual"} 로봇팔 조작 모드 (수동 = 로봇 드라이버 끔 · 자동 = 다시 띄움)
POST /api/ctl/dispense-test  토출 테스트 (test 경로) · POST /api/ctl/stop  로봇 작업 정지
POST /api/ctl/purge {"seconds": N} 본딩 토출 · POST /api/ctl/purge-stop
POST /api/ctl/settings {…} 작업 설정 · job-start {"parts": [1,4,5]} 본딩 순서대로 · job-stop · job-resume · job-cancel
POST /api/ctl/fr5 {"action": "enable"|"home"[, "reset": true = 홈 복귀 성공하면 멈춘 작업 정리]} · camera-mode {"mode": "proj"|"warm"|"off"}
POST /api/ctl/dev-pin {"pin"} 개발자 모드 잠금 풀기 → {ok, tries, locked, wait} · dev-pin-set {"old", "new"} 비밀번호 바꾸기 (SSD dev_pin.json 에 해시)
POST /api/ctl/cam-check 현재 상태 촬영 (3D + 2D, 스캔 폴더 check/) · cam-2d {"exposure","aperture","brightness","gain"} 2D 시험 촬영 · cam-2d-save {…} 2D 설정 저장
GET  /api/events?after=N  장비 이벤트 기록 (events.py — 로봇팔 상태 변화 · 드라이버 ERROR/WARN · 서버 기록 줄 · PC 이상), 개발자 «로그»가 읽음
GET  /api/report?ids=..   리포트 ZIP (report.md + 토출 기록 내려받기: 사진 · PCD · 실행 기록) — check=1 이면 크기만
GET  /api/inputs · runs · result · scan_points · image2d · export · fr5/model · fr5/joints · cad_mesh, /out/* · /fr5/mesh/*
                          개발자 모드 «상세 화면» 카드(js/detail.js)가 읽는 것 (engine.Routes, 읽기만 — 11-05 옛 상세 화면 /ec/ 은 지움)
기록: 화면과 /media/jet/data/AIglass_dashboard/logs/bonding_dashboard.log 에 «날짜 시각 내용»
연결은 같은 네트워크(인터페이스 서브넷 · Tailscale · 링크 로컬)에서 온 것만 받는다 (예전 8770 --lan 과 같음).
조작(POST /api/ctl/*)은 이 화면(Host·Origin 이 이 PC, X-Bonding-Dashboard 머리)에서 온 것만 받는다. 인증은 없다.
"""
import argparse
import functools
import http.server
import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import time
import urllib.parse

import engine as E
import export
from ctl import Control, CtlError
from events import EV
from live import Live
from logbook import log


def local_nets():
    """이 PC 의 인터페이스 주소·서브넷 (ip -j addr) — 같은 네트워크에서 온 요청인지 보는 데 쓴다."""
    nets, addrs = [], set()
    try:
        out = subprocess.run(['ip', '-j', 'addr'], capture_output=True, text=True, timeout=5).stdout
        for itf in json.loads(out or '[]'):
            for a in itf.get('addr_info') or []:
                try:
                    i = ipaddress.ip_interface('%s/%s' % (a['local'], a['prefixlen']))
                except (KeyError, ValueError):
                    continue
                nets.append(i.network)
                addrs.add(str(i.ip))
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    nets += [ipaddress.ip_network('127.0.0.0/8'), ipaddress.ip_network('::1/128'),
             ipaddress.ip_network('100.64.0.0/10'), ipaddress.ip_network('fd7a:115c:a1e0::/48')]     # Tailscale
    return nets, addrs


def client_ip(addr):
    """보낸 쪽 주소 → ip_address (IPv6 소켓의 ::ffff:a.b.c.d 는 IPv4 로, %zone 은 뺌). 못 읽으면 None."""
    try:
        a = ipaddress.ip_address(addr.split('%')[0])
    except ValueError:
        return None
    return a.ipv4_mapped if getattr(a, 'ipv4_mapped', None) else a


class Handler(E.Routes, http.server.SimpleHTTPRequestHandler):
    live = None
    ctl = None
    passive = False
    extra_hosts = ()
    _nets = (0.0, [], set())
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        '.html': 'text/html; charset=utf-8',
        '.js': 'text/javascript; charset=utf-8',
        '.css': 'text/css; charset=utf-8',
        '.md': 'text/markdown; charset=utf-8',
        '.json': 'application/json; charset=utf-8',
    }

    # 정적 파일은 화면에 쓰는 것만 (2026-11-06 사용자 «대시보드는 동작하고 코드만 못 보게»): README·셸 스크립트·서비스 파일·
    # tools/·폴더 목록은 내보내지 않는다. 나머지 경로(/api/·/out/·/fr5/ …)는 위에서 E.Routes 가 먼저 답한다
    STATIC_OK = re.compile(r'^/(index\.html)?$|^/(js|dc|vendor)/[\w.\-]+\.(js|html|css|map|png|svg|ico|woff2?)$')

    def end_headers(self):
        # the .dc.html files are read on every load, so edits show up after a refresh
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def do_GET(self):
        path = self.path.split('?', 1)[0]
        if path == '/api/live':
            if not self.live:
                return self.send_json(404, {'error': '실데이터가 꺼져 있어요 (serve.py --no-live)'})
            try:
                snap = self.live.snapshot()
                if self.ctl:
                    snap['ctl'] = self.ctl.state()
                snap['ev'] = EV.head()                   # 이벤트 기록 마지막 번호 — 바뀌면 화면이 /api/events 로 가져감
                return self.send_json(200, snap)
            except Exception as e:                   # 모으는 중 오류 — 화면은 «연결 끊김»으로 보인다
                return self.send_json(500, {'error': '%s: %s' % (type(e).__name__, e)})
        if path == '/api/events':                      # 개발자 «로그»: 장비 이벤트 (events.py) — after=<seq> 다음 것만
            if not self.live:
                return self.send_json(404, {'error': '실데이터가 꺼져 있어요'})
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            try:
                after = int((q.get('after') or ['0'])[0])
            except ValueError:
                after = 0
            return self.send_json(200, EV.since(after))
        if path == '/api/report':
            return self.export()
        if self.ctl and E.owns(path):                # 상세 카드가 읽는 API (engine.Routes)
            if self.post_ok(header=None):
                self.eng_get()
            return
        if path.startswith(('/api/', '/backup/', '/__pycache__/')) or path.endswith(('.py', '.pyc')) or not self.STATIC_OK.match(path):
            return self.send_json(404, {'error': '없는 주소'})
        return super().do_GET()

    def do_HEAD(self):
        if not self.STATIC_OK.match(self.path.split('?', 1)[0]):   # GET 과 같게 — 화면 파일 말고는 있는지도 알리지 않음
            return self.send_error(404)
        return super().do_HEAD()

    # ------------------------------------------------------------------ 조작
    @classmethod
    def nets(cls):
        t, nets, addrs = cls._nets
        if time.time() - t > 60:
            nets, addrs = local_nets()
            cls._nets = (time.time(), nets, addrs)
        return nets, addrs

    def post_ok(self, header='X-Bonding-Dashboard'):
        """조작 요청 검사 — 아니면 403 을 보내고 False.
        Host 가 이 PC 의 주소·이름 (DNS rebinding 차단), Origin 이 있으면 Host 와 같음, 화면이 붙이는 머리 header (값 1 —
        이 화면 X-Bonding-Dashboard, None 이면 빼고 — 링크로 받는 내려받기·상세 카드 GET), 보낸 쪽이 이 PC 의 네트워크(인터페이스 서브넷 · Tailscale)."""
        nets, addrs = self.nets()
        host = (self.headers.get('Host') or '').strip().lower()
        h = host[1:host.find(']')] if host.startswith('[') else host.rsplit(':', 1)[0] if host.count(':') == 1 else host
        name = socket.gethostname().lower()
        ok_host = h in addrs or h in ('localhost', '127.0.0.1', '::1', name, name + '.local') or h in self.extra_hosts or h.endswith('.ts.net')
        org = self.headers.get('Origin')
        client = client_ip(self.client_address[0])
        why = ('허용되지 않은 Host: %s (--allow-host)' % host if not ok_host else
               '다른 출처에서 온 요청' if org and (org == 'null' or urllib.parse.urlparse(org).netloc.lower() != host) else
               '대시보드 화면에서만' if header and self.headers.get(header) != '1' else
               '같은 네트워크에서만' if not client or not any(client in n for n in nets if n.version == client.version) else '')
        if why:
            self.send_json(403, {'error': why})
            return False
        return True

    def do_POST(self):
        path = self.path.split('?', 1)[0]
        if not path.startswith('/api/'):
            return self.send_json(404, {'error': '없는 주소'})
        if not self.ctl:
            return self.send_json(404, {'error': '조작이 꺼져 있어요 (serve.py --no-live)'})
        if self.passive:
            return self.send_json(403, {'error': '시험 모드(--passive)라 조작을 받지 않아요'})
        if not path.startswith('/api/ctl/'):
            return self.send_json(404, {'error': '없는 주소'})
        if not self.post_ok():
            return
        try:
            n = int(self.headers.get('Content-Length') or 0)
            p = json.loads(self.rfile.read(n) or b'{}') if n else {}
            who = self.client_address[0]
            if path == '/api/ctl/dev-pin':                  # 개발자 모드 잠금 풀기 (비밀번호는 기록에 남기지 않음)
                return self.send_json(200, self.ctl.dev_pin(p.get('pin'), who))
            if path == '/api/ctl/dev-pin-set':
                return self.send_json(200, self.ctl.dev_pin_set(p.get('old'), p.get('new'), who))
            if path == '/api/ctl/restart':
                log('[ctl] %s 가 드라이버 다시 시작 요청: %s' % (who, p.get('dev')))
                return self.send_json(200, self.ctl.restart(p.get('dev')))
            if path == '/api/ctl/robot-mode':               # 로봇팔 자동 조작 · 수동 조작 (수동 = 드라이버 끔)
                return self.send_json(200, self.ctl.robot_mode(p.get('mode'), who))
            if path == '/api/ctl/dispense-test':
                log('[ctl] %s 가 토출 테스트 요청' % who)
                return self.send_json(200, self.ctl.dispense_test())
            if path == '/api/ctl/stop':
                log('[ctl] %s 가 정지 요청' % who)
                return self.send_json(200, self.ctl.stop())
            if path == '/api/ctl/purge':
                log('[ctl] %s 가 본딩 토출 요청: %s초' % (who, p.get('seconds')))
                return self.send_json(200, self.ctl.purge(p.get('seconds')))
            if path == '/api/ctl/purge-stop':
                log('[ctl] %s 가 본딩 토출 멈춤 요청' % who)
                return self.send_json(200, self.ctl.purge_stop())
            if path == '/api/ctl/settings':
                return self.send_json(200, self.ctl.set_settings(p, who=self.client_address[0]))
            if path == '/api/ctl/job-start':
                log('[ctl] %s 가 작업 시작 요청: %s' % (who, p.get('parts')))
                return self.send_json(200, self.ctl.job_start(p.get('parts')))
            if path == '/api/ctl/job-stop':
                log('[ctl] %s 가 작업 정지 요청' % who)
                return self.send_json(200, self.ctl.job_stop())
            if path == '/api/ctl/job-resume':
                log('[ctl] %s 가 작업 이어 하기 요청' % who)
                return self.send_json(200, self.ctl.job_resume())
            if path == '/api/ctl/job-cancel':
                return self.send_json(200, self.ctl.job_cancel())
            if path == '/api/ctl/fr5':
                log('[ctl] %s 가 FR5 %s 요청' % (who, p.get('action')))
                return self.send_json(200, self.ctl.fr5(p.get('action'), reset=bool(p.get('reset'))))
            if path == '/api/ctl/camera-mode':
                log('[ctl] %s 가 카메라 대기 모드 요청: %s' % (who, p.get('mode')))
                return self.send_json(200, self.ctl.camera_mode(p.get('mode')))
            if path == '/api/ctl/cam-check':
                log('[ctl] %s 가 카메라 현재 상태 촬영 요청' % who)
                return self.send_json(200, self.ctl.cam_check())
            if path == '/api/ctl/cam-2d':
                log('[ctl] %s 가 2D 시험 촬영 요청' % who)
                return self.send_json(200, self.ctl.cam_2d(p))
            if path == '/api/ctl/cam-2d-save':
                log('[ctl] %s 가 2D 촬영 설정 저장 요청' % who)
                return self.send_json(200, self.ctl.cam_2d_save(p))
            return self.send_json(404, {'error': '없는 주소'})
        except CtlError as e:
            log('[ctl] 거절: %s' % e)
            return self.send_json(409, {'error': str(e)})
        except Exception as e:
            log('[ctl] 오류: %s: %s' % (type(e).__name__, e))
            return self.send_json(500, {'error': '%s: %s' % (type(e).__name__, e)})

    # ------------------------------------------------------------------ 리포트 ZIP (사진 · PCD · 실행 기록 + report.md)
    def export(self):
        if not self.ctl:
            return self.send_json(404, {'error': '실데이터가 꺼져 있어요 (serve.py --no-live)'})
        if not self.post_ok(header=None):
            return
        q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        ids = [s for s in (q.get('ids') or [''])[-1].split(',') if s]
        if not ids:
            return self.send_json(400, {'error': '고른 실행 기록이 없어요'})
        try:
            if (q.get('check') or [''])[-1] == '1':
                return self.send_json(200, export.check(ids))
            fn, n = export.build(ids, stats=(q.get('stats') or [''])[-1] == '1')     # stats=1: report.md 에 부품별 본딩 시간 표
        except CtlError as e:
            return self.send_json(409, {'error': str(e)})
        except Exception as e:
            log('[export] 오류: %s: %s' % (type(e).__name__, e))
            return self.send_json(500, {'error': '%s: %s' % (type(e).__name__, e)})
        name = 'bonding-report_%s_%d.zip' % (time.strftime('%Y%m%d_%H%M%S'), n)
        try:
            self.send_response(200)
            self.send_header('Content-Type', 'application/zip')
            self.send_header('Content-Length', str(os.path.getsize(fn)))
            self.send_header('Content-Disposition', "attachment; filename*=UTF-8''%s" % urllib.parse.quote(name))
            self.end_headers()
            with open(fn, 'rb') as f:
                shutil.copyfileobj(f, self.wfile, 1 << 20)
            log('[export] %s 에 %s 보냄' % (self.client_address[0], name))
        except (BrokenPipeError, ConnectionResetError):
            log('[export] 받는 쪽이 끊었어요 (%s)' % name)
        finally:
            export._rm(fn)

    def send_json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        if not str(args[1] if len(args) > 1 else '').startswith(('2', '3')):
            log('[http] %s %s' % (self.client_address[0], fmt % args))


class Server(http.server.ThreadingHTTPServer):
    """같은 네트워크(인터페이스 서브넷 · Tailscale · 루프백 · 링크 로컬)에서 온 연결만 — 공인 IPv6 등 밖에서 온 것은 바로 끊는다 (예전 8770 --lan).
    dual = IPv4·IPv6 한 소켓 (:: 에 V6ONLY 끔 — 핫스팟처럼 기기끼리 IPv6 로만 통하는 망)."""
    daemon_threads = True
    dual = False
    refused = set()

    def server_bind(self):
        if self.dual:
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        super().server_bind()

    def verify_request(self, request, client_address):
        a = client_ip(client_address[0])
        if a and (a.is_loopback or a.is_link_local):
            return True
        nets = Handler.nets()[0]
        if a and any(a in n for n in nets if n.version == a.version and not n.is_loopback):
            return True
        if a and len(nets) <= 4 and a.is_private:        # ip 명령을 못 읽음 (루프백·Tailscale 만) — 사설 주소는 받는다
            return True
        if client_address[0] not in self.refused:
            self.refused.add(client_address[0])
            log('[serve] 다른 네트워크에서 온 연결을 끊음: %s' % client_address[0])
        return False


class Server6(Server):
    address_family = socket.AF_INET6
    dual = True


def local_ips():
    ips = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('10.255.255.255', 1))
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith('127.'))


def main():
    ap = argparse.ArgumentParser(description='스마트 글라스 본딩 대시보드')
    ap.add_argument('--host', default='0.0.0.0')
    ap.add_argument('--port', type=int, default=int(os.environ.get('DASHBOARD_PORT', '8080')))
    ap.add_argument('--no-live', action='store_true', help='실데이터·조작 없이 시연 화면만')
    ap.add_argument('--passive', action='store_true', help='시험: 장비에 닿는 것 없이 읽기만 (조작 거절)')
    ap.add_argument('--allow-host', action='append', default=[], help='조작을 받을 Host 이름 추가')
    args = ap.parse_args()
    root = os.path.dirname(os.path.abspath(__file__))
    handler = functools.partial(Handler, directory=root)
    try:
        if args.host in ('0.0.0.0', '', '::'):
            try:
                httpd = Server6(('::', args.port), handler)
            except OSError as e:                         # IPv6 를 끈 PC — IPv4 만
                if e.errno == 98:
                    raise
                httpd = Server(('0.0.0.0', args.port), handler)
        else:
            httpd = Server((args.host, args.port), handler)
    except OSError as e:
        raise SystemExit('포트 %d 를 열지 못했어요 (%s) — 이미 떠 있나요? --port 로 다른 번호를' % (args.port, e))
    if not args.no_live:
        if not args.passive:
            EV.hook()                                    # 서버 기록 줄 → 이벤트 (엔진 시작 줄부터)
        E.start(passive=args.passive)                    # 장비 서버 — 예전 8770 이 떠 있으면 여기서 멈춘다
        Handler.live = Live()
        Handler.live.start()
        Handler.ctl = Control()
        Handler.passive = args.passive
        if not args.passive:
            EV.start(live=Handler.live)                  # 로봇팔 상태 · 드라이버 ERROR/WARN · PC 감시 (events.py)
    Handler.extra_hosts = tuple(h.lower() for h in args.allow_host)
    print('본딩 대시보드 실행 중 · 종료는 Ctrl+C')
    print('  이 장비에서:  http://localhost:%d' % args.port)
    if args.host in ('0.0.0.0', ''):
        for ip in local_ips():
            print('  같은 네트워크: http://%s:%d' % (ip, args.port))
    print('  실데이터: ' + ('끔 (--no-live)' if args.no_live else '시험 모드 — 읽기만, 조작 거절 (--passive)' if args.passive else
                            '장비 서버(engine.py)를 이 프로세스에서'))
    print('  기록: 이 창 + %s' % export.os.path.join('/media/jet/data/AIglass_dashboard/logs', 'bonding_dashboard.log'))
    log('[serve] 시작 · 포트 %d · %s' % (args.port, '시연만' if args.no_live else '시험 모드 (읽기만)' if args.passive else '장비 서버 포함'))
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
