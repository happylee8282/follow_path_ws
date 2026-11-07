#!/usr/bin/env python3
"""tools/purge.py — 본딩 토출(퍼지): 디스펜서를 정한 초 동안 켰다가 끈다 (로봇은 움직이지 않음).

    source /opt/ros/humble/setup.bash && ROS_DOMAIN_ID=119 python3 tools/purge.py --seconds 30

1. /dispense/interlock (latched) 가 E-stop 차단이면 켜지 않는다.
2. /dispense/set true 로 켜고 (거절 이유를 받으려고 서비스로), 그 뒤 /dispense/cmd true 를 10 Hz 로 보낸다
   (디스펜서 노드는 true 가 cmd_timeout 0.5초 끊기면 스스로 끈다 — 이 스크립트가 죽어도 0.5초 안에 꺼진다).
3. 시간이 다 되거나 SIGINT/SIGTERM 을 받거나 E-stop 차단이 걸리면 /dispense/cmd false 와 /dispense/set false 로 끈다.

출력 (serve.py 의 ctl.py 가 한 줄씩 읽는다): PURGE ON · PURGE DONE <초> · PURGE STOPPED <초> · PURGE FAIL <이유>
"""
import argparse
import json
import signal
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Bool, String
from std_srvs.srv import SetBool


def say(s):
    print(s, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=float, required=True)
    ap.add_argument('--rate', type=float, default=10.0, help='true 를 보내는 횟수/초 (cmd_timeout 0.5초의 3배 이상 빠르게)')
    a = ap.parse_args()
    if not 1 <= a.seconds <= 600:
        say('PURGE FAIL 토출 시간은 1~600초예요')
        return 2

    stop = {'v': False}

    def on_signal(*_):
        stop['v'] = True
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    node = Node('bonding_dashboard_purge')
    pub = node.create_publisher(Bool, '/dispense/cmd', QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
    cli = node.create_client(SetBool, '/dispense/set')
    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    st = {'interlock': None}
    node.create_subscription(String, '/dispense/interlock', lambda m: st.__setitem__('interlock', m.data), latched)

    def spin_for(sec):
        end = time.monotonic() + sec
        while not stop['v']:
            left = end - time.monotonic()
            if left <= 0:
                break
            rclpy.spin_once(node, timeout_sec=left)

    def call(on, timeout=3.0):
        f = cli.call_async(SetBool.Request(data=on))
        end = time.monotonic() + timeout
        while not f.done() and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.05)
        return f.result() if f.done() else None

    def estop():
        try:
            il = json.loads(st['interlock'] or '{}')
        except ValueError:
            return ''
        return str(il.get('reason') or 'E-stop') if il.get('estop') else ''

    def off():
        for _ in range(3):
            pub.publish(Bool(data=False))
            time.sleep(0.02)
        if cli.service_is_ready():
            call(False, 2.0)

    on = False
    t0 = None
    try:
        if not cli.wait_for_service(timeout_sec=6.0):
            say('PURGE FAIL 디스펜서 노드(/dispense/set)가 안 보여요 — dispense.service 를 확인해 주세요')
            return 1
        spin_for(1.0)                                   # latched interlock 받기
        if stop['v']:
            say('PURGE STOPPED 0.0')
            return 0
        why = estop()
        if why:
            say('PURGE FAIL E-stop 차단 중이라 켜지 않아요 (%s)' % why)
            return 1
        r = call(True)
        if r is None or not r.success:
            say('PURGE FAIL 디스펜서가 켜기를 거절했어요: %s' % (r.message if r else '응답 없음'))
            off()
            return 1
        on, t0 = True, time.monotonic()
        say('PURGE ON')
        period = 1.0 / max(4.0, a.rate)
        fail = ''
        while not stop['v'] and time.monotonic() - t0 < a.seconds:
            pub.publish(Bool(data=True))
            spin_for(period)
            fail = estop()
            if fail:
                break
        el = time.monotonic() - t0
        off()
        on = False
        say('PURGE FAIL E-stop 으로 멈췄어요 (%s) · %.1f' % (fail, el) if fail else 'PURGE STOPPED %.1f' % el if stop['v'] else 'PURGE DONE %.1f' % el)
        return 0
    finally:
        if on:                                          # 예외로 빠져나갈 때도 끈다
            try:
                off()
            except Exception:
                pass
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    sys.exit(main())
