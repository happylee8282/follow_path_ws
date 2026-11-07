#!/bin/bash
# USB 릴레이 dispense 서비스(unicon/src/dispense)를 fairino_dispense 서비스로 교체한다.
#  1) 기존 dispense.service 정지 (노드는 종료 시 릴레이 OFF)
#  2) 새 unit 설치, enable, 시작
#  3) 기존 udev 규칙(/dev/dispenser)과 unicon/{src,build,install}/dispense 삭제
# 백업: /home/jet/unicon/dispense_usb_relay_backup_2026-10-16.tar.gz
# 사용법: sudo ./switch_from_usb_relay.sh
set -euo pipefail
cd "$(dirname "$0")"
WS=/home/jet/unicon
UNICON=/home/jet/unicon

[ -f "$WS/install/fairino_dispense/share/fairino_dispense/launch/dispense.launch.py" ] \
    || { echo "fairino_dispense가 빌드되어 있지 않다. colcon build --packages-select fairino_dispense 먼저."; exit 1; }
[ -f "$UNICON/dispense_usb_relay_backup_2026-10-16.tar.gz" ] || { echo "백업 tarball이 없다. 중단."; exit 1; }

echo "== 1. 기존 서비스 정지"
systemctl stop dispense.service || true
systemctl disable dispense.service || true

echo "== 2. 새 서비스 설치"
install -m 644 dispense.service /etc/systemd/system/dispense.service
systemctl daemon-reload
systemctl enable dispense.service
systemctl start dispense.service

echo "== 3. 기존 코드/규칙 삭제"
rm -f /etc/udev/rules.d/99-dispenser.rules
udevadm control --reload-rules || true
rm -rf "$UNICON/src/dispense" "$UNICON/build/dispense" "$UNICON/install/dispense"
# unicon/install/setup.bash는 .bashrc가 source하므로 남겨 둔다 (패키지만 비게 된다).

sleep 3
echo "== 상태"
systemctl --no-pager --full status dispense.service | head -12
echo "== 최근 로그"
journalctl -u dispense.service --no-pager -n 6
