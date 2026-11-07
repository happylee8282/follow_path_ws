#!/bin/bash
# systemd 서비스(dispense.service)를 설치하고 부팅 시 자동 실행을 켠다.
# 먼저 ~/aiglass_ws 에서 `colcon build --packages-select fairino_dispense`가 되어 있어야 한다.
# 사용법: sudo ./install.sh
set -e
cd "$(dirname "$0")"

install -m 644 dispense.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable dispense.service
systemctl restart dispense.service

sleep 2
systemctl --no-pager status dispense.service
