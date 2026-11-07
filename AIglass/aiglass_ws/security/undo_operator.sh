#!/bin/bash
# setup_operator.sh 되돌리기 — 예전처럼 jet 로그인 때 로봇·카메라·대시보드를 띄우고 SSD 는 로그인 때 udisks 로.
#   sudo bash ~/aiglass_ws/security/undo_operator.sh
# model 계정은 지울지 묻는다 (그 홈의 파일 — 작업자가 받은 기록 ZIP 등 — 도 같이 지워진다). /home/jet 750 은 예전 그대로라 둔다.
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "sudo 로 실행할 것: sudo bash $0"; exit 1; }
OP=model
MARK='# aiglass-security 2026-11-06'
SSD_UUID=A6C2122CC212016B
BK=/home/jet/aiglass_ws/backup/security_undo_$(date +%Y%m%d_%H%M%S)
mkdir -p "$BK"; cp -p /etc/fstab /etc/gdm3/custom.conf "$BK"/; chown -R jet:jet "$BK"
say() { echo "[undo] $*"; }

systemctl disable aiglass-stack.service >/dev/null 2>&1 || true
rm -f /etc/systemd/system/aiglass-stack.service; systemctl daemon-reload
say "aiglass-stack.service 끔 (지금 도는 tmux 세션은 그대로 — jet 로그인 때 GNOME 자동 시작이 다시 띄운다)"

python3 - "$MARK" "$SSD_UUID" <<'EOF'
import sys
mark, uuid = sys.argv[1], sys.argv[2]
p = '/etc/fstab'
lines = open(p, encoding='utf-8').read().splitlines(keepends=True)
out = [l for l in lines if not (l.startswith(mark) or l.startswith('UUID=%s ' % uuid))]
open(p, 'w', encoding='utf-8').writelines(out)
p = '/etc/gdm3/custom.conf'
lines = open(p, encoding='utf-8').read().splitlines(keepends=True)
out, skip = [], 0
for l in lines:
    if l.startswith(mark): skip = 2; continue                 # 표시 줄 + 그 아래 두 줄 (AutomaticLoginEnable · AutomaticLogin)
    if skip and l.strip().startswith('AutomaticLogin'): skip -= 1; continue
    out.append(l)
open(p, 'w', encoding='utf-8').writelines(out)
EOF
findmnt --verify --tab-file /etc/fstab >/dev/null 2>&1 || { echo "[undo] /etc/fstab 검사 실패 — 백업 $BK/fstab 로 되돌림"; install -m 644 -o root -g root "$BK/fstab" /etc/fstab; exit 1; }
say "/etc/fstab 의 SSD 줄 · GDM 자동 로그인 지움 (백업 $BK)"
rm -f /usr/local/bin/bonding-dashboard-open

if id "$OP" >/dev/null 2>&1; then
    read -r -p "[undo] 계정 $OP 와 그 홈 폴더를 지울까요? [y/N] " a
    if [ "${a:-n}" = y ]; then deluser --remove-home "$OP"; say "계정 $OP 지움"; else say "계정 $OP 는 둠 (로그인 화면에 남음)"; fi
fi
say "끝 — 다시 부팅하면 예전처럼 (jet 로그인 → 로봇·카메라·대시보드)"
