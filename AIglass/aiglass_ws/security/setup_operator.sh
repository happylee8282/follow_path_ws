#!/bin/bash
# 작업자 계정 분리 — 대시보드·로봇·카메라는 지금처럼 jet 권한으로 돌고, 작업자는 model 계정에서 대시보드 화면만 쓴다.
# model 는 /home/jet(750)·SSD(jet 전용 마운트)를 열 수 없어 코드를 보거나 USB 로 복사할 수 없다.
#
#   sudo bash ~/aiglass_ws/security/setup_operator.sh      (되돌리기: sudo bash ~/aiglass_ws/security/undo_operator.sh)
#
# 하는 일 (다시 돌려도 같은 결과, 바꾸는 시스템 파일은 먼저 ~/aiglass_ws/backup/security_<시각>/ 에 복사):
#   1. model 계정 만들기 (sudo 없음, jet 그룹 아님) — 비밀번호를 묻는다
#   2. /home/jet 을 750 으로 (다른 계정은 못 엶)
#   3. 기록 SSD 를 부팅 때 /media/jet/data 에 jet 전용(umask 077)으로 붙이기 — /etc/fstab 한 줄 (2026-11-06 «새 볼륨» 에서 옮김)
#   4. 로봇·카메라·대시보드를 jet 로그인 없이 부팅 때 띄우기 — systemd aiglass-stack.service (autostart.sh 그대로)
#   5. model 자동 로그인 + 로그인하면 대시보드 앱 창 (/usr/local/bin/bonding-dashboard-open), 화면 잠금·꺼짐 끔
#   6. jet 비밀번호 바꾸기 (묻는다 — 작업자가 지금 jet 비밀번호를 알면 꼭 바꿀 것)
# 적용은 다시 부팅한 뒤부터. 지금 돌고 있는 로봇·대시보드는 건드리지 않는다.
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "sudo 로 실행할 것: sudo bash $0"; exit 1; }
OP=model
JET=jet
SEC=/home/$JET/aiglass_ws/security
SSD_UUID=A6C2122CC212016B
SSD_DIR=/media/jet/data
MARK='# aiglass-security 2026-11-06'
BK=/home/$JET/aiglass_ws/backup/security_$(date +%Y%m%d_%H%M%S)
mkdir -p "$BK"; cp -p /etc/fstab /etc/gdm3/custom.conf "$BK"/; chown -R $JET:$JET "$BK"
say() { echo "[setup] $*"; }

# 1. model 계정
if id "$OP" >/dev/null 2>&1; then
    say "계정 $OP 이미 있음"
else
    adduser --gecos "작업자" --disabled-password "$OP" >/dev/null
    say "계정 $OP 만듦 — 비밀번호를 정한다 (화면 잠금을 풀 때 등)"
    passwd "$OP"
fi
if id -nG "$OP" | tr ' ' '\n' | grep -qxE "sudo|$JET|adm|docker"; then
    echo "[setup] 경고: $OP 가 sudo/$JET/adm/docker 그룹에 있다 — 빼야 코드가 막힌다"; exit 1
fi

# 2. jet 홈
chmod 750 /home/$JET
say "/home/$JET = $(stat -c %A /home/$JET) (그룹 $JET: $(getent group $JET | cut -d: -f4))"

# 3. SSD — 부팅 때 jet 전용으로 (로그인 없이 대시보드가 기록을 쓸 수 있게)
mountpoint -q "$SSD_DIR" || mkdir -p "$SSD_DIR"           # 지금 붙어 있으면 그 자리 그대로
chown root:root /media/jet; chmod 750 /media/jet; setfacl -m u:$JET:rx /media/jet
# 형식 ntfs: 디스크 검사(root 의 findmnt --verify)가 읽는 종류와 같게 — 붙이는 것은 /sbin/mount.ntfs → ntfs-3g 그대로
# (11-06 첫 실행: ntfs-3g 로 적어 «on-disk ntfs 와 다름» 으로 검사 실패 → 되돌림)
if ! grep -q "$SSD_UUID" /etc/fstab; then
    printf '%s — SSD data 기록 전용, jet 만 (작업자 계정은 못 엶)\nUUID=%s /media/jet/data ntfs uid=%s,gid=%s,umask=077,windows_names,nofail,x-gvfs-hide,x-systemd.device-timeout=15s 0 0\n' \
        "$MARK" "$SSD_UUID" "$(id -u $JET)" "$(id -g $JET)" >> /etc/fstab
    say "/etc/fstab 에 SSD 줄 추가 (다음 부팅부터)"
else
    say "/etc/fstab 에 SSD 줄 이미 있음"
fi
if ! findmnt --verify --tab-file /etc/fstab >/dev/null 2>&1; then
    echo "[setup] /etc/fstab 검사 실패 — 백업 $BK/fstab 로 되돌림. 검사 결과:"
    findmnt --verify --verbose --tab-file /etc/fstab 2>&1 | grep -E "^\S|\[E\]" | grep -B1 "\[E\]" || true
    install -m 644 -o root -g root "$BK/fstab" /etc/fstab; exit 1
fi

# 4. 로봇·카메라·대시보드 — 부팅 때 jet 권한으로
install -m 644 "$SEC/aiglass-stack.service" /etc/systemd/system/aiglass-stack.service
systemctl daemon-reload
systemctl enable aiglass-stack.service >/dev/null 2>&1
say "aiglass-stack.service 켬 (다음 부팅부터 — 지금 도는 tmux 세션은 그대로)"

# 5. model 화면: 자동 로그인 + 대시보드 앱 창
install -m 755 "$SEC/bonding-dashboard-open" /usr/local/bin/bonding-dashboard-open
OH=$(getent passwd "$OP" | cut -d: -f6)
DESK='[Desktop Entry]
Type=Application
Name=본딩 대시보드
Exec=/usr/local/bin/bonding-dashboard-open
Icon=applications-engineering
Terminal=false
StartupWMClass=BondingDashboard'
for d in "$OH/.config/autostart" "$OH/Desktop" "$OH/.local/share/applications"; do
    mkdir -p "$d"; printf '%s\n' "$DESK" > "$d/bonding-dashboard.desktop"; chmod 755 "$d/bonding-dashboard.desktop"
done
chown -R "$OP:$OP" "$OH/.config" "$OH/Desktop" "$OH/.local"
# 바탕화면 아이콘을 «실행 허용» 없이 바로 열리게 (신뢰 표시) + 왼쪽 독에 고정 + 화면 잠금·꺼짐 끔 — model 의 설정에
sudo -u "$OP" -H dbus-run-session bash -c '
    gio set "$HOME/Desktop/bonding-dashboard.desktop" metadata::trusted true
    gsettings set org.gnome.shell favorite-apps "[\"bonding-dashboard.desktop\", \"org.gnome.Nautilus.desktop\"]"
    gsettings set org.gnome.desktop.screensaver lock-enabled false
    gsettings set org.gnome.desktop.session idle-delay 0' 2>/dev/null || say "참고: model 의 독 고정·아이콘 신뢰 표시를 못 했다 — 처음 한 번 아이콘 오른쪽 클릭 → «실행 허용»"
say "model: 바탕화면·앱 목록·독에 «본딩 대시보드» 아이콘, 로그인하면 자동으로 열림"
if ! grep -q "^AutomaticLogin *= *$OP" /etc/gdm3/custom.conf; then
    python3 - "$OP" "$MARK" <<'EOF'
import re, sys
op, mark = sys.argv[1], sys.argv[2]
p = '/etc/gdm3/custom.conf'
s = open(p, encoding='utf-8').read()
s = re.sub(r'(?m)^\s*AutomaticLogin(Enable)?\s*=.*\n', '', s)          # 예전 값 지움
s = s.replace('[daemon]\n', '[daemon]\n%s — 작업자 자동 로그인\nAutomaticLoginEnable = true\nAutomaticLogin = %s\n' % (mark, op), 1)
open(p, 'w', encoding='utf-8').write(s)
EOF
    say "GDM: $OP 자동 로그인 (다음 부팅부터)"
fi
sudo -u "$OP" dbus-run-session true 2>/dev/null || true

# 확인: operator 가 코드를 열 수 없는가, 대시보드에는 닿는가
FAIL=0
for f in /home/$JET/aiglass_ws/autostart.sh /home/$JET/dashboard/serve.py /home/$JET/aiglass_ws/sg_fast/c11_src/common.py "$SSD_DIR/읽어보기.txt"; do
    if sudo -u "$OP" test -r "$f" 2>/dev/null; then echo "[setup] 실패: $OP 가 읽을 수 있다 — $f"; FAIL=1; fi
done
if mountpoint -q "$SSD_DIR" && ! grep -q "umask=077" <(findmnt -no OPTIONS "$SSD_DIR"); then
    say "참고: SSD 는 지금 예전 방식(udisks)으로 붙어 있어 다시 부팅해야 jet 전용이 된다 (/media/jet 이 750 이라 지금도 $OP 는 못 엶)"
fi
sudo -u "$OP" curl -s -o /dev/null --max-time 5 http://localhost:8080/ && say "$OP → 대시보드 http://localhost:8080 닿음" || say "참고: 대시보드가 지금 안 떠 있다"
[ $FAIL = 0 ] && say "확인: $OP 는 코드·SSD 를 못 엶" || exit 1

# 6. jet 비밀번호
echo
read -r -p "[setup] jet 비밀번호를 지금 바꿀까요? 작업자가 지금 비밀번호를 알면 꼭 바꾸세요 [y/N] " a
[ "${a:-n}" = y ] && passwd $JET
echo
say "끝 — 다시 부팅하면 적용 (sudo reboot). 백업: $BK"
say "부팅 뒤: 화면 = $OP (대시보드 창), 로봇·카메라·대시보드 = jet 권한 tmux aiglass. jet 으로 일하려면 오른쪽 위 메뉴 → 사용자 전환."
