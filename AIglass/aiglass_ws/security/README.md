# 코드 보호 — 작업자 계정 분리 (2026-11-06)

목표: **대시보드·로봇은 그대로 동작하고, 이 PC 앞의 작업자는 코드를 보거나 복사할 수 없게.** 원격(SSH·VS Code·Tailscale)은 그대로.

| | 지금 | 적용 뒤 |
|---|---|---|
| 부팅하면 화면 | jet 로그인 화면 (비밀번호) | **model 자동 로그인 → 본딩 대시보드 창** |
| 로봇·카메라·대시보드 | jet 이 로그인해야 뜸 (GNOME 자동 시작) | **부팅 때 jet 권한으로 뜸** (`aiglass-stack.service` → `autostart.sh`, tmux `aiglass`) |
| 코드 (`/home/jet`) | 모두 jet 이라 다 보임 | model 는 못 엶 (750) |
| SSD 기록 | 누구나 읽음 (NTFS) | jet 전용 (fstab `umask=077`) — 기록 내려받기는 대시보드로 |
| 대시보드 8080 정적 파일 | README·스크립트·폴더 목록도 나감 | 화면 파일만 (`~/dashboard/serve.py` STATIC_OK, 이미 적용) |

## 적용
```
sudo bash ~/aiglass_ws/security/setup_operator.sh   # model 비밀번호, jet 비밀번호 변경을 묻는다
sudo reboot
```
- **jet 비밀번호는 본인만** 알게 바꿀 것 — 작업자가 알면 jet 으로 들어와 다 볼 수 있다 (sudo 도 됨).
- 부팅 뒤 jet 으로 일할 때: 화면 오른쪽 위 메뉴 → 사용자 전환 → jet. 자리를 뜨면 잠금 (Super+L).
  jet 화면 자동 잠금 켜기 (jet 으로 로그인해서 한 번): `gsettings set org.gnome.desktop.screensaver lock-enabled true; gsettings set org.gnome.desktop.session idle-delay 300`
- 원격: SSH·VS Code 는 jet 그대로. RustDesk 는 «지금 화면» 을 보여 주므로 model 화면이 보인다 (jet 으로 바꾸려면 사용자 전환).
- 작업자는 tmux(로봇 드라이버 창의 Enter 복구 등)·bond_runner 같은 jet 터미널 일을 못 한다 — 대시보드(작업 화면·FR5·장비 상태)로.

## 부팅 뒤 확인
```
systemctl status aiglass-stack.service           # active (exited)
tmux ls                                          # aiglass: 3 windows (jet 으로)
findmnt "/media/jet/data"                      # OPTIONS 에 umask=077
sudo -u model ls /home/jet                    # Permission denied 여야 함
```

## 되돌리기
```
sudo bash ~/aiglass_ws/security/undo_operator.sh   # 서비스·fstab 줄·자동 로그인 지움, model 계정은 묻고 지움
sudo reboot
```

## 남는 한계
USB 로 부팅하거나 Jetson 복구 모드로 eMMC·SSD 를 직접 읽는 것은 못 막는다 (디스크 암호화가 필요 — 부팅마다 비밀번호 또는 재설치).
