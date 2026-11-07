#!/bin/bash
# 로그인(자동 로그인) 때 로봇·카메라·본딩 대시보드를 tmux 세션 "aiglass" 의 창 셋에 띄운다.
#   ~/.config/autostart/aiglass-autostart.desktop 이 GNOME 로그인 때 인자 없이 실행한다.
#   2026-11-04: ~/unicon/autostart.sh (세션 unicon) 에서 옮김 — 로봇 드라이버·카메라 overlay·디스펜서·대시보드 모두 ~/aiglass_ws 하나에서.
#   2026-11-05: 본딩 대시보드(~/dashboard, 8080)가 장비 서버(engine.py)를 품는다. 예전 오차보정 대시보드(error_compensator/dashboard.py, 8770)와
#               옛 상세 화면(/ec/)은 같은 날 사용자 요청으로 지웠다 (git 저장소 기록에만 남음).
#
#   보기 (SSH 에서도):  tmux attach -t aiglass      창 바꾸기 Ctrl+b 0/1/2 (robot / camera / bonding), 빠져나오기 Ctrl+b d
#   하나만 다시 켜기:   ~/aiglass_ws/autostart.sh robot | camera | bonding   (이미 떠 있으면 안 띄움)
#
# 로봇 launch 는 E-stop 이 풀리면 스스로 복구하지만(estop_auto_recovery), 다른 이유로 멈췄을 때·자동 복구가 실패했을 때는
# 터미널 Enter 로 복구하므로 화면 없이(nohup) 돌리지 않고 tmux 창에서 돌린다.
# 프로그램이 끝나거나 Ctrl+C 로 멈추면 그 창은 출력을 남긴 채 bash 로 바뀐다 (.bashrc 환경).
# 기록: tmux 화면, ros2 launch 로그는 ~/.ros/log (tmpfs), 본딩 대시보드는 SSD logs/bonding_dashboard.log.

# set -u 는 쓰지 않는다: ROS setup.bash 가 정의 안 된 변수를 읽는다.

SELF=$(readlink -f "$0")
SESSION=aiglass
ROBOT_IP=192.168.58.2                     # FR5 제어박스 (eno1)
CAMERA_IP=172.28.60.5                     # Zivid (eno1)
SSD_UUID=A6C2122CC212016B                 # nvme0n1p2 라벨 data (NTFS) — /etc/fstab 으로 부팅 때 붙음, 안 붙었으면 mount_ssd
SSD_DIR=/media/jet/data                   # 2026-11-06 «/media/jet/새 볼륨» 에서 옮김 (예전 경로는 이리로 가는 링크 — ~/bin/ssd_to_data.sh)
BOOT_LOG=/home/jet/.ros/log/autostart.log # tmpfs (eMMC 쓰기 멈춤 피함)
# Fast DDS 정기 알림 3초 → 0.5초 (2026-11-04). 새 ROS 프로세스(검증·실행)가 이 스택을 찾는 대기가
# 평균 1.6초 → 0.35초. 이유는 그 파일 안 설명. robot·camera 창의 ros2 launch 가 읽는다.
FASTDDS_XML=/home/jet/aiglass_ws/fastdds_discovery.xml

say() { echo "[autostart] $(date '+%F %T') $*"; }

# 이미 떠 있으면 다시 띄우지 않는다 (같은 도메인 119 에 로봇 드라이버·카메라가 둘이면 안 됨).
# 패턴 첫 글자를 [] 로 감싸 pgrep -f 가 자기 셸을 잡지 않게 한다.
already() {
    if pgrep -f "$1" >/dev/null; then
        say "$2 이(가) 이미 떠 있어 띄우지 않음:"
        pgrep -af "$1" | cut -c1-150
        return 0
    fi
    return 1
}

# 부팅 직후면 http-time-sync(부팅 20초 뒤 한 번)가 시계를 맞출 때까지 기다린다 (최대 90초).
# 노드가 뜬 뒤 시계가 뛰면 /joint_states 시각 비교가 어긋난다.
wait_clock() {
    [ "$(cut -d. -f1 /proc/uptime)" -gt 300 ] && return
    say "시계 맞추기(http-time-sync) 기다리는 중…"
    for _ in $(seq 45); do
        [ "$(systemctl show -p ExecMainExitTimestampMonotonic --value http-time-sync.service)" != 0 ] && return
        sleep 2
    done
    say "시계 맞추기를 90초 기다리다 넘어감"
}

# 장비가 ping 에 답할 때까지 기다린다. 기다렸다면 장비 안 서비스가 뜨도록 $3 초 더.
wait_ping() {
    ping -c1 -W1 "$1" >/dev/null 2>&1 && return
    say "$2 ($1) 응답 기다리는 중… (전원·랜선 확인)"
    until ping -c1 -W1 "$1" >/dev/null 2>&1; do sleep 2; done
    say "$2 응답함 — 서비스가 뜨도록 $3 초 더 기다림"
    sleep "$3"
}

mount_ssd() {
    mountpoint -q "$SSD_DIR" && return 0
    udisksctl mount -b "/dev/disk/by-uuid/$SSD_UUID" --no-user-interaction >/dev/null 2>&1
    mountpoint -q "$SSD_DIR"
}

# 창 안에서 돌린 프로그램이 끝나면 출력을 남긴 채 bash 로 바꾼다.
# trap 은 이 스크립트만 Ctrl+C 에 살아남게 한다 (자식인 ros2 launch·python 은 평소처럼 SIGINT 를 받는다).
finish() {
    say "$1 끝남 (종료 코드 $2). 다시 켜기: $SELF $1"
    exec bash -i
}

run_robot() {
    trap ':' INT
    already '[d]emo_gripper.launch.py' 로봇 && exec bash -i
    wait_clock
    wait_ping "$ROBOT_IP" "FR5 제어박스" 30
    # aiglass_ws 의 setup.bash 가 /opt/ros 와 zivid_ws(local_setup) 를 함께 불러온다. ~/unicon·lite6_ws 는 넣지 않는다.
    source /opt/ros/humble/setup.bash
    source /home/jet/aiglass_ws/install/setup.bash
    export ROS_DOMAIN_ID=119
    export FASTRTPS_DEFAULT_PROFILES_FILE=$FASTDDS_XML
    say "ros2 launch fairino5_v6_moveit2_config demo_gripper.launch.py mode:=real use_rviz:=false (도메인 $ROS_DOMAIN_ID)"
    ros2 launch fairino5_v6_moveit2_config demo_gripper.launch.py mode:=real use_rviz:=false
    finish robot $?
}

run_camera() {
    trap ':' INT
    already '[c]amera_warmup' 카메라 && exec bash -i
    wait_clock
    wait_ping "$CAMERA_IP" "Zivid 카메라" 20
    # zivid_ws(launch·예열 노드) 위에 aiglass_ws/src/zivid_camera(상태·온도 서비스를 더한 overlay 드라이버)가 얹힌다
    source /opt/ros/humble/setup.bash
    source /home/jet/aiglass_ws/install/setup.bash
    export ROS_DOMAIN_ID=119
    export FASTRTPS_DEFAULT_PROFILES_FILE=$FASTDDS_XML
    say "ros2 launch zivid_bringup 1_camera_warmup_fast.launch.py (도메인 $ROS_DOMAIN_ID)"
    ros2 launch zivid_bringup 1_camera_warmup_fast.launch.py
    finish camera $?
}

# SSD($SSD_DIR) 가 붙을 때까지 (기록 폴더를 import 때 정하므로 먼저 붙인다 — 아니면 기록이 eMMC error_compensator/scans·out 으로)
wait_ssd() {
    if ! mount_ssd; then
        say "SSD($SSD_DIR) 를 붙이지 못함 — 터미널에서 sudo mount $SSD_DIR 하면 이어서 켬"
        until mount_ssd; do sleep 5; done
    fi
}

# 본딩 대시보드 (2026-11-05 — 작업자가 쓰는 화면, http://<이 PC>:8080). 장비 서버(engine.py — 촬영·정합·승인·검증·로봇 실행·카메라·FR5·기록)를
# 같은 프로세스에서 돌린다.
# 기록은 이 창과 SSD logs/bonding_dashboard.log (serve.py 가 «날짜 시각» 을 붙여 씀). 바탕화면 «본딩 대시보드» = ~/dashboard/open_dashboard.sh
# -s: 사용자 site 의 numpy 와 시스템 scipy 충돌 회피 (보정 도구에도 넘김), PATH 의 cuda: 정합 GPU.
run_bonding() {
    trap ':' INT
    already 'dashboard/[s]erve.py' 본딩대시보드 && exec bash -i
    wait_ssd
    cd /home/jet/dashboard || exec bash -i
    export PATH=/home/jet/.local/bin:/usr/local/cuda/bin:$PATH PYTHONDONTWRITEBYTECODE=1
    say "python3 -s -u /home/jet/dashboard/serve.py (포트 8080, 장비 서버 포함)"
    python3 -s -u /home/jet/dashboard/serve.py
    finish bonding $?
}

start_session() {
    exec >>"$BOOT_LOG" 2>&1
    if tmux has-session -t "$SESSION" 2>/dev/null; then
        say "tmux 세션 $SESSION 이 이미 있어 그대로 둠"
        exit 0
    fi
    tmux start-server \; set-option -g history-limit 50000 \; \
        new-session -d -s "$SESSION" -c "$HOME" -n robot "exec '$SELF' robot" \; \
        new-window -t "$SESSION:1" -c "$HOME" -n camera "exec '$SELF' camera" \; \
        new-window -t "$SESSION:2" -c "$HOME" -n bonding "exec '$SELF' bonding" \; \
        select-window -t "$SESSION:0"
    say "tmux 세션 $SESSION 시작 (0 robot / 1 camera / 2 bonding) — 보기: tmux attach -t $SESSION"
}

case "${1:-}" in
    '')        start_session ;;
    robot)     run_robot ;;
    camera)    run_camera ;;
    bonding)   run_bonding ;;
    *)         echo "쓰임: $0 [robot|camera|bonding]   (인자 없으면 tmux 세션 $SESSION 에 셋 다)"; exit 2 ;;
esac
