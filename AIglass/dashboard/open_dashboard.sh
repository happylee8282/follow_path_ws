#!/bin/bash
# 본딩 대시보드를 이 PC 에서 앱 창(주소창·탭 없는 Chromium --app)으로 연다. 바탕화면·앱 목록의 «본딩 대시보드» 가 부른다.
# 본딩 대시보드(8080)가 안 떠 있으면 autostart.sh bonding 으로 tmux 세션 aiglass 의 bonding 창에 띄우고 뜰 때까지 기다린다.
# 장비 서버(촬영·정합·로봇 실행·카메라·FR5)도 이 서버 안에서 돈다 (2026-11-05 — 예전 8770 서버는 띄우지 않음).
# 다른 PC 에서는 브라우저로 http://<이 PC 주소>:8080/

PORT=8080
URL="http://localhost:$PORT/"
SESSION=aiglass
AUTOSTART=/home/jet/aiglass_ws/autostart.sh

listening() { ss -ltn "sport = :$1" 2>/dev/null | grep -q LISTEN; }

# tmux 세션 aiglass 의 창 $1 에서 autostart.sh $1 을 (다시) 띄운다
start_window() {
    if ! tmux has-session -t "$SESSION" 2>/dev/null; then
        tmux new-session -d -s "$SESSION" -n "$1" -c "$HOME" "exec '$AUTOSTART' $1"
    elif tmux list-windows -t "$SESSION" -F '#W' | grep -qx "$1"; then
        tmux respawn-window -k -t "$SESSION:$1" "exec '$AUTOSTART' $1"     # 끝난 창(남은 bash)을 다시
    else
        tmux new-window -d -t "$SESSION" -n "$1" -c "$HOME" "exec '$AUTOSTART' $1"
    fi
}

if ! listening "$PORT"; then
    notify-send -i system-run "본딩 대시보드" "대시보드가 꺼져 있어 띄우는 중… (tmux 세션 $SESSION, 창 bonding)" 2>/dev/null
    pgrep -f 'dashboard/[s]erve.py' >/dev/null || start_window bonding
    for _ in $(seq 60); do listening "$PORT" && break; sleep 1; done
    if ! listening "$PORT"; then
        notify-send -u critical -i dialog-error "본딩 대시보드" "60초 안에 안 떴다 — tmux attach -t $SESSION (창 bonding) 에서 확인 (SSD /media/jet/data 가 안 붙었으면 기다림)" 2>/dev/null
        exit 1
    fi
fi

# --enable-unsafe-swiftshader: 이 Jetson 의 snap Chromium 은 GPU 를 못 써 WebGL 이 막힌다 (개발자 모드 상세 화면 3D, 2026-11-04).
# Chromium 이 이미 떠 있으면 새 플래그는 무시되므로 Chromium 창을 모두 닫고 다시 열어야 적용된다.
exec /snap/bin/chromium --app="$URL" --class=BondingDashboard --enable-unsafe-swiftshader
