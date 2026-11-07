#!/bin/bash
# 정합 파이프라인 병렬 실행 (사용자 요청 2026-11-02 «스레드 사용 가능한 파트 적용, 정확도 유지»).
# 계산은 원본 스크립트와 같고, 서로 독립인 단계·부품만 동시에 돈다. 결과는 차례로 돌린 원본과 비트 단위로 같다
# (segment 의 지그 평면 RANSAC 은 원본도 실행마다 달라지므로, 같은 평면을 주었을 때 같다).
#   1  segment_par.py run                          (회전각 탐색·라벨 ICP 5개·자석·테두리 동시)
#   2  piecewise_par.py (R12, 95 ICP 동시) | jig_warp.py | segment_par.py plot   — 셋 동시
#   3  contact_lift_par.py × 부품 3개 동시        (각 부품 안 시작점 3개는 원본처럼 동시)
#   4  path_from_registration.py × 경로 3개 동시
# 사용 (src 에서): bash run_pipeline_par.sh <series>
#   환경변수: PY(기본 ../.venv/bin/python) SG_PAR_WORKERS(기본 8 — 2·3 단계 작업 프로세스 수, 로봇 ROS 몫으로 코어를 남긴다)
#            SG_PAR_R15=opt|orig(기본 opt = R15-Optimized) SG_PATH_SRC(기본 ../data/bonding_path/aiglass_ws_bonding_path1030)
#            SG_PAR_PATHS(기본 "1:1 4:2 5:3" = 경로번호:부품 — R15 는 여기 나온 부품만 돈다, 예 "5:3" 이면 오른 다리만)
#            SEGMENT_CMD(segment 명령 바꾸기, 시험용)
set -uo pipefail
S=${1:?series}
export SG_SERIES=$S
export OPENBLAS_THREAD_TIMEOUT=${OPENBLAS_THREAD_TIMEOUT:-4}   # 쉬는 BLAS 스레드가 바로 잠들게 (스레드 수·계산은 그대로) — 프로세스 여럿이 코어를 서로 뺏지 않게
PY=${PY:-../.venv/bin/python}
SRCSET=${SG_PATH_SRC:-../data/bonding_path/aiglass_ws_bonding_path1030}
PATHS=${SG_PAR_PATHS:-"1:1 4:2 5:3"}
BASE=R12_piecewise_tukey_multistart
TAG=$([ "${SG_PAR_R15:-opt}" = opt ] && echo R15opt || echo R15)
LOG=../results/par_logs/$S
mkdir -p "$LOG"
T0=$(date +%s.%N)
now() { date +%s.%N; }
stamp() { printf "%-34s %7.1f s\n" "$1" "$(echo "$(now) - $2" | bc)" | tee -a "$LOG/timing.txt"; }
fail() { echo "FAILED: $1 (로그 $LOG/$1.log)" | tee -a "$LOG/timing.txt"; exit 1; }
: > "$LOG/timing.txt"
echo "series $S  workers ${SG_PAR_WORKERS:-8}  R15 $TAG  $(date '+%F %T')" | tee -a "$LOG/timing.txt"

t=$(now)
${SEGMENT_CMD:-nice -n 10 $PY segment_par.py run} > "$LOG/segment.log" 2>&1 || fail segment
stamp "1 segment" "$t"

t=$(now)
nice -n 10 $PY piecewise_par.py > "$LOG/R12.log" 2>&1 & p1=$!
nice -n 10 $PY jig_warp.py > "$LOG/jig_warp.log" 2>&1 & p2=$!
nice -n 10 $PY segment_par.py plot > "$LOG/segment_plot.log" 2>&1 & p3=$!
wait $p2 || fail jig_warp
wait $p3 || fail segment_plot
wait $p1 || fail R12
stamp "2 R12 | jig_warp | segment plot" "$t"

t=$(now)
pids=(); bodies=()
for pb in $PATHS; do b=${pb##*:}; [[ " ${bodies[*]} " == *" $b "* ]] || bodies+=("$b"); done
# 안경테(1)가 가장 오래 걸려 전체 시간을 정한다 → 안경테는 nice 5, 다리(2·3)는 nice 15 로 남는 코어를 쓴다 (우선순위만, 계산 그대로).
# 같은 우선순위로 셋을 돌리면 안경테가 다리와 코어를 나눠 오히려 늦어졌다 (s1101_170235: 안경테 design 시작 329 → 418 s, 2026-11-02).
for B in "${bodies[@]}"; do
  SG_LIFT_BODY=$B SG_LIFT_BASE=$BASE nice -n $([ $B = 1 ] && echo 5 || echo 15) $PY contact_lift_par.py > "$LOG/R15_b$B.log" 2>&1 & pids+=($!)
done
for i in "${!pids[@]}"; do wait ${pids[$i]} || fail "R15_b${bodies[$i]}"; done
stamp "3 R15 (부품 ${bodies[*]})" "$t"

t=$(now)
pids=(); names=()
for pb in $PATHS; do
  p=${pb%%:*}; b=${pb##*:}
  exp=${TAG}_lift_CR_h15_lb1$([ "$b" = 1 ] || echo "_b$b")
  nice -n 10 $PY path_from_registration.py --exp "$exp" --paths "$p" --src "$SRCSET" > "$LOG/path$p.log" 2>&1 & pids+=($!); names+=("path$p")
done
for i in "${!pids[@]}"; do wait ${pids[$i]} || fail "${names[$i]}"; done
stamp "4 paths" "$t"
stamp "TOTAL" "$T0"
