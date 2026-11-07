# CSV 경로 대비 TCP 오차 (도포 구간)

실제 TCP = 관절 엔코더 값(/joint_states)의 FK. 높이 = CSV 법선 방향(+는 표면 위), 횡방향 = 진행 방향 기준 좌우.
계획 = 계획 궤적 TCP와 CSV의 차이(계획 오차). 단위 mm.

## dispense_test_path.csv (SUCCEEDED)

- 실행: `/home/jet/aiglass_ws/src/frcobot_ros2/fairino5_v6_moveit2_config/path_div/fin_json/execution_runs/20261105T023851_618774Z_249245`
- 도포 구간 샘플 3004개, 간격 0.020 s, 실제 TCP: FK of /joint_states (saved robot_description.urdf)
- 전체: 거리 평균 0.007 / p95 0.022 / 최대 0.109, 높이 평균 -0.001 / p95 0.019, 횡방향 p95 0.009, 계획 오차 최대 0.000

| label | 길이 | 샘플 | 거리 평균 | 거리 p95 | 거리 최대 | 높이 평균 | 높이 p95 | 횡 p95 | 계획 최대 | 시작점 | 끝점 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 120.0 | 3004 | 0.007 | 0.022 | 0.109 | -0.001 | 0.019 | 0.009 | 0.000 | 0.066 | - |

