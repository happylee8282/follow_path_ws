# CSV 경로 대비 TCP 오차 (도포 구간)

실제 TCP = 관절 엔코더 값(/joint_states)의 FK. 높이 = CSV 법선 방향(+는 표면 위), 횡방향 = 진행 방향 기준 좌우.
계획 = 계획 궤적 TCP와 CSV의 차이(계획 오차). 단위 mm.

## path2.csv (SUCCEEDED)

- 실행: `/home/jet/unicon/src/frcobot_ros2/fairino5_v6_moveit2_config/path_div/fin_json/execution_runs/20261030T040937_885837Z_b66263`
- 도포 구간 샘플 904개, 간격 0.020 s, 실제 TCP: FK of /joint_states (saved robot_description.urdf)
- 전체: 거리 평균 0.050 / p95 0.178 / 최대 0.358, 높이 평균 -0.009 / p95 0.172, 횡방향 p95 0.062, 계획 오차 최대 0.106

| label | 길이 | 샘플 | 거리 평균 | 거리 p95 | 거리 최대 | 높이 평균 | 높이 p95 | 횡 p95 | 계획 최대 | 시작점 | 끝점 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 45.7 | 904 | 0.050 | 0.178 | 0.358 | -0.009 | 0.172 | 0.062 | 0.106 | 0.178 | - |

