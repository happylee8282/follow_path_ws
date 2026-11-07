# CSV 경로 대비 TCP 오차 (도포 구간)

실제 TCP = 관절 엔코더 값(/joint_states)의 FK. 높이 = CSV 법선 방향(+는 표면 위), 횡방향 = 진행 방향 기준 좌우.
계획 = 계획 궤적 TCP와 CSV의 차이(계획 오차). 단위 mm.

## path3.csv (SUCCEEDED)

- 실행: `/home/jet/unicon/src/frcobot_ros2/fairino5_v6_moveit2_config/path_div/fin_json/execution_runs/20261030T042043_171127Z_a25f9e`
- 도포 구간 샘플 1072개, 간격 0.020 s, 실제 TCP: FK of /joint_states (saved robot_description.urdf)
- 전체: 거리 평균 0.043 / p95 0.154 / 최대 0.363, 높이 평균 -0.007 / p95 0.146, 횡방향 p95 0.065, 계획 오차 최대 0.091

| label | 길이 | 샘플 | 거리 평균 | 거리 p95 | 거리 최대 | 높이 평균 | 높이 p95 | 횡 p95 | 계획 최대 | 시작점 | 끝점 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 45.1 | 1072 | 0.043 | 0.154 | 0.363 | -0.007 | 0.146 | 0.065 | 0.091 | 0.194 | - |

