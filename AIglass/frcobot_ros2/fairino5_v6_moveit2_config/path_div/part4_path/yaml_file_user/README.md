# yaml_file_user — 대시보드 «내 설정» (TCP·속도), path4

**2026-11-05 15:3x 부터 이 폴더 = `yaml_file` (같은 파일).** 사용자 «내 설정을 다른 파트들과 같은 형식으로 — 내 설정을 안 해도 되게».
- 아래 «내 설정» 의 label TCP(① 6.3 · ② 5.7 · ③ 6.3 · ④ 5.6 · ⑤ 5.6 · ⑥ 5.5)와 구간 TCP(②·③)는 경로 위치로 옮겼다:
  `post_process/path4.yaml` 의 label 마다 `tcp_bake` → `apply.py` 가 실행기와 같은 식(label 값 + 구간 lift, 앞뒤 3 mm 섞음)으로
  점마다 노즐 축 방향 −(TCP − 6.5) mm 옮겨 `bonding_path1103/path4.csv` 를 만든다. 구간 s 는 14:25 실행(승인 20261105_142453) 경로의 행 → 지금 경로로 옮긴 값.
- label YAML 은 TCP 6.5 · 구간 없음, 속도·속도 구간은 «내 설정» 그대로 (⑥ 3 mm/s 포함). 대시보드 기본 «TCP 통일 6.5» 로 돌리면 예전 «내 설정» 과 같은 자리를 지난다.
- 그래서 «내 설정» 을 골라도 결과가 같다 (예전 TCP 값을 이 폴더에 다시 넣으면 경로에 이미 들어간 만큼 **두 번** 내려가니 넣지 말 것 — TCP 를 바꾸려면 path4.yaml 의 tcp_bake 를 고치고 apply.py 4).
- 바꾸기 전 파일: `post_process/bak_tcpbake_path4_20261105/` (path4.yaml · path4.csv · yaml_file · yaml_file_user · apply.py).

아래는 그 전 기록.

대시보드 «TCP·속도: 내 설정» 을 고르면 승인 사본이 이 폴더의 label YAML 을 그대로 쓴다 (robot_exec.approve label_set='user').
기본 «통일» 은 `yaml_file` 을 쓰고 모든 라벨 TCP 를 6.5 로 맞추며 tcp_z_zones 를 비운다 — 이 폴더는 쓰지 않는다.

- 2026-11-04 (사용자 «path4도 path5처럼», «결과가 13:37 실행과 같게»): 13:37 실행 (s1104_121113, SUCCEEDED) 의 label YAML 그대로
  (`~/smartglass_c8/moveit/s1104_121113_c11v13p6/path4/labels_tcp6.3_disp_zones/yaml_file`). label_src = part4_0280 (10-30 18:39 label + ③ 끝 감속
  118.3–146.48), 모든 label tcp_z_mm 6.3 → TCPZ ② 5.7 · ④ 5.6 · ⑤ 5.6 · ⑥ 5.5, 구간 TCP ② 0–63.08 5.6 · 69.23–107.09 6.0 · 115.24–146.9 6.0 /
  ③ 0–5.67 6.2 · 73.98–115.99 5.8 · 143.89–149.44 5.8, 2 mm/s 구간 ② 140.74–146.86 · ③ 0.6–5.67 · ③ 119.67–149.35 · ④ 0.36–3.25.
- s 는 13:37 실행 경로(정합 후) 기준. 경로 = `bonding_path1103/path4.csv` (post_process/path4.yaml: 13:37 경로를 그 정합으로 역산한 경로를 base 대비 행마다
  dx·dy·dz) 를 정합 2번(C11)으로 보정한 것 — 12:11 스캔이면 13:37 경로와 같고, 다른 스캔도 s 는 거의 같다 (정합은 거의 강체).
- 그 전 (11-04 11:36, build_user_labels.py 로 s1103_201501 값을 그때 bonding_path1103 에 맞춘 것): `~/aiglass_ws/backup/path4_post_20261104/part4_yaml_file_user/`
- `yaml_file` 을 고치거나 post_process/path4.yaml 을 다시 만들면 여기는 저절로 바뀌지 않는다 — 같이 고칠 것.

- 17:19 ② 시작 0.5 mm 늘림(post_process ext_start) 에 맞춰 label_2 구간 s +0.5 (0 시작 구간은 0 그대로). label_3 ③ 2 mm/s 구간 119.67–149.35 → 141–149.35 (사용자 그림 동그라미 «3mm/s», ③ s 약 122–141).
