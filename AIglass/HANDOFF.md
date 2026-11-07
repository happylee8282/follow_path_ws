# 인수인계 — AI 스마트글라스 본딩 경로 대시보드 (2026-10-29 정리)

다른 컴퓨터에서 이어서 작업하기 위한 문서입니다. 사용법은 [path_generator/README.md](path_generator/README.md),
STP→PCD 절차는 [path_generator/README_STP_PCD.md](path_generator/README_STP_PCD.md), 스캔 정합·경로 보정은 `error_compensator/README.md` 에 있습니다.
여기에는 **지금 상태·동작 요약·남은 일**만 적습니다. 날짜별 작업 기록(예전 1~37번)은 2026-10-29 정리 때 요약으로 바꿨고, 원문은 git 기록
(`git log -p HANDOFF.md`)에 있습니다.

## 1. 무엇을 하는 프로젝트인가

모델솔루션 스마트글라스의 본딩(접착제 도포)을 다축 로봇(FAIRINO) + 정압 디스펜서로 자동화하기 위한 도구입니다.
STP 의 면을 3D 대시보드(단일 HTML)에서 골라 디스펜싱 경로(CSV/JSON/G-code)를 뽑습니다.

| 폴더 | 내용 |
|---|---|
| `path_generator/` | 면 선택·경로 생성 대시보드 (2026-10-29 `model/` 에서 이름 바꿈) |
| `path_generator/BONDING_FIXING_JIG_1015_면선택_대시보드.html` | **지금 쓰는 것** — 지그 1015 (커버 리어·템플 L/R·스피커 브래킷 등 14부품) |
| `path_generator/BONDING_FIXING_JIG_ASM_면선택_대시보드.html` | 예전 지그 조립체 (자동 테스트 대부분이 이것을 씀) |
| `path_generator/work/template.html` | 두 HTML 의 원본. **고칠 곳은 template.html**, HTML 은 `make_dash.py` 로 다시 만든다 |
| `path_generator/path/` | 현장에 쓴 경로 CSV (`bonding_path1019/`, `body.csv`, `left_leg.csv`) |
| `error_compensator/` | 스캔(Zivid) 정합 → 경로 보정 (7절) |
| `frcobot_ros2/`, `fairino_dispense/` | 로봇 ROS2 패키지 (unicon/src 에서 가져옴) |

공정 조건 (사용자 지정): 토출 압력 60 kPa · 접착제 Loctite EA M-121HP · 로봇은 토출 on/off 만 제어.
니들은 «니들 게이지»(20~27G)로 고르며 현장 시험은 22G (외경 0.72 · 내경 0.41) 위주.

## 2. 새 컴퓨터 준비 (Ubuntu)

```bash
git clone git@github.com:UNICON-ROBOT/AIglass.git && cd AIglass
python3 -m venv ~/.venvs/aiglass && source ~/.venvs/aiglass/bin/activate    # conda 를 쓰면 생략
pip install -r path_generator/work/requirements.txt                                  # numpy, aiohttp, cadquery-ocp
```

- `cadquery-ocp` 는 STP 를 다시 뽑을 때만, `aiohttp` 는 자동 테스트에만 필요합니다.
- 자동 테스트는 Chrome/Chromium 을 헤드리스로 띄웁니다 (PATH 에서 찾음, 다른 경로는 환경변수 `CHROME`).
- 큰 PCD(0.05mm, 1.1~1.2GB)는 저장소에 없습니다 → `README_STP_PCD.md` «0.05mm PCD» 로 다시 만든다.

## 3. 템플릿을 고친 뒤: 대시보드 재빌드 + 테스트 (`path_generator/work` 에서)

```bash
# 예전 지그 (환경변수를 주지 않으면 지그 기본값)
python3 make_dash.py ../pcd/BONDING_FIXING_JIG_ASM_mesh_0.05mm.pcd assign_jig005.npz "../BONDING_FIXING_JIG_ASM_면선택_대시보드.html"
# 지그 1015
PRESETS=presets_jig1015.json MESH=brep_mesh_jig1015.npz META=brep_meta_jig1015.json SUMMARY=faces_summary_jig1015.json \
VIEW=0.9,-1.3,1.6 UP=0,0,1 TITLE='BONDING FIXING JIG 1015 — 면 선택 대시보드' \
python3 make_dash.py ../pcd/BONDING_FIXING_JIG_1015_mesh_0.05mm.pcd assign_jig1015_005.npz "../BONDING_FIXING_JIG_1015_면선택_대시보드.html"
python3 devtools/run_tests.py          # 15개, 한 번에 하나씩 (8절)
```

## 4. 경로 생성이 지금 하는 일 (요약)

경로 코드는 `template.html` 두 번째 `<script>` 의 IIFE 안. 디버그 훅 `window.__pathDebug` (`run`, `LAST()`, `generate`, `readOpts` …).

**경로 유형** (`#pmode`): 적응형(기본) · 외곽 오프셋 · **외곽 오프셋 + 옆면** · 중심선(자동/의료축) · 경계 오프셋 · 오프셋 채움 · ㄹ자 채움.
현장은 «외곽 오프셋»(오프셋 0.5~0.6) 또는 «외곽 오프셋 + 옆면» 을 쓴다.

**공통 흐름** `run()`: 선택 면 → (아래 보는 면 `DOWN_MAX`·거의 선 벽면 `WALL_UP` 0.35 제외, 경고) → 면 그룹(`faceGroups`) →
그룹마다 `generate` → 경로 없는 면 보충(`RESCUE_A`) → 좌우 대칭(`symmetrize`: 거울 짝 면이 함께 선택되면 왼쪽 경로를 오른쪽에 거울로) →
그룹 사이 잇기(`joinAcross`) → 좁은 고리·U 한 줄(`collapseHairpins`, `collapseEndHooks`) → 매듭 펴기(`deKnot`) →
모이는 꼬리 정리(`trimParallelTails`) → 줄 끝을 다른 줄 머리 뒤에 잇기(`joinCutHead`) → 높이 단 곧게(`stepStraighten`) →
니들 회피(`avoidNeedle`) → 순서·이동(`finalize` = `orderPaths` + `travelPlan`) → 니들 검사(`needleCheck`).

**외곽 오프셋** (`generate` 의 outer 블록)
- 바깥 가장자리 = 위에서 본 부품 윤곽(`partSilhouette`, 닫힌 구멍 메움) + 부품 양 끝 구역(`OUTER_DROP_END` 반폭의 0.8배 바깥)의 턱(`dropOff`,
  턱 아래 6mm 안에 선택 면이 있으면 아님)·얇은 립(`lipUp`) + 바깥 가장자리 사이 3mm 이하 틈(`GAP_FILL`).
- 줄 = 바깥 가장자리에서 min(오프셋, 띠 반폭) (F = Dout − min(off,(Dout+Din)/2)). 좁은 띠는 중심선(`chC`, 양쪽 다 바깥인 좁은 띠 포함),
  바깥 줄에서 먼 넓은 띠는 «먼 띠»(`chF`). 바깥에서 2mm 넘게 먼 8mm 미만 중심선 조각은 뺀다(`CHC_ISO`/`CHC_FAR`, 가운데 사각 창 아래).
- 올가미 모양 줄 나누기(`lassoSplit`), 나란한 좁은 U 나누기(`foldSplit`), 줄 끝을 띠 가운데 따라 늘이기(`extendAlongMedial`, 최대 8mm).
- 경로가 하나도 안 나오는 그룹은 «중심선» 으로 다시 계산.
- **외곽 오프셋 + 옆면** (`outerside` → `readOpts` 가 mode='outer' + `sideWalls`): 선택한 옆벽(위 성분 < `WALL_UP`)을 빼지 않고 묶어
  벽 **윗모서리에서 `SIDE_TOP` 0.3mm 아래**에 줄을 깔고 앞뒤 경로와 잇는다 (지그 1015 양 끝 블록 바깥 ㄷ·ㄱ).

**잇기·정리 상수**: `JOIN_ON` 0.3 · `JOIN_CORNER_GAP` 1.2/110° · `JOIN_ALIGN_GAP` 2.5/50°(`JOIN_ON_FAR` 0.6) · `LOOP_ONE` 2.2 ·
`PAR_END` 1 / `PAR_D` 2 / `PAR_MIN` 1.5 · `HEADJ_GAP` 2.5 / `HEADJ_HEAD` 2 / 60° · `STEP_DZ` 0.2 / `STEP_W` 1.2.

**니들**: 니들 원기둥(외경, 법선 방향, 노즐 이격)이 다른 면·부품에 닿으면 옆으로 최대 1mm 옮기고(`AVOID_MAX`), 안 되면 이웃 법선으로
최대 20° 기울여 보고(`TILT_MAX`), 그래도 닿으면 그 점을 뺀다. 단 바로 앞 낮은 쪽 충돌점은 옮기지 않고 뺀다(`nStepDrop`).
테스트는 모든 케이스에서 «니들 간섭 없음» 을 본다.

**스무딩**: 반경 < Rmin(0.6) 인 점 앞뒤만 다듬는다 (전체를 평균하면 곡선이 오그라든다).

**내보내기**: CSV 행 = `seq,label,type,x,y,z,nx,ny,nz,s_mm,speed_mm_s,dispense`, type = approach→start→path…→end→retract (경로마다).
label = 작업 순서 1,2,3… (화면 번호와 같음, 다시 뽑으면 바뀜). 좌표계 «고급 설정 → 내보낼 좌표계» 기본 = 로봇 베이스 A 배치, 지그 원점
(−640, 0, 10) (현장: 지그가 로봇 −X 쪽 10mm 판 위, R = [[0,1,0],[-1,0,0],[0,0,1]]). 첫 줄에 `# frame=…` 와
`| settings: mode= outer= gauge= … build=(템플릿 해시) faces=[…]` — **사용자 CSV 하나로 화면을 그대로 재현**할 수 있다.
노즐 이격 기본 0 (좌표가 표면 위). approach/retract 는 법선 방향으로 리프트 + 이동 안전 높이(`travelTop` + 3mm)까지, 위험 이동은 빨간 점선.
예전 CSV 변환: `path_generator/work/csv_to_robot.py`.

**선택 저장**: «선택» 칸에서 이름으로 저장·불러오기 (브라우저 localStorage `aiglass_sel_presets::<PCD 이름>`). 이 PC 의 Chrome 저장값은
`~/.config/google-chrome/Default/Local Storage/leveldb` 에서 읽을 수 있다 (2026-10-29 기준 part1(49면)·part1_1026(56면, 양 끝 옆벽 포함)·part2~5).
빌드 때 기본 선택을 넣으려면 `presets_jig1015.json` 에 넣고 `PRESETS=` 로 재빌드.

## 5. 확인된 사실 (본딩 대상 형상)

- 고객 자료 `BONDING_area.STP` 의 빨간 면(예전 지그 면 번호): 커버 리어 84 · 좌 템플 58 · 우 템플 62면 → `path_generator/work/red_faces_jig.json`.
- 템플 로어 둘레 립은 2단 (텅 상면 약 0.55mm 폭 / 외곽 단턱 약 0.36mm, 0.55mm 낮음). 외곽 단턱은 니들이 전 구간 간섭 (이격 ≥ 0.8mm 필요).
- 지그 1015 커버 양 끝 패드 창: 왼쪽은 바깥 변에 테두리(2180)가 있고 오른쪽은 바깥으로 열려 있다 → 경로가 좌우 대칭이 아닌 게 맞다.
- 양 끝 위 테는 큰 면(1039 / 1244)에서 좁은 띠(1943 / 1557)로 바뀌며 끝단에서 줄이 조금 휜다. 고쳐 봤으나 사용자가 «수정 전이 낫다» 해서 되돌림 (2026-10-26).
- Gap filling(힌지 홀·EYE 카메라·노즈패드 센서부)은 수작업 — 자동화 대상 아님. 커버 리어 확정 도포 영역은 고객 회신 대기.

## 6. 남은 일 · 알려진 한계

- **2026-10-30 로봇 경로 세트 `bonding_path1030`** (로봇 `path_div/bonding_path1030/README.md`): path1~3 은 1029 그대로, path4·5 는 좁은 랜드 가운데로 옮기고
  (`path_generator/work/recenter_on_land.py` — path5 가 거울이라 랜드 안쪽으로 0.1 mm 치우쳐 U자에서 비드가 넘쳤음) U자·ㄱ자 가운데서 끊어 다시 시작(0.5 s 정지)
  (`split_path_strokes.py --mid-of`). 직선 3 mm/s · 코너 2 mm/s.
  경로 생성 대시보드에도 같은 규칙의 «U자·ㄱ자 코너 가운데서 끊고 다시 시작» 체크를 넣었다 (path_generator README «U자·ㄱ자 코너 가운데서 끊기»).
  0.05mm PCD 없이 템플릿만 바꿨을 때는 `devtools/retemplate.py <대시보드.html>` 로 다시 만든다. 오차보정 대시보드의 로봇 작업 공간 `~/aiglass_ws` 도 1030 으로 맞췄다 (2026-10-30, 백업 `~/aiglass_ws/sync_backup_20261030_1030paths/`;
  aiglass_ws 의 bond_runner·path_error_report·test_bond_runner 는 자기 폴더 기준이라 덮어쓰지 않음).

- **니들 실제 간섭으로 끊기는 곳** (옮기기·20° 기울이기로 못 피함): 위 테 끝 ↔ 1664 위 변(옆 돌기 1702), «옆면» 모드의 뒤 안쪽 모서리(양쪽)·
  왼쪽 앞 모서리, 템플·커버의 자석(MAGNET_3X5) 옆. 접착 때 자석이 없으면 «부품 표시»에서 끄면 이어진다 — **사용자 확인 대기**.
- 이동 중 위험(빨간 점선)으로 남는 곳: 법선이 옆을 보는 다리 쪽. 로봇 경유점으로 처리할지 결정 필요.
- 화면 번호는 설정(오프셋·게이지)·선택에 따라 바뀐다 — 사용자가 번호로 말하면 CSV(첫 줄 settings)로 재현해서 확인할 것.
- «오프셋 채움»·«ㄹ자» 등 다른 모드는 지그 1015 에서 최근 점검하지 않았다.

## 7. 스캔 정합·경로 보정 (`error_compensator/`)

**자석 뺀 0.1mm CAD PCD + 스캔 정합으로 경로 보정 시험 폴더 `error_compensator/`** (2026-10-28 사용자: «STEP 에서 자석을 뺀 0.1mm PCD»,
    «pac 의 정합·경로 보정을 test 폴더에서 이 프로젝트에 맞게, 가장 최근 경로를 보정»)
   - `mesh_pcd.py` 에 `EXCLUDE` (부품 빼기, 면 번호 그대로 — 없으면 출력이 전과 바이트 동일). `path_generator/pcd/BONDING_FIXING_JIG_1015_mesh_0.1mm_no_magnet.pcd`
     (12,589,282점, 302MB, gitignore) + `path_generator/work/assign_jig1015_01_nomag.npz`. 자석 MAGNET_3X5 = Ø3×5 33개(165면).
   - `error_compensator/scan_correct.py` + `scanreg.py`: pac `paintpath/scan` 의 register(전역·부품별 ICP, 약한 방향 잘라내기)·correct(부품 실제 배치 + 실측 높이)를
     옮기고 초기 정합은 예전 `ws/align/align_test.py` (판 RANSAC → FFT). 결과 = 로봇이 그대로 읽는 `<경로>_corrected.csv` (행 구조 그대로,
     로봇 `path_preview_data.load_path` 로 검사) + 보고서·그림. 판정 ok/local/over/mismatch/no_scan, 부품 «자세 불확실도»(실측 반쪽 빼고 다시 맞춤).
     `error_compensator/selftest.py` (합성 스캔, 정답 대비 위치 오차 0.03mm 이하) 통과. 사용법·결과는 `error_compensator/README.md`.
   - 스캔 `error_compensator/scans/zivid_20261027_115940.pcd`(~/Downloads/pcd 에서 복사) + 최근 경로 `~/Downloads/path1.csv`(10-26 커버 리어 17경로):
     판 RMS 0.19mm, 배율 +0.38%, 판 돔 P-V 0.98mm. 부품 강체 이동 0.3~0.9mm (z 는 모두 약 +0.35). **커버 리어 윗변 왼쪽이 CAD 보다 1~1.5mm 높고
     좁게 보이고 경로 랜드 자리엔 아래 면이 보여(mismatch 560점) 커버 자세가 실측 반쪽에 따라 4°·경로점 최대 1.9mm 바뀐다** → 실물 안착·형상 확인 후 재촬영.
   - 이어서(사용자: «test 안에 보정되는 걸 볼 수 있는 대시보드, 스캔 PCD 는 내가 업로드»): `error_compensator/dashboard.py` (표준 라이브러리 로컬 서버, 기본
     127.0.0.1:8770) + `error_compensator/dashboard/` (three.js r128, 면 선택 대시보드와 같은 테마·조작). 스캔 올리기(→ error_compensator/scans)·경로 고르기 → `scan_correct.py`
     를 그대로 돌림(한 번에 하나) → 결과 폴더의 `viewer.json`·`viewer_scan.bin` 으로 실측·CAD 부품(설계/실제)·원래/보정 경로·판정, 점 클릭 정보, 과장 표시.
     헤드리스 Chrome 으로 불러오기·점 고르기·올리기·실행 확인 (콘솔 오류 0).
   - 시험 중 예전 지그 스캔(10-07)을 1015 CAD 에 맞췄더니 배율 0.932 로 «맞춘 척» 보정 CSV 까지 나옴 → **정합 확인** 추가: 배율 |s−1| > 1.5% 또는
     지그 범위 실측 중 CAD 1mm 안 < 90% 면 정합 실패 (보정 CSV 안 씀, 종료 코드 2, 대시보드 빨간 배너). 10-27 스캔 0.38%·99.7%, 10-07 6.8%·86%.
   - 스캔 PCD 인식을 «머리에 zivid» → «x y z 필드 + CAD 합성 PCD(# synthetic) 아님» 으로 넓힘 (올린 파일 이름·주석이 달라도 잡히게).
   - 2026-10-29 사용자 요청: 올린 스캔은 `error_compensator/scans/` 에 저장, **`ws/` 폴더 삭제**. 예전 정합 스크립트 `ws/align/align_test.py` 와 예전 지그 스캔 2개
     (`zivid_20261007_jig.pcd`, `20261008_zig.pcd`)는 git `fab9a5c` 에 있다 (`git checkout fab9a5c -- ws`). 함께 지운 것: 1.1GB CAD PCD 사본
     (`path_generator/pcd` 와 바이트 동일)과 `ws/align/out` (10-08 정합 결과, 다시 만들 수 있음). 10-27·10-28 스캔은 `error_compensator/scans/` 로 옮김.
   - 2026-10-29 사용자 요청: 폴더 이름 `test/` → **`error_compensator/`** (잠깐 «Error compensator» 로 바꿨다가 공백 없는 이름으로 다시).
     같은 날 사용자가 `model/` → `path_generator/` 로 이름을 바꾸고 참조도 함께 고침.

## 8. 사용자에게 확인할 것

- 템플 립에서 니들을 어느 단 위로 지나가게 할지 (텅 상면 / 외곽 단턱 — 단턱은 이격 0.8mm 이상 필요).
- 접착 때 자석(MAGNET_3X5)이 지그에 있는지 (없으면 끊김 대부분이 사라짐).
- 니들 길이는 정해진 값 없음 (기본 12.7mm). 1샷 실측 질량 없음 → 유량·속도는 추정값.
- «외곽 오프셋 + 옆면» 의 옆벽(수직면)은 니들이 거의 수평으로 들어간다 — 로봇 자세 가능 여부.

## 9. 자동 테스트 (`path_generator/work/devtools/`)

현재 `template.html` + 이미 빌드된 HTML 의 데이터로 테스트용 HTML 을 조립해 헤드리스 Chrome 으로 돌립니다 (재빌드 불필요).
결과·스크린샷·브라우저 프로필은 `devtools/out/` (gitignore — 지워도 된다, 테스트가 다시 만든다. 내보낸 파일은 `devtools/out/downloads`).

```bash
cd path_generator/work
python3 devtools/run_tests.py                 # 전부 — 한 번에 하나씩, 케이스당 timeout, 기대값(run_tests.py EXPECT)과 자동 비교
python3 devtools/run_tests.py cover_rear      # 일부만
python3 devtools/cdp_test.py "../BONDING_FIXING_JIG_ASM_면선택_대시보드.html" devtools/cases/rim_left_tongue.json devtools/out/t1
```

| 케이스 | 내용 | 기대값 |
|---|---|---|
| `rim_left_tongue` / `rim_left_ledge` / `rim_right_chain` | 템플 립 (예전 지그) | 경로 1개 · 약 292~295mm |
| `cover_rear` | 커버 리어 넓은 면 12개 | 경로 22개, 커버리지 ≥ 90% |
| `csv_labels` / `on_faces` / `csv_frame` | 같은 선택 → CSV 형식·label / 면 위 0.05mm / 로봇 좌표 변환 | 경로 22개 |
| `cover_red_default` / `_center` / `_coarse` | 고객 빨간 면 84개 (기본 / 중심선 / 해상도 0.15) | 700~860 / 450~560 / 380~470mm |
| `modes_jig` · `unit_cylinder` | 전 모드 스모크 · 원기둥–삼각형 단위 테스트 | 예외 없음 · 11개 ok |
| `temple_r_1015` | 지그 1015 우 템플 32면 | 가장 긴 경로 ≥ 190mm |
| `cover_sel_1015` | 지그 1015 커버 리어 55면, 외곽 오프셋 | 양 끝 아래 띠 경로점, 고리 한 줄 7, 매듭 ≤ 3, 브리지 오프셋 ≥ 0.25 |
| `preset_gauge_1015` | 저장한 선택 불러오기 + 25G | part1 55면, 25G 치수 |

모든 경로 케이스는 «니들 간섭 없음» 도 검사한다. 그 밖에: `chain_find.py <시드면>`(연속 띠), `xsec.py`(단면), `frame_fig.py`(좌표계 그림), `tpl_edit.py`.

## 10. 작업할 때 주의

- **긴 스크립트를 Bash heredoc 으로 넘기면 깨진다** (따옴표·백틱). 파일로 써서 실행할 것.
- 긴 작업은 반드시 `timeout` 을 걸 것. 테스트는 **한 번에 하나씩** (`run_tests.py` 가 그렇게 돌린다).
- 테스트가 중단되면 헤드리스 Chrome 이 남을 수 있다 (`pgrep -af prof_cdp_`). 사용자의 브라우저는 건드리지 말 것.
- 노즐 이격 기본값은 0(좌표가 표면 위)이다. 내보낸 좌표의 의미가 바뀌므로 기본값을 임의로 바꾸지 말 것.
- CSV 행 형식(approach/start/path/end/retract)은 로봇 쪽이 그대로 읽는다 — 새 행 종류를 넣지 말 것.
