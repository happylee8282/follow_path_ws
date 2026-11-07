# STP → 원하는 정밀도의 PCD → 면 선택 대시보드 만들기

새 STP(단품이든 조립체든)를 받았을 때, **원하는 점 간격의 포인트 클라우드**를 뽑고
**면을 클릭해 고를 수 있는 대시보드**까지 만드는 절차입니다.
`BONDING_FIXING_JIG_ASM.STP` 를 예로 씁니다. 모든 명령은 우분투 터미널에서, `path_generator/work` 폴더 안에서 실행합니다.

---

## 0. 준비 (최초 1회)

```bash
pip install -r requirements.txt      # numpy, cadquery-ocp (+ 테스트용 aiohttp)
```

`cadquery-ocp` 는 OpenCascade 바인딩입니다(약 400MB). STP 를 면 단위로 삼각분할하는 데만 쓰고,
그 뒤 단계는 `numpy` 만 있으면 됩니다.

---

## 1. 한 번에 끝내기

```bash
cd path_generator/work

# ① STP → 면별 삼각메시 + 면 메타 (brep_mesh_jig.npz, brep_meta_jig.json)
LIN=0.04 python3 stp_brep.py ../stp/BONDING_FIXING_JIG_ASM.STP jig

# ② 메시 → 포인트 클라우드 (간격 0.05mm, 1.1GB) + 면 라벨 — 아래 «0.05mm PCD» 의 LIN=0.025 메시(brep_mesh_jig_lin025.npz)를 먼저 만든다
SPACING=0.05 python3 mesh_pcd.py brep_mesh_jig_lin025.npz ../pcd/BONDING_FIXING_JIG_ASM_mesh_0.05mm.pcd assign_jig005.npz

# ③ 대시보드 HTML (환경변수를 생략하면 아래 값이 기본값)
MESH=brep_mesh_jig.npz META=brep_meta_jig.json SUMMARY=faces_summary_jig.json VIEW=0.9,1.6,1.3 \
TITLE="BONDING FIXING JIG ASM — 면 선택 대시보드" \
python3 make_dash.py ../pcd/BONDING_FIXING_JIG_ASM_mesh_0.05mm.pcd assign_jig005.npz ../BONDING_FIXING_JIG_ASM_면선택_대시보드.html
```

`jig` 자리에 다른 태그를 쓰면 다른 모델의 산출물과 섞이지 않습니다.
지그 전체(115,902 mm²)를 기준으로 ①은 약 5~12초, ②는 약 3분, ③은 몇 초 걸립니다. (예전 0.2mm PCD·assign_jig.npz 는 2026-10-29 정리 때 지웠다)

---

## 2. 정밀도를 정하는 두 가지 값

포인트의 **위치 오차**와 **간격**은 서로 다른 단계에서 정해집니다.

| 값 | 어디서 | 뜻 | 기본 |
|---|---|---|---|
| `LIN` | ① `stp_brep.py` | **현 편차(mm)** — 삼각형과 진짜 CAD 곡면 사이의 최대 거리. 점은 삼각형 위에 찍히므로 **점의 위치 오차 상한**이다 | 0.04 |
| `ANG` | ① `stp_brep.py` | 각 편차(rad). 곡률 큰 곳의 분할 밀도 | 0.25 |
| `SPACING` | ② `mesh_pcd.py` | **점 간격(mm)**. 면적 1 mm² 당 `1/SPACING²` 개를 균일 랜덤으로 찍는다 | 0.2 |

**원하는 정밀도가 X mm 라면**: `SPACING = X`, `LIN ≤ X/2` (곡면이 많으면 `X/4`) 로 잡으세요.
`LIN` 을 `SPACING` 보다 크게 두면 점은 촘촘한데 곡면에서 떨어진 자리에 찍혀 의미가 없습니다.

### 점 수 · 파일 크기 (지그 조립체 115,902 mm² 기준)

| `SPACING` | 점 밀도 | 점 수 | PCD 크기 (float32 ×6) | 용도 |
|---|---|---|---|---|
| 0.5 mm | 4 /mm² | 46만 | 11 MB | 빠른 확인 |
| **0.2 mm** | 25 /mm² | **290만** | **70 MB** | **기본. 대시보드·경로 생성에 충분** |
| 0.1 mm | 100 /mm² | 1,160만 | 278 MB | 세밀한 면 분리 검증 |
| 0.05 mm | 400 /mm² | 4,640만 | 1.1 GB | 스캔(0.05mm)과 1:1 비교용 |

`mesh_pcd.py` 는 `CHUNK`(기본 200만 점)씩 끊어서 쓰므로 점 수가 많아도 메모리는 늘지 않습니다.
PCD 안에서 점은 **면 번호 순으로 정렬**되어 있어 뒤의 추출이 빠릅니다.

### `LIN` 에 따른 메시 크기 (지그, 2,841면)

| `LIN` | 정점 | 삼각형 |
|---|---|---|
| 0.04 (기본) | 93,592 | 117,796 |
| 0.02 | 107,344 | 139,010 |

작은 형상의 분할은 각 편차 `ANG`(0.25rad)가 이미 지배하고 있어서, `LIN` 을 절반으로 줄여도 삼각형은 18%만 늘어납니다
(0.01 은 실측하지 않았습니다).
메시는 대시보드 안에 통째로 들어가므로(선택 정확도와 경로 생성이 메시 기준), 너무 작게 잡으면 HTML 이 커지고 브라우저가 무거워집니다.
`LIN=0.04` 면 실사용 정밀도 ±0.04~0.05 mm 입니다.

---

## 3. 각 단계가 만드는 것

### ① `stp_brep.py <stp> <tag>` → `brep_mesh_<tag>.npz`, `brep_meta_<tag>.json`

- STP 를 XCAF 로 읽어 **조립 트리를 따라가며 부품 이름과 배치(location)** 를 적용합니다. 인스턴스가 여럿이면 각각 따로 면이 됩니다.
- `ADVANCED_FACE` 하나 = 면 ID 하나. 면마다 삼각형·정점 법선·면적·종류(평면/원통/구/토러스/원뿔/B-스플라인/압출)·중심·법선/축/반경·**부품명** 을 기록합니다.
- 파라미터화가 깨져 메시가 안 잡히는 면은 상대 편차 모드로 자동 복구합니다(지그에서 1개).
- 정점 법선은 곡면 해석 법선을 쓰고, 삼각형 법선과 어긋나는 면은 삼각형 기반 법선으로 바꿉니다(지그에서 2개).
  끝에 찍히는 `normal-fix N` 이 면 수의 몇 % 를 넘으면 배치 변환을 의심하세요.
- 면적은 **메시 면적**을 씁니다. OpenCascade 의 해석 면적은 깨진 B-스플라인에서 터무니없는 값을 내는 경우가 있습니다.

```
VP (N,3) 정점 · VN (N,3) 법선 · VF (N,) 정점→면 ID · TRI (M,3) 삼각형 · face_area (F,)
```

### ② `mesh_pcd.py <mesh.npz> <out.pcd> <assign.npz>` → PCD + 라벨

- 면적 비례로 삼각형마다 점 수를 정하고(확률 반올림) 삼각형 안에 균일하게 찍습니다. 점이 하나도 안 생기는 작은 면에도 1점은 보장합니다.
- 법선은 정점 법선을 보간합니다(날카로운 모서리에서는 삼각형 법선으로 대체).
- `assign.npz` = `labels`(점별 면 ID, int16) + `dist`(0) + `count`(면별 점 수). **라벨은 정의상 100% 정확**합니다.
- `SEED` 로 난수 시드를 고정할 수 있습니다(기본 0 → 같은 입력이면 같은 점).
- `EXCLUDE=부품이름,…` 이면 그 부품 면에는 점을 찍지 않습니다(면 번호는 그대로, 부품 이름은 옆의 `brep_meta_<tag>.json` 또는 `META`).
  예: 자석을 뺀 지그 1015 0.1mm PCD (`error_compensator/README.md` 의 스캔 정합용 CAD)
  `EXCLUDE=MAGNET_3X5 SPACING=0.1 python3 mesh_pcd.py brep_mesh_jig1015_lin025.npz ../pcd/BONDING_FIXING_JIG_1015_mesh_0.1mm_no_magnet.pcd assign_jig1015_01_nomag.npz`

> 스캔 PCD 가 **있는** 모델이면 ②를 건너뛰고 `assign.py brep_mesh_<tag>.npz <스캔.pcd> assign_<tag>.npz` 로 스캔 점에 면 라벨을 붙입니다.
> (점–면 거리 통계가 실제 편차를 뜻하게 됩니다.)

### ③ `make_dash.py <pcd> <assign.npz> <out.html>` → 단일 HTML

환경변수로 입력을 고릅니다. 비우면 지그 기본값(`brep_mesh_jig.npz`, `brep_meta_jig.json`)입니다.

| 변수 | 뜻 |
|---|---|
| `MESH`, `META` | ①의 산출물 |
| `SUMMARY` | 면 요약 JSON 출력 이름 (기본 `faces_summary_jig.json`) |
| `TITLE` | 대시보드 제목 |
| `VIEW` | 초기 카메라 방향 `x,y,z` (bbox 반경 배수). 기본 `0.9,1.6,1.3` (위에서 내려다봄) |
| `UP` | 카메라 up 벡터 (기본 `0,1,0`) |
| `TARGET` | 화면에 표시할 점 수 (기본 620,000). 선택·내보내기는 항상 전체 점 기준 |

조립체면 대시보드에 **«부품 표시» 체크박스**와 면 목록의 **부품 필터**가 자동으로 생깁니다.

---

## 4. 면을 골라서 포인트 뽑기

1. HTML 을 브라우저로 엽니다 (`xdg-open <파일>` 또는 더블클릭 — Chrome/Chromium/Firefox). 조립체면 안 쓰는 부품(예: `BONDING_FIXING_JIG_PLATE`)을 꺼 두면 고르기 쉽습니다.
2. 면을 클릭해 누적 선택합니다 (`Shift+드래그` 박스 선택, `Ctrl+클릭` 해제, `F` 선택 면으로 이동).
3. **«선택 내보내기 (JSON)»** → `selected_faces.json`. 이 파일에는 어떤 PCD 와 라벨을 썼는지(`source`, `labels`)와 부품명이 함께 적힙니다.
4. 전체 해상도로 추출:

```bash
cd path_generator/work
python3 export_faces.py ~/Downloads/selected_faces.json --out jig_faces
python3 export_faces.py ~/Downloads/selected_faces.json --split --format csv --out jig_faces
```

JSON 에 적힌 PCD/라벨을 자동으로 찾으므로 `--pcd`/`--labels` 를 안 줘도 됩니다
(다른 간격으로 뽑은 PCD 를 쓰고 싶으면 `--pcd ../pcd/…_0.1mm.pcd --labels assign_jig01.npz` 처럼 지정).
`--ids 887,1408` 로 JSON 없이 면 번호를 직접 줄 수도 있습니다.

같은 STP 에서 만든 PCD 는 간격·`LIN` 이 달라도 **면 ID 가 동일**하므로, 대시보드에서 고른 선택을 그대로 재사용할 수 있습니다.

### 0.05mm PCD (지그)

`path_generator/pcd/BONDING_FIXING_JIG_ASM_mesh_0.05mm.pcd` (1.1GB, 46,361,851점) — **GitHub 한도(100MB)를 넘어 저장소에는 없습니다** (`.gitignore`).
라벨 `assign_jig005.npz` 와 메시 `brep_mesh_jig_lin025.npz` 는 저장소에 있고, PCD 는 아래 두 줄로 다시 만듭니다 (약 15초, 메모리 0.7GB).
2번째 줄만 다시 돌려도 같은 점이 나옵니다 (`SEED` 고정).

```bash
LIN=0.025 python3 stp_brep.py ../stp/BONDING_FIXING_JIG_ASM.STP jig_lin025          # 정밀도 0.05 → LIN = 0.05/2
SPACING=0.05 python3 mesh_pcd.py brep_mesh_jig_lin025.npz ../pcd/BONDING_FIXING_JIG_ASM_mesh_0.05mm.pcd assign_jig005.npz
```

선택한 면의 점을 0.05mm 로 뽑기 (대시보드의 «선택 내보내기 (JSON)» 결과를 그대로 씀):

```bash
python3 export_faces.py selected_faces.json --pcd ../pcd/BONDING_FIXING_JIG_ASM_mesh_0.05mm.pcd --labels assign_jig005.npz --out jig_faces_005
```

확인 결과 (2026-10-06): 면 2,841개 모두 점이 있고 면별 점 수는 면적 × 400 의 0.998~1.004배.
점이 CAD 해석 곡면에서 떨어진 거리는 원통 면 최대 0.013mm (0.2mm PCD 는 0.017mm), 평면 최대 0.003mm.
면 887(303mm²) 추출: 121,266점 (0.2mm PCD 는 7,581점), 0.2초.
**지그 대시보드는 이 0.05mm PCD 를 가리킵니다** (2026-10-06부터). 그래서 대시보드에서 «선택 내보내기 (JSON)» 한 파일은
`--pcd`/`--labels` 없이 `python3 export_faces.py selected_faces.json` 만으로 0.05mm 점을 뽑습니다 (PCD 가 없는 PC 에서는 만드는 법을 안내하고 멈춤).
경로 생성은 PCD 가 아니라 대시보드 안의 메시로 계산하므로 PCD 를 바꿔도 경로는 그대로입니다.

대시보드 다시 만들기 (0.05mm PCD 기준):

```bash
python3 make_dash.py ../pcd/BONDING_FIXING_JIG_ASM_mesh_0.05mm.pcd assign_jig005.npz ../BONDING_FIXING_JIG_ASM_면선택_대시보드.html
```

---

## 5. 자주 묻는 것

- **점이 격자가 아니라 랜덤인데?** — 균일 랜덤 샘플이라 평균 간격이 `SPACING` 입니다. 격자 샘플은 곡면에서 방향에 따라 간격이 왜곡되고 모아레를 만들어 일부러 쓰지 않았습니다. 통계·면적·경로 생성에는 차이가 없습니다.
- **스캔 데이터 대용으로 써도 되나?** — 아닙니다. 메시에서 합성한 점은 CAD 그 자체라서 실물 편차 검증에는 쓸 수 없습니다. 면 선택·접착 면적·경로 생성 용도입니다.
- **면 수가 많아 목록이 길다** — 검색창에 부품명·종류·번호를 치거나, 종류/부품 필터와 «면적 큰 순» 정렬을 쓰세요.
- **STP 에 색이 있는데 대시보드에 안 보인다** — `stp_brep.py` 는 색을 읽지 않습니다. 이번 지그 STP 에는 면 색이 들어 있지 않았습니다(붉은 표시는 PPT 에만 있음).

관련: [README.md](README.md) — 대시보드 조작, 본딩 경로 생성, 정밀도 분석.
