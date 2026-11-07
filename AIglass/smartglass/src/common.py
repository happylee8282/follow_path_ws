"""공통 유틸: 입력 경로/해시, PCD 로딩, 국소 평면 노이즈 추정."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
# 결과 시리즈: v1 = 초기 실행(TEMPLE_L face 122 누락 CAD 메쉬), v2 = 테셀레이션 수정 후 재실행.
SERIES = os.environ.get("SG_SERIES", "v1")


# v3 = 필터 적용 PCD 평가 계열(사용자 결정 2026-10-27). CAD 메쉬(f001)·고정 평가 집합(f002)·초기정합(f003)은 v2 를 그대로 사용.
# v4 = 기준 CAD BONDING_FIXING_JIG_1028_1.step (사용자 지시 2026-10-28) + 기존 PCD. f001/f002/f003 모두 새로 생성.
# v5 = 기준 CAD 1028_1 + 신규 PCD 1027_median7_2230.pcd (7장 중첩 촬영, 사용자 제공 2026-10-28). CAD 메쉬(f001)는 v4 공유.
# v6 = 기준 CAD 1028_1 + 신규 PCD E1_1028_1626.pcd (전해상도, 사용자 제공 2026-10-28). 필터 없음, CAD 메쉬(f001)는 v4 공유.
# v7 = v6 + 자석 강체 정합(평행이동)·자석 라벨(-2) (사용자 제안 2026-10-28: 자석 위 점이 템플 평가에 섞이는 문제). 평가 집합 신규.
# v8 = v4(기존 PCD + 1028_1, guided1.0 필터) + 자석 정합·라벨 (사용자 요청 2026-10-28: 기존 PCD 도 자석 포함 오차표).
# v9 = 기준 CAD 1028_1 + 신규 PCD zivid_20261029_231121.pcd (jet 촬영, 2026-10-29), v7 설정. 분할·R12 까지 돌리고 중단 —
#      사용자 지시(«검증된 v8 로», 재촬영)로 쓰지 않는다. 스피커가 지그에 없던 촬영.
# v10 = 기준 CAD 1028_1 + 신규 PCD zivid_20261029_232304.pcd (jet 재촬영, 사용자 제공 2026-10-29) + v8 과 같은 설정
#      (SG_PCD_FILTER=guided1.0 — 이 PCD 로 다시 계산한 results/f002_v10/pcd_guided1.0.npz, 센서 반경 0.6 mm, 자석 정합·라벨).
# v11 = v10 과 같은 PCD(zivid_20261029_232304) + v7 과 같은 설정 (필터 없음, 센서 반경 0.53 mm, 자석 정합·라벨).
#      사용자 요청 2026-10-29: 새 촬영을 v7·v8 설정 둘 다로 정합해 RMS 비교.
# v12 = 신규 PCD zivid_20261030_102829.pcd (jet 재촬영, 사용자 제공 2026-10-30) + v7 설정 (필터 없음, 0.53 mm, 자석). COVER_REAR 실기 도포용.
# v13 = 신규 PCD zivid_20261030_125510.pcd (jet 재촬영, 2026-10-30 12:55) + v7 설정. 촬영 간 배치오차 비교용(분할·R12).
# v14 = 신규 PCD zivid_20261030_135613.pcd (jet camera_capture.py, E1 프리셋 2장, 2026-10-30 13:56) + v7 설정. 오른쪽 안경다리 본딩용.
# v15 = 신규 PCD zivid_20261030_143207.pcd (jet camera_capture.py, E1 프리셋 2장, 14:32) + v7 설정. 오른쪽 안경다리 TCP 6.5 재시도용.
# v16 = 신규 PCD zivid_20261030_163140.pcd (jet camera_capture.py, E1 프리셋 2장) + v7 설정. 왼쪽 안경다리 U 끝 1 mm/s 재시도용.
# v17 = 신규 PCD zivid_20261030_181248.pcd (jet camera_capture.py 기본 = 2장 합치기 E1m_C4+E1fix3, 18:12) + v7 설정. 왼쪽 안경다리 R15 재정합·U 끝 1 mm/s 실기용 (사용자 지시 2026-10-30).
# v18 = 신규 PCD zivid_20261030_184707.pcd (jet camera_capture.py 2장 합치기, 주 E1m_S16 + 빈곳 Fm_hole05 — night10h 설정, 18:47) + v7 설정. 사용자 지시 2026-10-30 «프리셋 합성 e1m_s16 -> 빈곳 fm_hole05».
# v19 = 신규 PCD zivid_20261030_190025.pcd (v18 과 같은 프리셋 E1m_S16 + 빈곳 Fm_hole05, 19:00) + v7 설정. 왼쪽 안경다리 TCP 6.3 실기용 (사용자 지시 2026-10-30).
# s185944 = 신규 PCD zivid_20261030_185944.pcd (jet camera_capture.py 기본 2장 합치기 E1m_C4+E1fix3, 18:59, 2D 함께 저장) + v7 설정. 왼쪽 안경다리 U 1 mm 연장 시험용 (사용자 지시 2026-10-30, 다른 세션 v18·v19 와 번호 겹침 피함).
# s191648 = 신규 PCD zivid_20261030_191648.pcd (E1m_S16 + 빈곳 Fm_hole05, 19:16, 안경테 교체 뒤) + v7 설정. 왼쪽 안경다리 1030 경로 끝 +1 mm 용 (사용자 지시 2026-10-30).
# s1101_154957 = 신규 PCD zivid_20261101_154957.pcd (E1m_S16 + 빈곳 Fm_hole05, 2026-11-01 15:49) + v7 설정. 안경테 path1 R15 실기용 (사용자 지시 2026-11-01).
# s1101_162831 = 신규 PCD zivid_20261101_162831.pcd (E1m_S16 + 빈곳 Fm_hole05, 16:28) + v7 설정. 안경테 path1 label 5 임시 2 mm/s 실기용 (사용자 지시 2026-11-01).
# s1101_164624 = 신규 PCD zivid_20261101_164624.pcd (E1m_S16 + 빈곳 Fm_hole05, 16:46) + v7 설정. 안경테 path1 label 5 2 mm/s·TCP −0.2 실기용 (사용자 지시 2026-11-01).
# s1101_170235 = 신규 PCD zivid_20261101_170235.pcd (E1m_S16 + 빈곳 Fm_hole05, 17:02, 새 앞테로 교체 뒤) + v7 설정. 안경테 path1 label 5 TCP 6.0 실기용 (사용자 지시 2026-11-01).
# s1102_192232 = 신규 PCD zivid_20261102_192232.pcd (jet camera_capture.py E1m_S16 + 빈곳 Fm_hole05, --shots 2, 19:22) + v7 설정. 병렬 파이프라인으로 오른쪽 다리 path5 TCP 6.5 실기용 (사용자 지시 2026-11-02, Jetson 세션).
# s1102_201642 = 신규 PCD zivid_20261102_201642.pcd (같은 프리셋, 20:16) + v7 설정. 대시보드·smartglass 원본·병렬판·C8 정합 시간·정확도 비교용 (사용자 지시 2026-11-02, Jetson 세션).
# s1103_140012 = 신규 PCD zivid_20261103_140012.pcd (같은 프리셋 + 바로 뒤 2D D2_hdr) + v7 설정. 본딩 여부 구분 시험 — 왼 다리 새 부품(본딩 전), 오른 다리 본딩 완료 (사용자 2026-11-03, Jetson 세션).
# t191648 = s191648 과 같은 PCD·설정. 파이프라인 단계별 시간 측정·R15-Optimized 비트 동일 확인 전용 (사용자 요청 2026-11-01, s191648 결과를 덮어쓰지 않으려고 분리).
_SHARED = {"v3": {"f001": "v2", "f002": "v2", "f003": "v2"}, "v5": {"f001": "v4"}, "v6": {"f001": "v4"}, "v7": {"f001": "v4"},
           "v8": {"f001": "v4"}, "v9": {"f001": "v4"}, "v10": {"f001": "v4"},
           "v11": {"f001": "v4"}, "v12": {"f001": "v4"}, "v13": {"f001": "v4"}, "v14": {"f001": "v4"}, "v15": {"f001": "v4"}, "v16": {"f001": "v4"},
           "v17": {"f001": "v4"}, "v18": {"f001": "v4"}, "v19": {"f001": "v4"},
           "s185944": {"f001": "v4"}, "s191648": {"f001": "v4"}, "s1101_154957": {"f001": "v4"}, "t191648": {"f001": "v4"}, "s1101_162831": {"f001": "v4"}, "s1101_164624": {"f001": "v4"}, "s1101_170235": {"f001": "v4"}, "s1102_192232": {"f001": "v4"}, "s1102_201642": {"f001": "v4"}, "s1103_140012": {"f001": "v4"}}
MAGNET_BODIES = SERIES in ("v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "s185944", "s191648", "s1101_154957", "t191648", "s1101_162831", "s1101_164624", "s1101_170235", "s1102_192232", "s1102_201642", "s1103_140012")  # segment: 자석을 라벨 후보·강체(평행이동) 정합 대상으로 포함
PCD_FILTER = os.environ.get("SG_PCD_FILTER", "")  # v3/v4: 적용할 필터 이름 (results/f002_v3/pcd_<name>.npz)


def rdir(name: str) -> Path:
    """시리즈별 결과 디렉터리: v1 -> results/<name>, 그 외 -> results/<name>_<series> (_SHARED 로 공유 가능)."""
    series = _SHARED.get(SERIES, {}).get(name, SERIES)
    d = RESULTS / (name if series == "v1" else f"{name}_{series}")
    d.mkdir(parents=True, exist_ok=True)
    return d

# 기록된 원본 해시 (원본 보존 확인용). v1–v3: 1022 CAD + zivid_20261027_115940 PCD.
_CAD_1022 = (ROOT / "data/CAD/BONDING_FIXING_JIG_1022.step", "5d6b7aa15fdc2e94296870a9a0b2eef8e8ff6065348fe3911ca107dbc9e08231")
_CAD_1028_1 = (ROOT / "data/CAD/BONDING_FIXING_JIG_1028_1.step", "437b5009f9d65f715c12ce1553a7173a46ac89589185a340a409874e8d18906f")
_PCD_ORIG = (ROOT / "data/PCD/zivid_20261027_115940.pcd", "19020ed2c1e59decfda58a4ecb229d5575ac1c7fecebcc00ccfde2487acd8bab")
_PCD_MEDIAN7 = (ROOT / "data/PCD/1027_median7_2230.pcd", "c920d79f3ca5422fda7e612b798feaa3ff23e40300f6021ebd2fce4cfd5d674c")
_PCD_E1 = (ROOT / "data/PCD/E1_1028_1626.pcd", "0536d6847051d7b3c5882e4d59ecca8114164f5f34d8885bfcaff61dc6a8b4e9")
_PCD_1029 = (ROOT / "data/PCD/zivid_20261029_231121.pcd", "261db04442610b66310fd1cd4b66c3b985c83134ed63ed77708a16212fe0f5f0")
_PCD_1029B = (ROOT / "data/PCD/zivid_20261029_232304.pcd", "848947482eb2a2c840d8a2c3259504373b9f41ede13ed79e5a635cf197e35a40")
_PCD_1030 = (ROOT / "data/PCD/zivid_20261030_102829.pcd", "5123450b2280c29c3b4cf8d134051ae1b3b2934e62e79405a4317755f7c4c8d7")
_PCD_1030B = (ROOT / "data/PCD/zivid_20261030_125510.pcd", "a2b5e42b96878a76f44647dbbf99d8d9c4bc3231ec713685412204b85c387271")
_PCD_1030C = (ROOT / "data/PCD/zivid_20261030_135613.pcd", "d46f09d8d333a9fa0c2c55f6e81defe5d684faab84054c091c53345121ea84d4")
_PCD_1030D = (ROOT / "data/PCD/zivid_20261030_143207.pcd", "1302fe1d37bb037eefa759f44a7427808363a9ccb51d7367344e9edba828692e")
_PCD_1030E = (ROOT / "data/PCD/zivid_20261030_163140.pcd", "7342f0c779710abf01081c87c55a498f6cef3c718ca2db9e3bd0d7f9fe14fdf5")
_PCD_1030F = (ROOT / "data/PCD/zivid_20261030_181248.pcd", "e3a69671fbdc1017614211a69ba2642c456b824399e36e07343f23007bd6c3c7")
_PCD_1030G = (ROOT / "data/PCD/zivid_20261030_184707.pcd", "42d1fc413bdb1fe8436849b82ba78e6b208bbd2c333cd94690efd42bf73e5adf")
_PCD_1030H = (ROOT / "data/PCD/zivid_20261030_190025.pcd", "aa8594abbbd7c4a2086f4013c75718704bb41599bc6f2a9bfb20be58c87dd607")
_PCD_S185944 = (ROOT / "data/PCD/zivid_20261030_185944.pcd", "b4d2ed4735708098ad6dfa923ca7e7592c79dd98deffb78c21952aca5ac97c82")
_PCD_S191648 = (ROOT / "data/PCD/zivid_20261030_191648.pcd", "53c5b5b6c79c8799d800092081201e19667038b53f4a1fca75861789930c8e34")
_PCD_S1101_154957 = (ROOT / "data/PCD/zivid_20261101_154957.pcd", "25d1fad3c9c61f115a408295366224612b2291910062f3d8c7457a81787e2a04")
_PCD_S1101_162831 = (ROOT / "data/PCD/zivid_20261101_162831.pcd", "6a55f25650ec35604daeeddda33c5779c886d478f7443505975b684a5668d86f")
_PCD_S1101_164624 = (ROOT / "data/PCD/zivid_20261101_164624.pcd", "310c301a83bdff678cd8b864464524a6aa07a1994a2a50c3a9ccca70d34b6a44")
_PCD_S1101_170235 = (ROOT / "data/PCD/zivid_20261101_170235.pcd", "01fcabca7914cf7ac2aa528c53f9974b096cf0895591d8b6810ea6a813762f1e")
_PCD_S1102_192232 = (ROOT / "data/PCD/zivid_20261102_192232.pcd", "9a887bb1c07ca2ff31e929b1c9f47dc92ae904454120fc37562b9787f4200f9e")
_PCD_S1102_201642 = (ROOT / "data/PCD/zivid_20261102_201642.pcd", "eb17755c28e8fdc7a18e14413eccef6f1e003414d81f31f4c7cabca688062500")
_PCD_S1103_140012 = (ROOT / "data/PCD/zivid_20261103_140012.pcd", "9ea3b34051d0e0610f9168c2a045d6e659dee0c5c646496cdca7d0cd8c75d28c")
_INPUTS = {"v4": (_CAD_1028_1, _PCD_ORIG), "v5": (_CAD_1028_1, _PCD_MEDIAN7), "v6": (_CAD_1028_1, _PCD_E1),
           "v7": (_CAD_1028_1, _PCD_E1), "v8": (_CAD_1028_1, _PCD_ORIG), "v9": (_CAD_1028_1, _PCD_1029),
           "v10": (_CAD_1028_1, _PCD_1029B), "v11": (_CAD_1028_1, _PCD_1029B),
           "v12": (_CAD_1028_1, _PCD_1030), "v13": (_CAD_1028_1, _PCD_1030B),
           "v14": (_CAD_1028_1, _PCD_1030C),
           "v15": (_CAD_1028_1, _PCD_1030D),
           "v16": (_CAD_1028_1, _PCD_1030E),
           "v17": (_CAD_1028_1, _PCD_1030F),
           "v18": (_CAD_1028_1, _PCD_1030G),
           "v19": (_CAD_1028_1, _PCD_1030H),
           "s185944": (_CAD_1028_1, _PCD_S185944),
           "s191648": (_CAD_1028_1, _PCD_S191648),
           "s1101_154957": (_CAD_1028_1, _PCD_S1101_154957),
           "t191648": (_CAD_1028_1, _PCD_S191648),
           "s1101_162831": (_CAD_1028_1, _PCD_S1101_162831),
           "s1101_164624": (_CAD_1028_1, _PCD_S1101_164624),
           "s1101_170235": (_CAD_1028_1, _PCD_S1101_170235), "s1102_192232": (_CAD_1028_1, _PCD_S1102_192232), "s1102_201642": (_CAD_1028_1, _PCD_S1102_201642), "s1103_140012": (_CAD_1028_1, _PCD_S1103_140012)}
(CAD_PATH, CAD_SHA256), (PCD_PATH, PCD_SHA256) = _INPUTS.get(SERIES, (_CAD_1022, _PCD_ORIG))
# 센서 유효점 radius outlier 반경 (mm, 8점 이상). 점 간격에 비례: 기존 PCD 0.2065 mm → 0.6, median7 0.728 mm → 2.1,
# E1 0.1823 mm → 0.53, 1029 신규 0.1819 mm → 0.53
SENSOR_RADIUS_MM = {"v5": 2.1, "v6": 0.53, "v7": 0.53, "v9": 0.53, "v11": 0.53, "v12": 0.53, "v13": 0.53, "v14": 0.53, "v15": 0.53, "v16": 0.53, "v17": 0.53, "v18": 0.53, "v19": 0.53, "s185944": 0.53, "s191648": 0.53, "s1101_154957": 0.53, "t191648": 0.53, "s1101_162831": 0.53, "s1101_164624": 0.53, "s1101_170235": 0.53, "s1102_192232": 0.53, "s1102_201642": 0.53, "s1103_140012": 0.53}.get(SERIES, 0.6)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_inputs() -> dict:
    c, p = sha256(CAD_PATH), sha256(PCD_PATH)
    if c != CAD_SHA256 or p != PCD_SHA256:
        raise RuntimeError(f"입력 해시 불일치: cad={c} pcd={p}")
    return dict(cad=str(CAD_PATH.relative_to(ROOT)), cad_sha256=c, pcd=str(PCD_PATH.relative_to(ROOT)), pcd_sha256=p)


def read_pcd_header(path) -> dict:
    hdr = {}
    with open(path, "rb") as f:
        while True:
            line = f.readline().decode("ascii", errors="replace").strip()
            if line.startswith("#"):
                if ":" in line:
                    k, v = line[1:].split(":", 1)
                    hdr[k.strip()] = v.strip()
                continue
            k, *v = line.split()
            hdr[k] = " ".join(v)
            if k == "DATA":
                break
    return hdr


def load_pcd(path=PCD_PATH) -> np.ndarray:
    """Zivid binary PCD (x y z float32, mm) -> (N,3) float64. 원본은 읽기 전용."""
    hdr = read_pcd_header(path)
    assert hdr["FIELDS"] == "x y z" and hdr["TYPE"] == "F F F" and hdr["DATA"] == "binary", hdr
    n = int(hdr["POINTS"])
    with open(path, "rb") as f:
        data = f.read()
    raw = np.frombuffer(data[len(data) - n * 12:], dtype="<f4").reshape(n, 3)
    return raw.astype(np.float64)


def load_points():
    """정합·평가에 쓸 점: SG_PCD_FILTER 가 지정되면 필터 적용 PCD(같은 인덱스, 좌표만 변경), 아니면 원본."""
    if not PCD_FILTER:
        return load_pcd()
    f = RESULTS / f"f002_{SERIES}" / f"pcd_{PCD_FILTER}.npz"  # 시리즈 고유 필터 PCD 우선 (v4/v5 경계 전처리 후보)
    if not f.exists():
        f = RESULTS / "f002_v3" / f"pcd_{PCD_FILTER}.npz"  # guided1.0 등 v3 필터 (원본 PCD 공유)
    d = np.load(f)
    assert str(d["source_sha256"]) == PCD_SHA256, "필터 PCD 의 원본 해시 불일치"
    return d["P"].astype(np.float64)


def local_plane_stats(P: np.ndarray, radius: float, query_idx=None, min_nb: int = 10):
    """각 질의점 주변 반경 내 점들의 PCA 평면 잔차 RMS (최소 고유값 sqrt)와 법선, 곡률 지표."""
    tree = cKDTree(P)
    Q = P if query_idx is None else P[query_idx]
    nbs = tree.query_ball_point(Q, radius, workers=-1)
    rms = np.full(len(Q), np.nan)
    normal = np.full((len(Q), 3), np.nan)
    curv = np.full(len(Q), np.nan)
    cnt = np.zeros(len(Q), dtype=int)
    for i, nb in enumerate(nbs):
        cnt[i] = len(nb)
        if len(nb) < min_nb:
            continue
        X = P[nb]
        X = X - X.mean(0)
        w, v = np.linalg.eigh(X.T @ X / len(nb))
        rms[i] = np.sqrt(max(w[0], 0))
        normal[i] = v[:, 0]
        curv[i] = w[0] / max(w.sum(), 1e-12)
    return rms, normal, curv, cnt


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float))
