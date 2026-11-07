#!/usr/bin/env python3
"""jet: label 도포 속도(work_speed_m_s)를 임시로 바꿔 계획·검증·실행 (2026-11-01 사용자: «5번 라벨 속도 2 mm/s 로 바꿔서 다음 본딩 경로 테스트
… 5번 라벨의 속도 2 mm/s 임시»). jet 에는 <BASE>/moveit_rerun_speed.py 로 둔다. moveit_rerun_tcp.py · moveit_verify_only.py ·
moveit_rerun_ext.py 는 고치지 않고 감싼다. 로봇 작업 공간의 라벨 YAML 원본은 건드리지 않는다(실행마다 만드는 라벨 사본만 바꿈).

환경변수 SPEED="label:speed_m_s[;…]" — 라벨 사본 label_<label>.yaml 의 work_speed_m_s 값만 바꾼다(줄이 정확히 1개가 아니면 오류).
  예) SPEED="5:0.002"  (label 5 전 구간 3 → 2 mm/s. 감속 구간 speed_zones 는 그대로 — 따로 바꾸려면 ZONES)
환경변수 TCPZ="label:delta_mm[;…]" — 그 label 사본의 tcp_z_mm 를 실행 TCP 값 + delta 로 (label 전체, 노즐 축 방향, − = 표면 쪽으로 낮춤).
  예) TCPZ="5:-0.2"  (2026-11-01 사용자: «라벨 5 ㄷ 부분만 TCP 위치를 0.2 mm 더 안경테에 가깝게» → 노즐 축, label 5 전체로 결정 — TCP 6.2 면 label 5 만 6.0)
ZONES·LABEL_SRC 는 moveit_rerun_ext.py 와 같다(그 래퍼를 먼저 불러 씀).
사용: SPEED="5:0.002" TCPZ="5:-0.2" python3 moveit_rerun_speed.py verify <BASE> 6.2 <dir>:1            (계획 → full 검증만, 로봇 무동작)
      SPEED="5:0.002" python3 moveit_rerun_speed.py run    <BASE> 6.2 <dir>:1 dispense   (계획 → full 검증 → 실기)
  출력 폴더 이름은 기존 스크립트 그대로(…_tcp6.2[_disp]) 이므로 <dir> 은 다른 실행과 겹치지 않게 새로 만든다(예: s1101_154957_l5s2).
"""
import os
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moveit_rerun_ext  # noqa: E402,F401  (ZONES 6칸·LABEL_SRC 처리 적용)
import moveit_rerun_tcp as T  # noqa: E402
import moveit_verify_only as VO  # noqa: E402

M = T.M
_prep = M.prep_labels


def apply_speed(lab_dir, spec):
    done = []
    for item in [x for x in (spec or "").split(";") if x.strip()]:
        lab, v = item.split(":")
        float(v)
        fn = os.path.join(lab_dir, "yaml_file", "label_%s.yaml" % lab)
        txt = open(fn, encoding="utf-8").read()
        pat = re.compile(r"^(work_speed_m_s:\s*)([0-9.eE+-]+)(.*)$", re.M)
        new, n = pat.subn(lambda m: "%s%s  # aiglass 사본(임시 속도): %s → %s m/s" % (m.group(1), v, m.group(2), v), txt)
        if n != 1:
            raise RuntimeError("label_%s.yaml 에 work_speed_m_s 줄이 %d 개" % (lab, n))
        open(fn, "w", encoding="utf-8").write(new)
        done.append(item)
    return done


def apply_tcpz(lab_dir, spec):
    done = []
    for item in [x for x in (spec or "").split(";") if x.strip()]:
        lab, dv = item.split(":")
        new_v = round(M.TCP_Z + float(dv), 4)
        if abs(float(dv)) > 1.5:      # 2026-11-01 사용자 (나) 선택: label 5 를 16:03 높이 − 0.2 에 맞추려 −1.06 → 한도 ±1 → ±1.5 mm (로봇 프로그램 한도 URDF ±3 mm)
            raise RuntimeError("TCPZ delta %s mm 는 ±1.5 mm 를 넘음 — 단위 확인" % dv)
        fn = os.path.join(lab_dir, "yaml_file", "label_%s.yaml" % lab)
        txt = open(fn, encoding="utf-8").read()
        pat = re.compile(r"^(tcp_z_mm:\s*)([0-9.eE+-]+|null)?(.*)$", re.M)
        new, n = pat.subn(lambda m: "%s%g  # aiglass 사본(임시 TCP): 실행 TCP %g %+g mm → %g" % (m.group(1), new_v, M.TCP_Z, float(dv), new_v), txt)
        if n != 1:
            raise RuntimeError("label_%s.yaml 에 tcp_z_mm 줄이 %d 개" % (lab, n))
        open(fn, "w", encoding="utf-8").write(new)
        done.append("%s:%g" % (lab, new_v))
    return done


def prep_labels(rob, part, dst):
    out = _prep(rob, part, dst)
    done = apply_speed(dst, os.environ.get("SPEED"))
    M.log("  SPEED 적용: %s" % (", ".join(done) or "없음"))
    done = apply_tcpz(dst, os.environ.get("TCPZ"))
    M.log("  TCPZ 적용(label:tcp_z_mm): %s" % (", ".join(done) or "없음"))
    return out


M.prep_labels = prep_labels

if __name__ == "__main__":
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "verify":
        VO.main(args[0], args[1], args[2], False)
    elif mode == "run":
        T.main(args[0], args[1], args[2], len(args) > 3 and args[3] == "dispense")
    else:
        raise SystemExit("mode = verify | run")
