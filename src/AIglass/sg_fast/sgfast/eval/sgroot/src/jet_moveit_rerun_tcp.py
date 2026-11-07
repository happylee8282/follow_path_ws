#!/usr/bin/env python3
"""jet: label tcp_z_mm 를 바꿔 다시 계획 → full 검증 → 실기 실행 (토출 끔). 2026-10-30 사용자: «6.7 로 두고 다시 돌려볼 수 있을까».

떠 있는 real 드라이버를 그대로 쓴다(이 스크립트는 드라이버를 띄우거나 끄지 않는다). 각 경로:
  1) labels_tcp<값>/ 사본 (tcp_z_zones 비움, tcp_z_mm = 값)
  2) preview_execute.launch.py … check_only:=true dispense_enabled:=false  → PLANNED + CHECKED (출력 *_tcp<값>/)
  3) execute_path.launch.py preview_result:=<새 번들> check_only:=true validation_mode:=full reuse_validation:=false → CHECKED
  4) execute_path.launch.py preview_result:=<새 번들> check_only:=false dispense_enabled:=false → SUCCEEDED
  어느 단계든 기대 상태가 아니면 멈춘다.
환경변수 ZONES="label:s_from:s_to:speed_m_s[;…]" — 라벨 사본의 speed_zones 에서 s_from·s_to 가 같은 줄의 속도만 바꾼다(없으면 오류).
  예) ZONES="2:140.1:149.4:0.001"  (2026-10-30 사용자: 왼쪽 다리 U 끝 2 → 1 mm/s)
사용: python3 moveit_rerun_tcp.py <BASE> 6.7 v11:1,4,5 [dispense]   (dispense 를 주면 4) 실기에서 실제 토출 — 2026-10-30 사용자 «실제 토출이 나오도록»)
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moveit_check as M  # noqa: E402

R = M.R


def apply_zones(lab_dir, spec):
    """ZONES 적용 → 바꾼 줄 목록. 맞는 줄이 없으면 RuntimeError."""
    done = []
    for item in [x for x in (spec or "").split(";") if x.strip()]:
        lab, s0, s1, v = item.split(":")
        f = os.path.join(lab_dir, "yaml_file", "label_%s.yaml" % lab)
        txt = open(f, encoding="utf-8").read()
        pat = re.compile(r"(\{\s*s_from_mm:\s*%s\s*,\s*s_to_mm:\s*%s\s*,\s*speed_m_s:\s*)([0-9.eE+-]+)(\s*\})" % (re.escape(s0), re.escape(s1)))
        new, n = pat.subn(lambda m: m.group(1) + v + m.group(3) + "  # aiglass 사본: %s → %s m/s" % (m.group(2), v), txt)
        if n != 1:
            raise RuntimeError("label_%s speed_zones 에 s %s–%s 줄이 %d 개" % (lab, s0, s1, n))
        open(f, "w", encoding="utf-8").write(new)
        done.append(item)
    return done


def run(cmd, e, logf, timeout):
    with open(logf, "w") as f:
        p = subprocess.Popen(cmd, cwd=M.WS, env=e, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return p.wait(timeout=timeout)
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            M.stop_group(p)
            return p.poll()


def status(d):
    r = M.newest_result(d)
    return (json.load(open(r)) if r else {}), r


def main(base, tcp, spec, dispense=False):
    tcp = float(tcp)
    M.TCP_Z = tcp
    rob = R.Robot(M.WS)
    e = M.env(base)
    ser, _, parts = spec.partition(":")
    tag = "tcp%g" % tcp + ("_disp" if dispense else "") + ("_zones" if os.environ.get("ZONES") else "")
    summary = []
    for part in [int(x) for x in parts.split(",")]:
        why = rob.preflight(start=True)
        if why:
            M.log("중단 — preflight: %s" % why)
            break
        d = os.path.join(base, ser, "path%d" % part)
        csvp = os.path.join(d, "path%d.csv" % part)
        lab_dir = os.path.join(d, "labels_" + tag)
        info = M.prep_labels(rob, part, lab_dir)
        zones_done = apply_zones(lab_dir, os.environ.get("ZONES"))
        outs = {k: os.path.join(d, "%s_%s" % (k, tag)) for k in ("preview", "bundle", "check", "check_full", "run_real")}
        for v in outs.values():
            if os.path.isdir(v):
                shutil.rmtree(v)
        labs = M.labels_of(csvp)
        s = dict(series=ser, part=part, tcp_z_mm=tcp, labels=labs, zones_override=zones_done, tcp_z_original={k: v["tcp_z_original"] for k, v in info.items()})
        # 2) 계획 + minimal 검사
        cmd = rob.launch(["preview_execute.launch.py", "part:=%d" % part, "csv_file:=" + csvp, "label_path_dir:=" + lab_dir,
                          "id_real:=" + ("%d-%d" % (labs[0], labs[-1]) if labs == list(range(labs[0], labs[-1] + 1)) else "all"),
                          "output_dir:=" + outs["preview"], "reference_dir:=" + outs["bundle"], "execute_output_dir:=" + outs["check"],
                          "check_only:=true", "dispense_enabled:=false", "wait_for_enter_at_path_start:=false",
                          "wait_for_enter_each_label:=false", "service_timeout_sec:=300.0"])
        M.log("%s path%d: 계획 (tcp_z_mm %g)" % (ser, part, tcp))
        rc = run(cmd, e, os.path.join(d, "verify_%s.log" % tag), 900)
        p, _ = status(outs["preview"])
        c, _ = status(outs["check"])
        s.update(preview=p.get("status"), check=c.get("status"), rc_verify=rc)
        bundle = M.newest_result(outs["bundle"])
        if p.get("status") != "PLANNED" or c.get("status") != "CHECKED" or not bundle:
            s["stopped_at"] = "plan"
            summary.append(s)
            M.log("  중단 — 계획/검사 %s/%s %s" % (p.get("status"), c.get("status"), p.get("detail") or c.get("detail") or ""))
            break
        # 3) full 검증
        cmd = rob.launch(["execute_path.launch.py", "preview_result:=" + bundle, "check_only:=true", "dispense_enabled:=false",
                          "validation_mode:=full", "reuse_validation:=false", "wait_for_enter_at_path_start:=false",
                          "wait_for_enter_each_label:=false", "service_timeout_sec:=300.0", "output_dir:=" + outs["check_full"],
                          "init_set_file:=" + os.path.join(rob.pkg, "config", "init_set.yaml")])
        M.log("  full 검증")
        rc = run(cmd, e, os.path.join(d, "validate_full_%s.log" % tag), 1800)
        f, _ = status(outs["check_full"])
        s.update(check_full=f.get("status"), check_full_samples=f.get("validation_samples"), rc_full=rc)
        if f.get("status") != "CHECKED":
            s["stopped_at"] = "full"
            summary.append(s)
            M.log("  중단 — full 검증 %s %s" % (f.get("status"), f.get("detail") or ""))
            break
        # 4) 실기 (토출 끔)
        if rob.preflight(start=True):
            s["stopped_at"] = "preflight"
            summary.append(s)
            break
        cmd = rob.launch(["execute_path.launch.py", "preview_result:=" + bundle, "check_only:=false",
                          "dispense_enabled:=%s" % ("true" if dispense else "false"),
                          "wait_for_enter_at_path_start:=false", "wait_for_enter_each_label:=false", "output_dir:=" + outs["run_real"],
                          "init_set_file:=" + os.path.join(rob.pkg, "config", "init_set.yaml")])
        M.log("  RUN 실기 (토출 %s)" % ("켬" if dispense else "끔"))
        t1 = time.time()
        rc = run(cmd, e, os.path.join(d, "run_real_%s.log" % tag), 1800)
        r, rf = status(outs["run_real"])
        s.update(dispense_enabled=bool(dispense), run=r.get("status"), run_detail=r.get("detail"), rc_run=rc, run_seconds=round(time.time() - t1, 1), run_result=rf)
        summary.append(s)
        json.dump(summary, open(os.path.join(base, "summary_rerun_%s.json" % tag), "w"), ensure_ascii=False, indent=1)
        M.log("  -> %s (%.0f s)%s" % (r.get("status"), s["run_seconds"], (" — %s" % r.get("detail")) if r.get("detail") else ""))
        if r.get("status") != "SUCCEEDED":
            M.log("중단 — SUCCEEDED 아님")
            break
    json.dump(summary, open(os.path.join(base, "summary_rerun_%s.json" % tag), "w"), ensure_ascii=False, indent=1)
    M.log("done")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], len(sys.argv) > 4 and sys.argv[4] == "dispense")
