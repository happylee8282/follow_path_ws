#!/usr/bin/env python3
"""jet: 검증한 번들을 실기로 실행 (2026-10-30 사용자 요청: v7 설정 path1·4·5, 토출 끔 시운전).

  execute_path.launch.py preview_result:=<번들 result.json> check_only:=false dispense_enabled:=false
드라이버는 사용자가 demo_gripper mode:=real 로 띄운다 — robot_exec.preflight(start=True) 가 통과할 때까지 기다린다(최대 15 분).
경로 하나라도 SUCCEEDED 가 아니면 멈춘다. 정지 = 이 스크립트 프로세스 그룹에 SIGINT (execute_path 가 목표를 취소).
사용: python3 moveit_run_real.py <BASE> v11:1,4,5
"""
import json
import os
import signal
import subprocess
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moveit_check as M  # noqa: E402

R = M.R


def main(base, spec):
    rob = R.Robot(M.WS)
    e = M.env(base)
    ser, _, parts = spec.partition(":")
    t0 = time.time()
    while True:
        why = rob.preflight(start=True)
        if not why:
            break
        if time.time() - t0 > 900:
            raise SystemExit("드라이버 대기 15 분 초과: %s" % why)
        M.log("대기: %s" % "; ".join(why))
        time.sleep(10)
    M.log("preflight OK: %s" % json.dumps(rob.processes()["stack"]))
    summary = []
    for part in [int(x) for x in parts.split(",")]:
        d = os.path.join(base, ser, "path%d" % part)
        bundle = M.newest_result(os.path.join(d, "bundle"))
        out = os.path.join(d, "run_real")
        why = rob.preflight(start=True)
        if why:
            M.log("중단 — preflight: %s" % why)
            break
        cmd = rob.launch(["execute_path.launch.py", "preview_result:=" + bundle, "check_only:=false", "dispense_enabled:=false",
                          "wait_for_enter_at_path_start:=false", "wait_for_enter_each_label:=false", "output_dir:=" + out,
                          "init_set_file:=" + os.path.join(rob.pkg, "config", "init_set.yaml")])
        M.log("RUN %s path%d (토출 끔)" % (ser, part))
        t1 = time.time()
        with open(os.path.join(d, "run_real.log"), "w") as f:
            p = subprocess.Popen(cmd, cwd=M.WS, env=e, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            json.dump(dict(pgid=p.pid, part=part), open(os.path.join(base, "run_real_job.json"), "w"))
            try:
                rc = p.wait(timeout=1800)
            except (KeyboardInterrupt, subprocess.TimeoutExpired):
                M.stop_group(p)
                rc = p.poll()
        r = M.newest_result(out)
        c = json.load(open(r)) if r else {}
        s = dict(series=ser, part=part, returncode=rc, seconds=round(time.time() - t1, 1), status=c.get("status"), detail=c.get("detail"),
                 dispense_enabled=False, result=r)
        summary.append(s)
        json.dump(summary, open(os.path.join(base, "summary_run_real.json"), "w"), ensure_ascii=False, indent=1)
        M.log("  -> %s (rc %s, %.0f s)%s" % (s["status"], rc, s["seconds"], (" — %s" % s["detail"]) if s["detail"] else ""))
        if s["status"] != "SUCCEEDED":
            M.log("중단 — SUCCEEDED 아님")
            break
    M.log("done")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
