#!/usr/bin/env python3
"""jet: 이미 계획한 번들을 execute_path validation_mode:=full 로 다시 검사 (로봇 움직이지 않음, 2026-10-30 사용자 요청 «Validate 모드»).

full = 컨트롤러 스플라인의 모든 표본에서 관절 한계·corridor + 충돌(/check_state_validity) + 툴 기울기 + CSV 법선 편차 검사
(minimal 은 충돌·기울기를 1 초 간격만). reuse_validation:=false 로 캐시를 쓰지 않고 다시 검사한다.
  execute_path.launch.py preview_result:=<번들 result.json> check_only:=true dispense_enabled:=false validation_mode:=full reuse_validation:=false
드라이버는 moveit_check.py 와 같이 demo_gripper mode:=read_only 를 띄우고 끝나면 끈다. 출력은 <BASE>/<series>/pathN/check_full/.
사용: python3 moveit_validate_full.py <BASE> v10:1,4,5 v11:1,4,5
"""
import json
import os
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moveit_check as M  # noqa: E402 — jet 에서는 같은 폴더의 moveit_check.py (= src/jet_moveit_check.py)

R = M.R


def main(base, specs):
    rob = R.Robot(M.WS)
    pr = rob.processes()
    if pr["busy"] or pr["runner"] or pr["stack"]:
        raise SystemExit("다른 로봇 작업/드라이버가 떠 있다 — 중단: %s" % json.dumps(pr, ensure_ascii=False))
    e = M.env(base)
    jobs = []
    for spec in specs:
        ser, _, parts = spec.partition(":")
        for part in [int(x) for x in parts.split(",")]:
            d = os.path.join(base, ser, "path%d" % part)
            res = M.newest_result(os.path.join(d, "bundle"))
            assert res and json.load(open(res)).get("status") == "PLANNED", d
            out = os.path.join(d, "check_full")
            if os.path.isdir(out):
                shutil.rmtree(out)
            jobs.append(dict(series=ser, part=part, dir=d, bundle=res, out=out))
    drv = M.start_driver(rob, e, base)
    summary = []
    try:
        for j in jobs:
            cmd = rob.launch(["execute_path.launch.py", "preview_result:=" + j["bundle"], "check_only:=true", "dispense_enabled:=false",
                              "validation_mode:=full", "reuse_validation:=false", "wait_for_enter_at_path_start:=false",
                              "wait_for_enter_each_label:=false", "service_timeout_sec:=300.0", "output_dir:=" + j["out"],
                              "init_set_file:=" + os.path.join(rob.pkg, "config", "init_set.yaml")])
            M.log("full validate %s path%d" % (j["series"], j["part"]))
            t0 = time.time()
            with open(os.path.join(j["dir"], "validate_full.log"), "w") as f:
                rc = subprocess.run(cmd, cwd=M.WS, env=e, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, timeout=1800).returncode
            ck = M.newest_result(j["out"])
            c = json.load(open(ck)) if ck else {}
            s = dict(series=j["series"], part=j["part"], returncode=rc, seconds=round(time.time() - t0, 1), status=c.get("status"),
                     detail=c.get("detail"), validation_mode=c.get("validation_mode"), validation_reused=c.get("validation_reused", False),
                     validation_samples=c.get("validation_samples"), validation_service_samples=c.get("validation_service_samples"),
                     max_velocity_rad_s=c.get("max_velocity_rad_s"), max_acceleration_rad_s2=c.get("max_acceleration_rad_s2"),
                     validated_max_surface_normal_deviation_deg=c.get("validated_max_surface_normal_deviation_deg"),
                     goal_sent=c.get("goal_sent"), approach_goal_sent=c.get("approach_goal_sent"), path_goal_sent=c.get("path_goal_sent"),
                     approach_steps=[dict(stage=a.get("stage"), status=a.get("status"), moveit_error_code=a.get("moveit_error_code"))
                                     for a in c.get("approach_steps", [])], result=ck)
            summary.append(s)
            M.log("  -> %s (mode %s, 표본 %s / 충돌 질의 %s, rc %s, %.0f s)%s" % (s["status"], s["validation_mode"], s["validation_samples"],
                  s["validation_service_samples"], rc, s["seconds"], (" — " + str(s["detail"])) if s["detail"] else ""))
            json.dump(summary, open(os.path.join(base, "summary_full.json"), "w"), ensure_ascii=False, indent=1)
    finally:
        M.stop_group(drv)
        M.log("driver stopped (returncode %s)" % drv.poll())
    json.dump(summary, open(os.path.join(base, "summary_full.json"), "w"), ensure_ascii=False, indent=1)
    M.log("done", os.path.join(base, "summary_full.json"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
