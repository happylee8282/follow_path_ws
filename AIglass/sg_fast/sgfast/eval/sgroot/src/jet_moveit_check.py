#!/usr/bin/env python3
"""jet: 정합 보정 경로 MoveIt 검증 (로봇을 움직이지 않음). 2026-10-30 사용자 요청: «V7, V8 로 뽑은 경로 MoveIt 자체검증».

대시보드(error_compensator/robot_exec.py)의 «검증» 과 같은 명령을 쓴다:
  preview_execute.launch.py part:=N csv_file:=… label_path_dir:=… id_real:=… check_only:=true dispense_enabled:=false
  → MoveIt 계획(PLANNED) + 실행 전 검사(CHECKED). goal_sent=False — 로봇·디스펜서에 아무것도 보내지 않는다.
라벨 YAML 은 승인과 같은 규칙으로 사본을 만든다 (tcp_z_zones 비움, tcp_z_mm 6 mm 통일 — 보정 경로용 unicon 2026-10-29 규칙).
로봇 드라이버는 demo_gripper mode:=read_only (실제 관절값만 읽음, 동작 명령 없음) 를 이 스크립트가 띄우고 끝나면 끈다.
루트 디스크가 꽉 차서 모든 출력·ROS 로그·임시 파일은 BASE(외장 SSD) 아래에 둔다.
사용: python3 moveit_check.py <BASE> <series:part,part …> …   예) python3 moveit_check.py "/media/jet/새 볼륨/smartglass_moveit_check" v10:1,4,5 v11:1,4,5
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.expanduser("~/aiglass_ws/src/AIglass/error_compensator"))
import robot_exec as R  # noqa: E402

WS = os.path.expanduser("~/aiglass_ws")
TCP_Z = 6.0


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def env(base):
    e = R.Robot(WS).env()
    e.update(ROS_LOG_DIR=os.path.join(base, "ros_log"), TMPDIR=os.path.join(base, "tmp"), PYTHONDONTWRITEBYTECODE="1")
    os.makedirs(e["ROS_LOG_DIR"], exist_ok=True)
    os.makedirs(e["TMPDIR"], exist_ok=True)
    return e


def prep_labels(rob, part, dst):
    yd = os.path.join(dst, "yaml_file")
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    os.makedirs(yd)
    src = os.path.join(rob.label_dir(part), "yaml_file")
    out = {}
    for fn in sorted(os.listdir(src)):
        if not fn.endswith(".yaml"):
            continue
        txt = open(os.path.join(src, fn), encoding="utf-8").read()
        txt, gone = R.drop_zones(txt)
        txt, orig = R.set_tcp_z(txt, TCP_Z)
        open(os.path.join(yd, fn), "w", encoding="utf-8").write(txt)
        out[fn] = dict(tcp_z_original=orig, zones_dropped=gone)
    return out


def labels_of(csv_path):
    labs = []
    for row in R.csv_rows(csv_path):
        L = int(row["label"])
        if not labs or labs[-1] != L:
            labs.append(L)
    return labs


def start_driver(rob, e, base):
    lg = open(os.path.join(base, "driver_read_only.log"), "w")
    cmd = rob.launch(["demo_gripper.launch.py", "mode:=read_only", "use_rviz:=false"])
    p = subprocess.Popen(cmd, cwd=WS, env=e, stdin=subprocess.DEVNULL, stdout=lg, stderr=subprocess.STDOUT, start_new_session=True)
    log("driver started pgid", p.pid)
    sh = 'source /opt/ros/humble/setup.bash >/dev/null 2>&1 && source "$1" >/dev/null 2>&1 && ros2 service list'
    t0 = time.time()
    while time.time() - t0 < 180:
        time.sleep(5)
        if p.poll() is not None:
            raise RuntimeError("driver exited %s — see driver_read_only.log" % p.returncode)
        try:
            out = subprocess.run(["bash", "--noprofile", "--norc", "-c", sh, "x", rob.setup], env=e, capture_output=True, text=True,
                                 timeout=30).stdout
        except subprocess.TimeoutExpired:
            continue
        if "/compute_cartesian_path" in out and "/check_state_validity" in out:
            log("move_group ready (%.0f s)" % (time.time() - t0))
            time.sleep(5)
            return p
    raise RuntimeError("move_group did not come up in 180 s")


def stop_group(p):
    for sig, wait in ((signal.SIGINT, 30), (signal.SIGTERM, 15), (signal.SIGKILL, 5)):
        if p.poll() is not None:
            return
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            return
        t0 = time.time()
        while time.time() - t0 < wait and p.poll() is None:
            time.sleep(0.5)


def newest_result(d):
    best = None
    for root, _, files in os.walk(d):
        if "result.json" in files:
            f = os.path.join(root, "result.json")
            if best is None or os.path.getmtime(f) > os.path.getmtime(best):
                best = f
    return best


def summarize(pr, ck):
    s = {}
    if pr:
        p = json.load(open(pr))
        om = p.get("orientation_metrics") or {}
        s.update(preview_status=p.get("status"), cartesian_fraction=p.get("cartesian_fraction"), cartesian_error_code=p.get("cartesian_error_code"),
                 start_ik_error_code=p.get("start_ik_error_code"), final_fk_error_m=p.get("final_fk_error_m"),
                 planned_max_tilt_deg=p.get("planned_max_tilt_deg"), planned_max_surface_normal_deviation_deg=p.get("planned_max_surface_normal_deviation_deg"),
                 max_orientation_step_deg=om.get("max_step_deg"), trajectory_points=p.get("trajectory_points"), max_joint_step_rad=p.get("max_joint_step_rad"),
                 retimed_max_joint_velocity_rad_s=p.get("retimed_max_joint_velocity_rad_s"),
                 retimed_max_joint_acceleration_rad_s2=p.get("retimed_max_joint_acceleration_rad_s2"),
                 duration_sec=(p.get("speed_profile") or {}).get("duration_sec"), selected_labels=p.get("selected_labels"),
                 world_object_ids=p.get("world_object_ids"), csv_sha256=p.get("csv_sha256"), preview_result=pr)
    if ck:
        c = json.load(open(ck))
        s.update(check_status=c.get("status"), goal_sent=c.get("goal_sent"), approach_goal_sent=c.get("approach_goal_sent"),
                 path_goal_sent=c.get("path_goal_sent"), validation_mode=c.get("validation_mode"),
                 validation_samples=c.get("validation_samples"), validation_service_samples=c.get("validation_service_samples"),
                 check_duration_sec=c.get("duration_sec"), check_result=ck)
    return s


def main(base, specs):
    rob = R.Robot(WS)
    why = rob.preflight(start=False)
    pr = rob.processes()
    if pr["busy"] or pr["runner"] or pr["stack"]:
        raise SystemExit("다른 로봇 작업/드라이버가 떠 있다 — 중단: %s" % json.dumps(pr, ensure_ascii=False))
    e = env(base)
    jobs = []
    for spec in specs:
        ser, _, parts = spec.partition(":")
        for part in [int(x) for x in parts.split(",")]:
            d = os.path.join(base, ser, "path%d" % part)
            csvp = os.path.join(d, "path%d.csv" % part)
            assert os.path.isfile(csvp), csvp
            for sub in ("preview", "bundle", "check"):
                if os.path.isdir(os.path.join(d, sub)):
                    shutil.rmtree(os.path.join(d, sub))
            lab_info = prep_labels(rob, part, os.path.join(d, "labels"))
            jobs.append(dict(series=ser, part=part, dir=d, csv=csvp, labels=labels_of(csvp), label_changes=lab_info))
    drv = start_driver(rob, e, base)
    summary = []
    try:
        for j in jobs:
            d, lab = j["dir"], j["labels"]
            a = dict(dir=d, part=j["part"], csv=j["csv"], labels=lab, label_path_dir=os.path.join(d, "labels"))
            cmd = rob.verify_cmd(a)
            log("verify %s path%d labels %s" % (j["series"], j["part"], lab))
            t0 = time.time()
            with open(os.path.join(d, "verify.log"), "w") as f:
                rc = subprocess.run(cmd, cwd=WS, env=e, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, timeout=900).returncode
            s = summarize(newest_result(os.path.join(d, "preview")), newest_result(os.path.join(d, "check")))
            s.update(series=j["series"], part=j["part"], labels=lab, returncode=rc, seconds=round(time.time() - t0, 1),
                     label_changes=j["label_changes"])
            summary.append(s)
            log("  -> preview %s, check %s, rc %s, %.0f s" % (s.get("preview_status"), s.get("check_status"), rc, s["seconds"]))
            json.dump(summary, open(os.path.join(base, "summary.json"), "w"), ensure_ascii=False, indent=1)
    finally:
        stop_group(drv)
        log("driver stopped (returncode %s)" % drv.poll())
    json.dump(summary, open(os.path.join(base, "summary.json"), "w"), ensure_ascii=False, indent=1)
    log("done", os.path.join(base, "summary.json"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
