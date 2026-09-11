#!/usr/bin/python3 -I
"""Stand the simulated IGRIS-C up using only the vendor Python SDK (igris_c_sdk).

Why this order: MuJoCo starts PAUSED -> RESUME. Mode switches are refused with torque OFF -> torque ON.
HOME preset makes the controller hold a pose. The model is free-floating (robot.yaml mujoco.fixed=false),
so it only stays up if RESET is sent while a pose is held -> RESET after HOME, retried a few times.
Exit code 1 if the robot is not standing, so this doubles as the image self-check.

  igris-bringup          stand up and stay in HIGH_LEVEL (HOME)
  igris-bringup --low    ... then switch to LOW_LEVEL_JOINT_CONTROL (you must stream rt/lowcmd yourself)
"""
import argparse
import subprocess
import time

import igris_c_sdk as igc  # needs python3 -I: the sourced ws puts the ROS 2 package of the same name first on sys.path


def base_z() -> float:
    out = subprocess.run(
        ["bash", "-lc", "timeout 8 ros2 topic echo --once --field pose.pose.position.z /mujoco/base_odom"],
        capture_output=True, text=True).stdout.split()  # "0.887\n---" ; nothing while the sim is paused
    for tok in out:
        try:
            return float(tok)
        except ValueError:
            pass
    return 0.0


def call(label, fn, *args) -> bool:
    # A request sent before DDS discovery completes is silently lost -> retry on timeout.
    for _ in range(3):
        r = fn(*args, 5000)  # timeout_ms
        if r.success() or "timeout" not in r.message().lower():
            break
    print(f"  {label}: {'OK' if r.success() else 'FAILED (' + r.message() + ')'}")
    return r.success()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domain-id", type=int, default=0)
    p.add_argument("--namespace", default="igris_c_001", help="igris_c_<user_suffix> from robot.yaml")
    p.add_argument("--low", action="store_true", help="hand over to LOW_LEVEL_JOINT_CONTROL at the end")
    p.add_argument("--stand-z", type=float, default=0.7, help="base height that counts as standing [m]")
    p.add_argument("--tries", type=int, default=8)
    a = p.parse_args()

    ch = igc.ChannelFactory.Instance()
    ch.Init(a.domain_id, a.namespace)
    cl = igc.IgrisC_Client()
    cl.Init()
    cl.SetTimeout(5.0)
    n = [0]
    sub = igc.LowStateSubscriber("rt/lowstate", igc.QosProfile.SensorData())
    sub.init(lambda _msg: n.__setitem__(0, n[0] + 1))
    time.sleep(1.5)  # DDS discovery; the bridge must have matched our request writer first
    try:
        print("[1/4] MuJoCo RESUME")
        call("resume", cl.SendMujocoSimCmd, igc.MujocoSimCommandType.MUJOCO_SIM_RESUME)
        time.sleep(2)
        print("[2/4] torque ON")
        call("torque", cl.SetTorque, igc.TorqueType.TORQUE_ON)
        time.sleep(2)
        print("[3/4] HOME preset (controller holds the pose)")
        call("home", cl.SendControlModeCommand,
             igc.ControlModeCommandType.CONTROL_MODE_CMD_MOTION_PRESET, "HOME", False)
        time.sleep(4)
        print("[4/4] RESET until standing")
        z = 0.0
        for i in range(1, a.tries + 1):
            call("reset", cl.SendMujocoSimCmd, igc.MujocoSimCommandType.MUJOCO_SIM_RESET)
            time.sleep(3)
            z = base_z()
            print(f"      reset #{i}: base z = {z:.3f}")
            if z > a.stand_z:
                break
        n0 = n[0]
        time.sleep(1.0)
        print(f"  rt/lowstate: {n[0] - n0} msgs in 1 s")
        if z <= a.stand_z:
            print("NOT standing. Check the sim log: docker logs igris-c-sim")
            return 1
        if a.low:
            call("low", cl.SendControlModeCommand,
                 igc.ControlModeCommandType.CONTROL_MODE_CMD_LOW_LEVEL_JOINT_CONTROL, "", False)
        print("standing")
        return 0
    finally:
        sub.stop()
        ch.Release()


if __name__ == "__main__":
    raise SystemExit(main())
