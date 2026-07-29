# rcv_yor

Bimanual Piper teleop & trajectory tests built on:

- **Control**: [pyAgxArm](https://github.com/agilexrobotics/pyAgxArm) (official AgileX SDK, CAN)
- **IK**: [pyroki](https://github.com/chungmin99/pyroki) (JAX-based, URDF kinematics)

Deliberately does **not** use `piperlib`, `piper_sdk`, or `ruckig`.

## Layout

```
rcv_yor/piper_teleop/
  config.py        per-arm config (channel, home, limits, step)
  arm.py           single-arm pyAgxArm handle (connect/enable/state/move)
  arms.py          bimanual (left+right) group control
  ik.py            pyroki IK (URDF -> ee pose -> joint angles)
  trajectory.py    joint/cartesian interpolation (min-jerk) — ruckig replacement
  keyboard.py      getch/keymap helpers shared by teleop scripts
  scripts/
    setup_can.sh       can0/can1 -> can_left/can_right
    reset_arms.py      robot.reset() + enable()
    fk_teleop.py       joint-space keyboard teleop (single/bimanual)
    ik_teleop.py       ee-pose keyboard teleop (pyroki)
    joint_traj_test.py FK test: follow joint trajectory, log tracking error
    ee_traj_test.py    IK test: follow ee trajectory, log tracking error
assets/
  piper/piper_no_gripper_description.urdf
  rcv_yor/rcv_yor.urdf + meshes/   (whole-body: lift column + bimanual arms)
```

## Setup

```bash
conda activate rcv_yor                      # cloned from `yor`
pip install -e .                            # this repo
pip install -e /home/jclee/workspace/src/pyAgxArm
pip install git+https://github.com/chungmin99/pyroki.git
```

## CAN bring-up & reset (run before any teleop)

```bash
bash rcv_yor/piper_teleop/scripts/setup_can.sh   # rename + bring up can_left / can_right
python rcv_yor/piper_teleop/scripts/reset_arms.py
```
