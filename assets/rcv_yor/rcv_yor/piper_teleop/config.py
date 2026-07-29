"""Per-arm configuration and shared asset paths.

One `ArmConfig` per physical arm; LEFT/RIGHT are the YOR bimanual setup.
Replaces the scattered ControllerConfig blocks in the old piper_*_teleop.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pyAgxArm import ArmModel, PiperFW

# ---- repo asset paths ----
REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS = REPO_ROOT / "assets"
PIPER_URDF = ASSETS / "piper" / "piper_no_gripper_description.urdf"
WHOLEBODY_URDF = ASSETS / "rcv_yor" / "rcv_yor.urdf"  # lift column + both arms
WHOLEBODY_NO_GRIPPER_URDF = ASSETS / "rcv_yor" / "rcv_yor_no_gripper.urdf"


@dataclass(frozen=True)
class ArmConfig:
    name: str                 # "left" / "right"
    channel: str              # socketcan netdev (see scripts/setup_can.sh)
    home: tuple[float, ...]   # home joint pose (rad), length 6
    disable_pose: tuple[float, ...] | None = None  # safe pose before torque off
    model: str = ArmModel.PIPER
    # Driver selection follows the main-controller software_version.
    # YOR arms report S-V1.8-2, so PiperFW.DEFAULT is correct.
    firmware: str = PiperFW.DEFAULT  # confirm on hardware (reset_arms.py prints it)
    bitrate: int = 1_000_000
    step: float = 0.02        # teleop joint step (rad)
    speed_percent: int = 20   # move_j speed (%) for teleop / trajectory
    enable_speed_percent: int = 5  # crawl speed while latching target on enable
    max_joint_spd: float = 0.5  # FIRMWARE hard cap (rad/s) so nothing moves fast
    enforce_joint_limits: bool = True  # set_joint_limits_enabled on connect
    # MIT impedance hold/track gains, PER JOINT (j1..j6).
    # baseline = 원래 잘 되던 값 (kp=15, kd=0.8): 윙윙거림 없음, 휘청임만 살짝.
    # 튜닝은 찔끔찔끔: 처지면 그 관절 kp +1~2, 휘청이면 kd +0.1~0.2,
    #               떨리거나 윙윙대면(과감쇠/노이즈) kd 도로 ↓.
    mit_kp: tuple[float, ...] = (15.0, 15.0, 15.0, 15.0, 15.0, 15.0)  # 강성(j1..j6)
    mit_kd: tuple[float, ...] = (0.8, 0.8, 0.8, 0.8, 0.8, 0.8)        # 감쇠(j1..j6)
    # MIT bypasses the firmware speed cap, so the stream ramps its target
    # toward the goal at this max joint speed (rad/s) -> smooth, bounded motion
    # even when the goal jumps far (e.g. reset_to_home).
    stream_vel: float = 0.6
    # Background MIT command publish rate. Keep this independent from external
    # teleop target rate; VR/image trajectories can arrive at 30Hz while the arm
    # still receives hold/track commands at this rate.
    stream_hz: float = 100.0


# YOR shoulder-packing home poses (CAN-measured encoder init poses, 2026-06).
# enable() latches to the *current* pose; home is the safe packed pose that
# reset_to_home / the '0' key / --home-on-start return to.
# disable_pose is the straight/packed pose to visit before torque off when
# --disable-pose-on-shutdown is requested.
LEFT = ArmConfig(
    name="left",
    channel="can_left",
    # home=(-1.57, 2.15, -1.8, 0.8, 0.40, 1.60),
    home=(-0.995, 2.091, -2.419, -0.991, 0.754, 1.594),
    disable_pose=(0.0, 2.21, -2.90, -0.084, -0.10, 0.20),  # 차렷
)

RIGHT = ArmConfig(
    name="right",
    channel="can_right",
    # home=(1.57, 2.15, -1.8, -0.8, 0.40, -1.60),
    home=(0.995, 2.091, -2.419, 0.991, 0.754, -1.594),
    disable_pose=(0.0, 2.21, -2.90, 0.084, -0.10, -0.20),  # 차렷
)

# LEFT = ArmConfig(
#     name="left",
#     channel="can_left",
#     home=(0.01, 2.21, -2.90, -0.084, -0.10, 0.20),
# )
# RIGHT = ArmConfig(
#     name="right",
#     channel="can_right",
#     home=(0.01, 2.21, -2.90, 0.084, -0.10, -0.20),
# )

ARMS: dict[str, ArmConfig] = {"left": LEFT, "right": RIGHT}
