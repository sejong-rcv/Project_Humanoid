#!/usr/bin/env python3
"""Snapshot both arms' init q pose + FK ee pose into init_pose_bimanual.json.

Read-only, like qpose_read / freedrive_get_traj:
  - it only receives high-speed motor feedback frames 0x251..0x256
  - it never calls enable(), disable(), move_j(), move_mit(), or set_target()

Put both arms in the desired init pose first, then run:

  python -m rcv_yor.piper_teleop.scripts.make_init_pose_bimanual

To regenerate the file offline from the recorded init poses in config.py
(no hardware / no CAN needed):

  python -m rcv_yor.piper_teleop.scripts.make_init_pose_bimanual --from-config
"""
from __future__ import annotations

import argparse
from datetime import datetime
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

from pyAgxArm.utiles.mdh_kinematics import fk_from_mdh, get_mdh

from rcv_yor.piper_teleop.config import ARMS
from rcv_yor.piper_teleop.scripts.freedrive_get_traj import (
    all_values,
    as_json_list,
    finite_or_none,
    wait_for_fresh_feedback,
    write_json_atomic,
)
from rcv_yor.piper_teleop.scripts.qpose_read import validate_can_interface

EE_POSE_LABELS = ["x", "y", "z", "roll", "pitch", "yaw"]
SIDES = ["left", "right"]


def read_q_from_can(side: str, can_channel: str, stale_s: float,
                    timeout_s: float) -> list[float]:
    """Live, read-only q snapshot of one arm from raw SocketCAN feedback."""
    import can

    validate_can_interface(can_channel)
    bus = can.Bus(interface="socketcan", channel=can_channel,
                  receive_own_messages=False)
    try:
        q, _dq, _current, _last_rx = wait_for_fresh_feedback(
            bus, stale_s=stale_s, timeout_s=timeout_s
        )
    finally:
        bus.shutdown()
    q_arr = all_values(q)
    if q_arr is None:
        raise RuntimeError(f"[{side}] fresh feedback without full q")
    return [float(v) for v in q_arr]


def build_arm_entry(side: str, q: list[float], mdh) -> dict[str, Any]:
    ee_pose = finite_or_none(np.asarray(fk_from_mdh(mdh, q), dtype=float))
    if ee_pose is None:
        raise RuntimeError(f"[{side}] FK produced non-finite ee pose for q={q}")
    return {
        "can": ARMS[side].channel,
        "q_rad": as_json_list(q),
        "q_deg": [float(math.degrees(v)) for v in q],
        "ee_pose": ee_pose,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", default="init_pose_bimanual.json", help="output JSON path"
    )
    parser.add_argument(
        "--from-config",
        action="store_true",
        help="use the recorded init poses in config.py (ARMS[side].home) "
        "instead of reading CAN (works offline, no hardware)",
    )
    parser.add_argument("--stale-ms", type=float, default=500.0)
    parser.add_argument("--feedback-timeout", type=float, default=5.0)
    parser.add_argument("--notes", default="")
    args = parser.parse_args()

    if args.stale_ms <= 0:
        parser.error("--stale-ms must be > 0")
    if args.feedback_timeout <= 0:
        parser.error("--feedback-timeout must be > 0")

    out_path = Path(args.out)
    # all arms are the same PIPER model -> one MDH table is enough.
    mdh = get_mdh(ARMS[SIDES[0]].model)
    source = "config_home" if args.from_config else "raw_socketcan_0x251_0x256"

    print(f"[make_init_pose_bimanual] source={source} out={out_path}")
    if not args.from_config:
        print("[make_init_pose_bimanual] READ-ONLY: no torque / enable / motion command")

    arms: dict[str, Any] = {}
    for side in SIDES:
        if args.from_config:
            q = [float(v) for v in ARMS[side].home]
        else:
            q = read_q_from_can(
                side, ARMS[side].channel,
                stale_s=args.stale_ms / 1000.0,
                timeout_s=args.feedback_timeout,
            )
        entry = build_arm_entry(side, q, mdh)
        arms[side] = entry
        print(f"[{side}] q(rad) = {np.round(q, 4).tolist()}")
        print(f"[{side}] q(deg) = {np.round(np.rad2deg(q), 2).tolist()}")
        print(f"[{side}] ee     = {np.round(entry['ee_pose'], 4).tolist()}  "
              f"({', '.join(EE_POSE_LABELS)})")

    payload: dict[str, Any] = {
        "schema": "rcv_yor_init_pose_bimanual_v1",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "frame": "flange",
        "ee_pose_labels": EE_POSE_LABELS,
        "source": source,
        "read_only": True,  # never sends torque/enable/motion in either mode
        "notes": args.notes,
        "arms": arms,
    }
    write_json_atomic(out_path, payload)
    print(f"[make_init_pose_bimanual] saved -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
