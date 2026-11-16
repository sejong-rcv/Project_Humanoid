"""Safe entry point. Default operation only checks package composition."""
from __future__ import annotations

import argparse
import json

from igris_core import SDK_JOINT_NAMES as CORE_SDK_JOINT_NAMES
from igris_pyroki.constants import SDK_JOINT_NAMES as PYROKI_SDK_JOINT_NAMES
from igris_pyroki.object_live import LiveObjectController
from rcv_hand import HandController
from tow3.transport import MasterArmSample, MasterArmSubscriber

from .core_limits import CoreArmLimits


def composition_check() -> dict:
    if tuple(CORE_SDK_JOINT_NAMES) != tuple(PYROKI_SDK_JOINT_NAMES):
        raise RuntimeError("igris-core and igris-pyroki joint order differs")
    limits = CoreArmLimits()
    controller = LiveObjectController(
        joint_limits=limits,
        downstream_managed_motion=True,
    )
    return {
        "ok": True,
        "joint_count": len(CORE_SDK_JOINT_NAMES),
        "controller_mode": controller.state()["mode"],
        "tow3_sample": MasterArmSample.__module__,
        "tow3_subscriber": MasterArmSubscriber.__module__,
        "hand_controller": HandController.__module__,
        "robot_command_sent": False,
        "hand_command_sent": False,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate composition without DDS or commands")
    args = parser.parse_args(argv)
    if not args.check:
        parser.error("only --check is enabled until the live owner is separately reviewed")
    print(json.dumps(composition_check(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
