"""Read status by default; --execute opts into the guarded shoulder session."""

import argparse
import json

from igris_core import Robot


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="config/ig17.hardware.toml",
        help="IG17 profile (manufacturer base + stable arm/neck gains + PyRoki guard)",
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--both-arms",
        action="store_true",
        help="execute the bounded 10-degree shoulder-pitch test on both arms",
    )
    parser.add_argument(
        "--delta-deg",
        type=float,
        default=-10.0,
        help="relative shoulder-pitch excursion in degrees (default: -10)",
    )
    args = parser.parse_args()

    with Robot(config=args.config) as robot:
        print(json.dumps(robot.status(), indent=2, ensure_ascii=False))
        if args.execute:
            robot.initialize()
            robot.prepare(mode="low")
            with robot.motion() as motion:
                changes = {"left_shoulder_pitch": args.delta_deg}
                if args.both_arms:
                    changes["right_shoulder_pitch"] = args.delta_deg
                motion.move_by(
                    changes,
                    unit="deg",
                    duration=3,
                )
                motion.wait(1)
                motion.return_to_start(duration=3)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
