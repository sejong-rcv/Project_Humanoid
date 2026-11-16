"""Read status by default; --execute opts into the guarded shoulder session."""

import argparse
import json
from pathlib import Path

from igris_core import Robot
from igris_core.core.config import load_config
from igris_core.io.recording import recording_identity_metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="profiles/ig17.hardware.toml",
        help="IG17 profile (manufacturer base + stable arm/neck gains + PyRoki guard)",
    )
    parser.add_argument(
        "--profile",
        choices=("real", "sim"),
        help="optional consistency check; backend selection still comes from --config",
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--boundary-policy",
        choices=("reject", "truncate"),
        help="optional per-session collision boundary policy override",
    )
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
    parser.add_argument(
        "--record-path",
        type=Path,
        help="new JSONL recording path (backend support required; never overwritten)",
    )
    parser.add_argument(
        "--manifest-sha256",
        help="optional pinned simulator artifact SHA256 stored in recording metadata",
    )
    args = parser.parse_args(argv)

    loaded = load_config(args.config)
    configured_profile = loaded["execution"]["profile"]
    if args.profile is not None and args.profile != configured_profile:
        parser.error(
            f"--profile {args.profile!r} does not match config profile "
            f"{configured_profile!r}"
        )

    metadata = recording_identity_metadata(
        loaded,
        manifest_sha256=args.manifest_sha256,
    )
    metadata.update(
        example="shoulder",
        read_only=not args.execute,
    )

    with Robot(
        config=args.config,
        record_path=args.record_path,
        record_metadata=metadata,
    ) as robot:
        print(json.dumps(robot.status(), indent=2, ensure_ascii=False))
        if args.execute:
            robot.initialize()
            robot.prepare(mode="low")
            motion_kwargs = (
                {}
                if args.boundary_policy is None
                else {"boundary_policy": args.boundary_policy}
            )
            with robot.motion(**motion_kwargs) as motion:
                changes = {"left_shoulder_pitch": args.delta_deg}
                if args.both_arms:
                    changes["right_shoulder_pitch"] = args.delta_deg
                result = motion.move_by(
                    changes,
                    unit="deg",
                    duration=3,
                )
                print(json.dumps({"motion_result": result}, ensure_ascii=False))
                if not result or not result.get("boundary_projected"):
                    motion.wait(1)
                    motion.return_to_start(duration=3)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
