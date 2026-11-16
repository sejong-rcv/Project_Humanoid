"""Use the Dynamixel hand through the robot-PC SSH bridge.

For manual initial-pose setup, use the web dashboard.  ``free`` means Torque
OFF; it is retained as an explicit safety stop, not as a placement mode.
"""

from __future__ import annotations

import argparse
import json
import math
import sys

from rcv_hand import DynamixelHandError, HandController


COMMANDS = (
    "state",
    "free",
    "compliant",
    "hold",
    "save_default",
    "off",
    "on",
    "recover",
    "activate",
    "pose",
)
PROFILES = ("mcc",)


def _parse_joints(values: list[str]) -> dict[str, float]:
    pose: dict[str, float] = {}
    for value in values:
        name, separator, raw_degrees = value.partition("=")
        if not separator or not name.strip():
            raise ValueError(f"joint must use NAME=DEG format: {value!r}")
        try:
            degrees = float(raw_degrees)
        except ValueError as exc:
            raise ValueError(f"joint angle must be numeric: {value!r}") from exc
        if not math.isfinite(degrees):
            raise ValueError(f"joint angle must be finite: {value!r}")
        if name in pose:
            raise ValueError(f"joint specified more than once: {name!r}")
        pose[name] = degrees
    return pose


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        nargs="?",
        choices=COMMANDS,
        default="state",
        help="operation to run (default: state)",
    )
    parser.add_argument(
        "--host",
        default="igrisc@192.168.99.17",
        help="robot-PC SSH target",
    )
    parser.add_argument(
        "--socket",
        default="/tmp/igris-hand.sock",
        help="robot-PC hand-agent Unix socket",
    )
    parser.add_argument(
        "--remote-python",
        help="optional Python executable on the robot PC (for example a venv path)",
    )
    parser.add_argument(
        "--ids",
        type=int,
        nargs="+",
        metavar="ID",
        help="motor IDs for on/off/free/recover; omitted means all or state-selected IDs",
    )
    parser.add_argument(
        "--joint",
        action="append",
        default=[],
        metavar="NAME=DEG",
        help="named joint target; repeat for pose/hold or an activate override",
    )
    parser.add_argument(
        "--profile",
        choices=PROFILES,
        default="mcc",
        help="compliant profile: mcc",
    )
    parser.add_argument(
        "--p-gain",
        type=int,
        help="Position P Gain override for hold/activate",
    )
    parser.add_argument(
        "--current-limit",
        type=int,
        help="Current Limit override in mA",
    )
    parser.add_argument(
        "--goal-current",
        type=int,
        help="Goal Current override in mA",
    )
    parser.add_argument(
        "--arming-current",
        type=int,
        default=20,
        help="temporary current used while arming a compliant profile",
    )
    return parser


def _validate_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> dict[str, float]:
    if args.ids and args.command not in {"on", "off", "free", "recover"}:
        parser.error("--ids is valid only with on, off, free, or recover")
    if args.joint and args.command not in {"pose", "hold", "activate", "save_default"}:
        parser.error("--joint is valid only with pose, hold, activate, or save_default")
    if args.command == "pose" and not args.joint:
        parser.error("pose requires at least one --joint NAME=DEG")
    if args.command != "compliant" and args.profile != "mcc":
        parser.error("--profile is valid only with compliant")
    if args.p_gain is not None and args.command not in {"hold", "activate"}:
        parser.error("--p-gain is valid only with hold or activate")
    if args.current_limit is not None and args.command not in {
        "compliant",
        "hold",
        "activate",
    }:
        parser.error("--current-limit is valid only with compliant, hold, or activate")
    if args.goal_current is not None and args.command not in {
        "compliant",
        "hold",
        "activate",
    }:
        parser.error("--goal-current is valid only with compliant, hold, or activate")
    if args.arming_current != 20 and args.command != "compliant":
        parser.error("--arming-current is valid only with compliant")
    try:
        return _parse_joints(args.joint)
    except ValueError as exc:
        parser.error(str(exc))
    raise AssertionError("argparse.error should not return")


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    pose = _validate_args(parser, args)

    remote_command = None
    if args.remote_python:
        remote_command = (
            args.remote_python,
            "-m",
            "rcv_hand.agent",
            "--stdio",
            "--socket",
            args.socket,
        )

    try:
        with HandController.over_ssh(
            host=args.host,
            socket_path=args.socket,
            remote_command=remote_command,
        ) as hand:
            if args.command == "state":
                result = hand.state
            elif args.command == "free":
                result = hand.free(ids=args.ids)
            elif args.command == "compliant":
                result = hand.compliant(
                    profile=args.profile,
                    current_limit_mA=args.current_limit,
                    goal_current_mA=args.goal_current,
                    arming_current_mA=args.arming_current,
                )
            elif args.command == "hold":
                result = hand.hold(
                    pose_deg=pose or None,
                    position_p_gain=args.p_gain,
                    current_limit_mA=args.current_limit,
                    goal_current_mA=args.goal_current,
                )
            elif args.command == "save_default":
                result = hand.save_default_pose(pose or None)
            elif args.command == "off":
                result = {"torque": hand.off(ids=args.ids)}
            elif args.command == "on":
                result = {"torque": hand.on(ids=args.ids)}
            elif args.command == "recover":
                result = hand.recover(ids=args.ids)
            elif args.command == "activate":
                result = hand.activate(
                    pose_deg=pose or None,
                    position_p_gain=args.p_gain,
                    current_limit_mA=args.current_limit,
                    goal_current_mA=args.goal_current,
                )
            else:
                result = {"pose_raw": hand.set_pose(pose)}
    except DynamixelHandError as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": {
                        "type": type(exc).__name__,
                        "message": str(exc),
                    },
                },
                indent=2,
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 2

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
