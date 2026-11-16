"""Use the Dynamixel hand through the robot-PC SSH bridge.

The default command is read-only.  ``on``, ``activate``, ``pose``, ``off``,
and ``recover`` are explicit commands because they change hand state.
"""

from __future__ import annotations

import argparse
import json
import math
import sys

from igris_core import DynamixelHandError, HandController


COMMANDS = ("state", "off", "on", "recover", "activate", "pose")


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
        help="motor IDs for on/off/recover; omitted means all or state-selected IDs",
    )
    parser.add_argument(
        "--joint",
        action="append",
        default=[],
        metavar="NAME=DEG",
        help="named joint target; repeat for pose or an activate override",
    )
    return parser


def _validate_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> dict[str, float]:
    if args.ids and args.command not in {"on", "off", "recover"}:
        parser.error("--ids is valid only with on, off, or recover")
    if args.joint and args.command not in {"pose", "activate"}:
        parser.error("--joint is valid only with pose or activate")
    if args.command == "pose" and not args.joint:
        parser.error("pose requires at least one --joint NAME=DEG")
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
            "igris_core.hand.agent",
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
            elif args.command == "off":
                result = {"torque": hand.off(ids=args.ids)}
            elif args.command == "on":
                result = {"torque": hand.on(ids=args.ids)}
            elif args.command == "recover":
                result = hand.recover(ids=args.ids)
            elif args.command == "activate":
                result = hand.activate(pose_deg=pose or None)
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
