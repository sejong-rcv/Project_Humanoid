from __future__ import annotations

import argparse
import sys
import time
from typing import Any


MODE_ENUM_NAMES = {
    "walk": "CONTROL_MODE_CMD_WALKMODE_ON",
    "low": "CONTROL_MODE_CMD_LOW_LEVEL_JOINT_CONTROL",
    "low-walk": "CONTROL_MODE_CMD_LOW_LEVEL_WALKMODE_ON",
}


def request_mode(
    domain_id: int,
    namespace: str,
    mode: str,
    *,
    sdk_module: Any | None = None,
    discovery_delay: float = 1.5,
    timeout_ms: int = 5000,
) -> str:
    if sdk_module is None:
        import igris_c_sdk as sdk_module
    try:
        enum_name = MODE_ENUM_NAMES[mode]
    except KeyError as exc:
        raise ValueError(f"unsupported control mode: {mode}") from exc

    channel = sdk_module.ChannelFactory.Instance()
    channel.Init(domain_id, namespace)
    try:
        client = sdk_module.IgrisC_Client()
        client.Init()
        client.SetTimeout(timeout_ms / 1000.0)
        time.sleep(discovery_delay)
        enum_value = getattr(sdk_module.ControlModeCommandType, enum_name)
        response = client.SendControlModeCommand(enum_value, "", False, timeout_ms)
        message = response.message()
        if not response.success():
            raise RuntimeError(f"target rejected {mode}: {message}")
        return message
    finally:
        channel.Release()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Set and verify an IGRIS-C control mode")
    parser.add_argument("--domain-id", type=int, required=True)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--mode", choices=sorted(MODE_ENUM_NAMES), required=True)
    args = parser.parse_args(argv)
    try:
        message = request_mode(args.domain_id, args.namespace, args.mode)
    except Exception as exc:
        print(f"mode activation failed: {exc}", file=sys.stderr)
        return 1
    print(message, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
