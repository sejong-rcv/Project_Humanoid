"""Command-line entry point for the local monitor dashboard."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from .approach_scenarios import APPROACH_SCENARIO_NAMES
from .contracts import TraceLoadError
from .scenarios import SCENARIO_NAMES
from .server import (
    build_approach_catalog,
    build_catalog,
    build_stage_a_catalog,
    create_server,
)
from .stage_a_scenarios import STAGE_A_SCENARIO_NAMES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replay synthetic or JSONL traces in the local robot-agent monitor."
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--scenario", choices=SCENARIO_NAMES)
    source.add_argument("--jsonl", type=Path)
    source.add_argument("--approach-scenario", choices=APPROACH_SCENARIO_NAMES)
    source.add_argument("--approach-jsonl", type=Path)
    source.add_argument("--stage-a-scenario", choices=STAGE_A_SCENARIO_NAMES)
    parser.add_argument("--port", type=int, default=8765)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        catalog = build_catalog(args.jsonl)
        approach_catalog = build_approach_catalog(args.approach_jsonl)
        stage_a_catalog = build_stage_a_catalog()
    except TraceLoadError as error:
        print(f"Trace load error: {error}", file=sys.stderr)
        return 2

    initial = "jsonl-replay" if args.jsonl else (args.scenario or "success")
    initial_approach = (
        "approach-jsonl-replay"
        if args.approach_jsonl
        else (args.approach_scenario or "approach_success")
    )
    server = create_server(
        args.port,
        catalog,
        initial,
        approach_catalog=approach_catalog,
        initial_approach_scenario=initial_approach,
        stage_a_catalog=stage_a_catalog,
        initial_stage_a_scenario=(
            args.stage_a_scenario or "stage_a_success"
        ),
    )
    print(f"Robot Agent Monitor: http://127.0.0.1:{server.server_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
