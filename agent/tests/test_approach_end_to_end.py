import json
from threading import Thread
from urllib.request import urlopen

import pytest

from robot_agent_monitor.__main__ import build_parser
from robot_agent_monitor.server import (
    build_approach_catalog,
    build_catalog,
    create_server,
)


def test_approach_success_scenario_end_to_end() -> None:
    server = create_server(
        0,
        build_catalog(),
        "success",
        approach_catalog=build_approach_catalog(),
        initial_approach_scenario="approach_success",
    )
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        with urlopen(
            f"http://{host}:{port}/api/approach/scenarios/approach_success"
        ) as response:
            payload = json.load(response)
        assert payload["metadata"]["data_origin"] == "SYNTHETIC"
        assert payload["metadata"]["transport_kind"] == "BUILTIN_SCENARIO"
        assert payload["snapshots"][-1]["primary_reason"] == "READY_STABLE"
        assert payload["snapshots"][-1]["transition_allowed"] is True
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def test_cli_accepts_approach_scenario_and_jsonl() -> None:
    parser = build_parser()
    scenario = parser.parse_args(["--approach-scenario", "approach_success"])
    replay = parser.parse_args(["--approach-jsonl", "trace.jsonl"])
    assert scenario.approach_scenario == "approach_success"
    assert replay.approach_jsonl.name == "trace.jsonl"
    with pytest.raises(SystemExit):
        parser.parse_args(["--scenario", "success", "--approach-scenario", "approach_success"])
