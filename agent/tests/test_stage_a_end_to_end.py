import json
from threading import Thread
from urllib.request import urlopen

from robot_agent_monitor.__main__ import build_parser
from robot_agent_monitor.server import (
    build_catalog,
    build_stage_a_catalog,
    create_server,
)


def test_stage_a_success_is_available_through_loopback_api() -> None:
    server = create_server(
        0,
        build_catalog(),
        "success",
        stage_a_catalog=build_stage_a_catalog(),
        initial_stage_a_scenario="stage_a_success",
    )
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        with urlopen(
            f"http://{host}:{port}/api/stage-a/scenarios/stage_a_success"
        ) as response:
            payload = json.load(response)
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()

    assert payload["metadata"]["data_origin"] == "SYNTHETIC"
    assert payload["validity_boundary"] == "SYNTHETIC_ORCHESTRATION_ONLY"
    assert len(payload["samples"]) == len(payload["snapshots"])
    assert payload["snapshots"][-1]["phase"] == "DONE"
    assert payload["snapshots"][-1]["status"] == "SUCCEEDED"
    assert payload["adapter"]["actuation_authority"] == "NONE"


def test_cli_accepts_stage_a_scenario() -> None:
    args = build_parser().parse_args(
        ["--stage-a-scenario", "stage_a_retry"]
    )
    assert args.stage_a_scenario == "stage_a_retry"
