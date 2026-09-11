import json
from threading import Thread
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

from robot_agent_monitor.server import (
    build_approach_catalog,
    build_catalog,
    create_server,
)


@pytest.fixture
def running_server():
    catalog = build_catalog()
    server = create_server(port=0, catalog=catalog, initial_scenario="success")
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


@pytest.fixture
def running_approach_server():
    server = create_server(
        port=0,
        catalog=build_catalog(),
        initial_scenario="success",
        approach_catalog=build_approach_catalog(),
        initial_approach_scenario="approach_success",
    )
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def get_json(server, path: str):
    host, port = server.server_address
    with urlopen(f"http://{host}:{port}{path}") as response:
        return response.status, json.load(response)


def test_server_binds_only_to_loopback(running_server) -> None:
    assert running_server.server_address[0] == "127.0.0.1"


def test_catalog_and_success_payload(running_server) -> None:
    _, catalog = get_json(running_server, "/api/scenarios")
    assert [entry["id"] for entry in catalog["scenarios"]] == [
        "success",
        "lift_stall",
        "slip",
        "sensor_stale",
    ]
    _, payload = get_json(running_server, "/api/scenarios/success")
    assert payload["metadata"]["data_origin"] == "SYNTHETIC"
    assert payload["metadata"]["transport_kind"] == "BUILTIN_SCENARIO"
    assert payload["snapshots"][-1]["primary_reason"] == "TASK_COMPLETED"


def test_unknown_scenario_is_json_404(running_server) -> None:
    with pytest.raises(HTTPError) as error:
        get_json(running_server, "/api/scenarios/not-present")
    assert error.value.code == 404
    assert json.loads(error.value.read())["error"] == "scenario_not_found"


def test_approach_config_and_catalog_routes(running_approach_server) -> None:
    _, config = get_json(running_approach_server, "/api/approach/config")
    _, catalog = get_json(running_approach_server, "/api/approach/scenarios")
    assert config["initial_scenario"] == "approach_success"
    assert config["monitor"]["version"] == "approach-demo-v0"
    assert config["monitor"]["demo_only"] is True
    assert len(catalog["scenarios"]) == 10


def test_approach_success_payload_is_visual_pregrasp_only(
    running_approach_server,
) -> None:
    _, payload = get_json(
        running_approach_server,
        "/api/approach/scenarios/approach_success",
    )
    assert len(payload["samples"]) == len(payload["snapshots"])
    assert payload["snapshots"][-1]["phase"] == "READY_STABLE"
    assert payload["snapshots"][-1]["transition_allowed"] is True
    assert payload["validity_boundary"] == "VISUAL_PREGRASP_ONLY"
    assert payload["adapter"] == {"kind": "SIMULATED", "request_count": 1}


def test_unknown_approach_scenario_is_json_404(running_approach_server) -> None:
    with pytest.raises(HTTPError) as error:
        get_json(running_approach_server, "/api/approach/scenarios/not-found")
    assert error.value.code == 404
    assert json.loads(error.value.read())["error"] == "approach_scenario_not_found"


@pytest.mark.parametrize(
    ("path", "content_type"),
    [
        ("/", "text/html"),
        ("/app.js", "text/javascript"),
        ("/styles.css", "text/css"),
    ],
)
def test_dashboard_assets_are_served(running_server, path: str, content_type: str) -> None:
    host, port = running_server.server_address
    with urlopen(f"http://{host}:{port}{path}") as response:
        assert response.status == 200
        assert response.headers["Content-Type"].startswith(content_type)
        assert response.read()
