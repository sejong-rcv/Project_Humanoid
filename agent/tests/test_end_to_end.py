import json
from threading import Thread
from urllib.request import urlopen

from robot_agent_monitor.server import build_catalog, create_server


def test_success_scenario_end_to_end() -> None:
    server = create_server(0, build_catalog(), "success")
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        with urlopen(f"http://{host}:{port}/api/scenarios/success") as response:
            payload = json.load(response)
        assert payload["metadata"] == {
            "run_id": "success-001",
            "data_origin": "SYNTHETIC",
            "source_id": "built-in:success",
            "transport_kind": "BUILTIN_SCENARIO",
        }
        assert payload["config"]["demo_only"] is True
        assert len(payload["samples"]) == len(payload["snapshots"])
        assert payload["snapshots"][-1]["phase"] == "DONE"
        assert payload["snapshots"][-1]["status"] == "DONE"
        assert payload["snapshots"][-1]["primary_reason"] == "TASK_COMPLETED"
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()
