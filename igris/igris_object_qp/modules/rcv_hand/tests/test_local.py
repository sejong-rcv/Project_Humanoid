from __future__ import annotations

import json
import socketserver
import threading

import pytest

from rcv_hand.device import DynamixelHand, HandSafetyError, HandTransportError
from rcv_hand.local import LocalHandTransport
from rcv_hand.web import HandWebService


@pytest.fixture
def daemon(tmp_path, monkeypatch):
    requests = []
    replies = []

    def forbidden(*args, **kwargs):
        raise AssertionError("local web client must not start SSH or open serial")

    monkeypatch.setattr("subprocess.Popen", forbidden)
    monkeypatch.setattr(DynamixelHand, "connect", forbidden)

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            for line in self.rfile:
                request = json.loads(line)
                requests.append(request)
                reply = replies.pop(0) if replies else {
                    "ok": True,
                    "result": {
                        "connected": True,
                        "motors": {str(i): {"id": i} for i in range(1, 7)},
                    },
                }
                reply.setdefault("id", request["id"])
                self.wfile.write((json.dumps(reply) + "\n").encode())
                self.wfile.flush()

    path = str(tmp_path / "hand.sock")
    server = socketserver.ThreadingUnixStreamServer(path, Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    try:
        yield path, requests, replies
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_local_web_connect_and_close_only_read_existing_daemon(daemon):
    path, requests, _ = daemon
    service = HandWebService(transport="local", socket_path=path)
    assert requests == []
    assert service.config()["transport"] == "local"
    assert service.config()["host"] == "local"
    try:
        assert service.connect()["connected"] is True
        assert service.state()["connected"] is True
    finally:
        service.disconnect()
    assert len(requests) >= 2
    assert {request["method"] for request in requests} == {"state"}


def test_local_transport_reuses_rpc_methods_and_normalizes_motor_ids(daemon):
    path, requests, _ = daemon
    client = LocalHandTransport(socket_path=path)
    try:
        client.connect()
        assert 4 in client.state["motors"]
        client.goal_position({4: 123})
        assert requests[-1]["method"] == "goal_position"
        assert requests[-1]["params"]["position"] == {"4": 123}
    finally:
        client.close()
    assert [request["method"] for request in requests] == ["state", "state", "goal_position"]


def test_daemon_rejection_is_preserved_and_protocol_fault_closes_client(daemon):
    path, _, replies = daemon
    client = LocalHandTransport(socket_path=path)
    client.connect()
    try:
        replies.append({"ok": False, "error": {"type": "HandSafetyError", "message": "fault"}})
        with pytest.raises(HandSafetyError, match="fault"):
            _ = client.state
        assert client.is_open
        replies.append({"id": -1, "ok": True, "result": {}})
        with pytest.raises(HandTransportError, match="ID mismatch"):
            _ = client.state
        assert not client.is_open
        client.connect()
        assert client.is_open
    finally:
        client.close()
