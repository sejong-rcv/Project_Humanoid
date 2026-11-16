from __future__ import annotations

import copy
import json
from http.server import ThreadingHTTPServer
import threading
from urllib.request import Request, urlopen

import pytest

from rcv_hand.device import HandParameterError, HandSafetyError
from rcv_hand.web import HandWebService, WEB_ROOT, _handler_for, load_saved_pose
from rcv_hand.controller import DEFAULT_HAND_JOINTS


SAVED_POSE = dict(zip(DEFAULT_HAND_JOINTS, [140., 270., 291., -49., 309., 117.]))


def test_config_defaults_and_explicit_override_without_connect(tmp_path):
    from rcv_hand.web import _parse_args
    config=tmp_path/'hand.json'
    config.write_text(json.dumps({'host':'robot@example','socket':'/tmp/test.sock','bind':'127.0.0.1','port':8765}))
    args=_parse_args(['--config',str(config),'--port','8766'])
    assert args.host=='robot@example' and args.port==8766
    assert args.socket=='/tmp/test.sock'


def test_config_rejects_automatic_activation(tmp_path):
    from rcv_hand.web import _parse_args
    config=tmp_path/'hand.json';config.write_text(json.dumps({'activate':True}))
    with pytest.raises(SystemExit):_parse_args(['--config',str(config)])


def test_local_transport_config_and_saved_pose_without_ssh(tmp_path, monkeypatch):
    from rcv_hand.web import _parse_args, load_local_saved_pose
    from pathlib import Path

    config = tmp_path / 'hand.json'
    config.write_text(json.dumps({'transport': 'local', 'bind': '0.0.0.0'}))
    args = _parse_args(['--config', str(config)])
    assert args.transport == 'local' and args.bind == '0.0.0.0'
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    with pytest.raises(FileNotFoundError):
        load_local_saved_pose('local')
    pose_file = tmp_path / '.config/rcv_hand/default_pose.json'
    pose_file.parent.mkdir(parents=True)
    pose_file.write_text(json.dumps({'version': 1, 'counts_per_rev': 4096, 'pose_deg': SAVED_POSE}))
    assert load_local_saved_pose('local') == SAVED_POSE
    config.write_text(json.dumps({'transport': 'serial'}))
    with pytest.raises(SystemExit):
        _parse_args(['--config', str(config)])


@pytest.fixture(autouse=True)
def no_real_saved_pose_ssh(monkeypatch):
    monkeypatch.setattr('rcv_hand.web.load_saved_pose', lambda host: dict(SAVED_POSE))


class FakeWebHand:
    def __init__(self):
        self.is_open = False
        self.calls: list[str] = []
        self._state = {
            "connected": True,
            "hardware_error_ids": [],
            "joints": {
                "left_mcp": {
                    "id": 4,
                    "present_position": 100,
                    "goal_position": 100,
                    "torque_enabled": False,
                    "position_p_gain": 110,
                    "current_limit_mA": 100,
                    "goal_current_mA": 100,
                    "present_current_mA": 0,
                    "hardware_error_status": 0,
                    "hardware_error_flags": [],
                },
                "right_mcp": {
                    "id": 1,
                    "present_position": 100,
                    "goal_position": 100,
                    "torque_enabled": False,
                    "position_p_gain": 1100,
                    "current_limit_mA": 500,
                    "goal_current_mA": 500,
                    "present_current_mA": 0,
                    "hardware_error_status": 0,
                    "hardware_error_flags": [],
                },
            },
        }

    @property
    def state(self):
        self.calls.append("state")
        return copy.deepcopy(self._state)

    def connect(self):
        self.calls.append("connect")
        self.is_open = True

    def close(self):
        self.calls.append("close")
        self.is_open = False

    def free(self):
        self.calls.append("free")
        for joint in self._state["joints"].values():
            joint["torque_enabled"] = False
        return {"mode": "free", "state": self.state}

    def hold(self):
        self.calls.append("hold")
        for joint in self._state["joints"].values():
            joint["torque_enabled"] = True
        return {"mode": "hold", "state": self.state}

    def activate(self, *, pose_deg):
        assert pose_deg == SAVED_POSE
        self.calls.append("activate_default_pose")
        for joint in self._state["joints"].values():
            joint["torque_enabled"] = True
        return {"state": self.state}

    def set_pose(self, pose, *, unit):
        assert unit == "deg"
        self.calls.append("set_pose")
        for name, degrees in pose.items():
            self._state["joints"][name]["goal_position"] = round(
                degrees * 4096 / 360
            )
        return {
            name: self._state["joints"][name]["goal_position"]
            for name in pose
        }

    def save_default_pose(self):
        self.calls.append("save_default_pose")
        return {
            "mode": "default_pose_saved",
            "path": "/tmp/default_pose.json",
            "state": self.state,
        }


def test_service_serializes_actions_and_caches_state():
    created: list[FakeWebHand] = []

    def factory(**kwargs):
        assert kwargs["host"] == "robot@example"
        hand = FakeWebHand()
        created.append(hand)
        return hand

    service = HandWebService(
        host="robot@example",
        socket_path="/tmp/test-hand.sock",
        controller_factory=factory,
    )

    connected = service.connect()
    assert connected["connected"] is True
    assert created[0].calls == ["connect", "state"]

    result = service.action("save_pose_and_hold")

    assert result["ok"] is True
    assert result["result"]["saved"]["path"] == "/tmp/default_pose.json"
    assert created[0].calls[2:] == [
        "save_default_pose",
        "state",
        "hold",
        "state",
    ]
    assert service.snapshot()["last_action"] == "save_pose_and_hold"

    disconnected = service.disconnect()
    assert disconnected["connected"] is False
    assert created[0].calls[-1] == "close"


def test_service_rejects_unlisted_actions_without_hardware_call():
    hand = FakeWebHand()
    service = HandWebService(controller_factory=lambda **kwargs: hand)
    service.connect()
    before = list(hand.calls)

    try:
        service.action("activate")
    except ValueError as exc:
        assert "unsupported action" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("unlisted action unexpectedly accepted")

    assert hand.calls == before


def test_init_pose_is_explicit_connected_action_using_saved_values_without_save():
    hand = FakeWebHand()
    service = HandWebService(controller_factory=lambda **kwargs: hand)
    assert hand.calls == []
    with pytest.raises(RuntimeError, match="not connected"):
        service.action("init_pose")
    assert hand.calls == []
    service.connect()
    assert hand.calls == ["connect", "state"]
    result = service.action("init_pose")
    assert result["ok"]
    assert hand.calls[2:] == ["activate_default_pose", "state"]
    assert service.snapshot()["last_action"] == "init_pose"
    assert service.snapshot()["busy"] is False


def test_init_pose_reports_failure_without_retry_or_saving():
    class FailedHand(FakeWebHand):
        def activate(self, *, pose_deg):
            assert pose_deg == SAVED_POSE
            self.calls.append("activate_default_pose")
            raise HandSafetyError("hardware error")
    hand = FailedHand()
    service = HandWebService(controller_factory=lambda **kwargs: hand)
    service.connect()
    with pytest.raises(HandSafetyError, match="hardware error"):
        service.action("init_pose")
    assert hand.calls == ["connect", "state", "activate_default_pose"]
    assert service.snapshot()["busy"] is False
    assert service.snapshot()["last_error"]["type"] == "HandSafetyError"


def test_missing_saved_file_never_calls_activate():
    def missing(host):
        raise FileNotFoundError('saved pose missing')
    hand = FakeWebHand()
    service = HandWebService(controller_factory=lambda **kw: hand, saved_pose_loader=missing)
    service.connect()
    with pytest.raises(FileNotFoundError):
        service.action('init_pose')
    assert hand.calls == ['connect', 'state']
    assert service.snapshot()['busy'] is False


def test_load_saved_pose_reads_robot_file_and_preserves_negative_angles(monkeypatch):
    from types import SimpleNamespace
    def run(command, **kwargs):
        assert command[-2] == 'robot@example'
        assert command[-1] == 'cat -- "$HOME/.config/rcv_hand/default_pose.json"'
        assert kwargs['check'] and kwargs['timeout'] == 10
        return SimpleNamespace(stdout=json.dumps(dict(version=1,counts_per_rev=4096,pose_deg=SAVED_POSE)))
    monkeypatch.setattr('rcv_hand.web.subprocess.run', run)
    assert load_saved_pose('robot@example') == SAVED_POSE


@pytest.mark.parametrize('payload', [
    {}, dict(version=1,counts_per_rev=4096,pose_deg={}),
    dict(version=1,counts_per_rev=1024,pose_deg=SAVED_POSE),
    dict(version=1,counts_per_rev=4096,pose_deg={**SAVED_POSE,'right_mcp':float('nan')}),
])
def test_invalid_saved_pose_rejected(monkeypatch,payload):
    from types import SimpleNamespace
    monkeypatch.setattr('rcv_hand.web.subprocess.run', lambda *a,**kw:SimpleNamespace(stdout=json.dumps(payload)))
    with pytest.raises(HandParameterError):
        load_saved_pose('robot@example')


def test_manual_pose_requires_hold_and_accepts_named_degree_targets():
    hand = FakeWebHand()
    service = HandWebService(controller_factory=lambda **kwargs: hand)
    service.connect()

    with pytest.raises(HandSafetyError, match="Torque ON"):
        service.pose({"left_mcp": 120.0})

    service.action("hold")
    result = service.pose({"left_mcp": 120.0})

    assert result["result"]["mode"] == "manual_pose_command"
    assert result["result"]["pose_raw"] == {"left_mcp": 1365}
    assert hand.calls[-2:] == ["set_pose", "state"]


def test_manual_pose_preserves_signed_mcp_command_direction():
    hand = FakeWebHand()
    service = HandWebService(controller_factory=lambda **kwargs: hand)
    service.connect()
    service.action("hold")

    result = service.pose({"left_mcp": 120.0, "right_mcp": -60.0})

    assert result["result"]["pose_deg"] == {
        "left_mcp": 120.0,
        "right_mcp": -60.0,
    }
    assert result["result"]["motor_pose_deg"] == {
        "left_mcp": 120.0,
        "right_mcp": -60.0,
    }
    assert result["result"]["pose_raw"] == {
        "left_mcp": 1365,
        "right_mcp": -683,
    }


def test_manual_pose_rejects_unknown_and_out_of_range_targets():
    with pytest.raises(HandParameterError, match="unknown joint"):
        HandWebService._validate_pose({"left_palm": 10})
    with pytest.raises(HandParameterError, match=r"\[0, 360\)"):
        HandWebService._validate_pose({"left_mcp": 360})
    assert HandWebService._validate_pose({"right_mcp": -60}) == {
        "right_mcp": -60.0
    }
    with pytest.raises(HandParameterError, match=r"\[-180, 180\)"):
        HandWebService._validate_pose({"right_mcp": 180})


def test_http_handler_serves_dashboard_and_actions():
    hand = FakeWebHand()
    service = HandWebService(controller_factory=lambda **kwargs: hand)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 0), _handler_for(service, WEB_ROOT))
    except PermissionError:
        pytest.skip("sandbox does not allow local listening sockets")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"

    def request(path, *, method="GET", payload=None):
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        request_object = Request(
            base_url + path,
            data=body,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request_object, timeout=2) as response:
            raw = response.read()
            content_type = response.headers["Content-Type"]
            return response.status, content_type, raw

    try:
        status, content_type, html = request("/")
        assert status == 200
        assert content_type.startswith("text/html")
        assert b"POSE STUDIO" in html
        assert b'data-action="init_pose"' in html

        _, _, config = request("/api/config")
        assert json.loads(config)["host"] == "igrisc@192.168.99.17"

        _, _, connected = request(
            "/api/connect",
            method="POST",
            payload={"host": "robot@example", "socket": "/tmp/hand.sock"},
        )
        assert json.loads(connected)["connected"] is True

        _, _, action = request(
            "/api/action",
            method="POST",
            payload={"action": "free"},
        )
        assert json.loads(action)["label"] == "Torque OFF"
        _, _, action = request("/api/action", method="POST", payload={"action": "init_pose"})
        assert json.loads(action)["action"] == "init_pose"
        assert hand.calls.count("activate_default_pose") == 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
