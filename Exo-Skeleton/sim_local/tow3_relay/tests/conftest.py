from __future__ import annotations

from pathlib import Path

import pytest
import yaml


@pytest.fixture
def unix_socket_path(tmp_path: Path) -> Path:
    return tmp_path / "pyroki.sock"


DEFAULT_CONFIG = {
    "tow3": {"domain_id": 0, "namespace": "igris_c_IG17", "http_port": 80, "websocket_port": 8765},
    "target": {"domain_id": 42, "namespace": "igris_c_IG17_sim"},
    "simulation": {
        "archive": "archives/igris-c-mujoco-sdk.tar.gz",
        "image": "igris-c-vanilla:2.1.0post1",
        "validation_container": "igris-c-validation-sim",
        "target_container": "igris-c-target-sim",
        "startup_timeout": 45.0,
    },
    "waist_hold": {"joint_ids": [0, 1, 2], "blend_seconds": 0.8},
    "waist_turn": {"joint_id": 0, "target_degrees": 90.0, "duration_seconds": 2.0},
    "pyroki": {
        "enabled": True,
        "runtime_image": "igris-c-pyroki-dev:0.1",
        "socket_path": "/tmp/tow3-pyroki.sock",
        "checkout": "/tmp/igris_pyroki",
        "double_click_seconds": 0.35,
        "minimum_palm_gap_m": 0.10,
        "approach_speed_m_s": 0.02,
        "twist_min_degrees": -90.0,
        "twist_max_degrees": 90.0,
        "twist_speed_degrees_s": 30.0,
        "arm_joint_ids": list(range(15, 29)),
        "target_timeout_seconds": 0.5,
        "return_blend_seconds": 0.8,
    },
    "buttons": {"joystick_deadband": 0.15, "joystick_max_hz": 10.0, "dummy_selects": ["side0.sel", "side1.sel"]},
    "safety": {"lowstate_max_age": 0.5, "lowcmd_timeout": 0.5,
               "websocket_timeout": 1.0, "operator_timeout": 300.0},
}


def write_config(tmp_path: Path, **overrides) -> Path:
    data = yaml.safe_load(yaml.safe_dump(DEFAULT_CONFIG))
    mapping = {
        "tow3_domain": ("tow3", "domain_id"),
        "tow3_ns": ("tow3", "namespace"),
        "target_domain": ("target", "domain_id"),
        "target_ns": ("target", "namespace"),
        "simulation_archive": ("simulation", "archive"),
        "simulation_image": ("simulation", "image"),
        "validation_container": ("simulation", "validation_container"),
        "target_container": ("simulation", "target_container"),
        "pyroki_socket_path": ("pyroki", "socket_path"),
        "pyroki_arm_joint_ids": ("pyroki", "arm_joint_ids"),
    }
    for name, value in overrides.items():
        section, key = mapping[name]
        data[section][key] = value
    path = tmp_path / "relay.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    return write_config(tmp_path)


@pytest.fixture
def config(config_path):
    from tow3_relay.config import load_config
    return load_config(config_path)


@pytest.fixture
def baseline_robot(tmp_path):
    data = {
        "version": 1,
        "igris_c": {
            "network": {"cyclonedds": {
                "namespace": {"suffix_policy": "custom", "user_suffix": "OLD"},
                "uri_file": "file:///old.xml", "domain_id": 0,
            }},
            "description": {"mujoco": {"fixed": "false"}},
        },
    }
    path = tmp_path / "robot.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


class RecordingRunner:
    def __init__(self, returncodes=None, stdouts=None, stderrs=None):
        self.calls = []
        self.returncodes = iter(returncodes or [])
        self.stdouts = iter(stdouts or [])
        self.stderrs = iter(stderrs or [])

    def run(self, argv, **kwargs):
        self.calls.append(list(argv))
        class Result:
            stdout = ""
            stderr = ""
            returncode = 0
        result = Result()
        result.returncode = next(self.returncodes, 0)
        result.stdout = next(self.stdouts, "")
        result.stderr = next(self.stderrs, "")
        return result


@pytest.fixture
def sample_lowcmd():
    from tow3_relay.messages import HeaderData, LowCmdData, MotorCmdData
    motors = tuple(
        MotorCmdData(id=i, q=0.01 * i, dq=0.02 * i,
                     tau=0.03 * i, kp=100.0 + i, kd=10.0 + i)
        for i in range(31)
    )
    return LowCmdData(HeaderData(7, 12, 34, "relay-test"), (1, 2, 3, 4, 5), motors)


@pytest.fixture
def fresh_lowstate():
    from tow3_relay.messages import LowStateData
    return LowStateData(
        received_at=9.9,
        joint_q=(0.10, -0.20, 0.30) + (0.0,) * 28,
        imu_wxyz=(1.0, 0.0, 0.0, 0.0),
    )


@pytest.fixture
def stale_lowstate():
    from tow3_relay.messages import LowStateData
    return LowStateData(received_at=8.0, joint_q=(0.10, -0.20, 0.30) + (0.0,) * 28)


def _controller_frame(sw1=0, sw2=0, sw3=0, sel=0, trigger=0.0, x=0.0, y=0.0):
    side = {"id": 18, "online": True, "fault": 0, "sw1": sw1, "sw2": sw2,
            "sw3": sw3, "sel": sel, "trigger": trigger, "x": x, "y": y}
    left = {"id": 17, "online": True, "fault": 0, "sw1": 0, "sw2": 0,
            "sw3": 0, "sel": 0, "trigger": 0.0, "x": 0.0, "y": 0.0}
    return {"controllerProc": {"sides": [left, side]}}


@pytest.fixture
def released_frame():
    return _controller_frame()


@pytest.fixture
def pressed_frame():
    return _controller_frame(sw1=1)


@pytest.fixture
def side1_sw3_event():
    from tow3_relay.buttons import ButtonEvent
    return ButtonEvent(1, "sw3", "rising", 1.0, 1.0)


class FakeBridge:
    def __init__(self):
        self.downstream_lowcmd_writes = []
        self.upstream_lowstate_writes = []
        self.twist_writes = []
        self.request_writes = []
        self.response_writes = []
        self.callbacks = None
        self.stopped = False

    def start(self, callbacks): self.callbacks = callbacks
    def stop(self): self.stopped = True
    def write_lowcmd(self, value): self.downstream_lowcmd_writes.append(value)
    def write_lowstate(self, value): self.upstream_lowstate_writes.append(value)
    def write_twist(self, value): self.twist_writes.append(value)
    def write_control_request(self, value): self.request_writes.append(value)
    def write_control_response(self, value): self.response_writes.append(value)


class FakePyrokiLink:
    def __init__(self, connected=True):
        self.connected = connected
        self.sent = []
        self.states = []
        self.callback = None
        self.closed = False

    def start(self, callback): self.callback = callback
    def send_state(self, value): self.states.append(value)
    def send_control(self, value): self.sent.append(value)
    def close(self): self.closed = True


class FakeClock:
    def __init__(self, value=10.0): self.value = value
    def now(self): return self.value
    def advance(self, seconds): self.value += seconds


@pytest.fixture
def clock(): return FakeClock()


@pytest.fixture
def runtime(config):
    from tow3_relay.buttons import ControllerEdgeDetector
    from tow3_relay.config import RelayMode
    from tow3_relay.relay_runtime import RelayRuntime
    from tow3_relay.palm_authority import PalmAuthorityController
    from tow3_relay.waist import WaistController
    link = FakePyrokiLink()
    palm = PalmAuthorityController(config.pyroki, link)
    return RelayRuntime(
        config,
        FakeBridge(),
        WaistController((0, 1, 2), blend_seconds=0.8, max_state_age=0.5),
        palm,
        ControllerEdgeDetector(joystick_deadband=0.15, joystick_max_hz=10.0),
        mode=RelayMode.RELAY,
    )
