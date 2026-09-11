import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest

from tow3_relay.pyroki_protocol import StateMessage
from tow3_relay.pyroki_state import (
    DEFAULT_TORSO_TO_IMU_WXYZ,
    LatestStateMonitor,
    pelvis_orientation_from_imu_wxyz,
)


def _state(sequence, *, sent_at=10.0, joints=None, imu=(1.0, 0.0, 0.0, 0.0)):
    return StateMessage(
        2,
        sequence,
        sent_at,
        tuple(0.0 for _ in range(31)) if joints is None else tuple(joints),
        tuple(imu),
    )


@pytest.mark.parametrize(
    "joints",
    [
        (0.0,) * 31,
        (0.3, -0.2, 0.1) + (0.0,) * 28,
        (-0.4, 0.5, -0.6) + (0.0,) * 28,
    ],
)
def test_pelvis_orientation_matches_pyroki_waist_compensation(joints):
    from igris_pyroki.robot.sdk_transport import _pelvis_orientation_from_imu_wxyz

    expected = _pelvis_orientation_from_imu_wxyz(
        (1.0, 0.0, 0.0, 0.0), joints, DEFAULT_TORSO_TO_IMU_WXYZ,
    )

    actual = pelvis_orientation_from_imu_wxyz(
        (1.0, 0.0, 0.0, 0.0), joints, DEFAULT_TORSO_TO_IMU_WXYZ,
    )

    assert actual[0] == pytest.approx(expected[0])
    assert actual[1] == pytest.approx(expected[1])


@pytest.mark.parametrize(
    "imu,joints,mount",
    [
        ((0.0, 0.0, 0.0, 0.0), (0.0,) * 31, DEFAULT_TORSO_TO_IMU_WXYZ),
        ((math.nan, 0.0, 0.0, 0.0), (0.0,) * 31, DEFAULT_TORSO_TO_IMU_WXYZ),
        ((1.0, 0.0, 0.0, 0.0), (0.0,) * 30, DEFAULT_TORSO_TO_IMU_WXYZ),
        ((1.0, 0.0, 0.0, 0.0), (0.0,) * 31, (0.0, 0.0, 0.0, 0.0)),
    ],
)
def test_pelvis_orientation_rejects_invalid_inputs(imu, joints, mount):
    with pytest.raises(ValueError):
        pelvis_orientation_from_imu_wxyz(imu, joints, mount)


class FakeLowState:
    def __init__(self, q_joint, received_at_s, *, imu_wxyz, imu_rpy):
        self.q_joint = tuple(q_joint)
        self.received_at_s = received_at_s
        self.imu_wxyz = tuple(imu_wxyz)
        self.imu_rpy = tuple(imu_rpy)


def test_monitor_keeps_only_latest_state_sequence():
    monitor = LatestStateMonitor(lowstate_factory=FakeLowState)

    assert monitor.update(_state(11, sent_at=11.0))
    assert monitor.update(_state(12, sent_at=12.0))
    assert not monitor.update(_state(10, sent_at=13.0))

    state = monitor.latest_lowstate()
    latest = monitor.latest_state()
    assert state is latest.snapshot
    assert latest.sequence == 12
    assert state.received_at_s == 12.0


def test_default_monitor_update_does_not_load_dds_adapter_modules():
    """The worker's default state path must remain transport-neutral."""
    source_root = Path(__file__).parents[1] / "src"
    environment = os.environ | {
        "PYTHONPATH": os.pathsep.join(
            (str(source_root), os.environ.get("PYTHONPATH", "")),
        ),
    }
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "\n".join(
                (
                    "import json, sys",
                    "import tow3_relay.pyroki_worker",
                    "from tow3_relay.pyroki_protocol import StateMessage",
                    "from tow3_relay.pyroki_state import LatestStateMonitor",
                    "monitor = LatestStateMonitor()",
                    "assert monitor.update(StateMessage(2, 17, 7.5, (0.0,) * 31, (1.0, 0.0, 0.0, 0.0)))",
                    "snapshot = monitor.latest_lowstate()",
                    "assert tuple(snapshot.q_joint) == (0.0,) * 31",
                    "assert snapshot.received_at_s == 7.5",
                    "assert len(snapshot.imu_wxyz) == 4",
                    "assert len(snapshot.imu_rpy) == 3",
                    "forbidden = ('igris_pyroki.robot.sdk_transport', 'igris_pyroki.robot.state_monitor', 'igris_c_sdk')",
                    "print(json.dumps([name for name in sys.modules if any(name == prefix or name.startswith(prefix + '.') for prefix in forbidden)]))",
                ),
            ),
        ],
        check=False,
        capture_output=True,
        env=environment,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == []
