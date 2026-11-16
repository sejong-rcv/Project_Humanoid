from __future__ import annotations

import unittest

import numpy as np

from igris_pyroki.robot import LowStateSnapshot


class FakeTransport:
    def __init__(self) -> None:
        self.on_lowstate = None
        self.closed = False
        self.publisher_constructed = False

    def start(self, on_lowcmd, on_lowstate) -> None:
        self.on_lowstate = on_lowstate

    def start_stream(self, *args, **kwargs) -> None:
        self.publisher_constructed = True
        raise AssertionError("read-only monitor must not start a publisher")

    def close(self) -> None:
        self.closed = True


class ReadOnlyRobotStateMonitorTest(unittest.TestCase):
    def test_receives_lowstate_without_constructing_a_publisher(self) -> None:
        from igris_pyroki.robot.state_monitor import ReadOnlyRobotStateMonitor

        transport = FakeTransport()
        monitor = ReadOnlyRobotStateMonitor(transport)
        monitor.start()
        state = LowStateSnapshot(
            np.arange(31, dtype=np.float64),
            1.0,
            imu_wxyz=[1.0, 0.0, 0.0, 0.0],
        )

        transport.on_lowstate(state)

        self.assertIs(monitor.latest_lowstate(), state)
        self.assertFalse(transport.publisher_constructed)
        monitor.close()
        self.assertTrue(transport.closed)


if __name__ == "__main__":
    unittest.main()
