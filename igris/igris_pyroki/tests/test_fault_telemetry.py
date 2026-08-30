from __future__ import annotations

import unittest

from igris_pyroki.robot import ControlState, SessionStatus


def status(
    state: ControlState,
    *,
    published: int,
    misses: int,
    recent: int,
) -> SessionStatus:
    reason = "stream_deadline_misses" if state is ControlState.FAULT_LOCKED else None
    return SessionStatus(
        state,
        () if reason is None else (reason,),
        reason,
        0.002,
        0.001,
        published,
        misses,
        recent,
    )


class FaultTelemetryTest(unittest.TestCase):
    def test_reports_recent_rates_once_when_session_faults(self) -> None:
        from igris_pyroki.robot.telemetry import FaultTelemetry

        telemetry = FaultTelemetry(sample_period_s=0.1, window_s=5.0)
        self.assertEqual(
            telemetry.observe(
                1.0,
                status(ControlState.ACTIVE, published=100, misses=2, recent=2),
            ),
            (),
        )
        self.assertEqual(
            telemetry.observe(
                1.1,
                status(ControlState.ACTIVE, published=130, misses=3, recent=3),
            ),
            (),
        )

        report = telemetry.observe(
            1.2,
            status(ControlState.FAULT_LOCKED, published=155, misses=34, recent=32),
        )

        self.assertTrue(report[0].startswith("FAULT TELEMETRY"))
        self.assertIn("state=FAULT_LOCKED", report[-1])
        self.assertIn("pub_hz=250.0", report[-1])
        self.assertIn("miss_delta=31", report[-1])
        self.assertIn("recent=32", report[-1])
        self.assertIn("lowcmd_age_ms=2.000", report[-1])
        self.assertEqual(
            telemetry.observe(
                1.3,
                status(ControlState.FAULT_LOCKED, published=155, misses=34, recent=32),
            ),
            (),
        )


if __name__ == "__main__":
    unittest.main()
