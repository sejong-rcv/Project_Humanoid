from __future__ import annotations

import unittest

import numpy as np

from igris_pyroki.robot import LowCmdSnapshot, LowStateSnapshot


def command(
    stamp: float,
    sequence: int,
    *,
    q=None,
    dq=None,
    tau=None,
    modes=None,
) -> LowCmdSnapshot:
    zeros = np.zeros(31)
    return LowCmdSnapshot(
        zeros if q is None else q,
        zeros if dq is None else dq,
        zeros if tau is None else tau,
        np.ones(31) * 30.0,
        np.ones(31) * 2.0,
        np.ones(5) if modes is None else modes,
        stamp,
        sequence,
    )


class RobotPreflightTest(unittest.TestCase):
    def test_ready_report_requires_fresh_progressing_capture_safe_streams(self) -> None:
        from igris_pyroki.robot import PreflightConfig, RealRobotPreflight

        check = RealRobotPreflight(PreflightConfig())
        check.on_lowcmd(command(1.00, 10))
        check.on_lowstate(LowStateSnapshot(np.zeros(31), 1.00))
        check.on_lowcmd(command(1.02, 11))
        check.on_lowstate(LowStateSnapshot(np.zeros(31), 1.02))

        report = check.finish(now_s=1.05)

        self.assertTrue(report.ready, report.reasons)
        self.assertEqual(report.reasons, ())
        self.assertEqual((report.lowcmd_count, report.lowstate_count), (2, 2))
        self.assertEqual(report.sequence_span, 1)
        self.assertEqual(report.max_position_error_rad, 0.0)
        self.assertEqual(report.max_abs_dq, 0.0)
        self.assertEqual(report.max_abs_tau, 0.0)

    def test_explicit_static_sequence_compatibility_uses_stream_health_instead(self) -> None:
        from igris_pyroki.robot import PreflightConfig, RealRobotPreflight

        check = RealRobotPreflight(
            PreflightConfig(require_progressing_sequence=False)
        )
        check.on_lowcmd(command(1.00, 0))
        check.on_lowstate(LowStateSnapshot(np.zeros(31), 1.00))
        check.on_lowcmd(command(1.02, 0))
        check.on_lowstate(LowStateSnapshot(np.zeros(31), 1.02))

        report = check.finish(now_s=1.05)

        self.assertTrue(report.ready, report.reasons)
        self.assertEqual(report.sequence_span, 0)
        self.assertNotIn("lowcmd_sequence_not_progressing", report.reasons)

    def test_report_lists_actionable_capture_blockers(self) -> None:
        from igris_pyroki.robot import PreflightConfig, RealRobotPreflight

        check = RealRobotPreflight(PreflightConfig())
        check.on_lowcmd(
            command(
                1.0,
                7,
                q=np.ones(31),
                dq=np.ones(31) * 0.01,
                tau=np.ones(31) * 0.02,
                modes=[1, 1, 0, 1, 1],
            )
        )
        check.on_lowstate(LowStateSnapshot(np.zeros(31), 1.0))

        report = check.finish(now_s=1.2)

        self.assertFalse(report.ready)
        self.assertEqual(
            set(report.reasons),
            {
                "lowcmd_samples_insufficient",
                "lowstate_samples_insufficient",
                "lowcmd_stale",
                "lowstate_stale",
                "lowcmd_sequence_not_progressing",
                "kinematic_mode_not_pjs",
                "position_mismatch",
                "nonzero_dq",
                "nonzero_tau",
                "lowcmd_observation_too_short",
                "lowstate_observation_too_short",
            },
        )

    def test_backward_sequence_low_rate_and_large_gaps_are_rejected(self) -> None:
        from igris_pyroki.robot import PreflightConfig, RealRobotPreflight

        check = RealRobotPreflight(
            PreflightConfig(
                expected_observation_s=0.20,
                minimum_rate_hz=20.0,
                maximum_interarrival_gap_s=0.05,
            )
        )
        check.on_lowcmd(command(1.0, 10))
        check.on_lowstate(LowStateSnapshot(np.zeros(31), 1.0))
        check.on_lowcmd(command(1.1, 9))
        check.on_lowstate(LowStateSnapshot(np.zeros(31), 1.1))

        report = check.finish(now_s=1.11)

        self.assertFalse(report.ready)
        self.assertTrue(
            {
                "lowcmd_sequence_anomaly",
                "lowcmd_observation_too_short",
                "lowstate_observation_too_short",
                "lowcmd_rate_too_low",
                "lowstate_rate_too_low",
                "lowcmd_gap_too_large",
                "lowstate_gap_too_large",
            }.issubset(report.reasons)
        )

    def test_missing_streams_are_reported_without_numeric_placeholders(self) -> None:
        from igris_pyroki.robot import PreflightConfig, RealRobotPreflight

        report = RealRobotPreflight(PreflightConfig()).finish(now_s=2.0)

        self.assertFalse(report.ready)
        self.assertEqual(
            report.reasons,
            ("lowcmd_missing", "lowstate_missing"),
        )
        self.assertIsNone(report.max_position_error_rad)
        self.assertIsNone(report.max_abs_dq)
        self.assertIsNone(report.max_abs_tau)

    def test_config_rejects_invalid_thresholds(self) -> None:
        from igris_pyroki.robot import PreflightConfig

        for kwargs in (
            {"stream_timeout_s": 0.0},
            {"capture_position_tolerance_rad": 0.0},
            {"capture_feedforward_tolerance": -1.0},
            {"minimum_samples": 1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                PreflightConfig(**kwargs)


if __name__ == "__main__":
    unittest.main()
