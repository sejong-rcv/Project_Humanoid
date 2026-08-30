from __future__ import annotations

import unittest

from tests.vr_campaign_harness import run_campaign


class VRReplayCampaignTest(unittest.TestCase):
    def test_full_replay_campaign_is_bounded_and_read_only(self) -> None:
        result = run_campaign(
            tracker_hz=90.0,
            target_hz=100.0,
            jitter_ms=30.0,
            dropout_probability=0.10,
            interruptions_ms=(50, 100, 150),
            random_seed=7,
        )

        self.assertLessEqual(result.max_pending_tracker_samples, 1)
        self.assertLessEqual(result.max_pending_ik_samples, 1)
        self.assertEqual(result.fixed_axis_mismatches, 0)
        self.assertEqual(result.velocity_limit_violations, 0)
        self.assertEqual(result.acceleration_limit_violations, 0)
        self.assertEqual(result.lowcmd_publish_count, 0)
        self.assertGreaterEqual(result.timeout_faults, 1)
        self.assertEqual(result.automatic_recoveries, 0)

    def test_nominal_replay_finishes_without_unexpected_fault(self) -> None:
        result = run_campaign(
            tracker_hz=90.0,
            target_hz=100.0,
            jitter_ms=0.0,
            dropout_probability=0.0,
            interruptions_ms=(),
            random_seed=1,
        )

        self.assertEqual(result.timeout_faults, 0)
        self.assertEqual(result.unexpected_failures, 0)
        self.assertGreater(result.generated_samples, 0)
        self.assertEqual(result.lowcmd_publish_count, 0)


if __name__ == "__main__":
    unittest.main()
