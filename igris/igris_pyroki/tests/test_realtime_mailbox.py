from __future__ import annotations

from threading import Thread
import unittest

import numpy as np

from igris_pyroki import Pose, RobotConfiguration, UpperBodyPoses
from igris_pyroki.realtime.types import TrackerSample


def _sample(sequence: int) -> TrackerSample:
    pose = Pose([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
    return TrackerSample(
        sequence=sequence,
        captured_at_s=float(sequence),
        motion_time_s=float(sequence),
        targets=UpperBodyPoses(pose, pose, pose),
        reference=RobotConfiguration.from_sdk(np.zeros(31)),
    )


class RealtimeMailboxTest(unittest.TestCase):
    def test_publish_overwrites_unread_sample_without_growing_queue(self) -> None:
        from igris_pyroki.realtime.mailbox import LatestSampleMailbox

        mailbox = LatestSampleMailbox()
        self.assertFalse(mailbox.publish(_sample(1)))
        self.assertTrue(mailbox.publish(_sample(2)))
        self.assertEqual(mailbox.pending_count, 1)
        self.assertEqual(mailbox.take().sequence, 2)
        self.assertEqual(mailbox.pending_count, 0)

    def test_close_wakes_waiter_and_take_returns_none(self) -> None:
        from igris_pyroki.realtime.mailbox import LatestSampleMailbox

        mailbox = LatestSampleMailbox()
        received = []
        waiter = Thread(target=lambda: received.append(mailbox.take()))
        waiter.start()
        mailbox.close()
        waiter.join(timeout=1.0)

        self.assertFalse(waiter.is_alive())
        self.assertEqual(received, [None])
        self.assertTrue(mailbox.closed)

    def test_pending_count_stays_bounded_across_many_publishes(self) -> None:
        from igris_pyroki.realtime.mailbox import LatestSampleMailbox

        mailbox = LatestSampleMailbox()
        overwritten = sum(mailbox.publish(_sample(index)) for index in range(10_000))
        self.assertEqual(overwritten, 9_999)
        self.assertEqual(mailbox.pending_count, 1)
        self.assertEqual(mailbox.take().sequence, 9_999)

    def test_publish_after_close_and_wrong_type_are_rejected(self) -> None:
        from igris_pyroki.realtime.mailbox import LatestSampleMailbox

        mailbox = LatestSampleMailbox()
        with self.assertRaises(ValueError):
            mailbox.publish(object())
        mailbox.close()
        with self.assertRaises(RuntimeError):
            mailbox.publish(_sample(1))


if __name__ == "__main__":
    unittest.main()
