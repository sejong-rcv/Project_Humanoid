"""Offline failure and flush behavior for sender diagnostics, without DDS."""

import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from lerobot.robots.igris_c.act_direct import next_deadline, require_deadline
from lerobot.robots.igris_c.act_sender_diagnostics import AsyncCommandLog, SenderTiming


class BlockedFile(io.StringIO):
    def __init__(self, *, failure=False):
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()
        self.failure = failure
        self.contents = None

    def write(self, text):
        self.entered.set()
        if not self.release.wait(2):
            raise TimeoutError("test did not release writer")
        if self.failure:
            raise OSError("injected disk failure")
        return super().write(text)

    def close(self):
        self.contents = self.getvalue()
        super().close()


class CommandLogTests(unittest.TestCase):
    def test_close_flushes_all_records_in_order(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "commands.jsonl"
            log = AsyncCommandLog(path)
            for seq in range(100):
                log.write({"seq": seq, "q": [seq / 100] * 31})
            receipt = log.close()
            self.assertEqual(receipt["submitted"], 100)
            self.assertEqual(receipt["written"], 100)
            self.assertEqual(receipt["pending"], 0)
            self.assertFalse(receipt["thread_alive"])
            self.assertIsNone(receipt["error"])
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([row["seq"] for row in rows], list(range(100)))

    def blocked_log(self, *, capacity=2, failure=False):
        stream = BlockedFile(failure=failure)
        with patch.object(Path, "open", return_value=stream):
            log = AsyncCommandLog("unused", capacity=capacity)
        self.addCleanup(stream.release.set)
        return log, stream

    def test_enqueue_is_independent_of_blocked_disk_writer(self):
        log, stream = self.blocked_log()
        log.write({"seq": 0})
        self.assertTrue(stream.entered.wait(1))
        finished = threading.Event()
        enqueue = threading.Thread(target=lambda: (log.write({"seq": 1}), finished.set()))
        enqueue.start()
        self.assertTrue(finished.wait(.1), "enqueue waited on blocked filesystem write")
        self.assertFalse(stream.release.is_set())
        stream.release.set()
        enqueue.join(1)
        receipt = log.close()
        self.assertEqual(receipt["written"], 2)
        self.assertIsNone(receipt["error"])

    def test_full_queue_latches_error_without_discarding_accepted_records(self):
        log, stream = self.blocked_log(capacity=1)
        log.write({"seq": 0})
        self.assertTrue(stream.entered.wait(1))
        log.write({"seq": 1})
        with self.assertRaisesRegex(RuntimeError, "queue full"):
            log.check()  # Final pre-DDS health check blocks the next command.
        with self.assertRaisesRegex(RuntimeError, "queue full"):
            log.write({"seq": 2})
        with self.assertRaisesRegex(RuntimeError, "queue full"):
            log.check()
        stream.release.set()
        receipt = log.close()
        self.assertEqual(receipt["submitted"], 2)
        self.assertEqual(receipt["written"], 2)
        self.assertEqual([json.loads(line)["seq"] for line in stream.contents.splitlines()], [0, 1])

    def test_disk_failure_reaches_health_check_and_close(self):
        log, stream = self.blocked_log(failure=True)
        log.write({"seq": 0})
        self.assertTrue(stream.entered.wait(1))
        stream.release.set()
        log.thread.join(1)
        with self.assertRaisesRegex(RuntimeError, "injected disk failure"):
            log.check()
        receipt = log.close()
        self.assertIn("injected disk failure", receipt["error"])
        self.assertEqual(receipt["written"], 0)
        with self.assertRaises(RuntimeError):
            log.write({"seq": 1})

    def test_close_reports_timeout_instead_of_waiting_forever(self):
        log, stream = self.blocked_log()
        log.write({"seq": 0})
        self.assertTrue(stream.entered.wait(1))
        receipt = log.close(timeout=.01)
        self.assertTrue(receipt["thread_alive"])
        self.assertIn("shutdown timed out", receipt["error"])
        stream.release.set()
        log.thread.join(1)

    def test_closed_log_rejects_new_records(self):
        with tempfile.TemporaryDirectory() as folder:
            log = AsyncCommandLog(Path(folder) / "commands.jsonl")
            self.assertIsNone(log.close()["error"])
            with self.assertRaisesRegex(RuntimeError, "closed"):
                log.write({"seq": 0})


class DeadlineTimingTests(unittest.TestCase):
    def timing(self, times):
        values = iter(times)
        return SenderTiming(clock=lambda: next(values))

    def test_wake_timeout_retains_prior_tick_and_does_not_relax_gate(self):
        timing = self.timing([1.001, 1.002, 1.02074])
        timing.begin(1., 1, "waiting")
        timing.check("wake", require_deadline, gate=True)
        timing.mark("log_enqueue")
        timing.finish()
        timing.begin(1.01, 2, "waiting")
        with self.assertRaisesRegex(TimeoutError, "10.74 ms; no catch-up; stage=wake"):
            timing.check("wake", require_deadline, gate=True)
        failure = timing.snapshot()["deadline_failure"]
        self.assertEqual(failure["control_phase"], "waiting")
        self.assertEqual(failure["previous_tick"]["tick"], 1)
        self.assertAlmostEqual(failure["stages_ms"]["wake"], 10.74)

    def test_slow_in_tick_work_identified_before_write(self):
        timing = self.timing([1.001, 1.009, 1.011])
        timing.begin(1., 1, "policy")
        timing.check("wake", require_deadline, gate=True)
        timing.mark("state_read")
        with self.assertRaisesRegex(TimeoutError, "stage=final_validation"):
            timing.check("final_validation", require_deadline, gate=True)
        failure = timing.snapshot()["deadline_failure"]
        self.assertAlmostEqual(failure["stages_ms"]["state_read"], 8.)
        self.assertAlmostEqual(failure["lateness_ms"], 11.)

    def test_existing_explicit_relaxed_mode_still_rebases_without_burst(self):
        timing = self.timing([1.034])
        timing.begin(1., 1, "waiting")
        self.assertAlmostEqual(timing.check("wake", require_deadline, gate=False), .034)
        self.assertAlmostEqual(next_deadline(1., 1.034, gate=False), 1.044)
        self.assertIsNone(timing.snapshot()["deadline_failure"])


if __name__ == "__main__":
    unittest.main()
