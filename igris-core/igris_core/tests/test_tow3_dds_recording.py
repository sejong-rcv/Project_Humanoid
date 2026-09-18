import csv
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from igris_core.tow3_dds_recording import DdsTow3Recorder


def telemetry(button=False, **side_overrides):
    side = {"online": True, "fault": False, "sw2": button}
    side.update(side_overrides)
    return {
        "type": "telemetry",
        "robot": {"q": [999.0] * 31},  # Must never become recorded motion.
        "controllerProc": {
            "connected": True,
            "sides": [
                {"online": True, "fault": False, "sw2": False},
                side,
            ],
        },
    }


def masterarm(
    sequence,
    q_value=0.0,
    *,
    sec=100,
    nanosec=0,
    dropped=0,
    host_monotonic_ns=None,
    host_wall_time_ns=None,
):
    header = {
        "sequence": sequence,
        "timestamp": {"sec": sec, "nanosec": nanosec},
        "frame_id": "masterarm",
    }
    return {
        "source_header": header,
        "host_receive_monotonic_ns": (
            10_000_000_000 + sequence if host_monotonic_ns is None else host_monotonic_ns
        ),
        "host_receive_wall_time_ns": (
            20_000_000_000 + sequence if host_wall_time_ns is None else host_wall_time_ns
        ),
        "native_queue_dropped_total": dropped,
        "data": {
            "state": 1,
            "joint_state": [
                {"q": q_value, "dq": q_value + 1, "tau_est": q_value + 2, "status_bits": i}
                for i in range(31)
            ],
            "motor_state": [
                {
                    "q": q_value + 3,
                    "dq": q_value + 4,
                    "tau_est": q_value + 5,
                    "temperature": 30 + i,
                    "status_bits": i,
                }
                for i in range(31)
            ],
            "imu_state": {
                "quaternion": [1.0, 0.0, 0.0, 0.0],
                "gyroscope": [0.1, 0.2, 0.3],
                "accelerometer": [1.0, 2.0, 3.0],
                "rpy": [0.01, 0.02, 0.03],
            },
            "joy_state": {"source_header": header, "axes": [0.25, -0.5], "buttons": [0, 1]},
        },
    }


class DdsTow3RecorderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.recorder = DdsTow3Recorder(
            Path(self.tmp.name),
            "ws://controller",
            metadata={"topic": "rt/masterarmstate", "domain": 7, "namespace": "igris_c_IG18"},
        )
        self.addCleanup(self.recorder.stop, "test_cleanup")

    def feed_button(self, value, seconds):
        self.recorder.consume(telemetry(value), now_ns=int(seconds * 1e9))

    def test_multiple_dds_frames_between_websocket_ticks_and_ws_is_not_motion(self):
        self.feed_button(False, 1)
        self.feed_button(True, 2)
        self.recorder.consume_masterarm(
            masterarm(
                10,
                0.1,
                nanosec=0,
                dropped=2,
                host_monotonic_ns=111_222_333,
                host_wall_time_ns=1_111_222_333,
            )
        )
        with mock.patch(
            "igris_core.tow3_dds_recording.time.monotonic_ns",
            return_value=9_999_999_999,
        ):
            self.recorder.consume_masterarm(
                masterarm(
                    11,
                    0.2,
                    nanosec=10_000_000,
                    dropped=3,
                    host_monotonic_ns=222_333_444,
                    host_wall_time_ns=2_222_333_444,
                )
            )
        self.recorder.consume_masterarm(masterarm(12, 0.3, nanosec=20_000_000, dropped=5))
        self.feed_button(False, 3)
        self.feed_button(True, 4)

        episode = next(Path(self.tmp.name).glob("episode_dds_*"))
        records = [json.loads(line) for line in (episode / "raw.jsonl").read_text().splitlines()]
        samples = [record for record in records if record.get("record_type") == "sample"]
        self.assertEqual([record["source_header"]["sequence"] for record in samples], [10, 11, 12])
        self.assertEqual([item["q"] for item in samples[1]["data"]["joint_state"]], [0.2] * 31)
        self.assertEqual(samples[1]["stream"], "tow3_masterarmstate")
        self.assertEqual(samples[1]["native_queue_dropped_total"], 3)
        self.assertEqual(samples[1]["host_receive_monotonic_ns"], 222_333_444)
        self.assertEqual(samples[1]["host_receive_wall_time_ns"], 2_222_333_444)
        self.assertEqual(samples[1]["host_python_ingress_monotonic_ns"], 9_999_999_999)
        self.assertFalse(any("telemetry" in record for record in records))
        self.assertTrue(all(record["source"] == "cyclonedds" for record in samples))

        summary = json.loads((episode / "summary.json").read_text())
        self.assertEqual(summary["samples"], 3)
        self.assertFalse(summary["empty"])
        self.assertEqual(summary["topic"], "rt/masterarmstate")
        with (episode / "joints.csv").open(newline="") as infile:
            rows = list(csv.reader(infile))
        self.assertEqual(len(rows), 4)
        self.assertIn("joint_q_30", rows[0])
        self.assertIn("motor_temperature_30", rows[0])
        self.assertIn("joy_axes_json", rows[0])
        self.assertEqual(rows[2][rows[0].index("host_receive_monotonic_ns")], "222333444")
        self.assertEqual(rows[2][rows[0].index("host_receive_wall_time_ns")], "2222333444")
        self.assertEqual(rows[2][rows[0].index("host_python_ingress_monotonic_ns")], "9999999999")
        self.assertEqual(summary["native_queue_drops"], 3)

    def test_initial_hold_and_debounce_do_not_retrigger(self):
        self.feed_button(True, 1)
        self.assertFalse(self.recorder.recording)
        self.feed_button(False, 2)
        self.feed_button(True, 3)
        self.feed_button(False, 3.01)
        self.feed_button(True, 3.02)
        self.assertTrue(self.recorder.recording)
        self.feed_button(True, 4)
        self.assertTrue(self.recorder.recording)
        self.feed_button(False, 5)
        self.feed_button(True, 6)
        self.assertFalse(self.recorder.recording)

    def test_empty_episode_is_explicit_and_idle_dds_is_not_backfilled(self):
        self.recorder.consume_masterarm(masterarm(1, 8.0))
        self.assertEqual(self.recorder.snapshot()["dds_frames"], 1)
        self.recorder.start()
        summary = self.recorder.stop("finite_probe")
        self.assertEqual(summary["status"], "empty")
        self.assertTrue(summary["empty"])
        self.assertEqual(summary["samples"], 0)
        self.assertIsNone(summary["observed_hz"])
        self.assertEqual(len((self.recorder.directory / "joints.csv").read_text().splitlines()), 1)

    def test_source_sequence_gaps_duplicates_and_resets_are_distinct(self):
        self.recorder.start()
        for sequence in (10, 12, 12, 2, 4):
            self.recorder.consume_masterarm(masterarm(sequence, sec=sequence))
        summary = self.recorder.stop("done")
        self.assertEqual(summary["source_sequence_gap_events"], 2)
        self.assertEqual(summary["source_sequence_positions_skipped"], 2)
        self.assertEqual(summary["source_sequence_duplicates"], 1)
        self.assertEqual(summary["source_sequence_resets"], 1)

    def test_malformed_and_nonfinite_samples_are_counted_without_raising(self):
        self.recorder.start()
        wrong = masterarm(1)
        wrong["data"]["joint_state"] = wrong["data"]["joint_state"][:30]
        nonfinite = masterarm(2)
        nonfinite["data"]["joint_state"][3]["q"] = float("nan")
        missing_timestamp = masterarm(3)
        del missing_timestamp["host_receive_monotonic_ns"]
        invalid_timestamp = masterarm(4)
        invalid_timestamp["host_receive_wall_time_ns"] = -1
        self.recorder.consume_masterarm(wrong)
        self.recorder.consume_masterarm(nonfinite)
        self.recorder.consume_masterarm(missing_timestamp)
        self.recorder.consume_masterarm(invalid_timestamp)
        self.recorder.consume_masterarm(None)  # type: ignore[arg-type]
        self.assertEqual(self.recorder.snapshot()["last_dds_receive_ns"], 10_000_000_004)
        summary = self.recorder.stop("done")
        self.assertEqual(summary["samples"], 0)
        self.assertEqual(summary["rejected_samples"], 5)
        self.assertEqual(summary["rejected_by_reason"]["wrong_length_q"], 1)
        self.assertEqual(summary["rejected_by_reason"]["nonfinite"], 1)
        self.assertEqual(summary["rejected_by_reason"]["malformed"], 1)
        self.assertEqual(summary["rejected_by_reason"]["missing_host_timestamp"], 1)
        self.assertEqual(summary["rejected_by_reason"]["invalid_host_timestamp"], 1)

    def test_callback_racing_stop_is_safe_and_every_written_row_is_complete(self):
        self.recorder.start()
        gate = threading.Barrier(2)

        def produce():
            gate.wait()
            for sequence in range(300):
                self.recorder.consume_masterarm(masterarm(sequence, float(sequence)))

        thread = threading.Thread(target=produce)
        thread.start()
        gate.wait()
        summary = self.recorder.stop("concurrent_stop")
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        self.assertFalse(self.recorder.recording)
        records = [
            json.loads(line)
            for line in (self.recorder.directory / "raw.jsonl").read_text().splitlines()
        ]
        samples = [record for record in records if record.get("record_type") == "sample"]
        self.assertEqual(summary["samples"], len(samples))
        self.assertTrue(all(len(record["data"]["joint_state"]) == 31 for record in samples))

    def test_controller_loss_stops_and_requires_a_fresh_release(self):
        self.feed_button(False, 1)
        self.feed_button(True, 2)
        self.recorder.consume(telemetry(True, online=False), now_ns=3_000_000_000)
        self.assertFalse(self.recorder.recording)
        self.feed_button(True, 4)
        self.assertFalse(self.recorder.recording)
        self.feed_button(False, 5)
        self.feed_button(True, 6)
        self.assertTrue(self.recorder.recording)


if __name__ == "__main__":
    unittest.main()
