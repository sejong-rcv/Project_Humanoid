import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

from igris_core.io import capture
from igris_core.io.capture import capture_quality_status
from igris_core.io.quality import summarize_recording
from igris_core.io.recording import JsonlRecorder, SCHEMA_NAME, SCHEMA_VERSION
from igris_core.transport.cyclone.backend import CycloneDdsBackend


class Header:
    def __init__(self, seq=0, sec=0, nanosec=0, frame_id=None):
        self._values = {
            "seq": seq,
            "sec": sec,
            "nanosec": nanosec,
            "frame_id": "" if frame_id is None else list(frame_id),
        }

    def _field(name):
        def accessor(self, value=None):
            if value is not None:
                self._values[name] = value
            return self._values[name]
        return accessor

    seq = _field("seq")
    sec = _field("sec")
    nanosec = _field("nanosec")
    frame_id = _field("frame_id")


class Motor:
    def __init__(self, id=0, q=0.0, dq=0.0, tau=0.0, kp=0.0, kd=0.0):
        self._values = {"id": id, "q": q, "dq": dq, "tau": tau,
                        "kp": kp, "kd": kd}

    def _field(name):
        def accessor(self, value=None):
            if value is not None:
                self._values[name] = value
            return self._values[name]
        return accessor

    id = _field("id")
    q = _field("q")
    dq = _field("dq")
    tau = _field("tau")
    kp = _field("kp")
    kd = _field("kd")


class LowCmd:
    def __init__(self, header=None, kinematic_modes=None, motors=None):
        self._header = header or Header()
        self._modes = list(kinematic_modes or [])
        self._motors = list(motors or [])

    def header(self):
        return self._header

    def kinematic_modes(self, value=None):
        if value is not None:
            self._modes = list(value)
        return self._modes

    def motors(self, value=None):
        if value is not None:
            self._motors = list(value)
        return self._motors


class Publisher:
    def __init__(self):
        self.messages = []

    def write(self, message):
        self.messages.append(message)
        return True

    def stop(self):
        return None


class MessageTypes:
    Header = Header
    MotorCmd = Motor
    LowCmd = LowCmd
    KinematicMode = int


def records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


class ValueState:
    def __init__(self, **values):
        self.values = values

    def __getattr__(self, name):
        if name not in self.values:
            raise AttributeError(name)
        return lambda: self.values[name]


class LowState:
    def __init__(self, seq):
        self._header = Header()
        self._header.seq(seq)
        self._header.sec(123)
        self._header.nanosec(456)

    def header(self):
        return self._header

    def motor_state(self):
        return [
            ValueState(
                id=4,
                q=1.25,
                dq=-0.5,
                tau_est=2.5,
                temperature=41.0,
            )
        ]

    def joint_state(self):
        return [ValueState(id=9, q=0.25, dq=0.75)]


def command():
    return {
        "q": [float(index) for index in range(31)],
        "dq": [0.1] * 31,
        "tau": [0.2] * 31,
        "kp": [10.0] * 31,
        "kd": [0.5] * 31,
        "kinematic_modes": [0, 0, 1, 0, 0],
    }


def synthetic_lowstate_record():
    return {
        "record_type": "sample",
        "stream": "lowstate",
        "source": "synthetic_sdk_test",
        "source_header": {
            "sequence": 1,
            "timestamp": {"sec": 1, "nanosec": 2},
            "frame_id": "synthetic",
        },
        "host_receive_monotonic_ns": time.monotonic_ns(),
        "data": {
            "motor_states": [{
                "q": 0.0, "dq": 0.0, "tau_est": None,
                "temperature": None, "status_bits": None,
            }],
            "joint_states": [{"q": 0.0, "dq": 0.0}],
        },
    }


class RecordingTests(unittest.TestCase):
    def test_joint_torque_and_status_are_preserved_or_null(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'capture.jsonl'
            backend = CycloneDdsBackend(message_types=MessageTypes, record_path=path)
            sample = LowState(9)
            sample.joint_state = lambda: [
                SimpleNamespace(q=.1,dq=.2,tau_est=3.5,status_bits=8),
                ValueState(q=.3,dq=.4),
            ]
            backend._on_lowstate(sample)
            backend.close()
            joints = next(r for r in records(path) if r.get('stream')=='lowstate')['data']['joint_states']
            self.assertEqual(joints[0]['tau_est'],3.5)
            self.assertEqual(joints[0]['status_bits'],8)
            self.assertIsNone(joints[1]['tau_est'])
            self.assertIsNone(joints[1]['status_bits'])

    def test_each_callback_and_fields_are_recorded_with_distinct_clocks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.jsonl"
            backend = CycloneDdsBackend(message_types=MessageTypes, record_path=path)
            sample = LowState(8)
            backend._on_lowstate(sample)
            backend._on_lowstate(sample)  # snapshot de-duplicates; recorder must not
            backend.close()

            samples = [
                item for item in records(path)
                if item.get("stream") == "lowstate"
            ]
            self.assertEqual(len(samples), 2)
            first = samples[0]
            self.assertEqual(first["source_header"]["sequence"], 8)
            self.assertEqual(first["source_header"]["timestamp"],
                             {"sec": 123, "nanosec": 456})
            self.assertIsInstance(first["host_receive_monotonic_ns"], int)
            self.assertIsInstance(first["host_write_monotonic_ns"], int)
            self.assertNotEqual(first["source_header"]["timestamp"],
                                first["host_receive_monotonic_ns"])
            motor = first["data"]["motor_states"][0]
            self.assertEqual(motor["q"], 1.25)
            self.assertEqual(motor["dq"], -0.5)
            self.assertEqual(motor["tau_est"], 2.5)
            self.assertEqual(motor["temperature"], 41.0)
            self.assertIsNone(motor["status_bits"])
            self.assertEqual(first["data"]["joint_states"][0]["dq"], 0.75)

    def test_incoming_own_lowcmd_is_recorded_without_other_writer_change(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.jsonl"
            backend = CycloneDdsBackend(message_types=MessageTypes, record_path=path)
            message = backend._make_lowcmd(command())
            backend._on_lowcmd(message)
            self.assertIsNone(backend._writer_at)
            backend.close()

            sample = next(
                item for item in records(path)
                if item.get("stream") == "lowcmd_in"
            )
            self.assertTrue(sample["is_local_frame"])
            self.assertEqual(sample["data"]["command"]["q"], command()["q"])
            self.assertEqual(sample["data"]["command"]["kinematic_modes"],
                             [0, 0, 1, 0, 0])

    def test_failed_publish_is_recorded_as_local_write_not_controller_receipt(self):
        class FailingPublisher(Publisher):
            def write(self, message):
                self.messages.append(message)
                return False

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.jsonl"
            backend = CycloneDdsBackend(message_types=MessageTypes, record_path=path)
            backend._pub = FailingPublisher()
            with self.assertRaisesRegex(RuntimeError, "write failed"):
                backend.publish(command())
            backend._pub = None
            backend.close()

            sample = next(
                item for item in records(path)
                if item.get("stream") == "lowcmd_out"
            )
            self.assertFalse(sample["outcome"]["success"])
            self.assertTrue(sample["outcome"]["write_called"])
            self.assertFalse(sample["outcome"]["write_return"])
            self.assertIn("not prove controller receipt", sample["outcome"]["meaning"])
            self.assertLessEqual(sample["host_publish_attempt_monotonic_ns"],
                                 sample["host_publish_return_monotonic_ns"])

    def test_recorder_reports_overflow_serialization_error_and_closes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.jsonl"
            recorder = JsonlRecorder(
                path, queue_size=1, metadata={"not_json": object()}
            )
            for index in range(2000):
                recorder.record({"record_type": "sample", "index": index})
            health = recorder.close()
            self.assertTrue(health["closed"])
            self.assertGreater(health["dropped_queue_full"], 0)
            self.assertGreater(health["serialization_errors"], 0)
            self.assertEqual(records(path)[-1]["record_type"], "health")
            self.assertFalse(recorder.record({"record_type": "sample"}))
            self.assertGreater(recorder.health()["capture_errors"], 0)

    def test_recorder_reports_write_error_and_still_writes_end_health(self):
        class FailOnce:
            def __init__(self, wrapped):
                self.wrapped = wrapped
                self.failed = False

            def write(self, value):
                if not self.failed:
                    self.failed = True
                    raise OSError("simulated disk error")
                return self.wrapped.write(value)

            def flush(self):
                return self.wrapped.flush()

            def close(self):
                return self.wrapped.close()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.jsonl"
            recorder = JsonlRecorder(path)
            recorder._queue.join()
            recorder._file = FailOnce(recorder._file)
            recorder.record({"record_type": "sample", "stream": "test"})
            recorder._queue.join()
            health = recorder.close()
            self.assertEqual(health["write_errors"], 1)
            end = records(path)[-1]
            self.assertEqual(end["record_type"], "health")
            self.assertEqual(end["health"]["write_errors"], 1)

    def test_existing_path_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.jsonl"
            path.write_text("keep")
            with self.assertRaises(FileExistsError):
                JsonlRecorder(path)
            self.assertEqual(path.read_text(), "keep")

    def test_read_only_capture_with_zero_lowstate_fails_quality(self):
        events = []

        class ObservationRobot:
            def __init__(self, **kwargs):
                events.append(("init", kwargs))
                self.recorder = JsonlRecorder(
                    kwargs["record_path"], metadata=kwargs["record_metadata"]
                )

            def __enter__(self):
                events.append("enter")
                return self

            def __exit__(self, exc_type, exc, traceback):
                events.append("exit")
                self.recorder.close()

            def recording_health(self):
                return self.recorder.health()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.jsonl"
            with mock.patch.object(capture, "Robot", ObservationRobot):
                with mock.patch("builtins.print") as output:
                    self.assertEqual(
                        capture.main([str(path), "--duration", "0.0001"]), 2
                    )
                report = json.loads(output.call_args.args[0])
        self.assertEqual([item for item in events if isinstance(item, str)],
                         ["enter", "exit"])
        self.assertFalse(report["quality_status"]["ok"])
        self.assertIn("zero_lowstate", {
            issue["code"] for issue in report["quality_status"]["issues"]
        })
        kwargs = events[0][1]
        self.assertTrue(kwargs["record_metadata"]["read_only"])
        self.assertNotIn("backend", kwargs)

    def test_read_only_synthetic_sdk_lowstate_is_healthy_with_optional_nulls(self):
        class ObservationRobot:
            def __init__(self, **kwargs):
                self.metadata = kwargs["record_metadata"]
                self.recorder = JsonlRecorder(
                    kwargs["record_path"], metadata=self.metadata
                )

            def __enter__(self):
                self.recorder.record(synthetic_lowstate_record())
                return self

            def __exit__(self, exc_type, exc, traceback):
                self.recorder.close()

            def recording_health(self):
                return self.recorder.health()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.jsonl"
            with mock.patch.object(capture, "Robot", ObservationRobot):
                with mock.patch("builtins.print") as output:
                    self.assertEqual(
                        capture.main([str(path), "--duration", "0.0001"]), 0
                    )
            report = json.loads(output.call_args.args[0])
            metadata = records(path)[0]["metadata"]
        self.assertTrue(report["quality_status"]["ok"])
        self.assertEqual(metadata["capture_kind"], "sdk_observation")
        self.assertNotIn("real", json.dumps(metadata).lower())
        self.assertEqual(
            report["missing_fields"]["lowstate.motor_states.tau_est"]
            ["missing_or_null"], 1
        )

    def test_capture_recorder_error_returns_nonzero(self):
        class ErrorRobot:
            def __init__(self, **kwargs):
                self.recorder = JsonlRecorder(kwargs["record_path"])

            def __enter__(self):
                self.recorder.record(synthetic_lowstate_record())
                self.recorder.record({"record_type": "sample", "bad": object()})
                return self

            def __exit__(self, exc_type, exc, traceback):
                self.recorder.close()

            def recording_health(self):
                return self.recorder.health()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.jsonl"
            with mock.patch.object(capture, "Robot", ErrorRobot):
                with mock.patch("builtins.print") as output:
                    self.assertEqual(
                        capture.main([str(path), "--duration", "0.0001"]), 2
                    )
            report = json.loads(output.call_args.args[0])
        self.assertIn("recorder_serialization_errors", {
            issue["code"] for issue in report["quality_status"]["issues"]
        })

    def test_quality_status_rejects_missing_health_and_malformed_data(self):
        report = {
            "loss": {"end_health_present": False, "reported": None},
            "malformed_lines": 2,
            "invalid_schema_records": 1,
            "record_counts": {"by_stream": {"lowstate": 1}},
        }
        status = capture_quality_status(report, {})
        self.assertFalse(status["ok"])
        self.assertEqual(
            {issue["code"] for issue in status["issues"]},
            {"missing_end_health", "malformed_jsonl", "invalid_schema"},
        )

    def test_capture_preserves_original_exception_after_flush_and_summary(self):
        class ObservationRobot:
            def __init__(self, **kwargs):
                self.recorder = JsonlRecorder(kwargs["record_path"])

            def __enter__(self):
                self.recorder.record(synthetic_lowstate_record())
                return self

            def __exit__(self, exc_type, exc, traceback):
                self.recorder.close()

            def recording_health(self):
                return self.recorder.health()

        injected = RuntimeError("injected capture failure")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.jsonl"
            with mock.patch.object(capture, "Robot", ObservationRobot):
                with mock.patch.object(capture.time, "sleep", side_effect=injected):
                    with mock.patch("builtins.print") as output:
                        try:
                            capture.main([str(path), "--duration", "1"])
                        except RuntimeError as caught:
                            self.assertIs(caught, injected)
                        else:
                            self.fail("capture exception was not preserved")
            report = json.loads(output.call_args.args[0])
            self.assertEqual(records(path)[-1]["record_type"], "health")
        self.assertIn("capture_exception", {
            issue["code"] for issue in report["quality_status"]["issues"]
        })

    def test_quality_summary_detects_sequence_and_loss_issues(self):
        def sample(seq, host, *, tau=1.0):
            return {
                "schema": SCHEMA_NAME,
                "schema_version": SCHEMA_VERSION,
                "record_type": "sample",
                "stream": "lowstate",
                "source_header": {"sequence": seq, "frame_id": "sensor"},
                "host_receive_monotonic_ns": host,
                "data": {
                    "motor_states": [{
                        "q": 0.0, "dq": 0.0, "tau_est": tau,
                        "temperature": None, "status_bits": None,
                    }],
                    "joint_states": [{"q": 0.0, "dq": 0.0}],
                },
            }

        values = [
            sample(1, 1_000_000),
            sample(3, 3_000_000, tau=None),
            sample(3, 3_000_000),
            sample(1, 4_000_000),
            {
                "schema": SCHEMA_NAME,
                "schema_version": SCHEMA_VERSION,
                "record_type": "health",
                "health": {"dropped_queue_full": 2, "capture_errors": 0,
                           "serialization_errors": 1, "write_errors": 0,
                           "flush_errors": 0},
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.jsonl"
            path.write_text("\n".join(json.dumps(item) for item in values) + "\n")
            report = summarize_recording(path)
        sequence = report["sequence"]["lowstate"]
        self.assertEqual(sequence["observed_forward_gaps"], 1)
        self.assertEqual(sequence["observed_sequence_positions_skipped"], 1)
        self.assertEqual(sequence["duplicates"], 1)
        self.assertEqual(sequence["reset_or_reordering"], 1)
        self.assertEqual(
            report["host_interarrival"]["lowstate"]["nonpositive_intervals"], 1
        )
        self.assertEqual(
            report["missing_fields"]["lowstate.motor_states.tau_est"]
            ["missing_or_null"], 1
        )
        self.assertEqual(report["loss"]["reported"]["dropped_queue_full"], 2)


if __name__ == "__main__":
    unittest.main()
