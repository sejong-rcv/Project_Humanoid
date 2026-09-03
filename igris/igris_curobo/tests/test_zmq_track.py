from __future__ import annotations

from pathlib import Path
import socket
import threading
import time
import unittest

from tests.cuda import CUDA_AVAILABLE

# Git-ignored recording produced by the sim_local pipeline; referenced, never copied.
GMR_PICKLE = Path("/home/rcv/workspace/Project_Humanoid/igris/sim_local/box_pickup.pkl")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


@unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
@unittest.skipUnless(GMR_PICKLE.exists(), f"{GMR_PICKLE} required")
class ZmqLoopbackTest(unittest.TestCase):
    def test_fake_publisher_stream_is_tracked_end_to_end(self) -> None:
        from igris_ik import GmrTrajectory, IKConfig, UpperBodyIK
        from igris_ik.realtime.zmq_fake_publisher import publish_gmr_stream
        from igris_ik.realtime.zmq_track import ZmqTrackConfig, run_zmq_tracking

        started = time.monotonic()
        trajectory = GmrTrajectory.load_pickle(GMR_PICKLE)
        solver = UpperBodyIK(IKConfig(control_dt_s=1.0 / 30.0))
        endpoint = f"tcp://127.0.0.1:{_free_port()}"
        stop = threading.Event()
        failures: list[BaseException] = []

        def publish() -> None:
            try:
                publish_gmr_stream(
                    trajectory,
                    endpoint=endpoint,
                    hz=30.0,
                    frames=60,
                    loop=True,
                    ik=solver,
                    stop=stop,
                )
            except BaseException as exc:  # surfaced in the assertions below
                failures.append(exc)

        publisher = threading.Thread(target=publish, name="fake-hmd", daemon=True)
        publisher.start()
        results = []
        try:
            summary = run_zmq_tracking(
                ZmqTrackConfig(endpoint=endpoint, control_hz=30.0, duration_s=3.0),
                ik=solver,
                on_result=lambda sample, result: results.append((sample, result)),
                printer=lambda line: None,
            )
        finally:
            stop.set()
            publisher.join(timeout=10.0)

        self.assertEqual(failures, [])
        self.assertFalse(publisher.is_alive())
        self.assertGreaterEqual(len(results), 40, summary)
        sequences = [sample.sequence for sample, _ in results]
        self.assertEqual(sequences, sorted(set(sequences)))
        self.assertEqual(summary["dropped_out_of_order"], 0)
        self.assertGreater(summary["receive_hz"], 20.0)
        self.assertLess(summary["hand_position_error_mm_p50"], 15.0, summary)
        self.assertLess(time.monotonic() - started, 30.0)


class ZmqTrackConfigTest(unittest.TestCase):
    def test_rejects_invalid_values(self) -> None:
        from igris_ik.realtime.zmq_track import ZmqTrackConfig

        invalid = (
            {"endpoint": ""},
            {"hand_mapping": "mirror"},
            {"control_hz": 0.0},
            {"duration_s": -1.0},
            {"print_every_s": 0.0},
            {"tcp_offset": [0.0, 0.0, 0.0]},
        )
        for values in invalid:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    ZmqTrackConfig(**{"endpoint": "tcp://127.0.0.1:5557", **values})


if __name__ == "__main__":
    unittest.main()
