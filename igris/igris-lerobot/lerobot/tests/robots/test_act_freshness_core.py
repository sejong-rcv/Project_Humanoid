"""Observable telemetry states and process-channel behavior without hardware."""

import multiprocessing
import time
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from lerobot.cameras.ros2 import Ros2Camera, Ros2CameraConfig
from lerobot.robots.igris_c.act_diagnostics import DiagnosticChannel, InferenceDiagnostics, diagnostic_view


def result(tracker, now, seq, *, generation=2, action=(.1, .2), frame_id=None, forward=True):
    identity = str(seq) if frame_id is None else frame_id
    sensor = {"frame_id": identity, "received_at": now - .02, "receive_events": [now - .02],
              "kind": "camera", "source": "gopro"}
    return tracker.update(
        seq=seq, generation=generation, observed=now - .02, started=now - .01, finished=now,
        action=np.asarray(action), sensors={"mode": "ros2_bundle", "bundle_sequence": seq,
                                           "sensors": {"head_cam": sensor}},
        inference={"forwards_this_call": int(forward),
                   "output_source": "fresh_forward" if forward else "cached_action_chunk",
                   "temporal_ensemble_coeff": None, "n_action_steps": 8},
    )


def child_publish(channel, payload, reply):
    reply.send(channel.publish(payload))
    reply.close()


class FreshnessStates(unittest.TestCase):
    def test_identical_camera_pixels_with_new_frame_ids_remain_fresh_in_the_view(self):
        camera = Ros2Camera(Ros2CameraConfig(topic="/camera", width=8, height=6))
        ok, encoded = cv2.imencode(".jpg", np.full((6, 8, 3), 40, np.uint8))
        self.assertTrue(ok)
        tracker, frames = InferenceDiagnostics(), []
        for seq in (1, 2):
            message = SimpleNamespace(
                header=SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=seq * 66_666_667)),
                format="jpeg", data=encoded.tobytes(),
            )
            camera._rx._callback(message)
            metadata = {}
            frame, stamp = camera.async_read_with_timestamp(diagnostics=metadata)
            frames.append(frame)
            worker = tracker.update(
                seq=seq, generation=2, observed=stamp, started=stamp + .001, finished=stamp + .01,
                action=np.zeros(17), sensors={"mode": "ros2_individual", "sensors": {"head_cam": metadata}},
                inference={"forwards_this_call": 1, "output_source": "fresh_forward"},
            )
        np.testing.assert_array_equal(*frames)
        view = diagnostic_view(worker, {}, now=stamp + .011, phase="policy")
        self.assertEqual(view["sensors"][0]["status"], "fresh")
        self.assertEqual(view["model_status"], "fresh_forward")
        self.assertTrue(view["output_exact_same"])

    def test_new_frame_same_output_still_reports_fresh_inference(self):
        tracker = InferenceDiagnostics()
        result(tracker, 10., 1)
        worker = result(tracker, 10.066, 2)
        view = diagnostic_view(worker, {}, now=10.07, phase="policy")
        self.assertEqual(view["result_status"], "fresh")
        self.assertEqual(view["model_status"], "fresh_forward")
        self.assertTrue(view["output_exact_same"])
        self.assertTrue(view["output_near_same"])
        self.assertEqual(view["output_repeat_streak"], 1)
        self.assertEqual(view["max_action_delta_rad"], 0.)
        self.assertEqual(view["sensors"][0]["status"], "fresh")
        self.assertFalse(view["sensors"][0]["frame_reused"])
        self.assertTrue(view["sensors"][0]["used_on_last_forward"])

    def test_cached_action_and_missing_new_result_are_distinct_from_same_fresh_output(self):
        tracker = InferenceDiagnostics()
        result(tracker, 10., 1)
        worker = result(tracker, 10.066, 2, forward=False)
        current = diagnostic_view(worker, {}, now=10.07, phase="policy")
        self.assertEqual(current["result_status"], "fresh")
        self.assertEqual(current["model_status"], "cached_action_chunk")
        self.assertTrue(current["output_exact_same"])
        self.assertFalse(current["sensors"][0]["used_on_last_forward"])
        self.assertEqual(current["result_count"], 2)
        self.assertEqual(current["forward_count"], 1)
        self.assertGreater(current["result_hz"], current["model_forward_hz"])
        later = diagnostic_view(worker, {"holding": True}, now=10.3, phase="policy")
        self.assertEqual(later["result_status"], "stale")
        self.assertEqual(later["model_status"], "stale")
        self.assertEqual(later["sender"]["status"], "stale_hold")

    def test_reused_source_identity_is_reported_even_when_result_is_new(self):
        tracker = InferenceDiagnostics()
        result(tracker, 10., 1, frame_id="123")
        worker = result(tracker, 10.066, 2, frame_id="123", action=(.11, .22))
        view = diagnostic_view(worker, {}, now=10.07, phase="policy")
        self.assertEqual(view["result_status"], "fresh")
        self.assertEqual(view["sensors"][0]["status"], "reused")
        self.assertEqual(view["sensors"][0]["reuse_count"], 1)
        self.assertFalse(view["output_near_same"])

    def test_all_rates_decay_to_zero_without_new_messages(self):
        tracker = InferenceDiagnostics()
        result(tracker, 10., 1)
        worker = result(tracker, 10.066, 2)
        view = diagnostic_view(worker, {}, now=12.067, phase="policy")
        self.assertEqual(view["result_hz"], 0.)
        self.assertEqual(view["model_forward_hz"], 0.)
        self.assertEqual(view["sensors"][0]["input_hz"], 0.)
        self.assertEqual(view["sensors"][0]["receive_hz"], 0.)
        self.assertEqual(view["result_status"], "stale")
        self.assertGreater(view["last_result_age_ms"], 2000.)
        self.assertEqual(view["sensors"][0]["status"], "stale")

    def test_pause_is_inactive_and_new_generation_resets_comparisons(self):
        tracker = InferenceDiagnostics()
        result(tracker, 10., 1)
        worker = result(tracker, 10.066, 2)
        paused = diagnostic_view(worker, {"holding": True}, now=10.07, phase="paused")
        self.assertEqual(paused["result_status"], "inactive")
        self.assertEqual(paused["model_status"], "inactive")
        self.assertEqual(paused["sender"]["status"], "inactive")
        self.assertEqual(paused["result_hz"], 0.)
        self.assertEqual(paused["model_forward_hz"], 0.)
        fresh = result(tracker, 10.2, 1, generation=4)
        resumed = diagnostic_view(fresh, {}, now=10.21, phase="policy")
        self.assertEqual(resumed["generation"], 4)
        self.assertEqual(resumed["result_count"], 1)
        self.assertEqual(resumed["forward_count"], 1)
        self.assertEqual(resumed["output_repeat_streak"], 0)
        self.assertFalse(resumed["output_exact_same"])
        self.assertEqual(resumed["result_status"], "fresh")


class SharedChannel(unittest.TestCase):
    def setUp(self):
        self.context = multiprocessing.get_context("spawn")
        self.channel = DiagnosticChannel(self.context)

    def test_json_roundtrip_preserves_source_identity_and_no_data_is_distinct(self):
        self.assertIsNone(self.channel.read())
        payload = {"label": "새 프레임", "frame_id": "1793587000123456789", "action": [0., -.2],
                   "nested": {"valid": True, "unknown": None}}
        self.assertTrue(self.channel.publish(payload))
        self.assertEqual(self.channel.read(), payload)

    def test_contended_channel_drops_diagnostics_without_deadlock_or_data_corruption(self):
        self.assertTrue(self.channel.publish({"seq": 1}))
        self.channel.lock.acquire()
        try:
            start = time.monotonic()
            self.assertFalse(self.channel.publish({"seq": 2}))
            self.assertIsNone(self.channel.read())
            self.assertLess(time.monotonic() - start, .5)
        finally:
            self.channel.lock.release()
        self.assertEqual(self.channel.read(), {"seq": 1})
        self.assertTrue(self.channel.publish({"seq": 3}))
        self.assertEqual(self.channel.read(), {"seq": 3})

    def test_oversize_or_nonfinite_payload_does_not_damage_previous_snapshot(self):
        self.channel.publish({"seq": 1})
        self.assertFalse(self.channel.publish({"large": "x" * 70_000}))
        with self.assertRaises(ValueError):
            self.channel.publish({"bad": float("nan")})
        self.assertEqual(self.channel.read(), {"seq": 1})

    @unittest.skipUnless("fork" in multiprocessing.get_all_start_methods(), "Linux process sharing")
    def test_published_diagnostics_are_visible_across_processes(self):
        context = multiprocessing.get_context("fork")
        reader, writer = context.Pipe(duplex=False)
        process = context.Process(target=child_publish, args=(self.channel, {"seq": 17}, writer))
        process.start()
        writer.close()
        try:
            self.assertTrue(reader.poll(5), "child publication blocked")
            self.assertTrue(reader.recv())
            process.join(5)
            self.assertFalse(process.is_alive())
            self.assertEqual(process.exitcode, 0)
            self.assertEqual(self.channel.read(), {"seq": 17})
        finally:
            if process.is_alive():
                process.terminate()
                process.join(5)
            reader.close()


if __name__ == "__main__":
    unittest.main()
