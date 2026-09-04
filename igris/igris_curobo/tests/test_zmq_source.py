from __future__ import annotations

import json
import math
import time
import unittest

import numpy as np

from igris_ik import Pose, RobotConfiguration


HEAD_DEFAULT = Pose([0.02, 0.0, 1.4], [1.0, 0.0, 0.0, 0.0])
TORSO_DEFAULT = Pose([0.01, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0])
QUARTER_TURN_Z_XYZW = [0.0, 0.0, math.sin(math.pi / 4.0), math.cos(math.pi / 4.0)]


def _entry(position, quat_xyzw) -> dict:
    return {"pos": list(position), "quat": list(quat_xyzw)}


def _message(sequence: int = 1, **overrides) -> dict:
    payload = {
        "seq": sequence,
        "t_capture": 1788330000.5,
        "t_capture_monotonic_ns": 123456789012345,
        "ee_frame": "robot_base",
        "left": _entry([0.3, 0.2, 1.0], [0.0, 0.0, 0.0, 1.0]),
        "right": _entry([0.3, -0.2, 1.0], QUARTER_TURN_Z_XYZW),
    }
    payload.update(overrides)
    return payload


def _reference() -> RobotConfiguration:
    return RobotConfiguration.from_sdk(np.zeros(31))


class ParsePoseMessageTest(unittest.TestCase):
    def test_valid_message_converts_xyzw_to_wxyz(self) -> None:
        from igris_ik.realtime.zmq_source import parse_pose_message

        message = parse_pose_message(json.dumps(_message(7)).encode("utf-8"))

        self.assertEqual(message.seq, 7)
        self.assertEqual(message.t_capture_s, 1788330000.5)
        self.assertEqual(message.t_capture_monotonic_ns, 123456789012345)
        self.assertEqual(message.ee_frame, "robot_base")
        self.assertIsNone(message.hmd)
        np.testing.assert_allclose(message.left.position, [0.3, 0.2, 1.0])
        np.testing.assert_allclose(message.left.wxyz, [1.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(
            message.right.wxyz, [math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0)]
        )

    def test_head_pose_key_with_hmd_alias_and_ignored_gripper(self) -> None:
        from igris_ik.realtime.zmq_source import parse_pose_message

        quarter_turn = [math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0)]
        head = _entry([0.0, 0.0, 1.6], QUARTER_TURN_Z_XYZW)
        identity = _entry([9.0, 9.0, 9.0], [0.0, 0.0, 0.0, 1.0])

        # the publisher's key
        message = parse_pose_message(
            json.dumps(_message(head=head, gripper={"left": 0.5, "right": 1.0}))
        )
        np.testing.assert_allclose(message.hmd.wxyz, quarter_turn)

        # the older alias still works
        message = parse_pose_message(json.dumps(_message(hmd=head)))
        np.testing.assert_allclose(message.hmd.wxyz, quarter_turn)

        # both present: "head" wins
        message = parse_pose_message(json.dumps(_message(head=head, hmd=identity)))
        np.testing.assert_allclose(message.hmd.wxyz, quarter_turn)

        # neither present
        self.assertIsNone(parse_pose_message(json.dumps(_message())).hmd)

    def test_invalid_messages_raise_value_error(self) -> None:
        from igris_ik.realtime.zmq_source import parse_pose_message

        invalid = {
            "not json": "{",
            "not an object": "[1, 2, 3]",
            "missing seq": json.dumps({k: v for k, v in _message().items() if k != "seq"}),
            "missing left": json.dumps({k: v for k, v in _message().items() if k != "left"}),
            "missing t_capture": json.dumps(
                {k: v for k, v in _message().items() if k != "t_capture"}
            ),
            "missing monotonic": json.dumps(
                {k: v for k, v in _message().items() if k != "t_capture_monotonic_ns"}
            ),
            "float seq": json.dumps(_message(**{"seq": 1.5})),
            "bool seq": json.dumps(_message(**{"seq": True})),
            "negative seq": json.dumps(_message(-1)),
            "wrong ee_frame": json.dumps(_message(ee_frame="world")),
            "non-finite t_capture": json.dumps(_message(t_capture=None)),
            "non-finite position": json.dumps(
                _message(left=_entry([0.0, float("nan"), 0.0], [0.0, 0.0, 0.0, 1.0]))
            ),
            "short quaternion": json.dumps(_message(left=_entry([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]))),
            "zero quaternion": json.dumps(
                _message(left=_entry([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]))
            ),
            "pose not an object": json.dumps(_message(right=[0.0, 0.0, 0.0])),
        }
        for label, payload in invalid.items():
            with self.subTest(label=label):
                with self.assertRaises(ValueError):
                    parse_pose_message(payload)


class ZmqPoseSubscriberTest(unittest.TestCase):
    def setUp(self) -> None:
        import zmq

        from igris_ik.realtime.zmq_source import ZmqPoseSubscriber

        self.context = zmq.Context()
        self.publisher = self.context.socket(zmq.PUB)
        self.publisher.setsockopt(zmq.LINGER, 0)
        self.publisher.bind("tcp://127.0.0.1:*")
        self.endpoint = self.publisher.getsockopt_string(zmq.LAST_ENDPOINT)
        self.addCleanup(self.context.term)
        self.addCleanup(self.publisher.close, 0)
        self._subscriber_factory = ZmqPoseSubscriber

    def _subscriber(self, **kwargs):
        subscriber = self._subscriber_factory(
            self.endpoint,
            head_default=kwargs.pop("head_default", HEAD_DEFAULT),
            recv_timeout_ms=kwargs.pop("recv_timeout_ms", 100),
            **kwargs,
        )
        self.addCleanup(subscriber.close)
        return subscriber

    def _connect(self, subscriber) -> None:
        """PUB drops messages sent before the SUB handshake finishes; retry until one lands."""
        for _ in range(100):
            self.publisher.send_string(json.dumps(_message(1)))
            if subscriber.receive(_reference()) is not None:
                return
        self.fail("subscriber never received the handshake message")

    def _receive(self, subscriber):
        for _ in range(50):
            sample = subscriber.receive(_reference())
            if sample is not None:
                return sample
        self.fail("no sample received")

    def test_timeout_returns_none(self) -> None:
        subscriber = self._subscriber(recv_timeout_ms=50)
        started = time.monotonic()
        self.assertIsNone(subscriber.receive(_reference()))
        self.assertLess(time.monotonic() - started, 2.0)

    def test_json_mapping_keeps_sides_and_fixes_head(self) -> None:
        subscriber = self._subscriber()
        self._connect(subscriber)
        self.publisher.send_string(json.dumps(_message(2)))
        sample = self._receive(subscriber)

        self.assertEqual(sample.sequence, 2)
        np.testing.assert_allclose(sample.targets.left.position, [0.3, 0.2, 1.0])
        np.testing.assert_allclose(sample.targets.right.position, [0.3, -0.2, 1.0])
        np.testing.assert_allclose(sample.targets.head.position, HEAD_DEFAULT.position)
        np.testing.assert_allclose(sample.targets.head.wxyz, HEAD_DEFAULT.wxyz)
        self.assertEqual(sample.motion_time_s, 0.0)
        self.assertIsNotNone(subscriber.latency_estimate_s)

    def test_swap_mapping_exchanges_sides(self) -> None:
        subscriber = self._subscriber(hand_mapping="swap")
        self._connect(subscriber)
        self.publisher.send_string(json.dumps(_message(2)))
        sample = self._receive(subscriber)

        np.testing.assert_allclose(sample.targets.left.position, [0.3, -0.2, 1.0])
        np.testing.assert_allclose(sample.targets.right.position, [0.3, 0.2, 1.0])

    def test_tcp_offset_composes_in_the_tcp_frame(self) -> None:
        """The offset is a child transform: T_hand_root = T_tcp * offset, in that order.

        The offset rotates about x while the right controller is yawed about z, so the two
        rotations do not commute and the reversed product would fail: z90*x90 is
        (0.5, 0.5, 0.5, 0.5) while x90*z90 is (0.5, 0.5, -0.5, 0.5).
        """
        root = math.sqrt(0.5)
        offset = Pose([0.1, 0.0, 0.0], [root, root, 0.0, 0.0])  # +90 deg about x
        subscriber = self._subscriber(tcp_offset=offset)
        self._connect(subscriber)
        self.publisher.send_string(json.dumps(_message(2)))
        sample = self._receive(subscriber)

        # left controller is unrotated: the offset lands as-is, shifted along +x
        np.testing.assert_allclose(sample.targets.left.position, [0.4, 0.2, 1.0], atol=1e-9)
        np.testing.assert_allclose(sample.targets.left.wxyz, [root, root, 0.0, 0.0], atol=1e-9)
        # right controller is yawed +90 deg, so its own +x offset moves it in world +y
        np.testing.assert_allclose(sample.targets.right.position, [0.3, -0.1, 1.0], atol=1e-9)
        np.testing.assert_allclose(sample.targets.right.wxyz, [0.5, 0.5, 0.5, 0.5], atol=1e-9)

    def test_head_field_drives_head_orientation_only(self) -> None:
        subscriber = self._subscriber()
        self._connect(subscriber)
        self.publisher.send_string(
            json.dumps(_message(2, head=_entry([9.0, 9.0, 9.0], QUARTER_TURN_Z_XYZW)))
        )
        sample = self._receive(subscriber)

        np.testing.assert_allclose(sample.targets.head.position, HEAD_DEFAULT.position)
        np.testing.assert_allclose(
            sample.targets.head.wxyz, [math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0)]
        )

    def test_torso_default_makes_the_hmd_drive_the_torso_orientation(self) -> None:
        # third_keypoint="torso": the same HMD rotation lands on the torso target, on top of
        # the fixed default torso position -- the solver reads that one, not the head.
        subscriber = self._subscriber(torso_default=TORSO_DEFAULT)
        self._connect(subscriber)
        self.publisher.send_string(
            json.dumps(_message(2, head=_entry([9.0, 9.0, 9.0], QUARTER_TURN_Z_XYZW)))
        )
        sample = self._receive(subscriber)

        quarter = [math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0)]
        np.testing.assert_allclose(sample.targets.torso.position, TORSO_DEFAULT.position)
        np.testing.assert_allclose(sample.targets.torso.wxyz, quarter)
        # the head target is still filled in, so the viewers and the head mode keep working
        np.testing.assert_allclose(sample.targets.head.position, HEAD_DEFAULT.position)
        np.testing.assert_allclose(sample.targets.head.wxyz, quarter)

    def test_torso_target_falls_back_to_the_default_without_a_head_field(self) -> None:
        subscriber = self._subscriber(torso_default=TORSO_DEFAULT)
        self._connect(subscriber)
        self.publisher.send_string(json.dumps(_message(2)))
        sample = self._receive(subscriber)

        np.testing.assert_allclose(sample.targets.torso.position, TORSO_DEFAULT.position)
        np.testing.assert_allclose(sample.targets.torso.wxyz, TORSO_DEFAULT.wxyz)

    def test_without_a_torso_default_the_targets_carry_no_torso(self) -> None:
        subscriber = self._subscriber()
        self._connect(subscriber)
        self.publisher.send_string(
            json.dumps(_message(2, head=_entry([9.0, 9.0, 9.0], QUARTER_TURN_Z_XYZW)))
        )
        self.assertIsNone(self._receive(subscriber).targets.torso)

    def test_malformed_frames_are_dropped_and_counted(self) -> None:
        subscriber = self._subscriber()
        self._connect(subscriber)
        self.publisher.send_string("{not json at all")
        for _ in range(50):
            self.assertIsNone(subscriber.receive(_reference()))
            if subscriber.dropped_malformed:
                break
        self.assertEqual(subscriber.dropped_malformed, 1)

        self.publisher.send_string(json.dumps(_message(2)))
        self.assertEqual(self._receive(subscriber).sequence, 2)
        self.assertEqual(subscriber.dropped_malformed, 1)

    def test_out_of_order_sequences_are_dropped_and_counted(self) -> None:
        subscriber = self._subscriber()
        self._connect(subscriber)
        self.publisher.send_string(json.dumps(_message(20)))
        self.assertEqual(self._receive(subscriber).sequence, 20)

        self.publisher.send_string(json.dumps(_message(19)))
        self.assertIsNone(subscriber.receive(_reference()))
        self.publisher.send_string(json.dumps(_message(20)))
        self.assertIsNone(subscriber.receive(_reference()))
        self.assertEqual(subscriber.dropped_out_of_order, 2)

        self.publisher.send_string(json.dumps(_message(21)))
        self.assertEqual(self._receive(subscriber).sequence, 21)

    def test_a_restarted_publisher_resets_the_sequence_baseline(self) -> None:
        subscriber = self._subscriber()
        self._connect(subscriber)
        base = _message()["t_capture"]

        def settled(sequence: int, **overrides):
            """Send, let it land, then receive: no timeout can slip in between."""
            self.publisher.send_string(json.dumps(_message(sequence, **overrides)))
            time.sleep(0.05)
            return subscriber.receive(_reference())

        for sequence in (2, 3, 4, 5):
            self.assertEqual(settled(sequence).sequence, sequence)

        # the publisher goes away for one receive and comes back counting from 1
        self.assertIsNone(subscriber.receive(_reference()))
        restarted = [
            settled(sequence, t_capture=base + 0.25 * index)
            for index, sequence in enumerate((1, 2, 3))
        ]

        self.assertEqual([sample.sequence for sample in restarted], [1, 2, 3])
        self.assertEqual(restarted[0].motion_time_s, 0.0)   # the timeline restarts too
        self.assertAlmostEqual(restarted[2].motion_time_s, 0.5, places=6)
        self.assertEqual(subscriber.stream_resets, 1)
        self.assertEqual(subscriber.dropped_out_of_order, 0)

        # inside a live stream an old frame is still an old frame
        self.assertEqual(settled(5).sequence, 5)
        self.assertIsNone(settled(3))
        self.assertEqual(subscriber.dropped_out_of_order, 1)
        self.assertEqual(subscriber.stream_resets, 1)

    def test_motion_time_is_relative_to_the_first_capture(self) -> None:
        subscriber = self._subscriber()
        self._connect(subscriber)
        # the handshake message fixes the baseline, so measure from its t_capture
        base = _message()["t_capture"]
        first = self._receive_after(subscriber, _message(2, t_capture=base))
        second = self._receive_after(subscriber, _message(3, t_capture=base + 0.25))

        self.assertEqual(first.motion_time_s, 0.0)
        self.assertAlmostEqual(second.motion_time_s, 0.25, places=6)

    def test_conflate_keeps_only_the_newest_message(self) -> None:
        subscriber = self._subscriber()
        self._connect(subscriber)
        for sequence in (10, 11, 12):
            self.publisher.send_string(json.dumps(_message(sequence)))
        time.sleep(0.2)
        sample = self._receive(subscriber)

        self.assertEqual(sample.sequence, 12)
        self.assertEqual(subscriber.dropped_out_of_order, 0)

    def test_rejects_invalid_construction(self) -> None:
        for kwargs in (
            {"hand_mapping": "mirror"},
            {"tcp_offset": [0.0, 0.0, 0.0]},
            {"recv_timeout_ms": 0},
            {"head_default": None},
            {"torso_default": [0.0, 0.0, 1.0]},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    self._subscriber(**kwargs)

    def _receive_after(self, subscriber, message: dict):
        self.publisher.send_string(json.dumps(message))
        return self._receive(subscriber)


if __name__ == "__main__":
    unittest.main()
