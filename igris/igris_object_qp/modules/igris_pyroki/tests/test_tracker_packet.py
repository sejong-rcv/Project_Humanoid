from __future__ import annotations

from dataclasses import FrozenInstanceError
import json
import unittest

import numpy as np

from igris_pyroki.geometry import Pose
from igris_pyroki.realtime.tracker_packet import (
    TrackedPose,
    TrackerPacket,
    TrackerRole,
    decode_tracker_packet,
    encode_tracker_packet,
)


def _packet() -> TrackerPacket:
    trackers = tuple(
        TrackedPose(
            role=role,
            serial=f"serial-{role.value}",
            valid=True,
            pose=Pose([index, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]),
        )
        for index, role in enumerate(TrackerRole)
    )
    return TrackerPacket(
        schema_version=1,
        sequence=7,
        source_timestamp_ns=1_000,
        sent_timestamp_ns=1_100,
        tracking_universe="standing",
        session_id="session-a",
        trackers=trackers,
    )


class TrackerPacketTest(unittest.TestCase):
    def test_codec_round_trip_is_canonical_and_owns_pose_arrays(self) -> None:
        original = _packet()

        encoded = encode_tracker_packet(original)
        decoded = decode_tracker_packet(encoded)

        self.assertEqual(encoded, encode_tracker_packet(decoded))
        self.assertEqual(decoded.schema_version, 1)
        self.assertEqual(decoded.sequence, 7)
        self.assertEqual(decoded.session_id, "session-a")
        self.assertEqual(
            decoded.by_role[TrackerRole.CHEST].serial,
            "serial-chest",
        )
        np.testing.assert_array_equal(
            decoded.by_role[TrackerRole.RIGHT_WRIST].pose.position,
            [2.0, 0.0, 1.0],
        )
        self.assertFalse(
            decoded.by_role[TrackerRole.CHEST].pose.position.flags.writeable
        )
        self.assertEqual(
            encoded,
            json.dumps(
                json.loads(encoded), sort_keys=True, separators=(",", ":")
            ).encode("utf-8"),
        )

    def test_values_and_role_mapping_are_immutable(self) -> None:
        packet = _packet()

        with self.assertRaises(FrozenInstanceError):
            packet.sequence = 8  # type: ignore[misc]
        with self.assertRaises(TypeError):
            packet.by_role[TrackerRole.CHEST] = packet.trackers[0]  # type: ignore[index]

    def test_packet_requires_exactly_one_of_each_role(self) -> None:
        good = _packet()

        with self.assertRaisesRegex(ValueError, "exactly once"):
            TrackerPacket(1, 0, 0, 0, "standing", "s", (good.trackers[0],) * 3)

    def test_packet_rejects_invalid_scalar_metadata(self) -> None:
        good = _packet()
        cases = (
            ((2, 0, 0, 0, "standing", "s", good.trackers), "schema version"),
            ((1.0, 0, 0, 0, "standing", "s", good.trackers), "schema version"),
            ((1, -1, 0, 0, "standing", "s", good.trackers), "sequence"),
            ((1, True, 0, 0, "standing", "s", good.trackers), "sequence"),
            ((1, 0, -1, 0, "standing", "s", good.trackers), "timestamp"),
            ((1, 0, 2, 1, "standing", "s", good.trackers), "before source"),
            ((1, 0, 0, 0, "raw", "s", good.trackers), "standing"),
            ((1, 0, 0, 0, "standing", "", good.trackers), "session"),
        )
        for arguments, message in cases:
            with self.subTest(arguments=arguments[:-1]):
                with self.assertRaisesRegex(ValueError, message):
                    TrackerPacket(*arguments)

    def test_tracked_pose_rejects_bad_types_and_empty_serial(self) -> None:
        pose = Pose([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])

        with self.assertRaisesRegex(ValueError, "TrackerRole"):
            TrackedPose("chest", "serial", True, pose)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "serial"):
            TrackedPose(TrackerRole.CHEST, "", True, pose)
        with self.assertRaisesRegex(ValueError, "boolean"):
            TrackedPose(TrackerRole.CHEST, "serial", 1, pose)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "Pose"):
            TrackedPose(TrackerRole.CHEST, "serial", True, object())  # type: ignore[arg-type]

    def test_decode_rejects_malformed_json_and_schema_keys(self) -> None:
        with self.assertRaisesRegex(ValueError, "JSON"):
            decode_tracker_packet(b"{not-json")

        raw = json.loads(encode_tracker_packet(_packet()))
        raw["unexpected"] = 1
        with self.assertRaisesRegex(ValueError, "keys"):
            decode_tracker_packet(json.dumps(raw).encode("utf-8"))

        raw = json.loads(encode_tracker_packet(_packet()))
        raw["trackers"][0]["unexpected"] = 1
        with self.assertRaisesRegex(ValueError, "tracker keys"):
            decode_tracker_packet(json.dumps(raw).encode("utf-8"))

    def test_decode_normalizes_all_wire_errors_to_value_error(self) -> None:
        invalid_payloads = (
            b"\xff",
            b"[]",
            b'{"schema_version":1}',
        )
        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    decode_tracker_packet(payload)

        with self.assertRaisesRegex(ValueError, "bytes"):
            decode_tracker_packet("not-bytes")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
