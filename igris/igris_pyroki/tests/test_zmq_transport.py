from __future__ import annotations

from threading import Condition, Event
import unittest

from igris_pyroki.geometry import Pose
from igris_pyroki.realtime.tracker_packet import (
    TrackedPose,
    TrackerPacket,
    TrackerRole,
    encode_tracker_packet,
)
from igris_pyroki.realtime.zmq_transport import (
    ZmqTrackerPublisher,
    ZmqTrackerReceiver,
)


class FakeSocket:
    def __init__(self, payloads: list[bytes] | None = None) -> None:
        self._payloads = list(payloads or [])
        self._condition = Condition()
        self._finished = False
        self.closed = False
        self.options: list[tuple[object, object]] = []
        self.connected: list[str] = []
        self.bound: list[str] = []
        self.sent: list[tuple[bytes, object]] = []

    def recv(self, flags: object = 0) -> bytes:
        del flags
        with self._condition:
            while not self._payloads and not self._finished and not self.closed:
                self._condition.wait(timeout=0.05)
            if self._payloads:
                return self._payloads.pop(0)
            raise TimeoutError

    def send(self, payload: bytes, flags: object = 0) -> None:
        self.sent.append((payload, flags))

    def setsockopt(self, option: object, value: object) -> None:
        self.options.append((option, value))

    def connect(self, endpoint: str) -> None:
        self.connected.append(endpoint)

    def bind(self, endpoint: str) -> None:
        self.bound.append(endpoint)

    def finish(self) -> None:
        with self._condition:
            self._finished = True
            self._condition.notify_all()

    def close(self) -> None:
        with self._condition:
            self.closed = True
            self._condition.notify_all()


def _packet(sequence: int, *, session_id: str = "a") -> TrackerPacket:
    trackers = tuple(
        TrackedPose(
            role,
            f"serial-{role.value}",
            True,
            Pose([index, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]),
        )
        for index, role in enumerate(TrackerRole)
    )
    return TrackerPacket(
        1,
        sequence,
        sequence * 1_000,
        sequence * 1_000 + 100,
        "standing",
        session_id,
        trackers,
    )


def _wait_for(event: Event) -> None:
    if not event.wait(timeout=1.0):
        raise AssertionError("receiver did not deliver expected packets")


class ZmqTransportTest(unittest.TestCase):
    def test_receiver_delivers_packets_and_records_bridge_processing_age(self) -> None:
        socket = FakeSocket(
            [encode_tracker_packet(_packet(1)), encode_tracker_packet(_packet(2))]
        )
        received = []
        delivered = Event()

        def consume(value: object) -> None:
            received.append(value)
            if len(received) == 2:
                delivered.set()

        receiver = ZmqTrackerReceiver(
            "tcp://127.0.0.1:5555",
            socket=socket,
            clock_ns=lambda: 20_000,
        )
        receiver.start(consume)
        _wait_for(delivered)
        socket.finish()
        receiver.close()

        self.assertEqual(received[-1].packet.sequence, 2)
        self.assertEqual(received[-1].received_at_ns, 20_000)
        self.assertEqual(received[-1].bridge_age_ns, 100)
        self.assertFalse(received[-1].session_changed)
        status = receiver.status()
        self.assertEqual(status.received_packets, 2)
        self.assertEqual(status.last_sequence, 2)
        self.assertEqual(status.decode_errors, 0)
        self.assertEqual(socket.connected, ["tcp://127.0.0.1:5555"])

    def test_receiver_rejects_reverse_sequence_and_marks_new_session(self) -> None:
        socket = FakeSocket(
            [
                encode_tracker_packet(_packet(5, session_id="a")),
                encode_tracker_packet(_packet(4, session_id="a")),
                encode_tracker_packet(_packet(0, session_id="b")),
            ]
        )
        received = []
        delivered = Event()

        def consume(value: object) -> None:
            received.append(value)
            if len(received) == 2:
                delivered.set()

        receiver = ZmqTrackerReceiver("tcp://127.0.0.1:5555", socket=socket)
        receiver.start(consume)
        _wait_for(delivered)
        socket.finish()
        receiver.close()

        self.assertEqual([value.packet.sequence for value in received], [5, 0])
        self.assertFalse(received[0].session_changed)
        self.assertTrue(received[1].session_changed)
        self.assertEqual(receiver.status().rejected_packets, 1)
        self.assertEqual(receiver.status().session_id, "b")

    def test_receiver_counts_decode_errors_without_calling_consumer(self) -> None:
        socket = FakeSocket([b"not-json", encode_tracker_packet(_packet(3))])
        received = []
        delivered = Event()

        def consume(value: object) -> None:
            received.append(value)
            delivered.set()

        receiver = ZmqTrackerReceiver("tcp://127.0.0.1:5555", socket=socket)
        receiver.start(consume)
        _wait_for(delivered)
        socket.finish()
        receiver.close()

        self.assertEqual([value.packet.sequence for value in received], [3])
        self.assertEqual(receiver.status().decode_errors, 1)

    def test_receiver_close_is_idempotent_and_start_is_single_use(self) -> None:
        socket = FakeSocket()
        receiver = ZmqTrackerReceiver("tcp://127.0.0.1:5555", socket=socket)
        receiver.start(lambda value: None)

        with self.assertRaisesRegex(RuntimeError, "already started"):
            receiver.start(lambda value: None)
        receiver.close()
        receiver.close()

        self.assertTrue(socket.closed)

    def test_publisher_sends_one_canonical_packet_and_closes_idempotently(self) -> None:
        socket = FakeSocket()
        publisher = ZmqTrackerPublisher("tcp://*:5555", socket=socket)

        publisher.send(_packet(9))
        publisher.close()
        publisher.close()

        self.assertEqual(socket.bound, ["tcp://*:5555"])
        self.assertEqual(len(socket.sent), 1)
        self.assertEqual(socket.sent[0][0], encode_tracker_packet(_packet(9)))
        self.assertNotEqual(socket.sent[0][1], 0)
        self.assertTrue(socket.closed)

    def test_publisher_rejects_non_packets(self) -> None:
        publisher = ZmqTrackerPublisher("tcp://*:5555", socket=FakeSocket())
        self.addCleanup(publisher.close)

        with self.assertRaisesRegex(ValueError, "TrackerPacket"):
            publisher.send(object())  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
