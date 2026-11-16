import multiprocessing

import pytest

from igris_object_qp.latest_packet import LatestPacket


def _spawn_write(packet, connection):
    try:
        connection.send(packet.write({"pid": "child", "values": [1, 2, 3]}))
    finally:
        connection.close()


def test_empty_overwrite_and_json_copy_semantics():
    packet = LatestPacket()
    assert packet.read() is None
    source = {"sequence": 1, "nested": {"value": "first"}}
    assert packet.write(source)
    source["nested"]["value"] = "mutated"
    assert packet.read() == {"sequence": 1, "nested": {"value": "first"}}
    assert packet.write({"sequence": 2})
    assert packet.read() == {"sequence": 2}


def test_spawn_child_roundtrip():
    ctx = multiprocessing.get_context("spawn")
    packet = LatestPacket(ctx=ctx)
    receiving, sending = ctx.Pipe(duplex=False)
    process = ctx.Process(target=_spawn_write, args=(packet, sending))
    process.start()
    sending.close()
    assert receiving.recv() is True
    process.join(timeout=20)
    assert process.exitcode == 0
    assert packet.read() == {"pid": "child", "values": [1, 2, 3]}
    receiving.close()


def test_invalid_and_oversize_packets_are_rejected_without_overwrite():
    packet = LatestPacket(capacity=32)
    assert packet.write({"ok": 1})
    with pytest.raises(TypeError, match="dict"):
        packet.write([1, 2, 3])
    with pytest.raises(ValueError):
        packet.write({"bad": float("nan")})
    with pytest.raises(TypeError):
        packet.write({"bad": object()})
    with pytest.raises(ValueError, match="capacity"):
        packet.write({"payload": "x" * 32})
    assert packet.read() == {"ok": 1}


@pytest.mark.parametrize("capacity", [0, -1, 1.5, True])
def test_capacity_must_be_positive_integer(capacity):
    with pytest.raises(ValueError):
        LatestPacket(capacity=capacity)


def test_read_and_write_return_immediately_when_lock_is_busy():
    packet = LatestPacket()
    assert packet.write({"stable": True})
    assert packet._lock.acquire(False)
    try:
        assert packet.read() is None
        assert packet.write({"replacement": True}) is False
    finally:
        packet._lock.release()
    assert packet.read() == {"stable": True}
