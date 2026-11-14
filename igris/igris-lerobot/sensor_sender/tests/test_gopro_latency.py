from types import SimpleNamespace
from unittest.mock import Mock

import av
import numpy as np
import pytest

import sensor_sources
from sensor_sources import VideoSource


def test_gopro_disables_frame_thread_queue_before_decoding(monkeypatch):
    pixels = np.zeros((720, 1280, 3), np.uint8)
    stream = SimpleNamespace(codec_context=SimpleNamespace(thread_count=16, thread_type="AUTO"))
    container = Mock(streams=SimpleNamespace(video=[stream]))

    def decode(selected):
        assert selected is stream
        assert stream.codec_context.thread_count == 1
        assert stream.codec_context.thread_type == "SLICE"
        return iter([Mock(to_ndarray=Mock(return_value=pixels))])

    container.decode.side_effect = decode
    open_decoder = Mock(return_value=container)
    monkeypatch.setattr(av, "open", open_decoder)
    source = VideoSource({"name": "gopro", "kind": "gopro", "serial": "717"})
    source.gopro = Mock(stream_url="udp://127.0.0.1:18556")
    try:
        source.open()
        assert source.read()[0] is pixels
        assert source.frame_stamp_ns > 0
        assert open_decoder.call_args.kwargs["timeout"] == (10, 3)
    finally:
        source.close()
    container.close.assert_called_once()


def test_missing_decoder_dependency_fails_before_camera_start(monkeypatch):
    monkeypatch.setattr(sensor_sources, "av", None)
    source = VideoSource({"name": "gopro", "kind": "gopro", "serial": "717"})
    source.gopro = Mock()
    with pytest.raises(RuntimeError, match="requirements-sensors"):
        source.open()
    source.gopro.start.assert_not_called()


def test_decoder_timeout_reopens_without_restarting_camera(monkeypatch):
    stream = SimpleNamespace(codec_context=SimpleNamespace())
    first = Mock(streams=SimpleNamespace(video=[stream]))

    def timed_out():
        raise av.error.TimeoutError(110, "read timeout")
        yield

    first.decode.return_value = timed_out()
    second = Mock(streams=SimpleNamespace(video=[stream]))
    second.decode.return_value = iter([])
    monkeypatch.setattr(av, "open", Mock(side_effect=[first, second]))
    source = VideoSource({"name": "gopro", "kind": "gopro", "serial": "717"})
    source.gopro = Mock()
    try:
        source.open()
        assert source.read() is None
        first.close.assert_called_once()
        source.gopro.start.assert_called_once()
        source.gopro.close.assert_not_called()
    finally:
        source.close()
