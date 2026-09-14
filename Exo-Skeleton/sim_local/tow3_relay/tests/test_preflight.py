import json

import pytest

from tow3_relay.config import Tow3Config
from tow3_relay import preflight
from tow3_relay.preflight import PreflightError, Tow3DetectedConfig, parse_route_interface, probe_tow3, validate_detected


def test_probe_accepts_tow3_config_response_type(monkeypatch):
    class HttpResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    class WebSocket:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def send(self, _message):
            pass

        def recv(self, timeout):
            assert timeout == 2.0
            return json.dumps({
                "type": "config",
                "network": {"domainId": 0},
                "general": {"namespace": "igris_c_IG18"},
            })

    monkeypatch.setattr(preflight, "urlopen", lambda *_args, **_kwargs: HttpResponse())
    monkeypatch.setattr("websockets.sync.client.connect", lambda *_args, **_kwargs: WebSocket())

    detected = probe_tow3(
        "192.168.99.31",
        Tow3Config(domain_id=0, namespace="igris_c_IG18", http_port=80, websocket_port=8765),
    )

    assert detected == Tow3DetectedConfig(domain_id=0, namespace="igris_c_IG18")


def test_detected_namespace_mismatch_is_fatal():
    expected = Tow3Config(domain_id=0, namespace="igris_c_IG17", http_port=80, websocket_port=8765)
    detected = Tow3DetectedConfig(domain_id=0, namespace="igris_c_IG18")
    with pytest.raises(PreflightError, match="Configured.*IG17.*Detected.*IG18"):
        validate_detected(expected, detected)


def test_detected_domain_mismatch_is_fatal():
    expected = Tow3Config(domain_id=0, namespace="igris_c_IG17", http_port=80, websocket_port=8765)
    detected = Tow3DetectedConfig(domain_id=7, namespace="igris_c_IG17")
    with pytest.raises(PreflightError, match="Configured.*0.*Detected.*7"):
        validate_detected(expected, detected)


def test_route_parser_returns_device_name():
    output = "192.168.99.30 dev enx00051bc1636f src 192.168.99.16 uid 1000\n"
    assert parse_route_interface(output) == "enx00051bc1636f"


def test_route_parser_rejects_missing_device():
    with pytest.raises(PreflightError, match="interface"):
        parse_route_interface("unreachable 192.168.99.30\n")
