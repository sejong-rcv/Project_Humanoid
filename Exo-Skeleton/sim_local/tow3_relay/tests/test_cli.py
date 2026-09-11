from pathlib import Path

import pytest

from tow3_relay.cli import activation_ready, build_parser, run_preflight
from tow3_relay.preflight import PreflightError, Tow3DetectedConfig


def test_mismatch_stops_in_preflight(config_path):
    events = []

    def probe(_ip, _tow3):
        events.append("probe")
        return Tow3DetectedConfig(0, "igris_c_OTHER")

    with pytest.raises(PreflightError):
        run_preflight(config_path, "192.168.99.30", probe_fn=probe,
                      route_fn=lambda _ip: "eth9")
    assert events == ["probe"]


@pytest.mark.parametrize(
    "first_lowcmd,expected",
    [(False, False), (True, True)],
)
def test_activation_gate_depends_only_on_tow3_lowcmd(first_lowcmd, expected):
    assert activation_ready(first_lowcmd) is expected


def test_matching_preflight_returns_route_and_config(config_path):
    config, detected, interface = run_preflight(
        config_path, "192.168.99.30",
        probe_fn=lambda *_: Tow3DetectedConfig(0, "igris_c_IG17"),
        route_fn=lambda _: "enx-test",
    )
    assert config.target.domain_id == 42
    assert detected.namespace == "igris_c_IG17"
    assert interface == "enx-test"


def test_worker_parser_requires_explicit_mode(config_path):
    with pytest.raises(SystemExit):
        build_parser().parse_args([
            "--worker", "--tow3-ip", "192.168.99.30", "--config", str(config_path),
            "--runtime-xml", "/tmp/cyclonedds.xml",
        ])


def test_worker_parser_accepts_both_supported_modes(config_path):
    for mode in ("dual-sim", "relay"):
        args = build_parser().parse_args([
            "--worker", "--tow3-ip", "192.168.99.30", "--config", str(config_path),
            "--runtime-xml", "/tmp/cyclonedds.xml", "--mode", mode,
        ])
        assert args.mode == mode


def test_worker_keeps_reverse_state_past_activation_timeout(
        config_path, tmp_path, runtime, clock, fresh_lowstate, sample_lowcmd, monkeypatch):
    from types import SimpleNamespace
    from tow3_relay import cli, relay_runtime, sdk_bridge, pyroki_link

    xml = tmp_path / "dds.xml"
    xml.write_text("<CycloneDDS/>")
    ready = tmp_path / "active"
    # Replace only external DDS/socket/signal boundaries; run the real worker
    # lifecycle and RelayRuntime callbacks with a controlled clock.
    monkeypatch.setattr(sdk_bridge, "SdkBridge", lambda *_: runtime.bridge)
    monkeypatch.setattr(pyroki_link, "PyrokiLink", lambda *_: runtime.palm.link)
    monkeypatch.setattr(relay_runtime, "RelayRuntime", lambda *_, **__: runtime)
    monkeypatch.setattr(cli.signal, "signal", lambda *_: None)
    runtime.on_downstream_lowstate(fresh_lowstate, now=clock.now())
    sleeps = []

    def sleep(_seconds):
        if runtime.has_first_lowcmd:
            runtime.request_stop("operator signal")
            return
        clock.advance(301.0)
        runtime.on_downstream_lowstate(fresh_lowstate, now=clock.now())
        sleeps.append(clock.now())
        if len(sleeps) == 2:
            runtime.on_lowcmd(sample_lowcmd, now=clock.now())

    monkeypatch.setattr(cli, "time", SimpleNamespace(monotonic=clock.now, sleep=sleep))
    monkeypatch.setattr(relay_runtime, "time", SimpleNamespace(monotonic=clock.now))
    args = SimpleNamespace(config=config_path, runtime_xml=xml, mode="relay",
                           tow3_ip=None, ready_file=ready, mock_tow3=False)
    assert cli.worker_main(args) == 0
    assert ready.read_text() == "active\n"
    assert len(runtime.bridge.upstream_lowstate_writes) == 3
    assert runtime.stop_reason == "operator signal"
