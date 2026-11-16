"""Deterministic callback/reader interleavings; no robot connection."""
import os

import pytest
from igris_core.transport.base import DdsBackendBase


def test_lowstate_warning_policy_preserves_freshness_and_other_guards(caplog):
    from types import SimpleNamespace
    from igris_core.core.robot import _require_safe
    backend = DdsBackendBase(lowstate_stale_policy='warn',
                            robotstate_stale_after_s=2., status_stale_after_s=2.,
                            status_url='ws://unused.invalid')
    backend.clock = lambda: 100.
    backend._low = SimpleNamespace(joint_state=[SimpleNamespace(q=0., dq=0.) for _ in range(31)])
    backend._low_at = 100. - .293294
    backend._robot_at = 100. - .392969
    backend._web_at = 100. - .295645
    state = backend.snapshot()
    assert state['fresh'] is False
    assert state['lowstate_stale_warning_only'] is True
    assert 'LowState stale' in state['telemetry_warning']
    backend.snapshot()
    assert len([r for r in caplog.records if 'LowState stale' in r.message]) == 1
    # Freshness is waived, not REAL/environment/torque checks.
    with pytest.raises(RuntimeError, match='REAL robot telemetry required'):
        _require_safe(state)
    backend._web_at = 97.
    assert not backend.snapshot()['lowstate_stale_warning_only']
    backend._web_at = 100.
    backend._low_at = 97.9
    assert not backend.snapshot()['lowstate_stale_warning_only']
    backend._low_at = None
    assert not backend.snapshot()['lowstate_stale_warning_only']
    backend._low_at = 99.
    backend._low.joint_state[0].q = float('nan')
    assert not backend.snapshot()['lowstate_stale_warning_only']


def test_lowstate_warning_policy_validation():
    with pytest.raises(ValueError, match='lowstate_stale_policy'):
        DdsBackendBase(lowstate_stale_policy='ignore')


class OnAcquire:
    def __init__(self, callback):
        self.callback = callback

    def __enter__(self):
        self.callback()

    def __exit__(self, *args):
        pass


@pytest.mark.parametrize('reader', ['snapshot', '_transport_fresh'])
def test_slow_robotstate_keeps_lowstate_deadline(reader):
    backend = DdsBackendBase(status_url='ws://unused.invalid',
                            robotstate_stale_after_s=2., status_stale_after_s=2.)
    backend.clock = lambda: 100.
    backend._web = {}
    backend._low_at = 100. - 0.00023192004300653934
    backend._robot_at = 100. - 0.25262898998335004
    backend._web_at = 100. - 0.011116226902231574

    def fresh():
        result = getattr(backend, reader)()
        return result['fresh'] if reader == 'snapshot' else result

    assert fresh()  # Reported failure: fresh joints with a 253 ms mode packet.
    for age in (.5, 1.5, 2.):
        backend._robot_at = 100. - age
        assert fresh()
    for stamp in (97.99, 100.001, None):
        backend._robot_at = stamp
        assert not fresh()
    backend._robot_at = 99.5
    backend._low_at = 99.749
    assert not fresh()
    backend._low_at = 100.
    backend._web_at = 97.99
    assert not fresh()


@pytest.mark.parametrize('value', [0, -1, float('nan'), float('inf')])
def test_robotstate_timeout_must_be_positive_and_finite(value):
    with pytest.raises(ValueError, match='robotstate_stale_after_s'):
        DdsBackendBase(robotstate_stale_after_s=value)


def test_cyclonedds_xml_path_with_spaces_is_not_percent_escaped(tmp_path, monkeypatch):
    directory = tmp_path / "Robot Agent"
    directory.mkdir()
    xml = directory / "cyclonedds.xml"
    xml.write_text("<CycloneDDS/>\n", encoding="utf-8")
    monkeypatch.delenv("CYCLONEDDS_URI", raising=False)

    DdsBackendBase(cyclonedds_xml=xml)._prepare_environment()

    assert os.environ["CYCLONEDDS_URI"] == f"file://{xml.resolve()}"
    assert "%20" not in os.environ["CYCLONEDDS_URI"]


@pytest.mark.parametrize('reader', ['snapshot', '_transport_fresh'])
def test_web_2hz_tolerance_does_not_relax_dds(reader):
    backend = DdsBackendBase(status_url='ws://unused.invalid', status_stale_after_s=2.)
    backend.clock = lambda: 100.
    backend._web = {}
    backend._low_at = backend._robot_at = 100.
    def fresh():
        result = getattr(backend, reader)()
        return result['fresh'] if reader == 'snapshot' else result
    for age in (.5, 1.5, 2.):
        backend._web_at = 100.-age
        assert fresh()
    backend._web_at = 97.99
    assert not fresh()
    backend._web_at = 99.5
    backend._low_at = 99.749
    assert not fresh()
    backend._low_at = 100.
    backend._robot_at = 99.749
    assert not fresh()


@pytest.mark.parametrize("reader", ["snapshot", "_transport_fresh"])
@pytest.mark.parametrize("stream", ["_low_at", "_robot_at", "_web_at"])
def test_callback_before_lock_does_not_make_fresh_data_negative(reader, stream):
    backend = DdsBackendBase(status_url="ws://unused.invalid")
    now = [100.0]
    backend.clock = lambda: now[0]
    backend._low_at = backend._robot_at = backend._web_at = 99.999
    backend._web = {}

    def callback():
        now[0] = 100.001
        setattr(backend, stream, now[0])

    backend._lock = OnAcquire(callback)
    result = getattr(backend, reader)()
    if reader == "snapshot":
        assert result["fresh"] is True
        assert all(age >= 0 for age in result["ages_s"].values())
    else:
        assert result is True


@pytest.mark.parametrize("reader", ["snapshot", "_transport_fresh"])
@pytest.mark.parametrize("stamp", [99.749, 100.001, None])
@pytest.mark.parametrize("stream", ["_low_at", "_robot_at", "_web_at"])
def test_stale_future_and_missing_data_still_rejected(reader, stamp, stream):
    backend = DdsBackendBase(status_url="ws://unused.invalid")
    backend.clock = lambda: 100.0
    backend._low_at = backend._robot_at = backend._web_at = 100.0
    backend._web = {}
    setattr(backend, stream, stamp)
    result = getattr(backend, reader)()
    assert (result["fresh"] if reader == "snapshot" else result) is False


@pytest.mark.parametrize("reader", ["snapshot", "_transport_fresh"])
def test_lock_wait_counts_toward_real_staleness(reader):
    backend = DdsBackendBase()
    now = [100.0]
    backend.clock = lambda: now[0]
    backend._low_at = backend._robot_at = 100.0
    backend._lock = OnAcquire(lambda: now.__setitem__(0, 100.251))
    result = getattr(backend, reader)()
    assert (result["fresh"] if reader == "snapshot" else result) is False
