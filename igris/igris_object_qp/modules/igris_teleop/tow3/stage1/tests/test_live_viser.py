from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from tow3.transport.masterarm import (
    MasterArmSample,
    TOW3_TYPE_NAME,
    _load_idl_types,
    _to_sample,
    dds_environment,
)


SCRIPT = Path(__file__).resolve().parents[1] / "live_viser.py"


def _module():
    spec = importlib.util.spec_from_file_location("stage1_tow3_live_viser", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _message(sequence: int, *, q: list[float] | None = None, buttons=None):
    values = list(np.linspace(-0.3, 0.3, 31) if q is None else q)
    joy_buttons = [0] * 8 if buttons is None else buttons
    return SimpleNamespace(
        header=SimpleNamespace(seq=sequence),
        joint_state=[SimpleNamespace(q=value) for value in values],
        joy_state=SimpleNamespace(axes=[0.0] * 6, buttons=joy_buttons),
    )


def test_typed_masterarm_message_keeps_the_full_q31() -> None:
    sample = _to_sample(_message(17))

    assert isinstance(sample, MasterArmSample)
    assert sample.sequence == 17
    assert sample.received_ns > 0
    assert not sample.right_a_pressed
    np.testing.assert_allclose(sample.q31, np.linspace(-0.3, 0.3, 31))


def test_masterarm_type_uses_the_idlc_namespace_and_final_contract() -> None:
    masterarm = _load_idl_types().MasterArmState

    assert masterarm.__idl_typename__ == "igris_c.msg.dds.MasterArmState"
    assert masterarm.__idl_typename__.replace(".", "::") == TOW3_TYPE_NAME
    assert masterarm.__idl_annotations__ == {
        "autoid": "sequential",
        "extensibility": "final",
    }


def test_typed_masterarm_message_rejects_bad_joint_payload() -> None:
    with pytest.raises(ValueError, match="31 finite"):
        _to_sample(_message(4, q=[0.0] * 30))


def test_latest_sample_rejects_duplicate_and_out_of_order_sequences() -> None:
    module = _module()
    latest = module.LatestSample()
    newer = _to_sample(_message(9))
    older = _to_sample(_message(8))

    assert latest.put(newer)
    assert not latest.put(newer)
    assert not latest.put(older)

    sample, received, invalid, out_of_order, error = latest.snapshot()
    assert sample is newer
    assert received == 1
    assert invalid == 0
    assert out_of_order == 2
    assert error == ""


def test_right_a_rising_edge_is_latched() -> None:
    module = _module()
    latest = module.LatestSample()
    released = _to_sample(_message(1))
    pressed = _to_sample(_message(2, buttons=[0, 0, 0, 0, 0, 0, 1, 0]))
    released_again = _to_sample(_message(3))

    latest.put(released)
    latest.put(pressed)
    latest.put(released_again)

    assert latest.consume_right_a_capture() is pressed
    assert latest.consume_right_a_capture() is None


def test_unarmed_preview_follows_tow_one_to_one_except_fixed_waist() -> None:
    module = _module()
    waist_anchor = np.asarray([0.11, -0.22, 0.33])
    tow = np.linspace(-0.7, 0.8, 31)

    output = module.fixed_waist_tow_follow(tow, waist_anchor)

    np.testing.assert_array_equal(output[:3], waist_anchor)
    np.testing.assert_array_equal(output[3:], tow[3:])


def test_rejected_tracker_candidate_keeps_the_last_accepted_output() -> None:
    module = _module()
    held = np.zeros(31)
    candidate = np.linspace(-0.4, 0.4, 31)
    result = SimpleNamespace(
        valid_update=False,
        configuration=SimpleNamespace(q_sdk=held),
        candidate_configuration=SimpleNamespace(q_sdk=candidate),
    )

    np.testing.assert_array_equal(module.visualized_tracker_configuration(result), held)


def test_default_dds_config_and_environment_pin_tow3_peer() -> None:
    module = _module()
    root = ET.parse(module.DEFAULT_DDS_XML).getroot()
    peers = [node.attrib["Address"] for node in root.findall(".//Peer")]
    interfaces = [node.attrib["name"] for node in root.findall(".//NetworkInterface")]

    assert peers == ["192.168.99.23"]
    assert interfaces == ["enx00051bc1636f"]
    assert root.findtext(".//AllowMulticast") == "spdp"
    environment = dds_environment(
        module.DEFAULT_DDS_XML,
        {"KEEP_ME": "yes", "CYCLONEDDS_URI": "file:///wrong.xml"},
    )
    assert environment["KEEP_ME"] == "yes"
    assert environment["CYCLONEDDS_URI"] == module.DEFAULT_DDS_XML.resolve().as_uri()
