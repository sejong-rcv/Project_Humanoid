from types import SimpleNamespace

import pytest

from tow3_relay.mode_control import request_mode


class FakeFactory:
    def __init__(self):
        self.calls = []

    def Init(self, domain_id, namespace):
        self.calls.append(("Init", domain_id, namespace))

    def Release(self):
        self.calls.append(("Release",))


class FakeClient:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def Init(self):
        self.calls.append(("Init",))

    def SetTimeout(self, timeout):
        self.calls.append(("SetTimeout", timeout))

    def SendControlModeCommand(self, mode, preset, cyclic, timeout_ms):
        self.calls.append(("SendControlModeCommand", mode, preset, cyclic, timeout_ms))
        return self.response


def _sdk(success=True, message="LOW_LEVEL_WALKMODE_ON accepted"):
    response = SimpleNamespace(success=lambda: success, message=lambda: message)
    factory = FakeFactory()
    client = FakeClient(response)
    enum = SimpleNamespace(CONTROL_MODE_CMD_LOW_LEVEL_WALKMODE_ON=6)
    channel = SimpleNamespace(Instance=lambda: factory)
    return SimpleNamespace(
        ChannelFactory=channel,
        IgrisC_Client=lambda: client,
        ControlModeCommandType=enum,
    ), factory, client


def test_low_walk_uses_exact_enum_and_requires_acceptance():
    sdk, factory, client = _sdk()

    message = request_mode(
        42, "igris_c_IG17_sim", "low-walk", sdk_module=sdk, discovery_delay=0,
    )

    assert message == "LOW_LEVEL_WALKMODE_ON accepted"
    assert client.calls[-1] == ("SendControlModeCommand", 6, "", False, 5000)
    assert factory.calls == [("Init", 42, "igris_c_IG17_sim"), ("Release",)]


def test_low_walk_rejection_is_an_error():
    sdk, factory, _client = _sdk(False, "mode rejected")

    with pytest.raises(RuntimeError, match="mode rejected"):
        request_mode(
            42, "igris_c_IG17_sim", "low-walk", sdk_module=sdk, discovery_delay=0,
        )

    assert factory.calls[-1] == ("Release",)
