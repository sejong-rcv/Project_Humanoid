from igris_ik.realtime.vr_teleop import Clutch


def test_start_requires_release_and_fault_never_auto_resumes():
    clutch = Clutch()
    assert clutch.update(True) == "hold"
    assert clutch.update(False) == "hold"
    assert clutch.update(True) == "start"
    assert clutch.update(True) == "follow"
    clutch.trip()
    assert clutch.update(True) == "hold"
    assert clutch.update(False) == "hold"
    assert clutch.update(True) == "start"
    assert clutch.update(True, stop=True) == "hold"
    assert clutch.update(True) == "hold"
    assert clutch.update(None) == "hold"
