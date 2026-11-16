from types import SimpleNamespace
from igris_object_qp.workflow import WorkflowButtons


def sample(ms,pressed=()):
    return SimpleNamespace(received_ns=ms*1_000_000,buttons=tuple(int(i in pressed) for i in range(8)))


def gate():
    d=WorkflowButtons()
    d.consume(sample(1000),'READY');d.consume(sample(1100),'READY')
    return d


def test_short_noise_rejected_then_stable_start_once():
    d=gate()
    assert d.consume(sample(1110,[4]),'READY')==[]
    assert d.consume(sample(1140),'READY')==[]
    assert d.consume(sample(1150,[4]),'READY')==[]
    assert d.consume(sample(1199,[4]),'READY')==[]
    assert d.consume(sample(1200,[4]),'READY')==['a_start']
    assert d.consume(sample(1210,[4]),'TOW3')==[]
    assert d.consume(sample(1220),'TOW3')==[]
    assert d.consume(sample(1230,[4]),'TOW3')==[]


def test_release_100ms_then_pause_immediate_and_resume_delayed():
    d=gate()
    assert d.consume(sample(1110,[4]),'TOW3')==['a_pause']
    assert d.consume(sample(1120),'PAUSED')==[]
    assert d.consume(sample(1219),'PAUSED')==[]
    assert d.consume(sample(1220),'PAUSED')==[]
    assert d.consume(sample(1230,[4]),'PAUSED')==[]
    assert d.consume(sample(1280,[4]),'PAUSED')==['a_resume']


def test_reconnect_with_button_held_does_not_fire():
    d=gate()
    assert d.consume(sample(2100,[4]),'TOW3')==[]
    assert d.consume(sample(2150,[4]),'TOW3')==[]
    d.consume(sample(2160),'TOW3');d.consume(sample(2260),'TOW3')
    assert d.consume(sample(2270,[4]),'TOW3')==['a_pause']


def test_right_a_and_queued_intent_do_not_change_meaning():
    d=gate()
    assert d.consume(sample(1110,[6]),'TOW3')==[]
    assert d.consume(sample(1160,[6]),'TOW3')==['object']
    d=gate()
    d.consume(sample(1110,[4]),'READY')
    assert d.consume(sample(1160,[4]),'TOW3')==['a_start']


def test_left_a_is_not_application_toggle():
    d=gate()
    assert d.consume(sample(1110,[2]),'READY')==[]
    assert d.consume(sample(1160,[2]),'READY')==[]

def test_integrated_operator_panel_does_not_route_right_a_to_qp():
    d=WorkflowButtons(allow_object_entry=False)
    d.consume(sample(1000),'TOW3')
    d.consume(sample(1100),'TOW3')
    assert d.consume(sample(1110,[6]),'TOW3')==[]
    assert d.consume(sample(1160,[6]),'TOW3')==[]
    d=WorkflowButtons()
    d.consume(sample(1200),'TOW3')
    assert d.consume(sample(1210,[2]),'READY')==[]
