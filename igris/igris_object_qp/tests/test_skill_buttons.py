from types import SimpleNamespace
from igris_object_qp.skill_buttons import SkillButtons, can_replay_saved
from igris_object_qp.skill_recording import Capture


def s(t,*pressed):
    return SimpleNamespace(received_ns=int(t*1e9),buttons=tuple(int(i in pressed) for i in range(8)))


def test_edges_and_hold():
    b=SkillButtons(0)
    assert b.consume(s(1))==[]
    assert b.consume(s(1.01,2))==['live']
    assert b.consume(s(1.02,2))==[]
    assert b.consume(s(1.03,1))==['record_toggle']
    assert b.consume(s(1.04))==[]
    assert b.consume(s(1.05,1))==['record_toggle']
    assert b.consume(s(1.06,0))==['save']
    assert b.consume(s(1.07,6))==['replay_saved']


def test_startup_reconnect_and_duplicate():
    b=SkillButtons()
    assert b.consume(s(1,1))==[]
    assert b.consume(s(1))==[]
    assert b.consume(s(3,1))==[]
    assert b.consume(s(3.01))==[]
    assert b.consume(s(3.02,0))==[]


def test_replay_only_saved_current_take():
    c=Capture()
    assert not can_replay_saved(c,None)
    assert can_replay_saved(c,{'samples':[]})
    c.active=True
    assert not can_replay_saved(c,{})
    c.active=False; c.rows=[{}]
    assert not can_replay_saved(c,{})
