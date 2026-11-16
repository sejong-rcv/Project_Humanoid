from types import SimpleNamespace
from igris_object_qp.real_tow3_buttons import RealTow3Buttons
from igris_object_qp.workflow import WorkflowInput
import pytest


def sample(ms, pressed=False, left_a=False):
    return SimpleNamespace(received_ns=ms*1_000_000,
        buttons=(0,0,int(left_a),0,int(pressed),0,0,0))


@pytest.mark.parametrize('index,action',[(0,'ready'),(1,'arm_hold'),(5,'tow3')])
def test_integrated_buttons_debounced(index,action):
    d=RealTow3Buttons();d.set_active(True)
    for ms in (1000,1100):d.consume(sample(ms))
    buttons=tuple(int(i==index) for i in range(8))
    for ms in (1110,1160,1170):
        d.consume(SimpleNamespace(received_ns=ms*1_000_000,buttons=buttons))
    assert d.actions.get()==(action,1160000000)
    assert d.actions.empty()


def test_enable_pause_resume_once_per_released_press():
    d=RealTow3Buttons();d.set_active(True)
    for ms in (1000,1100):d.consume(sample(ms))
    d.consume(sample(1110,True));assert d.events.empty()
    d.consume(sample(1160,True));assert d.events.get()==(True,1160000000)
    d.consume(sample(1170,True));assert d.events.empty()
    for ms in (1180,1280):d.consume(sample(ms))
    d.consume(sample(1290,True));assert d.events.get()==(False,1290000000)
    for ms in (1300,1400):d.consume(sample(ms))
    d.consume(sample(1410,True));d.consume(sample(1460,True))
    assert d.events.get()==(True,1460000000)


def test_inactive_and_held_at_activation_or_reconnect_ignored():
    d=RealTow3Buttons()
    for ms in (1000,1100,1200):d.consume(sample(ms,True))
    d.set_active(True)
    for ms in (1300,1400,1500):d.consume(sample(ms,True))
    assert d.events.empty()
    for ms in (1510,1610):d.consume(sample(ms))
    for ms in (2200,2250):d.consume(sample(ms,True))
    assert d.events.empty()


def test_dds_ingress_independent_of_preview_home():
    ingress=WorkflowInput();d=RealTow3Buttons();ingress.real_buttons=d
    d.set_active(True)
    for ms,pressed in ((1000,False),(1100,False),(1110,True),(1160,True)):
        ingress.receive(sample(ms,pressed))
    assert ingress.state=='HOME'
    assert d.events.get()==(True,1160000000)


def test_right_c_toggles_app_and_left_a_does_not():
    d=RealTow3Buttons();d.set_active(True)
    for ms in (1000,1100):d.consume(sample(ms))
    for ms in (1110,1160,1170):d.consume(sample(ms,pressed=True))
    assert d.events.get()==(True,1160000000)
    assert d.actions.empty() and d.events.empty()
    d.set_enabled(False)
    for ms in (1200,1300):d.consume(sample(ms,left_a=True))
    assert d.events.empty() and d.actions.empty()


def test_right_a_is_unassigned():
    d=RealTow3Buttons();d.set_active(True)
    for ms in (1000,1100):d.consume(sample(ms))
    pressed=tuple(int(i==6) for i in range(8))
    for ms in (1110,1160,1170):
        d.consume(SimpleNamespace(received_ns=ms*1_000_000,buttons=pressed))
    assert d.actions.empty() and d.events.empty()


def test_unmapped_and_manufacturer_buttons_are_visible_but_inert():
    records=[];d=RealTow3Buttons(observer=lambda event,**fields:records.append((event,fields)))
    d.set_active(True);d.consume(sample(1000));d.consume(sample(1100))
    pressed=tuple(int(i in (2,6)) for i in range(8))
    d.consume(SimpleNamespace(received_ns=1110_000_000,buttons=pressed))
    edge=next(fields for event,fields in records if event=='raw_edge' and fields['rising']==[2,6])
    assert edge['buttons']=={str(i):i in (2,6) for i in range(8)}
    assert edge['rising_roles']=={'2':'manufacturer_waist_imu_reset','6':'unmapped_right_a'}
    assert d.actions.empty() and d.events.empty()


def test_observer_reports_gate_reasons_without_changing_outputs():
    records=[];d=RealTow3Buttons(observer=lambda event,**fields:records.append((event,fields)))
    d.consume(sample(900))
    d.consume(sample(1000,True))
    assert any(event=='gate_rejected' and fields['reason']=='inactive'
               for event,fields in records)
    d.set_active(True)
    d.consume(sample(1100));d.consume(sample(1150,True))
    assert any(event=='gate_rejected' and fields['reason']=='unarmed'
               for event,fields in records)
    d.consume(sample(1160));d.consume(sample(1260))
    d.consume(sample(1270,True));d.consume(sample(1290))
    assert any(event=='gate_rejected' and fields['reason']=='short_pulse'
               for event,fields in records)
    d.consume(sample(1400));d.consume(sample(1410,True));d.consume(sample(1460,True))
    assert d.events.get()==(True,1460000000)
    assert any(event=='gate_accepted' and fields['action']=='enable'
               for event,fields in records)
    d.consume(sample(2000,True))
    assert any(event=='gate_reset' and fields['reason']=='sample_gap'
               for event,fields in records)


def test_observer_failure_is_fail_open():
    d=RealTow3Buttons(observer=lambda *args,**kwargs:(_ for _ in ()).throw(OSError('full')))
    d.set_active(True)
    for ms,pressed in ((1000,False),(1100,False),(1110,True),(1160,True)):
        d.consume(sample(ms,pressed))
    assert d.events.get()==(True,1160000000)
