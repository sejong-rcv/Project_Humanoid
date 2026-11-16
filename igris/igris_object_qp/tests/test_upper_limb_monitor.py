from types import SimpleNamespace
from contextlib import contextmanager
import pytest

from igris_object_qp.upper_limb_monitor import monitoring_tables, receive_diagnostics, UpperLimbMonitorPanel


def packet():
    motor_tau=[6.]*31
    motor_tau[19:22]=[-4.,8.,10.]
    motor_tau[26:29]=[-4.,4.,2.]
    return dict(kind='READ_ONLY',at=10.,ipc_age_s=.02,lowstate=dict(ages_s={'lowstate':.04},
        snapshot_ages_s={'lowstate':.02},
        receive_stats=dict(hz=500.,window_s=1.,window_count=500,received_count=2000),
        joint_tau_est=[float(i) for i in range(31)],
        motor_tau_est=motor_tau,
        motor_temperature_c=[float(30+i) for i in range(31)]))


def test_both_arm_axes_order_and_joint_motor_distinction():
    view=monitoring_tables(packet())
    assert '40 ms' in view['status']
    for side,base in [('left',15),('right',22)]:
        lines=view[side].splitlines()
        assert '| **Shoulder** | | | |' in lines
        assert '| **Elbow** | | | |' in lines
        assert '| **Wrist** | | | |' in lines
        assert f'| Pitch | +{base:.2f} | {30+base:.1f} | 10.0 |' in lines
        assert f'| Pitch † | +{base+6:.2f} |' in view[side]
        assert f'| Roll † | +{base+5:.2f} |' in view[side]
        assert f'| Yaw | +{base+4:.2f} |' in view[side]
    # PJS joint tau=21 is NOT divided by 8: two physical motor loads 8/8 and 10/8.
    assert 'F: **100.0** / B: **125.0**' in view['left']
    assert 'F: 50.0 / B: 51.0' in view['left']
    assert '| Yaw | +19.00 | 49.0 | 50.0 |' in view['left']


@pytest.mark.parametrize('key',['joint_tau_est','motor_tau_est','motor_temperature_c'])
def test_optional_sensor_fields_are_independent(key):
    p=packet();del p['lowstate'][key]
    view=monitoring_tables(p)
    assert 'N/A' in view['left']
    if key!='joint_tau_est':assert '+15.00' in view['left']
    if key!='motor_temperature_c':assert '45.0' in view['left']


@pytest.mark.parametrize('bad',[None,float('nan'),float('inf'),-1.,1.1])
@pytest.mark.parametrize('field',['ipc','sensor'])
def test_stale_or_unknown_age_hides_every_numeric_measurement(field,bad):
    p=packet()
    if field=='ipc':p['ipc_age_s']=bad
    else:p['lowstate']['ages_s']['lowstate']=bad
    view=monitoring_tables(p)
    assert '수신 지연' in view['status']
    assert '+15.00' not in view['left'] and '125.0' not in view['left']
    assert view['left'].count('N/A')==25


def test_missing_partial_and_nonfinite_sensor_data():
    p=packet()
    p['lowstate']['motor_temperature_c']=[float('nan')]*31
    p['lowstate']['motor_tau_est']=[True]*21
    p['lowstate']['joint_tau_est']=[float('inf')]*31
    view=monitoring_tables(p)
    assert view['left'].count('N/A')==25
    assert view['right'].count('N/A')==25
    assert 'LowState 없음' in monitoring_tables(None)['status']
    p=packet();p['kind']='MOCK'
    assert monitoring_tables(p)['status'].startswith('MOCK')


def test_panel_only_formats_values_without_control_session():
    class Gui:
        def __init__(self):self.path=[];self.items=[]
        def add(self,kind,label,**kw):
            item=SimpleNamespace(kind=kind,label=label,path=tuple(self.path),**kw)
            self.items.append(item)
            return item
        def add_text(self,label,value,**kw):return self.add('text',label,value=value,**kw)
        def add_markdown(self,content):return self.add('markdown','',content=content)
        def add_uplot(self,data,series,**kw):return self.add('plot',kw['title'],data=data,series=series,options=kw)
        @contextmanager
        def add_folder(self,label,**kw):
            self.add('folder',label,options=kw);self.path.append(label)
            try:yield self
            finally:self.path.pop()
    gui=Gui();panel=UpperLimbMonitorPanel(SimpleNamespace(gui=gui))
    folders=[item for item in gui.items if item.kind=='folder']
    assert [item.label for item in folders]==['최근 30초 · 물리 모터 부하 추세','왼팔','오른팔','수신 상태 / 진단']
    assert folders[-1].options['expand_by_default'] is False
    for handle in (panel.status,panel.receive_rate,panel.sample_age,panel.delivery_age):
        assert handle.path==('수신 상태 / 진단',)
    explanation=next(item for item in gui.items if item.kind=='markdown' and '모니터 전용 수신기' in item.content)
    assert explanation.path==('수신 상태 / 진단',)
    assert all(item.path==('수신 상태 / 진단',) for item in gui.items[gui.items.index(folders[-1])+1:])
    panel.update(packet())
    assert '**125.0**' in panel.left.content
    assert panel.receive_rate.value=='500.0 Hz'
    assert panel.sample_age.value=='20.0 ms'
    assert panel.delivery_age.value=='20.0 ms'
    panel.update(None)
    assert 'N/A' in panel.left.content and '125.0' not in panel.left.content
    assert panel.receive_rate.value==panel.sample_age.value==panel.delivery_age.value=='N/A'


def test_receive_rate_is_independent_of_sample_age_and_gui_delay():
    p=packet()
    p['ipc_age_s']=.099
    p['lowstate']['ages_s']['lowstate']=.1
    p['lowstate']['snapshot_ages_s']['lowstate']=.001
    view=receive_diagnostics(p)
    assert view==dict(rate='500.0 Hz',sample_age='1.0 ms',delivery_age='99.0 ms')
    assert '100 ms' in monitoring_tables(p)['status']


def test_stale_ipc_does_not_present_old_hz_or_tiny_age_as_current():
    p=packet();p['ipc_age_s']=2.
    view=receive_diagnostics(p)
    assert '500' not in view['rate'] and '전달 지연' in view['rate']
    assert 'N/A' in view['sample_age']
    assert '2000.0 ms' in view['delivery_age']


def test_fresh_ipc_can_report_zero_hz_and_old_sensor_value():
    p=packet();p['lowstate']['receive_stats']['hz']=0.
    p['lowstate']['snapshot_ages_s']['lowstate']=2.
    p['lowstate']['ages_s']['lowstate']=2.02
    view=receive_diagnostics(p)
    assert view['rate']=='0.0 Hz'
    assert view['sample_age']=='2000.0 ms'
    assert '수신 지연' in monitoring_tables(p)['status']
    assert '+15.00' not in monitoring_tables(p)['left']


def test_missing_stats_warmup_and_mock_are_not_fabricated_hz():
    p=packet();p['lowstate']['receive_stats']['hz']=None
    assert '집계 중' in receive_diagnostics(p)['rate']
    del p['lowstate']['receive_stats']
    assert '미계측' in receive_diagnostics(p)['rate']
    p['kind']='MOCK'
    assert all('MOCK' in value for value in receive_diagnostics(p).values())


@pytest.mark.parametrize('bad',[None,float('nan'),float('inf'),-1.,True])
def test_invalid_ipc_age_cannot_display_fresh_diagnostics(bad):
    p=packet();p['ipc_age_s']=bad
    assert receive_diagnostics(p)==dict(rate='N/A',sample_age='N/A',delivery_age='N/A')
