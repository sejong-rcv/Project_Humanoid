"""No DDS, robot connection, mode change, or real subprocess in these tests."""
from pathlib import Path
from types import SimpleNamespace
import json

import pytest

from igris_object_qp.console_session import ConsoleSession
from igris_object_qp.tow_load_panel import TowLoadPanel, status_view
from igris_object_qp.tow_load_governor import (
    default_console_config, governor_from_environment, write_session_config, report_governor)


CONFIG=dict(enabled=True,settings=dict(onset_nm=6.,full_nm=7.5,release_nm=5.))


def session(tmp_path):
    return ConsoleSession(Path(__file__).parents[1]/'config/ig17.hoist_object_qp.toml','xml',tmp_path,{})


def test_default_on_explicit_configuration_both_modes_and_busy_lock(tmp_path):
    s=session(tmp_path)
    assert s.hoist.load_governor_config==s.walk.load_governor_config==default_console_config()
    assert s.hoist.load_governor_config['enabled'] is True
    settings=s.hoist.load_governor_config['settings']
    assert (settings['onset_nm'],settings['full_nm'],settings['release_nm'])==(4.8,5.6,4.0)
    assert settings['prediction_enabled'] is False
    assert settings is not s.walk.load_governor_config['settings']
    assert settings is not session(tmp_path).hoist.load_governor_config['settings']
    s.configure_load_governor(CONFIG)
    assert s.hoist.load_governor_config==s.walk.load_governor_config
    assert s.hoist.load_governor_config is not s.walk.load_governor_config
    s.walk.process=SimpleNamespace(is_alive=lambda:True)
    with pytest.raises(RuntimeError):s.configure_load_governor({'enabled':False})
    assert s.walk.load_governor_config['enabled']
    s.walk.process=None
    with pytest.raises(ValueError):s.configure_load_governor(dict(enabled=True,settings=dict(onset_nm=6.,full_nm=5.,release_nm=4.)))
    assert s.walk.load_governor_config['settings']['full_nm']==7.5
    s.configure_load_governor({'enabled':False})
    assert s.hoist.load_governor_config==s.walk.load_governor_config=={'enabled':False}


@pytest.mark.parametrize('walking',[False,True])
@pytest.mark.parametrize('choice',['default','custom','off'])
def test_start_persists_snapshot_for_child_without_launching_real_process(tmp_path,monkeypatch,walking,choice):
    from test_walk_low_session import packet
    import igris_object_qp.hoist_session as hoist
    s=session(tmp_path)
    if choice!='default':
        s.configure_load_governor(CONFIG if choice=='custom' else {'enabled':False})
    expected=s.hoist.load_governor_config
    s.select_mode('보행 모드' if walking else '호이스트')
    calls=[]
    def process(**kw):
        directory=Path(kw['args'][0])
        def start():
            calls.append(json.loads((directory/'tow_load_filter_config.json').read_text()))
        return SimpleNamespace(start=start,is_alive=lambda:False,join=lambda:None)
    monkeypatch.setattr(hoist.mp,'get_context',lambda _:SimpleNamespace(Process=process))
    p=packet(mode='WALK_LOW' if walking else 'LOW',other_writer=walking)
    p['robot']['input_lowcmd_hz']=0
    s.start_mode(p)
    assert len(calls)==1 and calls[0]==expected
    original=calls[0].copy(); original_directory=s.directory
    s.configure_load_governor({'enabled':False})
    assert json.loads((s.directory/'tow_load_filter_config.json').read_text())==original
    s.start_mode(p)
    assert s.directory!=original_directory and calls[1]=={'enabled':False}
    assert json.loads((original_directory/'tow_load_filter_config.json').read_text())==original


@pytest.mark.parametrize('config',[CONFIG,default_console_config()])
def test_session_off_overrides_environment_and_on_reports_applied_config(tmp_path,monkeypatch,config):
    monkeypatch.setenv('IGRIS_TOW_LOAD_GOVERNOR_CONFIG','/does/not/exist')
    write_session_config(tmp_path,{'enabled':False})
    with governor_from_environment(object(),tmp_path) as governor:
        assert governor is None
    motion=SimpleNamespace(_tow_load_filter=None)
    motion.set_tow_load_filter=lambda g:setattr(motion,'_tow_load_filter',g)
    write_session_config(tmp_path,config)
    with governor_from_environment(motion,tmp_path) as governor:
        assert governor.settings.full_nm==config['settings']['full_nm']
        assert governor.settings.prediction_enabled is False
        report_governor(motion,tmp_path,10.)
        report=json.loads((tmp_path/'tow_load_filter_status.json').read_text())
        assert report['enabled'] and report['settings']['full_nm']==config['settings']['full_nm']
        assert not report['active']  # installed is not the same as filtering
    assert motion._tow_load_filter is None
    report_governor(motion,tmp_path,11.)
    assert not json.loads((tmp_path/'tow_load_filter_status.json').read_text())['enabled']


def test_bad_session_config_does_not_fall_back_to_env(tmp_path,monkeypatch):
    write_session_config(tmp_path,CONFIG)
    monkeypatch.setenv('IGRIS_TOW_LOAD_GOVERNOR_CONFIG',str(tmp_path/'tow_load_filter_config.json'))
    (tmp_path/'tow_load_filter_config.json').write_text('{broken')
    with pytest.raises(ValueError):
        with governor_from_environment(object(),tmp_path):pass


def test_runtime_view_distinguishes_installed_active_hold_stale_ended():
    packet=dict(at=10.,enabled=True,active=True,reason='load_governed',settings=CONFIG['settings'],
                motor_abs_tau_nm=[6.1]*6,motor_scales=[.5]*6,proximal_common_scale=.3)
    view=status_view(packet,running=True,now=10.1)
    assert '억제' in view['status'] and '6.10' in view['left'] and '30%' in view['common']
    assert status_view(dict(packet,active=False),running=True,now=10.1)['left']=='--'
    assert '대기' in status_view(dict(packet,active=False),running=True,now=10.1)['status']
    held=status_view(dict(packet,holding=True,reason='load_unavailable: stale LowState'),running=True,now=10.1)
    assert '목표 유지' in held['status'] and held['left']=='--'
    assert 'OFF' in status_view(dict(packet,enabled=False),running=True,now=10.1)['status']
    for now in (9.,12.,float('nan')):
        stale=status_view(packet,running=True,now=now)
        assert stale['left']=='--' and stale['applied']=='--'
    assert status_view(packet,running=False,now=10.1)['applied']=='--'
    assert '대기' in status_view(None,running=True,now=10.1)['status']


def test_runtime_view_supports_prediction_diagnostics_and_legacy_packets():
    packet=dict(at=10.,enabled=True,active=True,reason='load_governed',settings=CONFIG['settings'],
        motor_abs_tau_nm=[5.9]*6,motor_scales=[.8]*6,raw_motor_scales=[1.]*6,
        predictive_motor_scales=[.8]*6,effective_motor_scales=[.8]*6,
        prediction_forecast_nm=[6.3]*6,prediction_reason='credible_rise',
        prediction_sample_count=5,proximal_common_scale=1.)
    view=status_view(packet,running=True,now=10.1)
    assert '기존 100%' in view['left'] and '예측 80%' in view['left']
    assert '6.30 N·m' in view['left'] and 'credible_rise' in view['common']
    legacy=dict(packet)
    for key in ('raw_motor_scales','predictive_motor_scales','effective_motor_scales',
                'prediction_forecast_nm','prediction_reason','prediction_sample_count'):
        legacy.pop(key,None)
    assert '허용 80%' in status_view(legacy,running=True,now=10.1)['left']


def test_temperature_display_handles_missing_and_stale_data():
    packet=dict(at=10.,enabled=True,active=True,reason='load_governed',settings=CONFIG['settings'],
                motor_abs_tau_nm=[6.1]*6,motor_scales=[.5]*6,proximal_common_scale=.3,
                motor_temperature_c=[41.,42.5,None,0.,float('nan'),'bad'])
    view=status_view(packet,running=True,now=10.1)
    assert 'Yaw: 6.10 N·m / 41.0 °C' in view['left']
    assert '42.5 °C' in view['left'] and 'N/A' in view['left']
    assert '0.0 °C' in view['right'] and view['right'].count('N/A')==2
    assert status_view(packet,running=True,now=12.)['left']=='--'
    assert status_view(packet,running=False,now=10.1)['left']=='--'
    del packet['motor_temperature_c']
    assert status_view(packet,running=True,now=10.1)['left'].count('N/A')==3


class Gui:
    def add_folder(self,*a,**kw):return self
    def __enter__(self):return self
    def __exit__(self,*a):pass
    def add_markdown(self,*a,**kw):pass
    def add_text(self,label,value,**kw):return SimpleNamespace(value=value,**kw)
    add_checkbox=add_text
    def add_button(self,label,**kw):
        handle=SimpleNamespace(**kw)
        handle.on_click=lambda callback:setattr(handle,'click',callback)
        return handle


def test_gui_callback_only_queues_and_applies_with_no_control_start(tmp_path):
    s=session(tmp_path);p=TowLoadPanel(SimpleNamespace(gui=Gui()),s)
    assert s.process is None and s.active.load_governor_config['enabled']
    assert p.enabled.value is True
    assert p.prediction.value is False
    assert (p.onset.value,p.full.value,p.release.value)==('4.8','5.6','4.0')
    p.update()
    assert 'ON | 시작 4.8 / 차단 5.6 / 복원 4.0 N·m | 예측 OFF'==p.configured.value
    assert p.applied.value=='--'
    p.full.value=''
    p.apply.click(None);p.update()
    assert '미반영' in p.pending.value and s.active.load_governor_config==default_console_config()
    p.onset.value='6';p.full.value='7.5';p.release.value='5';p.prediction.value=True
    p.apply.click(None)
    assert s.active.load_governor_config==default_console_config()
    p.update()
    assert s.active.load_governor_config['enabled'] and s.process is None
    assert s.active.load_governor_config['settings']['prediction_enabled'] is True
    assert 'ON' in p.configured.value and p.applied.value=='--'
    s.hoist.process=SimpleNamespace(is_alive=lambda:True)
    p.enabled.value=False;p.apply.click(None);p.update()
    assert p.apply.disabled and p.enabled.disabled and p.prediction.disabled
    assert s.active.load_governor_config['enabled'] and '미반영' in p.pending.value


@pytest.mark.parametrize('enabled',[False,True])
def test_panel_opens_with_current_next_session_settings(tmp_path,enabled):
    s=session(tmp_path)
    s.configure_load_governor(CONFIG if enabled else {'enabled':False})
    p=TowLoadPanel(SimpleNamespace(gui=Gui()),s)
    assert p.enabled.value is enabled
    if enabled:
        assert (p.onset.value,p.full.value,p.release.value)==('6.0','7.5','5.0')
    p.update()
    assert p.applied.value=='--' and s.process is None
    assert p.configured.value.startswith('ON' if enabled else 'OFF')


def test_read_only_panel_stays_disabled():
    p=TowLoadPanel(SimpleNamespace(gui=Gui()),None)
    p.update()
    assert p.apply.disabled and p.enabled.disabled and p.prediction.disabled
