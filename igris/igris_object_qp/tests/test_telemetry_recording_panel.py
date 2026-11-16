import json
import time
from types import SimpleNamespace
from igris_object_qp.telemetry_recording_panel import (
    TelemetryRecording, TelemetryRecordingPanel, _record_worker)
from test_operator_layout import Gui


def test_buttons_do_not_autostart_and_stop_is_recording_only(tmp_path):
    gui=Gui();panel=TelemetryRecordingPanel(SimpleNamespace(gui=gui),'profile','xml',tmp_path)
    assert panel.session.process is None and not list(tmp_path.iterdir())
    calls=[]
    panel.session.start=lambda:calls.append('start')
    panel.session.stop=lambda:calls.append('stop')
    panel.start_button.callback(None)
    assert not calls  # UI callback only queues work.
    panel.update(1.)
    panel.stop_button.callback(None);panel.update(2.)
    assert calls==['start','stop']


def test_mock_cannot_start_hardware_recording(tmp_path):
    panel=TelemetryRecordingPanel(SimpleNamespace(gui=Gui()),'profile','xml',tmp_path,mock=True)
    panel.start_button.callback(None);panel.update(1.)
    assert panel.session.process is None and 'MOCK' in panel.error


def test_worker_is_read_only_and_stops_without_control_calls(tmp_path,monkeypatch):
    import igris_core
    import igris_object_qp.telemetry_recording_panel as module
    calls=[]
    (tmp_path/'heartbeat.json').write_text(json.dumps({'at':time.monotonic()}))
    class ReaderRobot:
        def __init__(self,**kwargs):
            assert kwargs['record_path']==str(tmp_path/'robot_telemetry.jsonl')
            calls.append('construct')
        def __enter__(self):calls.append('subscribe');return self
        def status(self):calls.append('snapshot');return {'ages_s':{'lowstate':.01}}
        def recording_health(self):return {'written':1,'dropped_queue_full':0}
        def __exit__(self,*args):calls.append('close')
    monkeypatch.setattr(igris_core,'Robot',ReaderRobot)
    monkeypatch.setattr(module.time,'sleep',lambda _: (tmp_path/'stop').touch())
    _record_worker(tmp_path,'profile','xml')
    assert calls==['construct','subscribe','snapshot','close']
    assert json.loads((tmp_path/'status.json').read_text())['status']=='SAVED'


def test_stop_does_not_touch_controller_and_abnormal_exit_is_visible(tmp_path):
    session=TelemetryRecording('profile','xml',tmp_path)
    session.directory=tmp_path
    alive=[True]
    session.process=SimpleNamespace(is_alive=lambda:alive[0],exitcode=1)
    session.stop()
    assert (tmp_path/'stop').exists() and session.snapshot()['status']=='SAVING'
    alive[0]=False
    assert session.snapshot()['status']=='ERROR'


def test_recording_io_failure_does_not_abort_gui_update(tmp_path):
    panel=TelemetryRecordingPanel(SimpleNamespace(gui=Gui()),'profile','xml',tmp_path)
    def failed():raise OSError('disk unavailable')
    panel.session.snapshot=failed;panel.update(1.)
    assert 'disk unavailable' in panel.status.value
