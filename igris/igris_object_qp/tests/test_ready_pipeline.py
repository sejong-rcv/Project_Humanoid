import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from igris_object_qp.ready_pipeline import run
from igris_object_qp.ready_sequence import Recorder


def state(t):
    q=[0.]*31;q[15]=q[22]=t*.1
    return dict(joint_q=q,joint_dq=[0.]*31,ages_s={'lowstate':0.},received_monotonic_s=t)


def capture(folder,side):
    r=Recorder(side)
    r.start(state(0.),namespace='fixture',domain=0)
    for t in (.1,.2,.3):r.feed(state(t))
    return r.save(folder,now=.3)


def args(tmp_path,**kw):
    return SimpleNamespace(**(dict(session=tmp_path/'session',left=None,right=None,
        dds_xml=tmp_path/'dds.xml',namespace='fixture',domain=0,rate_hz=100.,
        port=8131,headless=False,left_start=0.,right_start=0.)|kw))


def fake_launch(calls,fail_right=False,close_gui=False):
    def launch(cmd,check):
        assert check
        calls.append(cmd)
        module=cmd[2]
        def option(name):return cmd[cmd.index(name)+1]
        if module=='igris_object_qp.ready_sequence':
            assert '--once' in cmd
            if fail_right and option('--side')=='right':
                raise subprocess.CalledProcessError(1,cmd)
            capture(Path(option('--output')),option('--side'))
        elif module=='igris_object_qp.ready_alignment_preview':
            if close_gui:return
            from igris_object_qp.ready_alignment import Alignment
            from igris_object_qp.ready_conversion import convert_file
            from igris_object_qp.simulator_ipc import write_packet
            sources={s:Path(option('--'+s)) for s in ('left','right')}
            a=Alignment(*(json.loads(p.read_text()) for p in sources.values()))
            merged=a.save(option('--output'),sources)
            ready,report=convert_file(merged)
            write_packet(option('--result-json'),dict(merged=str(merged),ready=str(ready),report=str(report)))
        else:raise AssertionError('Unexpected process: '+module)
    return launch


def test_full_pipeline_and_completed_resume_no_recapture(tmp_path):
    a=args(tmp_path);calls=[]
    result=run(a,launch=fake_launch(calls))
    assert result['status']=='COMPLETED' and not result['robot_commands_sent']
    assert len(calls)==3
    original={p:p.read_bytes() for p in a.session.rglob('*.json')}
    run(a,launch=lambda *a,**kw:pytest.fail('Should not launch on completed resume'))
    assert all(p.read_bytes()==b for p,b in original.items())
    ready=json.loads(Path(result['outputs']['ready']['path']).read_text())
    assert ready['replay_velocity_limit_rad_s']==1.


def test_capture_failure_resumes_at_missing_arm(tmp_path):
    a=args(tmp_path);calls=[]
    with pytest.raises(subprocess.CalledProcessError):run(a,launch=fake_launch(calls,fail_right=True))
    manifest=json.loads((a.session/'session.json').read_text())
    left=Path(manifest['inputs']['left']['path']);before=left.read_bytes()
    calls=[]
    assert run(a,launch=fake_launch(calls))['status']=='COMPLETED'
    assert len(calls)==2 and calls[0][calls[0].index('--side')+1]=='right'
    assert left.read_bytes()==before


def test_gui_close_is_pending_not_success(tmp_path):
    a=args(tmp_path)
    assert run(a,launch=fake_launch([],close_gui=True))['status']=='WAITING_ALIGNMENT'
    assert run(a,launch=fake_launch([]))['status']=='COMPLETED'


def test_headless_existing_recordings_and_changed_input_rejected(tmp_path):
    left=capture(tmp_path/'source','left');right=capture(tmp_path/'source','right')
    a=args(tmp_path,left=left,right=right,headless=True,left_start=.1,right_start=.2)
    result=run(a,launch=lambda *a,**kw:pytest.fail('Headless must not launch'))
    merged=json.loads(Path(result['outputs']['merged']['path']).read_text())
    assert merged['start_times_s']=={'left':.1,'right':.2}
    left.write_text(left.read_text()+'\n')
    with pytest.raises(ValueError,match='File changed'):run(a)


def test_headless_missing_input_never_starts_capture(tmp_path):
    with pytest.raises(ValueError,match='requires saved'):
        run(args(tmp_path,headless=True),launch=lambda *a,**kw:pytest.fail('No DDS'))


def test_failed_conversion_keeps_raw_and_merged(tmp_path):
    left=capture(tmp_path/'source','left');right=capture(tmp_path/'source','right')
    data=json.loads(right.read_text())
    for sample in data['samples']:sample['q'][3]=-3.  # Too far below elbow limit.
    right.write_text(json.dumps(data))
    a=args(tmp_path,left=left,right=right,headless=True)
    with pytest.raises(ValueError,match='correction'):run(a)
    manifest=json.loads((a.session/'session.json').read_text())
    assert manifest['status']=='FAILED' and Path(manifest['last_merged']).is_file()
    assert left.is_file() and right.is_file() and 'outputs' not in manifest


def test_capture_once_stops_after_one_saved_sequence(tmp_path,monkeypatch):
    import igris_object_qp.ready_sequence as module
    readers=[]
    class Reader:
        error=None
        def __init__(self,recorder):self.recorder=recorder;readers.append(self)
        def start(self,*a):pass
        def snapshot(self):return state(0.)
        def close(self):self.closed=True
    count=0
    def enter(prompt):
        nonlocal count
        count+=1
        if count==2:readers[0].recorder.feed(state(.1))
        assert count<=2
        return ''
    xml=tmp_path/'dds.xml';xml.write_text('<CycloneDDS/>')
    monkeypatch.setattr(module,'SequenceReader',Reader)
    monkeypatch.setattr('builtins.input',enter)
    module.main(['--side','left','--once','--dds-xml',str(xml),'--output',str(tmp_path)])
    assert len(list((tmp_path/'left').glob('*.json')))==1 and readers[0].closed


@pytest.mark.skipif(os.environ.get('IGRIS_VISER_SMOKE')!='1',reason='Opt-in localhost Viser smoke')
def test_real_viser_conversion_receipt_and_clean_exit(tmp_path,monkeypatch):
    from queue import SimpleQueue
    from igris_object_qp import ready_alignment_preview as editor
    from igris_object_qp.ready_sequence import SequenceReader
    left=capture(tmp_path/'raw','left');right=capture(tmp_path/'raw','right')
    queue=SimpleQueue();queue.put('convert')
    monkeypatch.setattr(editor,'SimpleQueue',lambda:queue)
    monkeypatch.setattr(SequenceReader,'start',lambda *a:pytest.fail('Offline GUI opened DDS'))
    receipt=tmp_path/'result.json'
    editor.main(['--left',str(left),'--right',str(right),'--port','0',
                 '--output',str(tmp_path/'merged'),'--result-json',str(receipt),'--exit-after-convert'])
    paths=json.loads(receipt.read_text())
    assert all(Path(paths[key]).is_file() for key in ('merged','ready','report'))
