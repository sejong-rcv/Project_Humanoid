"""Two real IPC processes and the production client/server; worker is inert."""
import importlib.util
import multiprocessing as mp
import time
from pathlib import Path
from types import SimpleNamespace

from igris_object_qp.record_handoff import RecordHandoff
from igris_object_qp.simulator_ipc import read_packet, write_packet
from test_record_motion import payload

CLIENT_PATH = Path(__file__).resolve().parents[2]/'igris-lerobot/lerobot/src/lerobot/robots/igris_c/record_handoff.py'
spec=importlib.util.spec_from_file_location('record_motion_client',CLIENT_PATH)
client_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(client_module)


def server(root, stop, ready):
    class Session:
        def __init__(self):
            self.root=Path(root);self.pending=None;self.mode='보행 모드'
            self.status='WAIT_TOW3_ENABLE';self.alive=True;self.enables=[]
            directory=self.root/'worker';directory.mkdir()
            self.active=SimpleNamespace(directory=directory,process=SimpleNamespace(is_alive=lambda:self.alive))
        def snapshot(self):return dict(status=self.status)
        def tow3_control(self,enabled):self.enables.append(dict(enabled=enabled,at=time.monotonic()))
        def stop_lowcmd(self):raise AssertionError('successful motion must keep worker')
        def resume_lowcmd(self,*args):raise AssertionError('must not reconnect worker')
    session=Session();bridge=RecordHandoff(session)
    ready.set();seen=set();pending=None
    try:
        while not stop.is_set():
            bridge.poll({},tow_fresh=True)
            command=read_packet(session.active.directory/'record_motion_request.json')
            if command and command['id'] not in seen:
                seen.add(command['id']);pending=command
                session.status='RECORD_MOTION'
                pending['worker_received_at']=time.monotonic()
            if pending and time.monotonic()-pending['worker_received_at']>=.03:
                session.status='WAIT_TOW3_ENABLE'
                write_packet(session.active.directory/'record_motion_status.json',dict(
                    id=pending['id'],lease=pending['lease'],phase='completed',at=time.monotonic(),
                    requested_at=pending['at'],worker_received_at=pending['worker_received_at'],
                    completed_at=time.monotonic(),hardware_executed=False,dds_writes=0))
                pending=None
            stop.wait(.005)
    finally:
        write_packet(Path(root)/'server_result.json',dict(enables=session.enables,requests=len(seen),
                                                       worker_restarts=0,hardware_executed=False))


def run_exchange(root):
    import threading
    context=mp.get_context('spawn')
    stop,ready=context.Event(),context.Event()
    process=context.Process(target=server,args=(str(root),stop,ready));process.start()
    timings=[]
    try:
        assert ready.wait(10)
        for action in ('return_home','pre_pick','post_grasp_place','return_home','pre_pick','post_grasp_place'):
            automatic=action in ('pre_pick','post_grasp_place')
            client=client_module.ViserTowHandoff(root/'record_handoff',root/'client_logs',
                                                threading.Event(),lambda **kw:None,auto_resume=automatic)
            with client:client.execute(payload(action,root/'operator_stop'))
            result=client.state['motion']
            timings.append(dict(action=action,request_to_worker_s=result['worker_received_at']-result['requested_at'],
                                completed_to_confirmation_s=client.events[-1]['at']-result['completed_at']))
    finally:
        stop.set();process.join(10)
        if process.is_alive():process.terminate();process.join()
    assert process.exitcode==0
    summary=read_packet(root/'server_result.json')
    assert summary['requests']==6 and summary['worker_restarts']==0
    enables=[x for x in summary['enables'] if x['enabled']]
    assert len(enables)==4
    for timing in timings:
        assert timing['request_to_worker_s']<1.
        if timing['action']!='return_home':
            assert .2<=timing['completed_to_confirmation_s']<1.
    return dict(hardware_executed=False,worker='inert IPC peer',timings=timings,**{'server':summary})


def test_production_protocol_across_processes(tmp_path):
    write_packet(tmp_path/'ipc_result.json',run_exchange(tmp_path))
