"""Synthetic operator input through the real Workflow/QP and SIM mailbox."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from igris_object_qp.simulator_ipc import SimulatorMailbox, OWNED, write_packet
from igris_object_qp.workflow import Workflow
from igris_object_qp.skill_recording import load_recording
from igris_object_qp.core_limits import CoreArmLimits
from igris_pyroki.object_live import LiveObjectController


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session',type=Path,required=True)
    p.add_argument('--ready',type=Path,required=True)
    args=p.parse_args()
    box=SimulatorMailbox(args.session)
    qp=LiveObjectController(joint_limits=CoreArmLimits(),downstream_managed_motion=True,
                            object_input_mode='ee_center',elbow_clearance=True)
    qp.elbow_clearance.mode='spread';qp.elbow_clearance.spread_deg=20.
    flow=Workflow(qp,load_recording(args.ready),review_failed_path=True)
    source=np.zeros(31);box.enabled=True
    events=[];result={'success':False,'input':'synthetic operator, not live TOW3 DDS'}
    trace=(args.session/'workflow.jsonl').open('x')

    def tick(fresh=True,width=0.,waist=0.,dt=.02):
        start=time.monotonic()
        flow.tick(source if fresh else None,fresh=fresh,width_axis=width,waist_axis=waist,dt=dt,now=start)
        box.publish(flow)
        packet=box.snapshot()
        trace.write(json.dumps(dict(t=start,state=flow.state,reason=flow.reason,width=qp.width,q=flow.q.tolist(),
                                   sim_status=None if packet is None else packet['status']))+'\n');trace.flush()
        if flow.state=='FAULT':raise RuntimeError(flow.reason)
        if packet and packet['status']=='FAULT':raise RuntimeError(packet.get('error'))
        time.sleep(max(0.,.02-(time.monotonic()-start)))
        return packet

    def run(label,seconds,**kw):
        events.append(dict(label=label,at=time.monotonic(),state=flow.state))
        until=time.monotonic()+seconds
        while time.monotonic()<until:tick(**kw)
        result[label]=dict(state=flow.state,width=float(qp.width))

    try:
        deadline=time.monotonic()+35
        while time.monotonic()<deadline:
            packet=tick()
            if packet and packet['robot_mode']==6 and packet['status'] in ('TRACKING','CATCHING_UP'):break
        else:raise TimeoutError('SIM WALK_LOW start')
        run('home_convergence',3.)
        flow.action('ready');run('ready_path',11.)
        if flow.state!='READY':raise RuntimeError('READY did not complete')
        run('ready_settle',5.)
        source=flow.q.copy()
        flow.action('a',source);run('tow3_handover',2.5)
        # Small absolute operator motion, then pause and a receive gap.
        source[15]+=.05;source[22]+=.05
        run('tow3_motion',1.5)
        flow.action('a',source);paused=flow.q.copy();run('pause',.8)
        np.testing.assert_array_equal(flow.q,paused)
        flow.action('a',source);run('resume',2.2)
        run('gap',.8,fresh=False)
        if flow.state!='INPUT_HOLD':raise RuntimeError('missing INPUT_HOLD')
        run('gap_recovery',2.2)
        flow.action('object',source);run('object_qp',4.)
        if flow.state!='QP':raise RuntimeError('QP entry failed')
        initial_width=qp.width
        run('width',1.5,width=-.5)
        result['width_delta_m']=float(qp.width-initial_width)
        if qp.width >= initial_width-1e-4:
            raise RuntimeError('width did not decrease after alignment: '+flow.reason)
        flow.action('b',source);held=flow.q[15:29].copy()
        run('arm_hold_waist',.6,waist=.2)
        np.testing.assert_array_equal(flow.q[15:29],held)
        flow.action('b',source);run('arm_resume',.6)
        flow.action('ready');run('ready_return',4.)
        if flow.state!='READY':raise RuntimeError('READY return failed')
        run('final_settle',4.)
        packet=box.snapshot()
        result['final_arm_error_rad']=max(abs(packet['q'][i]-flow.q[i]) for i in OWNED)
        result['success']=True
    except Exception as exc:
        result['error']=repr(exc)
        raise
    finally:
        box.enabled=False;box.publish(flow)
        result['events']=events;write_packet(args.session/'workflow_summary.json',result)
        trace.close()
        print(json.dumps(result),flush=True)


if __name__=='__main__':main()
