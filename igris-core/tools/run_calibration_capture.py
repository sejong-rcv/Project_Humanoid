"""User-authorized bounded orchestration of existing web-reviewed poses.

Does not publish DDS, change gains, change guards, or create joint commands.
The existing web executor owns all motion and stop/handoff decisions.
"""
import argparse
import json
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request
import sys

import mujoco
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from expand_left_near import Geometry

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/live_calibration_20260911'
BASE='http://127.0.0.1:8789'


def get():
    return json.load(urllib.request.urlopen(BASE+'/api/session',timeout=3))


def post(path,body,timeout=8):
    req=urllib.request.Request(BASE+path,data=json.dumps(body).encode(),
                              headers={'Origin':BASE,'Content-Type':'application/json'},method='POST')
    try:return json.load(urllib.request.urlopen(req,timeout=timeout))
    except urllib.error.HTTPError as exc:raise RuntimeError(exc.read().decode()) from exc


def save(path,value):
    path.write_text(json.dumps(value,indent=2)+'\n')


def run_pose(number,planned,resume_prepared=False):
    ident=f'left_info_{number:02d}';out=OUT/f'pose_{number:02d}'
    if resume_prepared:
        assert out.is_dir() and not (out/'execute.json').exists(),'Do not retry a motion request'
    else:out.mkdir(exist_ok=False)
    s=get();e=s['execution']
    if not (e['phase'] in ('IDLE','PREPARED','RELEASED') and e['robot_mode'] in ('ROBOT_STATE_STOP','ROBOT_STATE_HIGH_MOTION_STANDBY','ROBOT_STATE_LOW')
            and e['telemetry_fresh'] and e['torque_on'] and not e['operation_busy']):
        raise RuntimeError('Not ready for a new pose: '+json.dumps(e))
    preset=next(v for v in s['presets'] if v['id']==ident)
    assert preset['joints_rad']==planned['joints_rad'],'Live preset changed'
    if not resume_prepared:
        save(out/'before.json',s)
        print(ident,'HOME -> LOW preparation',flush=True)
        prep=post('/api/executor/enter_low',{'operator_ready':True},35)
        save(out/'preparation.json',prep)
        post('/api/preview',{'candidate':ident})
    else:
        assert e['phase']=='PREPARED' and e['candidate']==ident and e['robot_mode']=='ROBOT_STATE_LOW'
    deadline=time.monotonic()+20
    while True:
        s=get()
        # Session and preview worker state are sampled under different locks:
        # busy can turn false just after status() copied a still-empty preview.
        if not s['preview_busy'] and (s['preview_error'] or
            (s.get('preview') and s['preview']['candidate']==ident)):break
        if time.monotonic()>deadline:raise RuntimeError('Preview deadline exceeded')
        time.sleep(.1)
    p=s.get('preview');save(out/'preview_status.json',s)
    if s['preview_error'] or not p:raise RuntimeError('Preview failed: '+str(s['preview_error']))
    if not (p['candidate']==ident and p['passes_geometry_screen'] and p['min_board_clearance_m']>=.010
            and p['joint_limit_margin_rad']>=0 and 6<=p['duration_s']<=35 and s['can_execute']):
        # No motion has been sent for this pose. Return LOW ownership if fresh.
        raise RuntimeError('Fresh preview did not meet experiment bounds')
    save(out/'preview.json',p)
    # Match the actual executor's collision engine, not the offline planner's
    # different MuJoCo version. Require a denser check before any LowCmd request.
    assert mujoco.__version__=='3.13.0','Run with the live web executor Python environment'
    geometry=Geometry();minimum=.2
    a=np.array(p['start_q']);b=np.array(p['goal_q'])
    for u in np.linspace(0,1,1001):
        geometry.fk(a+(b-a)*u)
        for mounted in geometry.plan['mounted_cad_ids']:
            for obstacle in geometry.plan['obstacle_geom_ids']:
                minimum=min(minimum,float(mujoco.mj_geomDistance(geometry.m,geometry.d,mounted,obstacle,.2,None)))
    save(out/'dense_screen.json',dict(mujoco_version=mujoco.__version__,samples=1001,minimum_gap_m=minimum))
    if minimum<.010:raise RuntimeError('Dense runtime-engine geometry screen failed')
    expected=p['execution_plan_id']
    print(ident,'preview passed',round(p['duration_s'],2),'s',round(1000*p['min_board_clearance_m'],2),'mm',flush=True)
    captures=[];began=False;quit=threading.Event();heartbeat_errors=[]
    def heartbeat():
        while not quit.wait(.2):
            try:post('/api/executor/heartbeat',{},2)
            except Exception as exc:heartbeat_errors.append(str(exc));return
    worker=threading.Thread(target=heartbeat,daemon=True)
    try:
        # Set began before the request: an uncertain response is never retried.
        began=True
        worker.start()
        result=post('/api/execute',{'plan_id':expected,'operator_ready':True})
        save(out/'execute.json',result)
        started=time.monotonic();lastprint=-10
        with (out/'monitor.jsonl').open('w',buffering=1) as log:
            while time.monotonic()-started<p['duration_s']+15:
                s=get();e=s['execution'];elapsed=time.monotonic()-started
                log.write(json.dumps(dict(elapsed_s=elapsed,execution=e,corners=s['detection']['corner_count'],
                                          capture_blocks=s['capture_blocks']))+'\n')
                if elapsed-lastprint>=5:
                    print(ident,round(elapsed,1),e['phase'],round(e['progress'],2),'tracking',round(e['max_tracking_error_rad'],4),
                          'corners',s['detection']['corner_count'],flush=True);lastprint=elapsed
                if heartbeat_errors:raise RuntimeError('Heartbeat request failed: '+heartbeat_errors[-1])
                if e['plan_id']!=expected or not e['telemetry_fresh'] or e['phase']=='FAULT':
                    raise RuntimeError('Execution fault or changed state: '+json.dumps(e))
                if e['phase'] in ('HOLDING','RELEASED') and e['progress']<.999:
                    raise RuntimeError('Motion stopped before its endpoint: '+json.dumps(e))
                if e['phase'] in ('HOLDING','REACHED','RELEASED') and e['progress']>=.999 and s['can_capture']:
                    try:
                        c=post('/api/capture',{});captures.append(c)
                        save(out/'captures.json',captures)
                        print(ident,'captured',c['id'],c['corners'],'corners',flush=True)
                    except RuntimeError as exc:
                        with (out/'capture_rejections.log').open('a') as f:f.write(str(exc)+'\n')
                    if len(captures)>=3:break
                time.sleep(.2)
        if len(captures)<3:raise RuntimeError('Not enough stationary detected frames before deadline')
        save(out/'capture_status.json',get())
    finally:
        # A single fresh-state handoff, never a retry and never HOME after a fault.
        s=get();e=s['execution'];save(out/'before_release.json',s)
        try:
            if e['releasing'] or 'Joint Position Hold failed:' in e.get('error',''):
                raise RuntimeError('Hold already pending or failed; no automatic retry')
            if (e['plan_id']==expected and e['telemetry_fresh'] and e['phase']=='RELEASED'
                    and e['robot_mode']=='ROBOT_STATE_STOP' and e['physical_stop_confirmed']):
                save(out/'release.json',e)
                print(ident,'controller Hold already confirmed',flush=True)
            elif e['plan_id']==expected and e['telemetry_fresh'] and e['robot_mode']=='ROBOT_STATE_LOW':
                release=post('/api/executor/release',{},10);save(out/'release.json',release)
                print(ident,'released',release['phase'],flush=True)
            elif began:raise RuntimeError('Fresh LOW state unavailable; handoff not attempted')
        finally:
            quit.set()
            if worker.is_alive():worker.join(timeout=3)
    return dict(pose=ident,split='validation' if number in (3,10) else 'fit',captures=captures)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--poses',nargs='+',type=int,required=True)
    ap.add_argument('--execute-authorized',action='store_true')
    ap.add_argument('--resume-first-prepared',action='store_true');args=ap.parse_args()
    if not args.execute_authorized:raise SystemExit('Explicit current-session hardware authorization required')
    if not all(2<=n<=11 for n in args.poses) or len(set(args.poses))!=len(args.poses):raise ValueError('Unique pose IDs 2..11 required')
    plan=json.loads((ROOT/'artifacts/left_calibration_information_20260910/optimized_plan.json').read_text())
    rows={p['id']:p for p in plan['presets']};manifest=[]
    save(OUT/'split_policy.json',dict(fit=[1,5,6,7,8,9],validation=[3,10],excluded_geometry=[2,4,11],
         frame_grouping='All repeated images of one pose stay in the same split'))
    for index,n in enumerate(args.poses):
        try:
            manifest.append(run_pose(n,rows[f'left_info_{n:02d}'],args.resume_first_prepared and index==0))
            save(OUT/('batch_'+'_'.join(map(str,args.poses))+'.json'),manifest)
        except Exception as exc:
            save(OUT/'sequence_interruption.json',dict(pose=n,error=str(exc),time=time.time()))
            print('SEQUENCE STOPPED',n,str(exc),flush=True)
            raise


if __name__=='__main__':main()
