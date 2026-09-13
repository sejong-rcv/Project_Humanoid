"""Offline full workflow with a loaded/unloaded model change at rest."""
import argparse
import json
from pathlib import Path
import mujoco
import numpy as np
from .simulation import Plant, quintic, make_command
from .startup import Startup, Phase


def check_action(action,attached,q,installation_q,dq):
    if action=='MOVE_HOME' and attached:
        raise ValueError('HOME is blocked while the board assembly is attached')
    if action in ('ATTACH','DETACH'):
        if attached != (action=='DETACH'):
            raise ValueError('Invalid attachment state')
        if (not np.isfinite(q).all() or not np.isfinite(dq).all() or
                np.max(np.abs(q-installation_q))>.01 or np.max(np.abs(dq))>.02):
            raise ValueError('Attachment operations require the settled installation pose')


def swap_model(plant,path):
    """Copy the measured state unchanged into the new mass/geometry model."""
    old=plant.data
    model=mujoco.MjModel.from_xml_path(path);data=mujoco.MjData(model)
    assert (model.nq,model.nv,model.nu)==(plant.model.nq,plant.model.nv,plant.model.nu)
    for name in ('qpos','qvel','ctrl'):
        getattr(data,name)[:]=getattr(old,name)
    data.time=old.time
    plant.model,plant.data=model,data
    mujoco.mj_forward(model,data)
    return dict(q_jump_rad=float(np.max(np.abs(data.qpos-old.qpos))),
                dq_jump_rad_s=float(np.max(np.abs(data.qvel-old.qvel))))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plan',type=Path,required=True)
    args=parser.parse_args();plan=json.loads(args.plan.read_text());out=args.plan.parent
    import igris_c_sdk as sdk
    assert not sdk.ChannelFactory.Instance().IsInitialized()
    plant=Plant(plan,sdk);install=np.array(plan['installation_q']);home=plant.home
    startup=Startup(plant,None,clock=lambda:plant.now,expected_environment='ROBOT_ENV_SIM')
    startup.begin(plant.feedback())
    # Video dwell is illustrative; real attachment requires operator confirmation.
    stages=[('MOVE_INSTALL',install,5.,None),('SETTLE_INSTALL',install,1.5,None),
            ('INSTALL_WAIT',install,3.,'ATTACH'),('ATTACHED_HOLD',install,1.5,None)]
    for capture in plan['captures']:
        stages += [('MOVE_'+capture['id'],np.array(capture['q']),4.,None),
                   ('CAPTURE_'+capture['id'],np.array(capture['q']),2.,None)]
    stages += [('MOVE_INSTALL_RETURN',install,4.,None),('SETTLE_RETURN',install,1.5,None),
               ('REMOVE_WAIT',install,3.,'DETACH'),('REMOVED_HOLD',install,1.,None),
               ('MOVE_HOME',home,5.,None),('HOME_HOLD',home,2.,None)]
    attached=False;index=-1;start=0.;q_start=None;rows=[];events=[];endpoints=[]
    max_tracking=0.;min_gap=.2;fault=None;done=False
    def record(label,**extra):
        events.append(dict(time_s=plant.now,event=label,attached=attached,**extra))
    record('STARTUP')
    while plant.now<70.:
        try:
            if index<0:
                startup.tick(plant.feedback())
                if startup.phase==Phase.LOW_CONFIRMED:
                    index=0;start=plant.now;q_start=plant.q;record(stages[index][0])
            if index>=0:
                startup.require_low_level(plant.feedback())
                name,goal,duration,action=stages[index]
                check_action(name,attached,plant.q,install,plant.dq)
                elapsed=plant.now-start
                q,dq=(quintic(q_start,goal,elapsed,duration) if name.startswith('MOVE') else (goal,np.zeros(31)))
                plant.consume_lowcmd(make_command(sdk,q,dq,plant.kp,plant.kd))
                error=float(np.max(np.abs(plant.q-plant.last_command)))
                max_tracking=max(max_tracking,error)
                if error>.05:raise RuntimeError(f'tracking error {error}')
                if elapsed>=duration:
                    if not name.startswith('MOVE'):
                        err=float(np.max(np.abs(plant.q-goal)));speed=float(np.max(np.abs(plant.dq)))
                        endpoints.append(dict(stage=name,time_s=plant.now,error_rad=err,speed_rad_s=speed))
                        if err>.01 or speed>.02:raise RuntimeError(f'Not settled at {name}: {err}, {speed}')
                    if action:
                        check_action(action,attached,plant.q,install,plant.dq)
                        continuity=swap_model(plant,plan['loaded_scene'] if action=='ATTACH' else plan['unloaded_scene'])
                        attached=action=='ATTACH';record(action,operator_event_simulated=True,**continuity)
                    index+=1
                    if index==len(stages):done=True;record('COMPLETE');break
                    start=plant.now;q_start=plant.q;record(stages[index][0])
            # 60 Hz distance queries on actual, torque-integrated loaded states.
            if attached and len(rows)%5==0:
                # MuJoCo 3.11 native CCD returned spurious zero for this mesh pair.
                # Use legacy convex distance for queries only; leave physics unchanged.
                flags=plant.model.opt.disableflags
                try:
                    plant.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
                    gap=min(mujoco.mj_geomDistance(plant.model,plant.data,a,b,.2,None)
                            for a in plan['mounted_cad_ids'] for b in plan['obstacle_geom_ids'])
                finally:plant.model.opt.disableflags=flags
                min_gap=min(min_gap,float(gap))
                if gap<.005:raise RuntimeError(f'CAD clearance {gap} m')
            rows.append(np.r_[plant.now,plant.q,plant.dq,plant.last_command,plant.tau,float(attached),index])
            plant.step()
        except Exception as exc:fault=str(exc);record('FAULT',reason=fault);break
    passed=done and fault is None and plant.max_tau_ratio<1 and plant.min_joint_margin>0
    np.savez_compressed(out/'trace.npz',trace=np.array(rows))
    report=dict(kind='SIM_INSTALL_CAPTURE_REMOVE_WORKFLOW',passed=passed,fault=fault,
                duration_s=plant.now,max_tracking_error_rad=max_tracking,min_loaded_cad_clearance_m=min_gap,
                max_torque_fraction=plant.max_tau_ratio,min_joint_margin_rad=plant.min_joint_margin,
                events=events,endpoints=endpoints,startup_events=startup.events,
                stages=[dict(name=n,q=q.tolist(),duration_s=t,action=a) for n,q,t,a in stages],
                dds_initialized=False,hardware_commands_sent=0,operator_events_simulated=True,
                limitations=plan['model_limitations']+['Vendor HOME unknown; unloaded SIM HOME uses repository default_pose.json',
                    'Assembly mass changes at rest; human manipulation and contact forces omitted',
                    'Service emulation and in-process SDK messages; DDS not used',
                    'Full-body self collision and real installation ergonomics unvalidated'])
    (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('stages','startup_events','limitations')},indent=2))
    if not passed:raise SystemExit(1)


if __name__=='__main__':main()
