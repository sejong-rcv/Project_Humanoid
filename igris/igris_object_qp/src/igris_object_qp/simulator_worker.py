"""Container-only ROS adapter: actual vendor SIM feedback -> core Motion."""
import argparse
import json
import os
import time
import uuid
from pathlib import Path

if __package__:
    from .simulator_ipc import OWNED, SessionClock, command_target, read_packet, write_packet
    from .simulator_gains import load_owned_gains
else:
    from simulator_ipc import OWNED, SessionClock, command_target, read_packet, write_packet
    from simulator_gains import load_owned_gains


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mailbox',type=Path,default=Path('/session'))
    p.add_argument('--seconds',type=float,default=600.)
    p.add_argument('--ready-replay',type=Path)
    p.add_argument('--replay-delay-ms',type=float,default=0.)
    p.add_argument('--replay-entry-offset-rad',type=float,default=0.)
    p.add_argument('--gains-profile',type=Path,default=Path('/core/profiles/ig17.sim.toml'))
    args=p.parse_args()
    if not 0<=args.replay_delay_ms<=200:raise ValueError('replay delay must be 0..200 ms')
    if not -.1<=args.replay_entry_offset_rad<=.1:raise ValueError('entry offset must be -0.1..0.1 rad')
    # Hard separation from all hardware, independent of the host GUI options.
    if sorted(os.listdir('/sys/class/net')) != ['lo'] or os.environ.get('ROS_DOMAIN_ID') != '223':
        raise RuntimeError('requires Docker network none and ROS domain 223')
    import rclpy
    import yaml
    from rclpy.qos import qos_profile_sensor_data as qos
    from igris_c_sdk.msg import RobotState,LowState,LowCmd,WalkTwist
    from igris_c_sdk.srv import TorqueCmd,MujocoSimCmd,ControlModeCommandRequest
    from nav_msgs.msg import Odometry
    from igris_core import Robot, BackendCapabilities, ExecutionProfile, URDF_JOINT_NAMES
    manifest=read_packet(args.mailbox/'session.json')
    assert manifest['kind']=='vendor-sim-network-none'
    session=manifest['session']
    rclpy.init();node=rclpy.create_node('object_qp_core_sim')
    prefix='/igris_c_yaw_ab/rt/'
    latest={};target=json.loads(Path('/robros/configs/motions/HOME.json').read_text())['motions'][0]['position']
    params=yaml.safe_load(Path('/robros/configs/controller/params.yaml').read_text())['igris_c_param_server']['ros__parameters']
    gain_overrides,gain_info=load_owned_gains(args.gains_profile,URDF_JOINT_NAMES,OWNED)
    write_packet(args.mailbox/'pd_config.json',gain_info)
    last_pd=None
    frames=0;status='WAIT_ENABLE';bootstrap=False;initialized=False;error='';heading=None
    clock=SessionClock(args.seconds);last_write=0.;held=False
    log=(args.mailbox/'samples.jsonl').open('x')

    def snapshot_packet():
        low=latest.get('low');rs=latest.get('state');odom=latest.get('odom')
        packet=dict(session=session,monotonic_ns=time.monotonic_ns(),status=status,error=error,
                    frames=frames,robot_mode=None if rs is None else rs[1].state,
                    q=None if low is None else [float(x.q) for x in low[1].joint_state],
                    target=target,age_s=None if low is None else time.monotonic()-low[0])
        if heading is not None:packet['heading_diagnostic']=heading.verify()
        packet['lowcmd_pd']=last_pd
        if low is not None:
            packet['tau_est']=[float(x.tau_est) for x in low[1].joint_state]
        if odom is not None:
            pose=odom[1].pose.pose
            packet['base']=dict(xyz=[pose.position.x,pose.position.y,pose.position.z],
                wxyz=[pose.orientation.w,pose.orientation.x,pose.orientation.y,pose.orientation.z])
        return packet

    def emit(force=False):
        nonlocal last_write
        if not force and time.monotonic()-last_write < .05:return
        last_write=time.monotonic();packet=snapshot_packet()
        write_packet(args.mailbox/'telemetry.json',packet)
        log.write(json.dumps(packet)+'\n');log.flush()

    def callback(key):
        def receive(msg):latest[key]=(time.monotonic(),msg)
        return receive
    subscriptions=[node.create_subscription(typ,topic,callback(key),qos) for typ,topic,key in (
        (RobotState,prefix+'robotstate','state'),(LowState,prefix+'lowstate','low'),
        (Odometry,'/mujoco/base_odom','odom'))]
    pub=node.create_publisher(LowCmd,prefix+'lowcmd',10)
    walkpub=node.create_publisher(WalkTwist,prefix+'cmd_vel',10)

    def wait(seconds):
        end=time.monotonic()+seconds
        while time.monotonic()<end:
            rclpy.spin_once(node,timeout_sec=min(.005,max(0.,end-time.monotonic())))
            emit()
            if status=='INITIALIZING':
                packet=read_packet(args.mailbox/'command.json')
                if packet and packet.get('session')==session and packet.get('enabled') is False:
                    raise RuntimeError('operator cancelled SIM initialization')

    def sim_fresh():
        state=latest.get('state')
        if not state or time.monotonic()-state[0]>.5 or state[1].environment!=1:
            raise RuntimeError('fresh manufacturer SIM RobotState required')

    def call(typ,name,**values):
        sim_fresh()
        client=node.create_client(typ,prefix+'service/'+name)
        try:
            if not client.wait_for_service(timeout_sec=5):raise RuntimeError(name+' unavailable')
            request=typ.Request();request.request_id=str(uuid.uuid4())
            for key,value in values.items():setattr(request,key,value)
            future=client.call_async(request);deadline=time.monotonic()+10
            while not future.done() and time.monotonic()<deadline:wait(.01)
            if not future.done():raise TimeoutError(name)
            response=future.result()
            log.write(json.dumps(dict(event='service',name=name,request=values,
                success=response.success,message=response.message))+'\n');log.flush()
            if not response.success:raise RuntimeError(response.message)
        finally:node.destroy_client(client)

    def publish(command):
        nonlocal target,frames,last_pd
        sim_fresh();target=list(command['q'])
        msg=LowCmd();msg.header.seq=frames
        msg.header.sec,msg.header.nanosec=divmod(time.time_ns(),10**9)
        msg.kinematic_modes=list(command['kinematic_modes'])
        for i,motor in enumerate(msg.motors):
            motor.id=i
            for key in ('q','dq','tau','kp','kd'):setattr(motor,key,float(command[key][i]))
        pub.publish(msg);twist=WalkTwist();twist.header=msg.header;walkpub.publish(twist)
        # Record the serialized message fields, not just the requested profile.
        pd=dict(kp=[float(m.kp) for m in msg.motors],kd=[float(m.kd) for m in msg.motors])
        if pd!=last_pd:
            last_pd=pd
            record=dict(event='lowcmd_pd_published',frames=frames,status=status,**pd)
            log.write(json.dumps(record)+'\n');log.flush()
            write_packet(args.mailbox/'pd_published.json',record)
        frames+=1
        if args.ready_replay:
            log.write(json.dumps(dict(event='replay_command',at=time.monotonic(),
                status=status,q=target,dq=list(command['dq']),kp=last_pd['kp'],kd=last_pd['kd']))+'\n')

    def base_command():
        return dict(q=target,kp=params['kp_sim'],kd=params['kd_sim'],dq=[0.]*31,tau=[0.]*31,kinematic_modes=[1]*5)

    def bootstrap_tick():
        if bootstrap:publish(base_command())
    timer=node.create_timer(.01,bootstrap_tick)

    class Backend:
        capabilities=BackendCapabilities(ExecutionProfile.SIM,services_emulated=False)
        def connect(self):pass
        def close(self):pass
        def clock(self):return time.monotonic()
        def sleep_until(self,deadline):wait(max(0.,deadline-self.clock()))
        def snapshot(self):
            rclpy.spin_once(node,timeout_sec=0.);sim_fresh()
            low=latest['low'];state=latest['state'][1]
            return dict(fresh=time.monotonic()-low[0]<.5,real=False,environment='SIM',
                initialized=initialized,torque_on=state.state not in (0,1),estop=False,
                mode={2:'STOP',6:'WALK_LOW'}.get(state.state,str(state.state)),
                other_writer=False,input_lowcmd_hz=100,kinematic_modes=[1]*5,
                motor_q=[float(x.q) for x in low[1].motor_state],joint_q=[float(x.q) for x in low[1].joint_state],
                motor_dq=[float(x.dq) for x in low[1].motor_state],joint_dq=[float(x.dq) for x in low[1].joint_state],
                command_q=target.copy(),kp=list(params['kp_sim']),kd=list(params['kd_sim']))
        def require_quiet(self,seconds=None):raise RuntimeError('attach-only SIM adapter')
        def command(self,name):raise RuntimeError('unexpected core mode transition: '+name)
        def acquire(self,*,allow_other_writer=False):
            sim_fresh()
            if latest['state'][1].state!=6:raise RuntimeError('WALK_LOW required')
        def publish(self,command):publish(command)
        def hold(self):
            nonlocal held,bootstrap
            bootstrap=False
            call(ControlModeCommandRequest,'control_mode',command_type=2)
            held=True;wait(.2)

    backend=Backend();summary={'success':False,'session':session,'physical_commands':False}
    try:
        # Opening the GUI alone never initializes even the simulator.
        while not clock.expired(time.monotonic()):
            wait(.05)
            if args.ready_replay:
                clock.enable(time.monotonic())
                state=latest.get('state')
                if state and state[1].environment==1 and time.monotonic()-state[0]<.5:break
                continue
            packet=read_packet(args.mailbox/'command.json')
            _,selection=command_target(packet,session,time.monotonic_ns(),target)
            state=latest.get('state')
            if selection not in ('DISABLED','STALE_HOLD'):
                clock.enable(time.monotonic())
                status='WAIT_TELEMETRY'
                if state and state[1].environment==1 and time.monotonic()-state[0]<.5:break
        else:raise TimeoutError('SIM telemetry timeout after Enable')
        status='INITIALIZING';emit(True)
        call(MujocoSimCmd,'mujoco_sim',command_type=1);wait(2)
        call(TorqueCmd,'torque',torque=1);initialized=True;wait(2)
        call(ControlModeCommandRequest,'control_mode',command_type=0,preset_id='HOME');wait(4)
        call(MujocoSimCmd,'mujoco_sim',command_type=3);wait(3)
        initialized=True;bootstrap=True;wait(.5)
        call(ControlModeCommandRequest,'control_mode',command_type=6);wait(4)
        if latest['state'][1].state!=6:raise RuntimeError('WALK_LOW entry failed')
        if manifest.get('heading_diagnostic'):
            bootstrap=False
            if __package__:from .simulator_heading import HeadingDiagnostic
            else:from simulator_heading import HeadingDiagnostic
            heading=HeadingDiagnostic(manifest)
            summary['heading_diagnostic']=heading.verify()
            write_packet(args.mailbox/'heading_applied.json',summary['heading_diagnostic'])
            # Heap discovery blocks this executor briefly; drain fresh telemetry
            # before Core attach without weakening the 0.5 s freshness check.
            wait(.3)
        bootstrap=False
        replay_options={'walk_low_max_velocity_rad_s':1.} if args.ready_replay else {}
        with Robot(backend=backend,execution_profile='sim',kinematic_modes=[1]*5,
                   gains=gain_overrides,gain_profile='live',
                   safety='limits',walk_low_minimum_motion_duration_s=.01,
                   guard_mode='research',research_abort_multiplier=3.,**replay_options) as robot:
            robot.prepare(mode='walk_low')
            # Match the current operator session gates only for this opt-in
            # isolated replay. Ordinary mailbox simulation is unchanged.
            with robot.motion(owned_joints=['arms','waist_yaw'],
                              tracking_error_gate=not bool(args.ready_replay),
                              sender_gap_gate=not bool(args.ready_replay)) as motion:
                if args.ready_replay:
                    from igris_object_qp.skill_recording import load_recording
                    from igris_object_qp.ready_trial import plan_operator_ready,execute_ready
                    recording=load_recording(args.ready_replay)
                    replay=[];summary['replay']=replay
                    def report_replay(label):
                        nonlocal status
                        status=label;emit(True)
                    original_servo=motion.servo
                    reverse_steps=0
                    def delayed_servo(*a,**kw):
                        nonlocal reverse_steps
                        if status=='PLAYING_GOTOHOME':
                            reverse_steps+=1
                            if reverse_steps in (30,300,700) and args.replay_delay_ms:
                                log.write(json.dumps(dict(event='injected_delay',step=reverse_steps,
                                    seconds=args.replay_delay_ms/1000))+'\n')
                                wait(args.replay_delay_ms/1000)
                        if latest['odom'][1].pose.pose.position.z < .65:
                            raise RuntimeError('simulator base height below 0.65 m')
                        return original_servo(*a,**kw)
                    motion.servo=delayed_servo
                    for reverse in (False,True):
                        planning_origin=list(motion._current_q)
                        planning_origin[23]+=args.replay_entry_offset_rad
                        plan=plan_operator_ready(recording,planning_origin,
                                                 motion._max_velocity_rad_s,reverse=reverse)
                        started=time.monotonic()
                        outcome=execute_ready(motion,plan,
                            lambda:clock.expired(time.monotonic()),report_replay)
                        replay.append(dict(reverse=reverse,outcome=outcome,
                            recorded_s=plan.duration,elapsed_with_connection_s=time.monotonic()-started,
                            planned_peak_rad_s=plan.peak,replay_limit_rad_s=plan.velocity,
                            core_session_limit_rad_s=motion._max_velocity_rad_s,
                            planning_origin_q31=planning_origin,
                            connection_origin_q31=getattr(plan,'connection_origin_q31',None),
                            connection_duration_s=sum(dt for _,dt in plan.connection)))
                        if outcome!='ENDED':raise RuntimeError('bounded replay did not finish')
                        report_replay('SETTLING_GOTOHOME' if reverse else 'SETTLING_READY')
                        for _ in range(100):motion.wait(.01)
                    summary['core_warnings']=motion.warning_events
                    summary['end_reason']='forward/reverse READY replay complete'
                    status='ENDED';summary['success']=True
                    return
                while not clock.expired(time.monotonic()):
                    packet=read_packet(args.mailbox/'command.json')
                    goal,status=command_target(packet,session,time.monotonic_ns(),target)
                    if status=='DISABLED':
                        summary['end_reason']='operator disabled';break
                    if latest['odom'][1].pose.pose.position.z < .65:
                        raise RuntimeError('simulator base height below 0.65 m')
                    motion.servo({URDF_JOINT_NAMES[i]:goal[i] for i in OWNED},duration=.02)
                else:summary['end_reason']='bounded runtime expired'
                summary['core_warnings']=motion.warning_events
        status='ENDED';summary['success']=True
    except Exception as exc:
        status='FAULT';error=f'{type(exc).__name__}: {exc}';summary['error']=error
        raise
    finally:
        bootstrap=False
        if initialized and not held:
            try:backend.hold()
            except Exception as exc:summary['hold_error']=str(exc)
        summary.update(frames=frames,held=held,final_state=None if 'state' not in latest else latest['state'][1].state)
        emit(True);write_packet(args.mailbox/'summary.json',summary)
        if heading is not None:heading.close()
        log.close();node.destroy_node();rclpy.shutdown()


if __name__=='__main__':main()
