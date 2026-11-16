"""Read-only integrated ready / TOW3 / object-QP workflow preview."""
import argparse
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
from .workflow import Workflow, WorkflowInput
from .skill_recording import load_recording
from .skill_preview import PersistentSubscriber
from .tow3_calibration import calibrate_tow3_shoulders


def add_reference_table(server, env):
    """Incomplete optional environment metadata must not prevent GUI startup."""
    if all(key in env for key in ('table_front_x_m','table_height_m')):
        server.scene.add_box('/table',dimensions=(.8,1.5,env['table_height_m']),
            position=(env['table_front_x_m']+.4,0,env['table_height_m']/2),
            color=(175,100,85),opacity=.18)
    elif env:
        server.gui.add_markdown('Reference table hidden: READY environment lacks table position or height.')


def observed_lowcmd_waist(packet):
    """Read PJS waist targets from DDS LowCmd, not WebSocket/LowState/planner q."""
    if not isinstance(packet, dict):
        return None
    state = packet.get('robot')
    if not isinstance(state, dict):
        return None
    command = state.get('external_lowcmd')
    if not isinstance(command, dict):
        return None
    modes, ids, q = (command.get(key) for key in ('kinematic_modes', 'motor_ids', 'q'))
    # Waist roll/pitch in MS cannot be used as URDF joint angles. Current
    # hoist/WALK_LOW profiles publish this group in PJS (mode index 0).
    if not isinstance(modes, (list, tuple)) or len(modes) != 5 or modes[0] != 1:
        return None
    if (not isinstance(ids, (list, tuple)) or len(ids) != 31
            or any(type(i) is not int for i in ids) or set(ids) != set(range(31))
            or not isinstance(q, (list, tuple)) or len(q) != 31):
        return None
    values = [q[ids.index(i)] for i in range(3)]
    at, age = packet.get('at'), state.get('external_lowcmd_age_s')
    if any(isinstance(v, bool) or not isinstance(v, (int, float))
           or not np.isfinite(v) for v in [*values, at, age]):
        return None
    if age < 0 or at < age:
        return None
    return np.asarray(values, dtype=float), float(at - age)


def update_robot_display(robot, root, adapter, flow, sample, *, operator_panel, waist_q=None):
    """Green operator model: raw TOW3 arms with observed LowCmd waist."""
    root.visible = not operator_panel or sample is not None
    if not root.visible:
        return
    # The TOW3 mailbox retains its last sample on a gap. Never modify it or
    # feed this display-only combination back to the planner/control process.
    q = np.asarray(sample.q31, dtype=float).copy() if operator_panel else flow.q
    if operator_panel:
        q[:3] = 0. if waist_q is None else waist_q
    robot.update_cfg(adapter.to_pyroki(q))


def main(argv=None):
    import viser
    from viser.extras import ViserUrdf
    from igris_pyroki.object_live import LiveObjectController
    from igris_pyroki.solver import load_pyroki_urdf
    from igris_pyroki.gui._viser_compat import viser_urdf_with_rgba
    from scipy.spatial.transform import Rotation
    from .core_limits import CoreArmLimits
    from .gravity import pelvis_to_torso_rotation

    root=Path(__file__).resolve().parents[2]
    p=argparse.ArgumentParser(description=__doc__)

    p.add_argument('--port',type=int,default=8122)
    p.add_argument('--host',default='127.0.0.1',
        help='Viser bind address; use 0.0.0.0 only for an explicitly intended LAN console')
    p.add_argument('--ready',type=Path,default=root/'artifacts/ready_sequences/merged/ready_both_20260923_183050_522a61a5_operator_ready.json')
    p.add_argument('--dds-xml',type=Path,default=root/'config/preview_tow3_ig17.xml')
    p.add_argument('--offline',action='store_true')
    p.add_argument('--operator-panel',action='store_true')
    p.add_argument('--allow-walk-steps',action='store_true',
        help='Enable explicitly clicked FK-based walking buttons; no automatic cmd_vel on startup')
    p.add_argument('--allow-real-hold',action='store_true',help='Arm explicitly clicked REAL hoist trials; server start remains command-free')
    p.add_argument('--allow-real-walk-low',action='store_true',
        help='Arm explicitly clicked REAL WALK_LOW arms-only overlay; server start remains command-free')
    p.add_argument('--core-profile',type=Path)
    p.add_argument('--mock-robot',action='store_true',help='Synthetic monitor only; no robot connection')
    p.add_argument('--sim-session',type=Path,help='Isolated manufacturer SIM mailbox; enables SIM-only command panel')
    p.add_argument('--operator-log-dir',type=Path,default=root/'artifacts/operator_events')
    p.add_argument('--review-failed-ready-path',action='store_true',
        help='Visualization ONLY: inspect a table-failed READY path; joint bounds remain enforced')
    args=p.parse_args(argv)

    if args.allow_walk_steps and (not args.operator_panel or args.offline or args.mock_robot
                                 or args.sim_session or args.allow_real_walk_low):
        p.error('--allow-walk-steps requires the real unified operator console (not offline/SIM/legacy walk panel)')

    if args.allow_real_hold and args.allow_real_walk_low:
        p.error('choose either --allow-real-hold or --allow-real-walk-low')
    if args.allow_real_hold and (not args.operator_panel or args.mock_robot or args.sim_session):
        p.error('--allow-real-hold requires real operator panel, no SIM/mock')
    if args.allow_real_walk_low and (not args.operator_panel or args.mock_robot or args.sim_session):
        p.error('--allow-real-walk-low requires real operator panel, no SIM/mock')
    if args.sim_session and args.operator_panel:
        p.error('Use a separate SIM console, not the real-robot monitor panel')
    if args.core_profile is None:
        args.core_profile=root/('config/ig17.walk_low_object_qp.toml'
            if args.allow_real_walk_low else 'config/ig17.hoist_object_qp.toml')

    ready=load_recording(args.ready)

    qp=LiveObjectController(joint_limits=CoreArmLimits(),downstream_managed_motion=True,
                            object_input_mode='ee_center',elbow_clearance=True)
    qp.elbow_clearance.mode='spread';qp.elbow_clearance.spread_deg=20.
    flow=Workflow(qp,ready,review_failed_path=args.review_failed_ready_path)
    ingress=WorkflowInput(allow_object_entry=not args.operator_panel);actions=ingress.actions
    server=viser.ViserServer(host=args.host,port=args.port)

    operator=None
    telemetry_recorder=None
    simulator=None
    if args.sim_session:
        from .simulator_ipc import SimulatorPanel
        simulator=SimulatorPanel(server,qp.adapter,args.sim_session)
    if args.operator_panel:
        if args.allow_real_walk_low:
            from .walk_low_panel import WalkLowPanel
            operator=WalkLowPanel(server,qp.adapter,ready,args.core_profile,args.dds_xml,
                mock=args.mock_robot,log_dir=args.operator_log_dir)
        else:
            from .console_panel import ConsolePanel
            operator=ConsolePanel(server,qp.adapter,ready,args.core_profile,args.dds_xml,actions,
                mock=args.mock_robot,log_dir=args.operator_log_dir,allow_real_hold=args.allow_real_hold,
                allow_walk_steps=args.allow_walk_steps)
        ingress.real_buttons=operator.real_buttons
        telemetry_recorder=getattr(operator,'telemetry_recorder',None)
    server.scene.add_grid('/ground',width=3.,height=3.)
    output_root=server.scene.add_frame('/output',position=(0,0,.89064),show_axes=False,
                                       visible=not args.operator_panel)
    robot=viser_urdf_with_rgba(ViserUrdf,server,load_pyroki_urdf(load_meshes=True),
        root_node_name='/output/robot',rgba=(45,205,105,.9))
    ghost_root=server.scene.add_frame('/home',position=(0,0,.89064),show_axes=False)
    ghost=viser_urdf_with_rgba(ViserUrdf,server,load_pyroki_urdf(load_meshes=True),
        root_node_name='/home/robot',rgba=(245,175,65,.18))
    ghost.update_cfg(qp.adapter.to_pyroki(np.zeros(31)))
    update_robot_display(robot,output_root,qp.adapter,flow,None,operator_panel=args.operator_panel)
    if args.operator_panel:
        server.gui.add_markdown('초록: 양팔 TOW3 원본 / 허리 DDS LowCmd · 파랑: 로봇 실측 · 주황: HOME\n\n'
            '초록은 표시 전용입니다. TOW3 수신 전에는 숨기고, 수신이 끊기면 마지막 자세를 유지합니다.')
        waist_status=server.gui.add_text('초록 허리 · 실제 LowCmd',
            'PJS LowCmd 미수신 — 허리 0 rad 임시 표시',disabled=True)
    last_lowcmd_waist=None;last_lowcmd_waist_at=None
    box=server.scene.add_box('/output/object',dimensions=(.20,.20,.15),color=(230,145,50),opacity=.45,visible=False)
    env=ready.get('environment',{})
    add_reference_table(server,env)
    @server.on_client_connect
    def focus(client):
        client.camera.position=(2.6,1.6,1.5);client.camera.look_at=(0,0,.95);client.camera.up_direction=(0,0,1)
    # Keep standalone preview diagnostics; omit this entire panel from the
    # operator console without changing the underlying collision/input logic.
    with server.gui.add_folder('프리뷰 / DDS / QP 상세 (실기 버튼 아님)',
            expand_by_default=not args.operator_panel,visible=not args.operator_panel):
        server.gui.add_markdown('## Integrated READY / TOW3 / Object QP\n'+
            ('**ISOLATED SIM COMMANDS — no real robot connection.**\n' if args.sim_session else
             '**REAL WALK_LOW arms-only overlay is armed only through the explicit controls above.**\n' if args.allow_real_walk_low else
             '**REAL hoist trials are armed only through the explicit controls above.**\n' if args.allow_real_hold else
             '**PREVIEW ONLY — no robot commands.**\n')+
            'Left C: READY · Right C: app start/pause/resume · Left A: TOW3 waist-IMU reset · Left B: arms HOLD. '+
            ('Physical Right A is unassigned in the integrated operator panel.\n' if args.operator_panel else
             'Right A enters Object-QP in this preview/SIM path.\n')+
            'TOW3: 2s blend then absolute joint tracking. QP: object-relative input. '
            'INPUT_HOLD: receive gap >0.5s; recovery blends TOW3 / re-anchors QP. '
            'PAUSED: app toggle requires a fresh Right C press to resume.\n'+
            ('Left stick horizontal: manufacturer walking policy; this QP overlay does not command waist. Right stick horizontal: object width.\n'
             if args.allow_real_walk_low else
             'Left stick horizontal: waist (0.4 rad/s max). Right stick horizontal: object width.\n')+
            '**READY return is an unvalidated joint interpolation. Table is visual reference during live control.** '
            'Position offset is not measured gripping force. Default Home is all-zero. '
            'Initial READY checks are sampled model checks only, not a hardware safety certificate.')
        state=server.gui.add_text('Workflow','HOME',disabled=True)
        if args.review_failed_ready_path:
            server.gui.add_markdown('**REVIEW ONLY: READY path intersects the reference table. '
                'This preview permits visualization, NOT robot execution. RESET targets the final READY pose; '
                'the return path is also unvalidated.**')
        info=server.gui.add_text('Reason','',disabled=True)
        rx_status=server.gui.add_text('DDS receive diagnostics','',disabled=True)
        raw_buttons=server.gui.add_text('DDS buttons (also while PAUSED)','',disabled=True)
        timing=server.gui.add_text('Loop','',disabled=True)
        server.gui.add_text('READY / RESET pose file',args.ready.name,disabled=True)
        server.gui.add_text('RESET arm target (deg)',str(np.rad2deg(flow.poses[-1,[15,16,18,22,23,25]]).round(1)),disabled=True)
        validation=ready.get('validation',{})
        server.gui.add_text('Initial READY validation',
            f"table={validation.get('sampled_table_check_passed','unknown')} / core={validation.get('core_limits_passed','unknown')} / sphere-self={validation.get('self_collision_margin_passed','unknown')}",disabled=True)
        for label,action in [('Left C — READY','ready'),('Right C — start/pause/resume','a'),
                             ('Left B — arm HOLD','b'),('Object-QP preview only','object'),('Right B — TOW3','tow3')]:
            h=server.gui.add_button(label)
            h.on_click(lambda _,a=action:actions.put((a,time.monotonic_ns())))
        server.gui.add_markdown('Only press C for return after RELEASE. No release sensor is available.')
        server.gui.add_markdown('Right C starts/pauses/resumes the app; Left A remains TOW3 waist-IMU reset. '
            'App toggle and Object entry require a stable press. Release for 100 ms before the next press.')
        show_ghost=server.gui.add_checkbox('Home ghost',True)
        with server.gui.add_folder('Confirm physical C button mapping'):
            server.gui.add_markdown('Click Learn, then press only that C button. Learning press does not move the preview.')
            for side in ('left',):
                h=server.gui.add_button(f'Learn {side} C')
                def learn(_,side=side):
                    ingress.learn(side)
                h.on_click(learn)
            c_status=server.gui.add_text('C mapping','Unverified — use GUI C',disabled=True)
    xml_dir=tempfile.TemporaryDirectory(prefix='igris-workflow-dds-',dir='/tmp')
    subscriber=None
    source_error=''
    try:
        if not args.offline:
            xml=Path(xml_dir.name)/'dds.xml';shutil.copyfile(args.dds_xml,xml)
            subscriber=PersistentSubscriber(ingress.receive,dds_xml=xml,domain=0,namespace='igris_c_IG18',
                on_error=lambda err:print('DDS_ERROR',err,flush=True))
            try:
                subscriber.start()
            except Exception as exc:
                if simulator is None:raise
                source_error=f'TOW3 unavailable: {type(exc).__name__}: {exc}'
                print(source_error,flush=True)
                subscriber.close();subscriber=None
        print(f'WORKFLOW READY http://127.0.0.1:{server.get_port()} | '+
              ('SIM ONLY; enable required' if simulator is not None else 'READ ONLY'),flush=True)
        previous=time.monotonic();last_draw=0.
        while True:
            now=time.monotonic();dt=min(now-previous,.05);previous=now
            sample,received,learning=ingress.snapshot()
            age=float('inf') if sample is None else (time.monotonic_ns()-sample.received_ns)/1e9
            fresh=age<=.5
            # One calibration boundary for preview, SIM and REAL IPC alike.
            # Downstream handover/QP sees this same calibrated source.
            raw=None if not fresh else calibrate_tow3_shoulders(sample.q31)
            while not actions.empty():
                action,stamp=actions.get()
                if action=='a_pause' or (time.monotonic_ns()-stamp)/1e9<=.5:flow.action(action,raw)
            ingress.set_state(flow.state)
            try:
                flow.tick(raw,fresh=fresh,width_axis=0. if not fresh else sample.axes[3],
                    waist_axis=0. if (not fresh or args.allow_real_walk_low) else sample.axes[0],dt=dt,now=now)
            except Exception as exc:
                flow.state='FAULT';flow._reset_rates();flow.reason=f'{type(exc).__name__}: {exc}'
            ingress.set_state(flow.state)
            if operator is not None:
                operator.update(flow,now,source=raw,
                    received_ns=0 if sample is None else sample.received_ns,
                    axes=None if sample is None else sample.axes,
                    tow3_q31=None if sample is None else sample.q31,
                    tow3_sequence=None if sample is None else sample.sequence)
            if simulator is not None:simulator.update(flow,now)
            if telemetry_recorder is not None:telemetry_recorder.update(now)
            if now-last_draw>=.033:
                last_draw=now
                if args.operator_panel:
                    observed=observed_lowcmd_waist(getattr(operator.monitor,'packet',None))
                    if observed is not None:
                        last_lowcmd_waist,last_lowcmd_waist_at=observed
                    if last_lowcmd_waist_at is not None:
                        command_age=max(0.,now-last_lowcmd_waist_at)
                        waist_status.value=(f"{'LIVE' if command_age<=1. else 'STALE · 마지막 값 유지'} "
                            f"· DDS LowCmd 허리 PJS · 수신 {command_age*1000:.0f} ms 전")
                c_status.value=learning
                raw_buttons.value='' if sample is None else str(sample.buttons)
                rx_status.value=((source_error or 'OFFLINE: DDS disabled') if subscriber is None else
                    f'rx={received} | seq={None if sample is None else sample.sequence} | '
                    f'invalid={subscriber.invalid} | callbacks={subscriber.callback_errors} | {subscriber.last_error}')
                update_robot_display(robot,output_root,qp.adapter,flow,sample,
                                     operator_panel=args.operator_panel,waist_q=last_lowcmd_waist)
                ghost_root.visible=show_ghost.value
                state.value=flow.state;info.value=flow.reason
                timing.value=f'{(time.monotonic()-now)*1000:.1f} ms'
                pose=qp.object_pose;box.visible=pose is not None
                if pose is not None:
                    R=pelvis_to_torso_rotation(flow.q)@pelvis_to_torso_rotation(qp.q).T
                    box.position=R@pose[4:]
                    box.wxyz=np.roll((Rotation.from_matrix(R)*Rotation.from_quat(np.roll(pose[:4],-1))).as_quat(),1)
                    box.dimensions=(.20,qp.width,.15)
            time.sleep(max(0,.01-(time.monotonic()-now)))
    except KeyboardInterrupt:
        pass
    finally:
        if telemetry_recorder is not None:telemetry_recorder.close()
        if operator is not None:operator.close()
        if simulator is not None:simulator.close()
        if subscriber is not None:subscriber.close()
        server.stop();xml_dir.cleanup()


if __name__=='__main__':main()
