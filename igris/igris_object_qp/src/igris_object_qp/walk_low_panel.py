"""Viser control surface for the separate WALK_LOW arms-overlay session."""
import json
import time
from pathlib import Path
from queue import SimpleQueue

import numpy as np
from igris_core import URDF_JOINT_NAMES
from igris_core.core.config import load_config

from .operator_monitor import OperatorMonitor
from .operator_panel import telemetry_values
from .walk_low_session import WalkLowSession, walk_low_prepare_ready, walk_low_ready


def walk_low_blockers(packet):
    if packet is None:
        return ['No robot telemetry']
    if packet.get('kind')!='READ_ONLY':
        return ['Not live REAL-robot telemetry']
    state=packet.get('robot',{})
    reasons=[]
    if packet.get('ipc_age_s',99)>.5: reasons.append('Monitor IPC stale')
    if state.get('fresh') is not True: reasons.append('RobotState / LowState not fresh')
    if state.get('real') is not True: reasons.append('REAL robot not confirmed')
    if state.get('estop') is not False: reasons.append('E-stop not confirmed clear')
    if state.get('mode')!='WALK_LOW': reasons.append('WALK_LOW not active')
    if state.get('initialized') is not True: reasons.append('Motors not initialized')
    if state.get('torque_on') is not True: reasons.append('Torque not ON')
    return reasons


class WalkLowPanel:
    """REAL-only panel; no body command is sent before an explicit click."""

    def __init__(self,server,adapter,ready,profile,xml,*,mock=False,log_dir=None):
        if mock:
            raise ValueError('WALK_LOW overlay panel requires real monitor mode')
        self.config=load_config(profile);self.adapter=adapter;self.ready=ready
        self.monitor=OperatorMonitor(profile,xml,mock=False);self.requests=SimpleQueue()
        from .real_tow3_buttons import RealTow3Buttons
        self.real_buttons=RealTow3Buttons()
        self.session=WalkLowSession(profile,xml,log_dir or 'artifacts/operator_events',ready)
        self.last=0.;self.last_event=None;self.log=None
        if log_dir:
            Path(log_dir).mkdir(parents=True,exist_ok=True)
            self.log=(Path(log_dir)/f'walk_low_operator_{time.time_ns()}.jsonl').open('x')
        with server.gui.add_folder('IGRIS-C WALK_LOW TOW3 overlay',expand_by_default=True):
            server.gui.add_markdown(
                '### REAL WALK_LOW — arms + waist TOW3 overlay\n'
                'TOW3 controls both arms and waist roll/pitch; app joystick controls waist yaw. '
                'The manufacturer handles walking internally; gait axes remain outside this overlay. '
                'Starting the Viser server and monitor sends no service or LowCmd command.\n\n'
                '**Before enabling:** start the manufacturer walking policy with `heading_command=true`, '
                'then verify fresh WALK_LOW robot state. No external policy LowCmd is required. Physical E-stop remains external.'
            )
            server.gui.add_text('Profile',str(profile),disabled=True)
            self.connect_button=server.gui.add_button('Connect monitor (read-only)')
            self.connect_button.on_click(lambda _:self.requests.put('connect'))
            server.gui.add_button('Disconnect monitor').on_click(lambda _:self.requests.put('disconnect'))
            self.connection=server.gui.add_text('Monitor','Disconnected',disabled=True)
            self.robot_status=server.gui.add_text('Robot / policy','--',disabled=True)
            self.age=server.gui.add_text('Telemetry ages','--',disabled=True)
            self.policy=server.gui.add_text('External policy frame','--',disabled=True)
            self.session_status=server.gui.add_text('WALK_LOW TOW3 session','DISABLED',disabled=True)
            self.confirm=server.gui.add_checkbox(
                'HOME 이동 / 보행 제어 공간 확인 — 실제 자세 전환 승인',False)
            self.prepare_button=server.gui.add_button(
                'Prepare: HOME → WALK STANDBY (WALK_LOW는 제조사 GUI)',disabled=True)
            self.prepare_button.on_click(lambda _:self.requests.put('prepare'))
            self.attach_button=server.gui.add_button(
                'Attach REAL WALK_LOW policy → current arms/waist → wait for right C',disabled=True)
            self.attach_button.on_click(lambda _:self.requests.put('attach'))
            self.tow3_toggle=server.gui.add_button('오른쪽 C 대체 — TOW3 시작 / 재개',disabled=True)
            self.tow3_toggle.on_click(lambda _:self.requests.put('tow3_toggle'))
            server.gui.add_markdown(
                'Prepare requires initialized motors and torque ON, then requests HOME → WALK STANDBY. '
                'Enable LOW-LEVEL WALKMODE in the manufacturer GUI; we only observe its state. '
                'No LOW/WALK enable command or LowCmd is sent while waiting. '
                'An already confirmed HOME is not repeated. '
                'Attach waits at the measured arm/waist pose; no READY skill is executed. '
                'End, FAULT and telemetry loss stop our publisher without Joint Hold or STOP commands. '
                'Policy recovery is not implied by publisher detachment.\n\n'
                'Physical controls after attachment: right C starts/pauses/resumes app tracking; left A runs TOW3 IMU waist reset; '
                'left B toggles arm HOLD; right A is unassigned; right B selects raw TOW3; left C READY is disabled. '
                'Left-horizontal controls waist yaw; right-horizontal has no real-control effect. '
            )
            server.gui.add_button('End TOW3 overlay (no Joint Hold / STOP)').on_click(
                lambda _:self.requests.put('stop'))
            self.blocks=server.gui.add_markdown('- Connect the read-only monitor')
            from .tow3_input_monitor import Tow3InputMonitorPanel
            self.tow3_monitor=Tow3InputMonitorPanel(server)
            with server.gui.add_folder('⚙️ 고급'):
                from .telemetry_recording_panel import TelemetryRecordingPanel
                self.telemetry_recorder=TelemetryRecordingPanel(
                    server,profile,xml,log_dir or 'artifacts/operator_events',mock=mock)
            with server.gui.add_folder('Arm feedback: deg / estimated torque (Nm)'):
                server.gui.add_markdown('`tau_est` is an estimate, not a measured grasp force.')
                self.fields={i:server.gui.add_text(URDF_JOINT_NAMES[i],'N/A',disabled=True)
                             for i in range(15,29)}

    def _request(self, request, packet):
        if request=='connect':
            self.monitor.connect();return
        if request=='disconnect':
            self.monitor.close();return
        if request=='stop':
            self.session.stop();return
        if request in ('attach','prepare'):
            if not self.confirm.value:
                raise RuntimeError('Confirm the WALK_LOW workspace first')
            self.session.start(packet,transition=request=='prepare')
            self.confirm.value=False
            return
        if request=='tow3_toggle':
            status=self.session.snapshot()['status']
            enable=status in ('WAIT_TOW3_ENABLE','TOW3_PAUSED')
            if not enable and not status.startswith('TOW3_'):
                raise RuntimeError('먼저 WALK_LOW TOW3 세션을 연결하세요')
            if enable:
                self.session.tow3_control(True)
                self.session.action('tow3_reconnect',time.monotonic_ns())
            else:
                self.session.tow3_control(False)
            self.real_buttons.set_enabled(enable)
            return
        if request in ('tow3_enable','tow3_pause'):
            if request=='tow3_enable':
                self.session.tow3_control(True)
                self.session.action('tow3_reconnect',time.monotonic_ns())
            else:
                self.session.tow3_control(False)
            self.real_buttons.set_enabled(request=='tow3_enable')
            return

    def update(self,flow,now,source=None,received_ns=0,axes=None,tow3_q31=None,tow3_sequence=None):
        while not self.real_buttons.actions.empty():
            action,stamp=self.real_buttons.actions.get()
            self.session.action(action,stamp)
        while not self.real_buttons.events.empty():
            enabled,stamp=self.real_buttons.events.get()
            if not enabled or time.monotonic_ns()-stamp<=500_000_000:
                self.requests.put('tow3_enable' if enabled else 'tow3_pause')
        packet=self.monitor.snapshot()
        while not self.requests.empty():
            request=self.requests.get()
            try:
                self._request(request,packet)
            except Exception as exc:
                self.session_status.value=f'{type(exc).__name__}: {exc}'
        self.session.heartbeat()
        self.session.tow3_input(source,received_ns,axes)
        if now-self.last<.1:
            return
        self.last=now;packet=self.monitor.snapshot();state=(packet or {}).get('robot',{})
        self.tow3_monitor.update(tow3_q31,received_ns,axes,sequence=tow3_sequence)
        session=self.session.snapshot();status=session['status']
        tow3_active=status=='WAIT_TOW3_ENABLE' or status.startswith('TOW3_')
        self.real_buttons.set_active(tow3_active)
        paused=status in ('WAIT_TOW3_ENABLE','TOW3_PAUSED')
        self.tow3_toggle.label=('오른쪽 C 대체 — TOW3 시작 / 재개' if paused
                                else '오른쪽 C 대체 — TOW3 일시정지')
        self.tow3_toggle.disabled=not tow3_active
        value=telemetry_values(packet)
        idle=self.session.process is None or not self.session.process.is_alive()
        self.attach_button.disabled=not (idle and self.confirm.value and walk_low_ready(packet))
        self.prepare_button.disabled=not (idle and self.confirm.value and walk_low_prepare_ready(packet))
        self.connection.value=self.monitor.error or (packet or {}).get('kind','Disconnected')
        confirmed=state.get('fresh') is True and (packet or {}).get('ipc_age_s',99)<=.5
        self.robot_status.value=(f"{'CONFIRMED' if confirmed else 'STALE / UNCONFIRMED'} "
            f"mode={state.get('mode','N/A')} | torque={state.get('torque_on','N/A')} | "
            f"estop={state.get('estop','N/A')}")
        self.age.value=str(state.get('ages_s',{}))
        self.policy.value=(f"writer={state.get('other_writer','N/A')} | "
            f"age={state.get('external_lowcmd_age_s','N/A')} s | "
            f"input={state.get('input_lowcmd_hz','N/A')} Hz")
        self.session_status.value=status+' '+session.get('error','')
        reasons=walk_low_blockers(packet)
        self.blocks.content=('**Session active:** arms modified on a copied 31-axis policy frame. '
            'Closing/End stops our publisher without a mode command; policy recovery unconfirmed.\n'
            if not idle else '')+'\n'.join('- '+r for r in reasons)
        def number(items,index):
            v=items[index] if index<len(items) else None
            return f'{v:+.3f}' if v is not None and np.isfinite(v) else 'N/A'
        for i,field in self.fields.items():
            field.value=('N/A' if value is None else
                f"q={np.rad2deg(value['joint_q'][i]):+.1f} | joint τ={number(value.get('joint_tau_est',[]),i)} | motor τ={number(value.get('motor_tau_est',[]),i)}")
        event=(status,self.connection.value,flow.state,flow.reason)
        if self.log and event!=self.last_event:
            self.log.write(json.dumps(dict(time=time.time(),walk_low_status=status,
                monitor=self.connection.value,preview_state=flow.state,preview_reason=flow.reason))+'\n');self.log.flush()
        self.last_event=event

    def close(self):
        self.session.close()
        self.monitor.close()
        if self.log:self.log.close()
