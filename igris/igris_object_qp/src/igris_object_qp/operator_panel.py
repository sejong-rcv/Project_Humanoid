"""Hardware monitor panel with optional, explicitly armed hoist trials."""
import json
import time
from pathlib import Path
from queue import SimpleQueue
import numpy as np
from igris_core import URDF_JOINT_NAMES
from igris_core.core.config import load_config
from .core_limits import CoreArmLimits
from .operator_monitor import OperatorMonitor


def readiness_reasons(config,ready,packet):
    reasons=['Body command sender not enabled in this GUI build',
             'core.prepare may request HOME; explicit no-HOME handover not verified']
    modes=tuple(config.get('motion',{}).get('kinematic_modes',()))
    # The first parallel group is waist-only in the hoist profile.  CoreArmLimits
    # describes the fourteen arm axes, so compare only the four arm groups.
    if modes[1:]!=CoreArmLimits.kinematic_modes[1:]:
        reasons.append(f'QP/core arm coordinate modes differ: {CoreArmLimits.kinematic_modes[1:]} / {modes[1:]}')
    if not ready.get('collision_validated',False):
        reasons.append('HOME → READY trajectory is not collision validated')
    reasons.append('Current pose → READY return path is not collision validated')
    if packet is None:reasons.append('No robot telemetry')
    elif packet.get('kind')!='READ_ONLY':reasons.append('Not live real-robot telemetry')
    else:
        robot=packet.get('robot',{})
        if packet.get('ipc_age_s',float('inf'))>.5:reasons.append('Monitor IPC stale')
        if not robot.get('fresh'):reasons.append('core telemetry not fresh')
        if not robot.get('real'):reasons.append('REAL robot not confirmed')
        if robot.get('estop') is not False:reasons.append('E-stop not confirmed clear')
    return reasons


def telemetry_values(packet):
    if packet is None or packet.get('ipc_age_s',float('inf'))>.5:return None
    value=packet.get('lowstate')
    if value is None:return None
    age=value.get('ages_s',{}).get('lowstate')
    q=np.asarray(value.get('joint_q',[]),float)
    if age is None or not np.isfinite(age) or age>.5 or q.shape!=(31,) or not np.isfinite(q).all():return None
    return value


class OperatorPanel:
    def __init__(self,server,adapter,ready,profile,xml,actions,*,mock=False,log_dir=None,allow_real_hold=False):
        from viser.extras import ViserUrdf
        from igris_pyroki.solver import load_pyroki_urdf
        from igris_pyroki.gui._viser_compat import viser_urdf_with_rgba
        self.config=load_config(profile);self.ready=ready;self.actions=actions
        self.monitor=OperatorMonitor(profile,xml,mock=mock);self.requests=SimpleQueue()
        from .real_tow3_buttons import RealTow3Buttons
        self.real_buttons=RealTow3Buttons()
        from .hoist_session import HoistSession
        self.hold_session=HoistSession(profile,xml,log_dir or 'artifacts/operator_events',ready=ready) if allow_real_hold and not mock else None
        self.adapter=adapter;self.last=0.;self.last_event=None
        self.log=None
        if log_dir:
            Path(log_dir).mkdir(parents=True,exist_ok=True)
            self.log=(Path(log_dir)/f'operator_{time.time_ns()}.jsonl').open('x')
        with server.gui.add_folder('IGRIS-C operator console',expand_by_default=True):
            server.gui.add_markdown('**REAL 제어 — 명시적 버튼으로만 시작**' if self.hold_session else '**읽기 전용 — 명령 송신 OFF**')
            self.hold_status=server.gui.add_text('제어 상태 / 오류','DISABLED',disabled=True)
            self.robot_status=server.gui.add_text('Mode / Torque / E-stop','--',disabled=True)
            self.telemetry_warning=server.gui.add_text('수신 경고','--',disabled=True)
            self.telemetry_warning.visible=False
            self.connection=server.gui.add_text('연결','Disconnected',disabled=True)
            self.connect_button=server.gui.add_button('상태 연결 (읽기 전용)')
            self.connect_button.on_click(lambda _:self.requests.put('connect'))
            tabs=server.gui.add_tab_group()
            with tabs.add_tab('🎮 조작'):
                self.tow3_pause=server.gui.add_button('TOW3 일시정지 (팔 목표 유지)',disabled=True)
                self.tow3_pause.on_click(lambda _:self.requests.put('tow3_pause'))
                server.gui.add_button('제어 종료 → 송신 해제 (전신 Hold 없음)').on_click(lambda _:self.requests.put('stop_hold'))
                server.gui.add_markdown('안전 대응: 양팔 목표 HOLD, 허리·하지 기존 명령 유지. 통신/모드 이상은 송신 해제. 종료는 비상정지가 아니며 물리 E-stop은 별도입니다.')
                with server.gui.add_folder('READY 이동',expand_by_default=False):
                    self.ready_confirm=server.gui.add_checkbox('READY: 작업대·박스 제거 / 팔 이동 공간 확인',False)
                    self.ready_button=server.gui.add_button('READY 이동 → TOW3 인계 대기',disabled=True)
                    self.ready_button.on_click(lambda _:self.requests.put('ready_tow3_trial'))
                    server.gui.add_markdown('실제 로봇이 움직입니다. READY 경로의 충돌 안전성은 인증되지 않았습니다. 복귀는 물체 릴리즈 후 수행하세요.')
                with server.gui.add_folder('조작 안내',expand_by_default=False):
                    server.gui.add_markdown('### 🎮 왼쪽 컨트롤러\n\n'
                        '- **A · waist IMU 초기화** — TOW3 기준 재설정\n'
                        '- **B · 양팔 HOLD / 해제** — 허리는 조작 가능\n'
                        '- **C · READY 복귀** — 물체 릴리즈 후 사용\n'
                        '- **스틱 ← → · 허리 회전**\n\n'
                        '### 📦 오른쪽 컨트롤러\n\n'
                        '- **A · 실기 조작에서 미할당** — Object-QP로 전환하지 않음\n'
                        '- **B · TOW3 추종 선택**\n'
                        '- **스틱 ← → · 실기 QP 입력 아님**\n'
                        '- **C · 앱 추종 시작 / 일시정지 / 재개**\n'
                        '- 파지 자세 캡처는 별도 스크립트로 수행\n\n'
                        '### ⚠️ 종료와 표시\n\n'
                        '- **일시정지 / HOLD:** 팔 목표 유지\n'
                        '- **안전 오류:** ARM_SAFETY_HOLD — 양팔 목표 유지, 자동 재개 없음\n'
                        '- **제어 종료 / HOLD 불가:** 송신 해제, 전신 Hold·STOP 호출 없음\n'
                        '- **Torque OFF:** 바디 모터 토크 해제, 지지 필요\n'
                        '- 🟢 계획 자세 / 🔵 실측 자세\n\n'
                        '물리 E-stop은 별도입니다. Object-QP는 별도 프리뷰/오프라인 분석에서만 사용합니다.')
            with tabs.add_tab('⚙️ 고급 제어'):
                with server.gui.add_folder('시험 / 상세 진단',expand_by_default=False):
                    server.gui.add_text('Profile',str(profile),disabled=True)
                    server.gui.add_text('Monitor source','MOCK' if mock else 'IG17 read-only',disabled=True)
                    self.age=server.gui.add_text('Telemetry ages','--',disabled=True)
                    self.workflow=server.gui.add_text('Preview workflow / reason','--',disabled=True)
                    self.enable_hold=server.gui.add_button('현재 자세 Hold 시험',disabled=True)
                    self.enable_hold.on_click(lambda _:self.requests.put('enable_hold'))
                    self.shoulder_button=server.gui.add_button('왼쪽 어깨 +3° / 복귀 시험',disabled=True)
                    self.shoulder_button.on_click(lambda _:self.requests.put('shoulder_trial'))
                    server.gui.add_button('상태 모니터 연결 해제 (제어 종료 아님)').on_click(lambda _:self.requests.put('disconnect'))
                    self.blocks=server.gui.add_markdown('Checking configuration…')
                with server.gui.add_folder('관절 / 추정 토크 상세',expand_by_default=False):
                    server.gui.add_markdown('Raw joint/motor tau_est are estimates, not measured gripping force. '
                        'Missing or stale values show N/A. Mock mode provides no torque values.')
                    self.fields={i:server.gui.add_text(URDF_JOINT_NAMES[i],'N/A',disabled=True) for i in [0,*range(15,29)]}
                server.gui.add_markdown('**제조사 모드·전신 동작 제어** — 이동 공간과 호이스트 지지를 확인하세요. LOW 진입 전 HOME preset이 필요합니다.')
                self.tow3_enable=server.gui.add_button('TOW3 인계 / 재개',disabled=True)
                self.tow3_enable.on_click(lambda _:self.requests.put('tow3_enable'))
                self.resume_button=server.gui.add_button('현재 LOW에 연결 / 재개',disabled=True)
                self.resume_button.on_click(lambda _:self.requests.put('resume_low'))
                with server.gui.add_folder('초기 준비',expand_by_default=False):
                    self.prepare_confirm=server.gui.add_checkbox('호이스트 고정 / HOME 이동 공간 확인',False)
                    self.prepare_button=server.gui.add_button('초기화 + Torque ON + HOME + LOW',disabled=True)
                    self.prepare_button.on_click(lambda _:self.requests.put('prepare_hold'))
                with server.gui.add_folder('🏠 제조사 Preset',expand_by_default=False):
                    server.gui.add_markdown('제어 종료 후 사용하세요. **전신 이동 가능** — 호이스트·이동 공간·물체 릴리즈를 확인하세요. Torque ON·LOW 전환은 자동 실행하지 않습니다.')
                    self.preset_confirm=server.gui.add_checkbox('전신 이동 공간과 지지 확인 — preset 이동 승인',False)
                    self.home_preset=server.gui.add_button('🏠 HOME pose',disabled=True)
                    self.walk_preset=server.gui.add_button('🚶 WALK_STANDBY preset',disabled=True)
                    self.home_preset.on_click(lambda _:self.requests.put('preset_HOME'))
                    self.walk_preset.on_click(lambda _:self.requests.put('preset_WALK_STANDBY'))
                    server.gui.add_markdown('HOME: 제조사 기본 자세 / WALK_STANDBY: 보행 대기 자세 (보행 시작 아님)')
                with server.gui.add_folder('🔌 바디 Torque ON / OFF',expand_by_default=False):
                    server.gui.add_markdown('**Torque ON은 모터를 활성화합니다.** 초기화 완료·제어 종료 상태에서 사용하며 HOME이나 LOW로 자동 전환하지 않습니다.')
                    self.torque_on_confirm=server.gui.add_checkbox('로봇 지지·주변 확인 — 바디 Torque ON 승인',False)
                    self.torque_on_button=server.gui.add_button('바디 Torque ON',disabled=True)
                    self.torque_on_button.on_click(lambda _:self.requests.put('preset_TORQUE_ON'))
                    server.gui.add_markdown('**팔·허리·하지의 지지력이 사라질 수 있습니다.** 호이스트·물체 지지를 먼저 확인하세요. 별도 핸드 Torque OFF는 포함하지 않습니다.')
                    self.torque_off_confirm=server.gui.add_checkbox('로봇과 물체 지지 확인 — 바디 Torque OFF 승인',False)
                    self.torque_off_button=server.gui.add_button('제어 종료 후 바디 Torque OFF',disabled=True)
                    self.torque_off_button.on_click(lambda _:self.requests.put('torque_off'))
        self.root=server.scene.add_frame('/measured_robot',position=(0,0,.89064),show_axes=False,visible=False)
        self.model=viser_urdf_with_rgba(ViserUrdf,server,load_pyroki_urdf(load_meshes=True),
            root_node_name='/measured_robot/robot',rgba=(45,125,245,.55))
        self.blocks.content='\n'.join('- '+r for r in readiness_reasons(self.config,ready,None))

    def update(self,flow,now,source=None,received_ns=0,axes=None):
        while not self.real_buttons.actions.empty():
            action,stamp=self.real_buttons.actions.get()
            if self.hold_session:self.hold_session.action(action,stamp)
        while not self.real_buttons.events.empty():
            enabled,stamp=self.real_buttons.events.get()
            if not enabled or time.monotonic_ns()-stamp<=500_000_000:
                self.requests.put('tow3_enable' if enabled else 'tow3_pause')
        while not self.requests.empty():
            request=self.requests.get()
            if request=='connect':self.monitor.connect()
            elif request=='resume_low' and self.hold_session:
                try:self.hold_session.start(self.monitor.snapshot(),trial='resume')
                except Exception as exc:self.hold_status.value=str(exc)
            elif request in ('enable_hold','shoulder_trial','ready_trial','ready_tow3_trial') and self.hold_session:
                try:
                    trial={'shoulder_trial':'shoulder','ready_trial':'ready_tow3','ready_tow3_trial':'ready_tow3','enable_hold':'hold'}[request]
                    if trial in ('ready','ready_tow3') and not self.ready_confirm.value:raise RuntimeError('Confirm cleared READY workspace first')
                    if self.hold_session.process:self.hold_session.enable(self.monitor.snapshot(),trial=trial)
                    else:self.hold_session.start(self.monitor.snapshot(),trial=trial)
                except Exception as exc:self.hold_status.value=str(exc)
            elif request=='prepare_hold' and self.hold_session:
                try:
                    if not self.prepare_confirm.value:raise RuntimeError('Confirm hoist and HOME clearance first')
                    self.hold_session.start(self.monitor.snapshot(),prepare=True)
                    self.prepare_confirm.value=False
                except Exception as exc:self.hold_status.value=str(exc)
            elif request=='stop_hold':
                if self.hold_session:self.hold_session.stop()
            elif request=='torque_off' and self.hold_session:
                try:
                    if not self.torque_off_confirm.value:raise RuntimeError('로봇과 물체 지지 확인이 필요합니다')
                    self.hold_session.request_torque_off()
                    self.torque_off_confirm.value=False
                    self.real_buttons.set_active(False)
                except Exception as exc:self.hold_status.value=str(exc)
            elif request in ('preset_HOME','preset_WALK_STANDBY','preset_TORQUE_ON') and self.hold_session:
                try:
                    confirmation=self.torque_on_confirm if request=='preset_TORQUE_ON' else self.preset_confirm
                    if not confirmation.value:raise RuntimeError('동작 승인 체크가 필요합니다')
                    self.hold_session.request_preset(self.monitor.snapshot(),request.removeprefix('preset_'))
                    confirmation.value=False
                except Exception as exc:self.hold_status.value=str(exc)
            elif request in ('tow3_enable','tow3_pause') and self.hold_session:
                try:
                    self.hold_session.tow3_control(request=='tow3_enable')
                    self.real_buttons.set_enabled(request=='tow3_enable')
                except Exception as exc:self.hold_status.value=str(exc)
            else:self.monitor.close()
        if self.hold_session:self.hold_session.heartbeat()
        if self.hold_session:self.hold_session.tow3_input(source,received_ns,axes)
        if now-self.last<.1:return
        self.last=now;packet=self.monitor.snapshot();value=telemetry_values(packet)
        from .hoist_session import hold_ready,prepare_ready
        robot_state=(packet or {}).get('robot',{})
        idle_session=self.hold_session and (self.hold_session.process is None or not self.hold_session.process.is_alive())
        self.resume_button.disabled=not (idle_session and hold_ready(packet))
        self.prepare_button.disabled=not (idle_session and self.prepare_confirm.value and prepare_ready(packet))
        off_busy=bool(self.hold_session and (self.hold_session.torque_off_pending is not None or
            self.hold_session.snapshot()['status']=='TORQUE_OFF_REQUESTING'))
        self.torque_off_button.disabled=not (self.hold_session and self.torque_off_confirm.value and not off_busy)
        from .hoist_session import preset_ready
        preset_enabled=bool(idle_session and not off_busy and self.preset_confirm.value and preset_ready(packet))
        self.home_preset.disabled=self.walk_preset.disabled=not preset_enabled
        self.torque_on_button.disabled=not (idle_session and not off_busy and self.torque_on_confirm.value
                                           and preset_ready(packet,torque_on=True))
        self.enable_hold.disabled=not (self.hold_session and (self.hold_session.process is None or self.hold_session.snapshot()['status']=='READY_LOW') and hold_ready(packet))
        self.shoulder_button.disabled=self.enable_hold.disabled
        self.ready_button.disabled=self.enable_hold.disabled or not self.ready_confirm.value
        session_status=self.hold_session.snapshot()['status'] if self.hold_session else ''
        tow3_active=session_status=='WAIT_TOW3_ENABLE' or session_status.startswith('TOW3_')
        self.real_buttons.set_active(tow3_active)
        self.tow3_enable.disabled=not tow3_active or source is None
        self.tow3_pause.disabled=not tow3_active
        if self.hold_session and self.hold_session.process:
            h=self.hold_session.snapshot();self.hold_status.value=h['status']+' '+h.get('error','')
            if h.get('safety_status') and h['safety_status']!=h['status']:
                self.hold_status.value+=' | '+h['safety_status']+' '+h.get('safety_error','')
        self.connection.value=self.monitor.error or (packet or {}).get('kind','Disconnected')
        robot=(packet or {}).get('robot',{})
        confirmed=robot.get('fresh') is True and (packet or {}).get('ipc_age_s',99)<=.5
        self.robot_status.value=f"{'CONFIRMED' if confirmed else 'STALE / UNCONFIRMED'} mode={robot.get('mode','N/A')} | torque={robot.get('torque_on','N/A')} | estop={robot.get('estop','N/A')}"
        self.age.value=str(robot.get('ages_s',{}))
        self.telemetry_warning.value=robot.get('telemetry_warning') or '--'
        self.telemetry_warning.visible=bool(robot.get('telemetry_warning'))
        self.workflow.value=f'{flow.state} | {flow.reason}'
        self.blocks.content='\n'.join('- '+r for r in readiness_reasons(self.config,self.ready,packet))
        if self.hold_session:
            self.blocks.content='**QP and preview buttons do not command the real robot.**\nOnly the explicit REAL trial buttons control hardware.\n'+ '\n'.join('- '+r for r in readiness_reasons(self.config,self.ready,packet)[2:])
        self.root.visible=value is not None
        if value is not None:self.model.update_cfg(self.adapter.to_pyroki(value['joint_q']))
        def number(items,index):
            v=items[index] if index<len(items) else None
            return f'{v:+.3f}' if v is not None and np.isfinite(v) else 'N/A'
        for i,field in self.fields.items():
            field.value=('N/A' if value is None else
                f"q={np.rad2deg(value['joint_q'][i]):+.1f} | joint τ={number(value.get('joint_tau_est',[]),i)} | motor τ={number(value.get('motor_tau_est',[]),i)}")
        event=(flow.state,flow.reason,self.connection.value)
        if self.log and event!=self.last_event:
            self.log.write(json.dumps(dict(time=time.time(),state=flow.state,reason=flow.reason,
                monitor=self.connection.value,command_transmission=bool(self.hold_session and self.hold_session.process and self.hold_session.process.is_alive())))+'\n');self.log.flush()
        self.last_event=event

    def close(self):
        if self.hold_session:self.hold_session.close()
        self.monitor.close()
        if self.log:self.log.close()
