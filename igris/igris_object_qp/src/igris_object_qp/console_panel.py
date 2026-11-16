"""Unified operator GUI. Construction does not command the robot."""
import time
from pathlib import Path
from queue import SimpleQueue
from .operator_monitor import OperatorMonitor
from .operator_panel import telemetry_values
from .hoist_session import prepare_ready, hold_ready
from .walk_low_session import (walk_low_ready, walk_low_prepare_ready,
                               walk_low_transition_ready)
from .real_tow3_buttons import RealTow3Buttons
from .button_diagnostics import ButtonDiagnostics
from .console_session import ConsoleSession, lowcmd_resume_ready
from .gui_waist_jog import (GuiWaistJog, LEFT_DIRECTION, RIGHT_DIRECTION,
                            SOURCE_GUI, SOURCE_JOYSTICK, scoped_button_row_css,
                            waist_jog_allowed)
from .walk_low_confirmation import WalkLowConfirmation


def walk_low_activation_ready(packet, clear_confirmed, ground_confirmed, *,
                              standby_completed=False):
    return (bool(clear_confirmed) and bool(ground_confirmed)
            and walk_low_transition_ready(packet,standby_completed=standby_completed))


def walk_low_gate_reason(packet, *, session_present, busy, clear_confirmed,
                         ground_confirmed, standby_completed):
    """Explain the existing transition gate; never grant command authority."""
    if not session_present:return 'read_only','제어 실행 옵션이 없는 읽기 전용 GUI입니다.'
    if not packet or packet.get('kind')!='READ_ONLY':
        return 'no_telemetry','상태 연결 (읽기 전용)을 먼저 연결하세요.'
    if packet.get('ipc_age_s',99)>.5:return 'stale_ipc','상태 모니터 전달이 지연되어 대기 중입니다.'
    state=packet.get('robot',{})
    if state.get('fresh') is not True:return 'stale_telemetry','최신 로봇 상태 수신을 기다리는 중입니다.'
    if state.get('mode')=='WALK_LOW':
        return 'already_walk_low','이미 WALK_LOW입니다. 전환 없이 TOW3 연결을 사용합니다.'
    if busy:return 'busy','준비 동작 또는 제어 세션이 진행 중입니다.'
    for key,expected,text in (
            ('real',True,'실로봇 상태가 확인되지 않았습니다.'),
            ('initialized',True,'로봇 초기화가 확인되지 않았습니다.'),
            ('torque_on',True,'Torque ON이 확인되지 않았습니다.'),
            ('estop',False,'E-stop 해제가 확인되지 않았습니다.'),
            ('other_writer',False,'다른 LowCmd 송신 여부를 확인하세요.')):
        if state.get(key) is not expected:return key,text
    mode=state.get('mode')
    if mode not in ('HIGH_MOTION_STANDBY','WALK_HIGH_MOTION_STANDBY'):
        return 'not_standby',f'Walk Standby 완료 대기 중입니다. 현재 mode={mode}'
    if state.get('need_to_go_home') is not False or state.get('home_progress')!=1:
        return 'home_unconfirmed','HOME / preset 완료 상태가 확인되지 않았습니다.'
    if mode=='HIGH_MOTION_STANDBY' and not standby_completed:
        return 'missing_standby_receipt','이 GUI의 Walk Standby 완료 기록이 없거나 무효화됐습니다.'
    if not clear_confirmed:return 'confirm_clear','주변 장애물 확인 체크가 필요합니다.'
    if not ground_confirmed:return 'confirm_ground','Walk Standby 이후 바닥 지지 확인 체크가 필요합니다.'
    if walk_low_activation_ready(packet,clear_confirmed,ground_confirmed,
                                 standby_completed=standby_completed):
        return 'ready','전환 가능 — 버튼을 누른 뒤 확인 창에서 실행하세요.'
    return 'blocked','전환 조건을 확인 중입니다.'


def mode_guidance(mode):
    """Display-only guidance for the selected mode, not observed robot state."""
    actual_mode = ('\n\n모드 선택만으로 로봇 모드가 바뀌지는 않습니다. '
                   '실제 상태는 상단 **Mode / Torque / E-stop**에서 확인하세요.')
    if mode == '보행 모드':
        return (
            '**보행 모드 안내**\n\n'
            '1. 호이스트 고정·이동 공간 확인 후 HOME을 완료합니다.\n'
            '2. **Walk Standby — preset 이동**을 실행하고 완료를 확인합니다.\n'
            '3. 그다음 로봇을 바닥에 내려 지지·주변 장애물을 확인합니다.\n'
            '4. **WALK_LOW 전환** → 확인 창의 **실행**을 누릅니다.\n'
            '5. 실제 WALK_LOW 확인 후 **WALK_LOW TOW3 연결** → **오른쪽 C**로 추종을 시작합니다.\n\n'
            '중간에 일반 LowCmd는 켜지 않습니다. **READY는 선택 동작**이며, '
            '하지는 제조사 보행 정책이 담당합니다. 이미 WALK_LOW이면 준비·전환 단계를 반복하지 않고 '
            '**WALK_LOW TOW3 연결**을 사용합니다.' + actual_mode,
            '**보행 모드 주의:** Arm Hold는 양팔만 홀드합니다. '
            '**Joint Hold는 전신 명령으로 제조사 보행 정책에도 개입합니다.** '
            '물리 E-stop이 아니며 통신에 의존합니다. 자동 오류 처리에서는 호출하지 않습니다.',
        )
    return (
        '**호이스트 안내**\n\n'
        '1. 초기 준비가 필요하면 호이스트 고정·HOME 이동 공간을 확인하고 HOME을 완료합니다.\n'
        '2. 주변 장애물을 확인한 뒤 **LowCmd**로 연결합니다. 이미 LOW이면 현재 자세에서 연결합니다.\n'
        '3. 현재 자세에서 TOW3 인계를 기다리며, **오른쪽 C**로 추종을 시작합니다.\n\n'
        '호이스트 지지를 유지하세요. **READY는 선택 동작**이며 반드시 거칠 필요는 없습니다. '
        '재연결은 **TOW3 연결** 버튼을 사용합니다.' + actual_mode,
        '**호이스트:** Arm Hold는 양팔만, 수동 **Joint Hold는 전신**을 홀드합니다. '
        'Joint Hold는 물리 E-stop이 아니며 통신에 의존합니다. 자동 오류 처리에서는 호출하지 않습니다.',
    )


class ConsolePanel:
    def __init__(self,server,adapter,ready,profile,xml,actions,*,mock=False,log_dir=None,allow_real_hold=False,allow_walk_steps=False):
        from viser.extras import ViserUrdf
        from igris_pyroki.solver import load_pyroki_urdf
        from igris_pyroki.gui._viser_compat import viser_urdf_with_rgba
        self.monitor=OperatorMonitor(profile,xml,mock=mock)
        self.requests=SimpleQueue()
        self.button_diagnostics=ButtonDiagnostics(log_dir or 'artifacts/operator_events')
        self.real_buttons=RealTow3Buttons(observer=self.button_diagnostics.record)
        self.session=ConsoleSession(profile,xml,log_dir or 'artifacts/operator_events',ready) if allow_real_hold and not mock else None
        from .record_handoff import RecordHandoff
        self.record_handoff=RecordHandoff(self.session) if self.session else None
        self.adapter=adapter; self.last=0.; self.error=''
        self.walk_low_confirmation=WalkLowConfirmation()
        self._last_gate_context=None;self._gate_context_text='not_evaluated'
        with server.gui.add_folder('IGRIS-C operator console',expand_by_default=True):
            self.status=server.gui.add_text('제어 상태 / 오류','DISABLED',disabled=True)
            self.robot_status=server.gui.add_text('Mode / Torque / E-stop','--',disabled=True)
            self.connect=server.gui.add_button('상태 연결 (읽기 전용)')
            self.connect.on_click(lambda _:self._enqueue('connect'))
            tabs=server.gui.add_tab_group()
            with tabs.add_tab('🎮 조작'):
                with server.gui.add_folder('초기 준비',expand_by_default=True):
                    self.home_confirm=server.gui.add_checkbox('호이스트 고정 / HOME 이동 공간 확인',False)
                    self.home_button=server.gui.add_button('초기화 + Torque ON + HOME',disabled=True)
                    self.home_button.on_click(lambda _:self._enqueue('initialize_home'))
                with server.gui.add_folder('Ready',expand_by_default=True):
                    self.clear_confirm=server.gui.add_checkbox('주변 장애물이 없는지 확인',False)
                    self.ground_confirm=server.gui.add_checkbox('Walk Standby → WALK_LOW 전환: 로봇이 바닥에 지지되어 있나요?',False)
                    self.ground_confirm.visible=False
                    self.mode=server.gui.add_dropdown('제어 모드',('호이스트','보행 모드'),initial_value='호이스트')
                    self.mode.on_update(lambda _:self._enqueue('mode'))
                    self.mode_guide=server.gui.add_markdown(mode_guidance(self.mode.value)[0])
                    self.standby_button=server.gui.add_button('Walk Standby — preset 이동',disabled=True)
                    self.standby_button.on_click(lambda _:self._enqueue('standby'))
                    self.walk_low_button=server.gui.add_button('WALK_LOW 전환',disabled=True,visible=False)
                    self.walk_low_button.on_click(lambda event:self.walk_low_confirmation.request(
                        event,self._enqueue))
                    self.walk_low_state=server.gui.add_text('WALK_LOW 전환 상태','--',
                                                            disabled=True,visible=False)
                    self.low_button=server.gui.add_button('LowCmd',disabled=True)
                    self.low_button.on_click(lambda _:self._enqueue('start_mode'))
                    self.lowcmd_stop=server.gui.add_button('LowCmd 송신 정지',disabled=True)
                    self.lowcmd_stop.on_click(lambda _:self._enqueue('stop_lowcmd'))
                    self.lowcmd_resume=server.gui.add_button('LowCmd 송신 재개 — 현재 자세',disabled=True)
                    self.lowcmd_resume.on_click(lambda _:self._enqueue('resume_lowcmd'))
                    server.gui.add_markdown('**LowCmd 송신 정지**는 Viser의 송신 세션을 해제합니다. '
                        'ACT 종료 후 **송신 재개**하면 현재 자세에서 연결하며 HOME/READY로 이동하지 않습니다. '
                        'TOW3 추종은 오른쪽 C로 별도 시작합니다. 토크 OFF나 비상정지가 아닙니다.')
                    self.ready_button=server.gui.add_button('Init Pose — READY 준비 / 끝 자세 복귀',disabled=True)
                    self.ready_button.on_click(lambda _:self._enqueue('ready_move'))
                    self.pre_grasp_button=server.gui.add_button('pre grasp pose',disabled=True)
                    self.pre_grasp_button.on_click(lambda _:self._enqueue('pre_grasp_pose'))
                    self.post_grasp_button=server.gui.add_button('post grasp pose',disabled=True)
                    self.post_grasp_button.on_click(lambda _:self._enqueue('post_grasp_pose'))
                    self.goto_home_button=server.gui.add_button('Ready → Home — 역재생',disabled=True)
                    self.goto_home_button.on_click(lambda _:self._enqueue('goto_home'))
                    self.ready_result=server.gui.add_text('Init / pre·post grasp / Ready → Home 결과','--',disabled=True)
                    server.gui.add_markdown('**Init Pose**: 최초에는 READY 궤적을 재생하고, 작업 도중에는 '
                        '현재 양팔 자세에서 READY 마지막 자세로 연결합니다. 허리는 이동 대상이 아닙니다. '
                        '**pre grasp pose / post grasp pose**: LowCmd/TOW3 연결 후 각각 저장된 양팔 자세로 이동하고 추종 대기합니다. '
                        '주변 장애물 확인 후 누르세요. 허리·하체 목표는 바꾸지 않습니다. '
                        '**Ready → Home**은 녹화 시작 자세로 역재생합니다. 제조사 HOME preset과 다릅니다. '
                        '역방향 경로의 장애물도 확인해주세요.')
                self.reconnect=server.gui.add_button('TOW3 연결',disabled=True)
                self.reconnect.on_click(lambda _:self._enqueue('reconnect'))
                self.right_c_fallback=server.gui.add_button(
                    '▶ TOW3 추종 시작 / 재개 · 물리 오른쪽 C와 동일',disabled=True)
                self.right_c_fallback.on_click(lambda _:self._enqueue('tow3_right_c'))
                server.gui.add_markdown('연결은 현재 자세에서 대기합니다. **오른쪽 C**: 추종 시작 / 팔·허리 일시정지 / 재개. **왼쪽 A**: TOW3 IMU 허리 초기화. **왼쪽 B**: 양팔만 Hold, 허리 조작 유지. READY는 별도 요청입니다.')
                server.gui.add_markdown('기존 TOW3 수신값에 양팔 제어를 다시 연결합니다. 전환 보간은 유지합니다.')
                with server.gui.add_folder('허리 회전',expand_by_default=True):
                    self.waist_source=server.gui.add_dropdown(
                        '입력 소스',(SOURCE_JOYSTICK,SOURCE_GUI),initial_value=SOURCE_JOYSTICK)
                    self.waist_left=server.gui.add_button('◀ 왼쪽',disabled=True)
                    self.waist_right=server.gui.add_button('오른쪽 ▶',disabled=True)
                    css=scoped_button_row_css(self.waist_left,self.waist_right)
                    if css:server.gui.add_html(css)
                    server.gui.add_markdown(
                        '**GUI 버튼** 선택 후 누르는 동안 회전합니다. 떼면 회전 입력이 0이 됩니다. '
                        '입력이 200ms 이상 갱신되지 않으면 다음 제어 주기에서 입력을 끕니다. '
                        '기존 허리 속도 제한은 유지합니다.')
                    self.gui_waist_jog=GuiWaistJog(
                        self.waist_source,self.waist_left,self.waist_right)
                    self.waist_source.on_update(self.gui_waist_jog.on_source_update)
                    async def waist_left_hold(event):
                        await self.gui_waist_jog.hold(event,LEFT_DIRECTION)
                    async def waist_left_release(event):
                        await self.gui_waist_jog.release(event,LEFT_DIRECTION)
                    async def waist_right_hold(event):
                        await self.gui_waist_jog.hold(event,RIGHT_DIRECTION)
                    async def waist_right_release(event):
                        await self.gui_waist_jog.release(event,RIGHT_DIRECTION)
                    self.waist_left.on_hold(waist_left_hold,callback_hz=20.0)
                    self.waist_left.on_click(waist_left_release)
                    self.waist_right.on_hold(waist_right_hold,callback_hz=20.0)
                    self.waist_right.on_click(waist_right_release)
                self.arm_hold=server.gui.add_button('Arm Hold — 양팔만 홀드',disabled=True)
                self.arm_hold.on_click(lambda _:self._enqueue('arm_hold'))
                self.joint_hold=server.gui.add_button('Joint Hold — 전신 홀드',disabled=True)
                self.joint_hold.on_click(lambda _:self._enqueue('joint_hold'))
                self.hold_guide=server.gui.add_markdown(mode_guidance(self.mode.value)[1])
                self.end_confirm=server.gui.add_checkbox('제어를 종료합니다.',False)
                self.end_button=server.gui.add_button('제어 종료',disabled=True)
                self.end_button.on_click(lambda _:self._enqueue('end'))
            with tabs.add_tab('🚶 한 걸음'):
                from .walk_step_panel import WalkStepPanel
                self.walk_steps=WalkStepPanel(server,profile,xml,log_dir or 'artifacts/operator_events',
                                             allowed=allow_walk_steps and not mock)
            with tabs.add_tab('📊 모니터링'):
                from .upper_limb_monitor import UpperLimbMonitorPanel
                from .tow3_input_monitor import Tow3InputMonitorPanel
                self.upper_monitor=UpperLimbMonitorPanel(server)
                with server.gui.add_folder('TOW3 입력 · 원본 DDS (읽기 전용)',expand_by_default=False):
                    self.tow3_monitor=Tow3InputMonitorPanel(server,folder=False)
            with tabs.add_tab('⚙️ 고급'):
                self.shoulder_interpolation=server.gui.add_button(
                    '어깨 추종 보간: ON',disabled=self.session is None)
                self.shoulder_interpolation.on_click(lambda _:self._enqueue('toggle_shoulder_interpolation'))
                server.gui.add_markdown('클릭하여 ON/OFF 전환 · 기본 ON · 다음 입력부터 적용. '
                    'OFF는 양쪽 어깨 pitch/roll/yaw의 추종 스무딩만 해제합니다. '
                    '어깨 속도 제한, 시작·재개 블렌딩, 팔꿈치·손목·허리 보간은 유지됩니다. '
                    'OFF에서는 어깨 가감속이 급해질 수 있습니다.')
                with server.gui.add_folder('시험 / 상세 진단',expand_by_default=False):
                    server.gui.add_text('Hoist profile',str(profile),disabled=True)
                    server.gui.add_text('Walk profile',str(Path(profile).with_name('ig17.walk_low_object_qp.toml')),disabled=True)
                    self.connection=server.gui.add_text('연결','Disconnected',disabled=True)
                    self.age=server.gui.add_text('Telemetry ages','--',disabled=True)
                    self.warning=server.gui.add_text('수신 경고','--',disabled=True)
                    self.workflow=server.gui.add_text('Workflow','--',disabled=True)
                    self.button_state=server.gui.add_text('TOW3 물리 버튼 상태','--',disabled=True)
                    self.button_reason=server.gui.add_text('TOW3 물리 버튼 최근 판정','--',disabled=True)
                    self.button_log=server.gui.add_text('TOW3 물리 버튼 로그',
                        str(getattr(getattr(self,'button_diagnostics',None),'path','--')),disabled=True)
                    self.hold_test=server.gui.add_button('현재 자세 Hold 시험',disabled=True)
                    self.hold_test.on_click(lambda _:self._enqueue('test_hold'))
                    self.shoulder_test=server.gui.add_button('왼쪽 어깨 +3° / 복귀 시험',disabled=True)
                    self.shoulder_test.on_click(lambda _:self._enqueue('test_shoulder'))
                    server.gui.add_button('상태 모니터 연결 해제').on_click(lambda _:self._enqueue('disconnect'))
                from .tow_load_panel import TowLoadPanel
                self.load_panel=TowLoadPanel(server,self.session)
                from .telemetry_recording_panel import TelemetryRecordingPanel
                self.telemetry_recorder=TelemetryRecordingPanel(
                    server,profile,xml,log_dir or 'artifacts/operator_events',mock=mock)
        def on_client_disconnect(client):
            self.walk_low_confirmation.disconnect(client)
            self.gui_waist_jog.on_client_disconnect(client)
            self.walk_steps.disconnect(client)
        server.on_client_disconnect(on_client_disconnect)
        self.root=server.scene.add_frame('/measured_robot',position=(0,0,.89064),show_axes=False,visible=False)
        self.model=viser_urdf_with_rgba(ViserUrdf,server,load_pyroki_urdf(load_meshes=True),
            root_node_name='/measured_robot/robot',rgba=(45,125,245,.55))

    def _enqueue(self, request):
        self.requests.put((request,'gui',time.monotonic_ns()))

    def _refresh_mode_guidance(self):
        for handle, content in zip((self.mode_guide,self.hold_guide),mode_guidance(self.mode.value)):
            if getattr(handle,'content',None)!=content:
                handle.content=content

    def _refresh_walk_low_gate(self,packet,*,busy,standby_completed):
        walking=self.mode.value=='보행 모드'
        standby_complete=walking and walk_low_transition_ready(
            packet,standby_completed=standby_completed)
        self.ground_confirm.visible=standby_complete
        self.ground_confirm.disabled=not standby_complete
        if not standby_complete:self.ground_confirm.value=False
        self.walk_low_button.visible=walking
        self.walk_low_button.disabled=not(walking and self.session and not busy
            and walk_low_activation_ready(packet,self.clear_confirm.value,
                self.ground_confirm.value,standby_completed=standby_completed))
        self.walk_low_state.visible=walking
        if not walking:return
        reason,text=walk_low_gate_reason(packet,session_present=self.session is not None,
            busy=busy,clear_confirmed=self.clear_confirm.value,
            ground_confirmed=self.ground_confirm.value,standby_completed=standby_completed)
        invalidation=getattr(self.session,'_standby_invalidated_reason','')
        if reason=='missing_standby_receipt' and invalidation:text+=f' ({invalidation})'
        self.walk_low_state.value=text
        state=(packet or {}).get('robot',{})
        context=(reason,state.get('mode'),standby_completed,invalidation,busy,
                 self.clear_confirm.value,self.ground_confirm.value)
        if context==getattr(self,'_last_walk_low_gate',None):return
        self._last_walk_low_gate=context
        self._button_record('walk_low_gate',reason=reason,message=text,
            mode=state.get('mode'),standby_completed=standby_completed,
            invalidation=invalidation,busy=busy,enabled=not self.walk_low_button.disabled,
            clear_confirmed=self.clear_confirm.value,ground_confirmed=self.ground_confirm.value,
            ipc_age_s=(packet or {}).get('ipc_age_s'),ages_s=state.get('ages_s'),
            flags={key:state.get(key) for key in ('fresh','real','initialized','torque_on',
                   'estop','other_writer','need_to_go_home','home_progress')})

    def _diagnostic_context(self, session=None):
        session=self.session if session is None else session
        context=dict(session=session is not None,button_active=self.real_buttons.active,
                     button_enabled=self.real_buttons.enabled)
        if session is None:return context
        target=getattr(session,'active',None);process=getattr(target,'process',None)
        try:context['process_alive']=bool(process and process.is_alive())
        except Exception:context['process_alive']=None
        context['pending']=getattr(session,'pending',None)
        try:context['status']=(session.snapshot() or {}).get('status')
        except Exception:context['status']=None
        return context

    def _button_record(self,event,**fields):
        diagnostics=getattr(self,'button_diagnostics',None)
        if diagnostics is not None:
            try:diagnostics.record(event,**fields)
            except Exception:pass

    def _refresh_button_diagnostics(self):
        try:
            state=self.real_buttons.diagnostic_snapshot();diag=self.button_diagnostics.snapshot()
            self.button_state.value=(f"active={state['active']} enabled={state['enabled']} "
                                     f"buttons={state['buttons']}")
            self.button_reason.value=(f"gate={self._gate_context_text} | button={state['reason']} | "
                                      f"{diag['event']}: {diag['reason']}")
            suffix=f" | dropped={diag['dropped']} errors={diag['errors']}"
            if diag['error']:suffix+=f" ({diag['error']})"
            self.button_log.value=diag['path']+suffix
        except Exception:pass

    def _record_gate_context(self, *, session_present, process_alive, pending, status, active):
        pending_key=None if pending is None else repr(pending)
        key=(session_present,process_alive,pending_key,status,active)
        if not session_present:reason='no_session'
        elif not process_alive:reason='process_not_alive'
        elif pending is not None:reason='pending'
        elif not (status=='WAIT_TOW3_ENABLE' or str(status).startswith('TOW3_')):
            reason='status_not_tow3'
        else:reason='active'
        self._gate_context_text=(f"{reason}; session={session_present} process_alive={process_alive} "
                                 f"pending={pending is not None} status={status} active={active}")
        if key!=getattr(self,'_last_gate_context',None):
            self._last_gate_context=key
            self._button_record('gate_context',reason=reason,session=session_present,
                process_alive=process_alive,pending=pending,status=status,active=active)

    def _request(self, request, packet):
        handoff=getattr(self,'record_handoff',None)
        if handoff and handoff.busy:
            if request=='stop_lowcmd':
                handoff.cancel('Viser operator cancelled Record Studio handoff', release_sender=True)
                self.real_buttons.set_active(False)
                return
            raise RuntimeError('Record Studio pose 인계 중입니다. 동작만 중단 후 다시 조작하세요')
        # Explicit mode/preset/end operations withdraw walking velocity first;
        # ordinary TOW3/Arm Hold requests do not own this independent input.
        if isinstance(request,str) and request in ('disconnect','mode','initialize_home',
                'standby','joint_hold','end','stop_lowcmd'):
            steps=getattr(self,'walk_steps',None)
            if steps is not None:steps.session.stop('console_'+request)
        if isinstance(request,dict):
            if request.get('command')!='activate_walk_low':
                raise ValueError('unknown GUI request')
            if not self.walk_low_confirmation.consume(request):
                raise RuntimeError('WALK_LOW 전환 확인이 만료되었거나 이미 사용되었습니다')
            request='activate_walk_low'
        elif request=='activate_walk_low':
            raise RuntimeError('WALK_LOW 전환은 해당 브라우저 확인창의 실행 버튼이 필요합니다')
        if request=='connect': self.monitor.connect(); return
        if request=='disconnect': self.monitor.close(); return
        s=self.session
        if s is None: raise RuntimeError('읽기 전용 GUI입니다')
        if request=='toggle_shoulder_interpolation':
            s.shoulder_interpolation_enabled=not s.shoulder_interpolation_enabled
            self.shoulder_interpolation.label=('어깨 추종 보간: ON' if s.shoulder_interpolation_enabled
                                               else '어깨 추종 보간: OFF')
        elif request=='mode':
            try: s.select_mode(self.mode.value)
            except Exception:
                self.mode.value=s.mode
                raise
            self.ground_confirm.value=False
        elif request=='initialize_home':
            if not self.home_confirm.value: raise RuntimeError('호이스트 고정과 HOME 이동 공간 확인 필요')
            s.initialize_home(packet); self.home_confirm.value=False
        elif request=='start_mode':
            if not self.clear_confirm.value: raise RuntimeError('주변 장애물 확인 필요')
            s.start_mode(packet); self.clear_confirm.value=False; self.ground_confirm.value=False
        elif request=='stop_lowcmd':
            s.stop_lowcmd(); self.real_buttons.set_active(False)
        elif request=='resume_lowcmd':
            if not self.clear_confirm.value: raise RuntimeError('주변 장애물 확인 필요')
            s.resume_lowcmd(packet); self.mode.value=s.mode
            self.clear_confirm.value=False; self.real_buttons.set_enabled(False)
        elif request=='activate_walk_low':
            if self.mode.value!='보행 모드' or s.mode!='보행 모드':
                raise RuntimeError('WALK_LOW 전환: 보행 모드 선택을 다시 확인하세요')
            if not self.clear_confirm.value:
                raise RuntimeError('WALK_LOW 전환: 주변 장애물 확인 필요')
            if not self.ground_confirm.value:
                raise RuntimeError('WALK_LOW 전환: 로봇의 바닥 지지 확인 필요')
            if not walk_low_transition_ready(packet,
                    standby_completed=s.walk_standby_completed(packet)):
                raise RuntimeError('WALK_LOW 전환: fresh Walk Standby / HOME 상태를 다시 확인하세요')
            s.activate_walk_low(packet)
            self.clear_confirm.value=False; self.ground_confirm.value=False
        elif request=='goto_home':
            if not self.clear_confirm.value:raise RuntimeError('역재생 경로의 주변 장애물 확인 필요')
            s.goto_home();self.clear_confirm.value=False
        elif request=='post_grasp_pose':
            if not self.clear_confirm.value:raise RuntimeError('주변 장애물 확인 필요')
            s.post_grasp_pose();self.clear_confirm.value=False
        elif request=='pre_grasp_pose':
            if not self.clear_confirm.value:raise RuntimeError('주변 장애물 확인 필요')
            s.pre_grasp_pose();self.clear_confirm.value=False
        elif request in ('standby','ready_move'):
            if not self.clear_confirm.value: raise RuntimeError('주변 장애물 확인 필요')
            if request=='standby':
                self.ground_confirm.value=False
                s.standby(packet)
            else:
                s.ready_move(packet)
                self.mode.value=s.mode
            self.clear_confirm.value=False
        elif request=='reconnect':
            s.connect_tow(packet); self.mode.value=s.mode; self.real_buttons.set_enabled(False)
        elif request=='tow3_right_c':
            # Mirror the physical right-C toggle, but never use a browser click
            # to create a session or launch READY motion.
            status=(s.snapshot() or {}).get('status','')
            if status in ('WAIT_TOW3_ENABLE','TOW3_PAUSED'):
                s.tow3_control(True); self.real_buttons.set_enabled(True)
            elif status.startswith('TOW3_'):
                s.tow3_control(False); self.real_buttons.set_enabled(False)
            else:
                raise RuntimeError('오른쪽 C 대체: 먼저 TOW3 연결 후 시작 대기 상태여야 합니다')
        elif request=='arm_hold': s.arm_hold()
        elif request in ('test_hold','test_shoulder'):
            if not self.clear_confirm.value: raise RuntimeError('주변 장애물 확인 필요')
            s.test(packet,request.removeprefix('test_'))
        elif request=='joint_hold': s.joint_hold(); self.real_buttons.set_active(False)
        elif request=='end':
            if not self.end_confirm.value: raise RuntimeError('제어 종료 확인 필요')
            s.stop(); self.end_confirm.value=False; self.real_buttons.set_active(False)
        elif request in ('tow3_enable','tow3_pause'):
            s.tow3_control(request=='tow3_enable'); self.real_buttons.set_enabled(request=='tow3_enable')
        else: raise ValueError('unknown GUI request')

    def update(self,flow,now,source=None,received_ns=0,axes=None,tow3_q31=None,tow3_sequence=None):
        s=self.session
        handoff=getattr(self,'record_handoff',None)
        handoff_blocked=bool(handoff and handoff.busy)
        if handoff:
            handoff.poll(self.monitor.snapshot(), tow_fresh=(source is not None
                and 0 <= time.monotonic_ns()-received_ns <= 500_000_000))
            if handoff.busy and not handoff_blocked:
                steps=getattr(self,'walk_steps',None)
                if steps is not None:steps.session.stop('record_pose_handoff')
            handoff_blocked=handoff_blocked or handoff.busy
            if handoff_blocked:
                self.real_buttons.set_active(False)
                while not self.real_buttons.actions.empty():self.real_buttons.actions.get()
                while not self.real_buttons.events.empty():self.real_buttons.events.get()
        while not self.real_buttons.actions.empty():
            action,stamp=self.real_buttons.actions.get()
            age=max(0,time.monotonic_ns()-stamp);context=self._diagnostic_context(s)
            if s:
                try:s.action(action,stamp)
                except Exception as exc:
                    self._button_record('dispatch',origin='physical',request=action,stamp_ns=stamp,
                        event_age_ns=age,result='failure',reason=str(exc),**context)
                    raise
                self._button_record('dispatch',origin='physical',request=action,stamp_ns=stamp,
                    event_age_ns=age,result='success',reason='session_method_returned',**context)
            else:
                self._button_record('dispatch',origin='physical',request=action,stamp_ns=stamp,
                    event_age_ns=age,result='ignored',reason='no_session',**context)
        while not self.real_buttons.events.empty():
            enabled,stamp=self.real_buttons.events.get()
            age=max(0,time.monotonic_ns()-stamp)
            if not enabled or age<=500_000_000:
                self.requests.put(('tow3_enable' if enabled else 'tow3_pause','physical',stamp))
            else:
                # Ingress optimistically toggles enabled. Rejection must undo it
                # so the next physical press retries enable, not pause.
                self.real_buttons.set_enabled(False)
                self.error='TOW3 시작 요청 지연으로 미전달: 오른쪽 C를 놓았다가 다시 눌러주세요'
                import logging
                logging.getLogger(__name__).warning('%s (event_ns=%s)',self.error,stamp)
                record=getattr(self,'_button_record',lambda *args,**kwargs:None)
                context_fn=getattr(self,'_diagnostic_context',lambda session:{})
                record('dispatch',origin='physical',request='tow3_enable',stamp_ns=stamp,
                    event_age_ns=age,result='rejected',reason='expired',
                    **context_fn(getattr(self,'session',None)))
        while not self.requests.empty():
            item=self.requests.get()
            if isinstance(item,tuple) and len(item)==3 and item[1] in ('gui','physical'):
                request,origin,stamp=item
            else:
                request=item;origin='gui';stamp=None
            age=None if stamp is None else max(0,time.monotonic_ns()-stamp)
            context=self._diagnostic_context(s)
            try:
                if handoff_blocked and request!='stop_lowcmd':
                    raise RuntimeError('Record Studio 제어권 인계 완료 후 다시 조작하세요')
                self._request(request,self.monitor.snapshot()); self.error=''
                self._button_record('dispatch',origin=origin,request=request,stamp_ns=stamp,
                    event_age_ns=age,result='success',reason='session_method_returned',**context)
            except Exception as exc:
                self.error=str(exc)
                reason='no_session' if s is None and request not in ('connect','disconnect') else str(exc)
                self._button_record('dispatch',origin=origin,request=request,stamp_ns=stamp,
                    event_age_ns=age,result='failure',reason=reason,**context)
        if s:
            s.heartbeat(); s.tow3_input(source,received_ns,axes)
        state=s.snapshot() if s else dict(status='READ_ONLY')
        process_alive=bool(s and s.active.process and s.active.process.is_alive())
        pending=s.pending if s else None
        active=bool(s and process_alive and pending is None and
                    (state['status']=='WAIT_TOW3_ENABLE' or state['status'].startswith('TOW3_'))
                    and not (handoff and handoff.busy))
        self.real_buttons.set_active(active)
        if active and handoff_blocked and handoff.phase == 'enabled':
            self.real_buttons.set_enabled(True)
        if active and getattr(s.active,'directory',None):
            from .simulator_ipc import read_packet
            control=read_packet(Path(s.active.directory)/'tow3_control.json') or {}
            if control.get('enabled') is False:
                # Worker-side cancellation must make the next physical C press an enable.
                self.real_buttons.set_enabled(False)
        jog=getattr(self,'gui_waist_jog',None)
        if jog is not None:
            jog.bind(s.directory if s else None,waist_jog_allowed(s,state.get('status'))
                     and not (handoff and handoff.busy))
        if now-self.last<.1:return
        self.last=now; packet=self.monitor.snapshot(); robot=(packet or {}).get('robot',{})
        steps=getattr(self,'walk_steps',None)
        if steps is not None:steps.update(packet)
        self.load_panel.update(now)
        self.tow3_monitor.update(tow3_q31,received_ns,axes,sequence=tow3_sequence)
        self.upper_monitor.update(packet)
        busy=bool(s and s.busy())
        standby_completed=bool(s and s.walk_standby_completed(packet))
        self._record_gate_context(session_present=s is not None,process_alive=process_alive,
            pending=pending,status=state['status'],active=active)
        self._refresh_button_diagnostics()
        self.mode.disabled=busy
        walking=self.mode.value=='보행 모드'
        self._refresh_mode_guidance()
        self.low_button.label='WALK_LOW TOW3 연결' if walking else 'LowCmd'
        self.standby_button.visible=walking
        self.ready_button.visible=True
        self._refresh_walk_low_gate(packet,busy=busy,standby_completed=standby_completed)
        self.standby_button.disabled=not(s and not busy and self.clear_confirm.value and walk_low_prepare_ready(packet))
        self.ready_button.disabled=not(s and self.clear_confirm.value and (active or (not busy and (hold_ready(packet) or walk_low_ready(packet)))))
        self.goto_home_button.disabled=not(s and active and self.clear_confirm.value)
        self.post_grasp_button.disabled=not(s and active and self.clear_confirm.value)
        self.pre_grasp_button.disabled=not(s and active and self.clear_confirm.value)
        self.home_button.disabled=not(s and not busy and self.home_confirm.value and prepare_ready(packet))
        mode_ready=walk_low_ready(packet) if walking else (hold_ready(packet) or prepare_ready(packet))
        self.low_button.disabled=not(s and not busy and self.clear_confirm.value and mode_ready)
        self.lowcmd_stop.disabled=not(s and ((handoff and handoff.busy) or
            (process_alive and pending is None
             and not (s.command_process and s.command_process.is_alive()))))
        self.lowcmd_resume.disabled=not(s and not busy and self.clear_confirm.value and lowcmd_resume_ready(packet))
        self.reconnect.disabled=not(s and source is not None and (active or
            (not busy and (walk_low_ready(packet) or hold_ready(packet)))))
        if active:
            paused=state['status'] in ('WAIT_TOW3_ENABLE','TOW3_PAUSED')
            self.right_c_fallback.label=(
                '▶ TOW3 추종 시작 / 재개 · 물리 오른쪽 C와 동일' if paused else
                'Ⅱ TOW3 추종 일시정지 · 물리 오른쪽 C와 동일')
        self.right_c_fallback.disabled=not active
        self.arm_hold.disabled=not active
        self.hold_test.disabled=self.shoulder_test.disabled=not(s and not busy and
            self.mode.value=='호이스트' and self.clear_confirm.value and hold_ready(packet))
        self.joint_hold.disabled=not(s and (packet or {}).get('ipc_age_s',99)<=.5 and robot.get('fresh') and robot.get('real') is True)
        self.end_button.disabled=not(s and self.end_confirm.value)
        self.status.value=self.error or (state['status']+' '+state.get('error','')+' '+state.get('safety_status',''))
        if not self.error and state['status']=='DISABLED':
            self.status.value='제어 세션 미연결 — 로봇 모드는 아래 표시 (LowCmd / TOW3 연결 / READY 선택)'
        self.robot_status.value=f"mode={robot.get('mode','N/A')} | torque={robot.get('torque_on','N/A')} | estop={robot.get('estop','N/A')}"
        if s and s.directory:
            from .simulator_ipc import read_packet
            ready_result=read_packet(Path(s.directory)/'ready_result.json') or {}
            self.ready_result.value=ready_result.get('status','--')+' '+ready_result.get('error','')+' '+ready_result.get('direction','')
        self.connection.value=self.monitor.error or (packet or {}).get('kind','Disconnected')
        self.age.value=str(robot.get('ages_s',{})); self.warning.value=robot.get('telemetry_warning') or '--'
        self.workflow.value=f'{flow.state} | {flow.reason}'
        value=telemetry_values(packet); self.root.visible=value is not None
        if value is not None:self.model.update_cfg(self.adapter.to_pyroki(value['joint_q']))

    def close(self):
        try:
            handoff=getattr(self,'record_handoff',None)
            if handoff:handoff.close()
            steps=getattr(self,'walk_steps',None)
            if steps is not None:steps.close()
            jog=getattr(self,'gui_waist_jog',None)
            if jog is not None:jog.close()
            if self.session:self.session.close()
            self.monitor.close()
        finally:
            confirmation=getattr(self,'walk_low_confirmation',None)
            if confirmation is not None:confirmation.close()
            diagnostics=getattr(self,'button_diagnostics',None)
            if diagnostics is not None:diagnostics.close()
