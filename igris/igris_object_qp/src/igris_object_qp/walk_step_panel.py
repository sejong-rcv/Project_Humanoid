"""Keyboard-shaped GUI for explicitly enabled, queued walking requests."""
from queue import SimpleQueue
import math
import threading

from .walk_step_session import HEARTBEAT_S, WalkStepSession, walking_readiness


LABELS = {
    'turn_left':'↶ 왼쪽 회전', 'forward':'↑ 앞으로', 'turn_right':'오른쪽 회전 ↷',
    'left':'← 왼쪽', 'backward':'↓ 뒤로', 'right':'오른쪽 →',
}


def permission_display(readiness, snapshot, *, allowed, confirmed, alive, sample_limit):
    """Render the actual gate result alongside measurements, not a second gate."""
    if not allowed:
        summary = '미허용 · 실행 옵션 --allow-walk-steps 없음'
    elif not readiness['allowed']:
        action = 'ZERO 대기' if readiness['transient'] else '허용 해제'
        summary = f"{action} · {readiness['reason']}"
    elif snapshot.get('state') == 'FAULT':
        summary = f"송신기 오류 · {snapshot.get('reason')}"
    elif snapshot.get('input_decision', {}).get('allowed') is False:
        action = 'ZERO 대기' if alive and snapshot.get('enabled') else '최근 송신 종료'
        summary = f"{action} · {snapshot['input_decision'].get('reason')}"
    elif alive and snapshot.get('state') == 'WAIT_INPUT':
        summary = f"ZERO 대기 · {snapshot.get('reason') or '수신 회복 / 양발 안정 확인 중'}"
    elif not alive and not confirmed:
        summary = '로봇 상태 검사 통과 · 현장 확인 체크 필요'
    else:
        summary = '로봇 상태 검사 통과'

    def age(value, maximum):
        if type(value) not in (int, float) or not math.isfinite(value):
            return f'수신 없음 / 기준 0–{maximum:.3f} s'
        return f'{value:.3f} s / 기준 0–{maximum:.3f} s'

    details = [
        f"판정: {readiness['reason']}",
        f"모드: {readiness.get('mode')} / 필요: WALK_LOW",
        f"실기 환경: {readiness.get('real')} / 필요: True",
        f"Torque ON: {readiness.get('torque_on')} / 필요: True",
        f"E-stop: {readiness.get('estop')} / 필요: False",
        '모니터 IPC: ' + age(readiness.get('ipc_age_s'), .5),
        '모니터 RobotState: ' + age(readiness.get('robotstate_age_s'), 2.),
        '모니터 status: ' + age(readiness.get('status_age_s'), 2.),
    ]
    if alive or 'heartbeat_age_s' in snapshot:
        child_heartbeat = snapshot.get('input_decision', {}).get('heartbeat', {})
        details.extend([
            '송신기 heartbeat: ' + age(snapshot.get('heartbeat_age_s'), HEARTBEAT_S),
            '송신기가 사용한 IPC: ' + age(child_heartbeat.get('ipc_age_s'), .5),
            '송신기가 사용한 모니터 RobotState: ' + age(child_heartbeat.get('robotstate_age_s'), 2.),
            '송신기가 사용한 status: ' + age(child_heartbeat.get('status_age_s'), 2.),
            '송신기 RobotState: ' + age(snapshot.get('raw_mode_age_s'), 2.),
            f"송신기 WALK_LOW: {snapshot.get('raw_walk_low')} / 필요: True",
            f"송신기 실기 환경: {snapshot.get('raw_real')} / 필요: True",
            '송신기 LowState: ' + age(snapshot.get('lowstate_age_s'), sample_limit),
            f"송신기 heartbeat 판정: {snapshot.get('heartbeat_permission_reason') or '--'}",
            f"송신기 판정 / 단계: {snapshot.get('reason') or snapshot.get('state')}",
        ])
    return summary, '\n\n'.join(details)


def keyboard_css(buttons):
    ids = [getattr(getattr(b, '_impl', None), 'uuid', None) for b in buttons]
    if not all(ids):
        return ''
    selectors = ','.join(f'div:has(> button[id="{key}"])' for key in ids)
    return ('<style>'+selectors+'{display:inline-block;width:33.333%;'
            'padding-inline:2px;box-sizing:border-box;vertical-align:top;}</style>')


class WalkStepPanel:
    def __init__(self, server, profile, xml, log_dir, *, allowed=False, session=None):
        self.allowed = allowed
        self.session = session or WalkStepSession(profile, xml, log_dir)
        self.requests = SimpleQueue()
        self._lock = threading.RLock()
        self._disconnected = set()
        self.owner = None
        self.error = ''
        self.packet = None
        gui = server.gui
        gui.add_markdown(
            '**한 번 클릭 = 한 걸음 요청** · 이동·착지 추정까지 20 Hz 송신 → '
            '**zero 구간** → 다음 요청. FK 기반 시험 기능이며 정확한 실제 걸음 수를 보장하지 않습니다.\n\n'
            '평탄한 지면에서 사용하세요. 팔 TOW3·Arm Hold와 별개이며 '
            'HOME·READY·모드 전환·전신 Joint Hold를 실행하지 않습니다.')
        if not allowed:
            gui.add_markdown('읽기 전용입니다. 사용하려면 서버 실행 시 **`--allow-walk-steps`**를 추가하세요.')
        self.confirm = gui.add_checkbox(
            '바닥 지지·이동 공간 확인 / 다른 Publish cmd_vel·보행 조이스틱 송신 OFF',
            initial_value=False)
        self.enable_button = gui.add_button('보행 버튼 입력 켜기', disabled=True)
        self.enable_button.on_click(lambda event:self._enqueue('enable', event))
        self.buttons = {}
        for direction, label in LABELS.items():
            button = gui.add_button(label, disabled=True)
            button.on_click(lambda event, direction=direction:self._enqueue(direction, event))
            self.buttons[direction] = button
        css = keyboard_css(self.buttons.values())
        if css:
            gui.add_html(css)
        self.zero_button = gui.add_button('■ 보행 ZERO · 예약 취소 / 입력 끄기', disabled=True)
        self.zero_button.on_click(lambda event:self._enqueue('stop', event))
        gui.add_markdown('발 들림 전: 선택한 방향만 추가 예약. 들림 후: 다른 방향도 예약 가능. '
                         '**예약은 착지 후 zero 구간을 거쳐 하나씩 실행**합니다. '
                         'ZERO는 물리 E-stop이나 로봇 모드 STOP이 아닙니다.')
        gui.add_markdown('일시적인 수신 공백에는 **입력 ON · ZERO 대기**를 유지합니다. '
                         '진행·예약 이동은 취소하고 방향 버튼만 잠시 잠급니다. '
                         '수신 회복과 양발 안정 확인 후 **새 클릭**을 받으며, 취소된 이동은 자동 재개하지 않습니다.')
        self.status = gui.add_text('보행 단계 / 사유', initial_value='DISABLED', disabled=True)
        self.permission = gui.add_text('보행 허용 조건 검사', initial_value='상태 수신 대기', disabled=True)
        with gui.add_folder('보행 허용 조건 상세', expand_by_default=False):
            self.permission_details = gui.add_markdown('상태 수신 대기')
        self.count = gui.add_text('요청 / 착지 추정 완료 / 예약 / 취소', initial_value='0 / 0 / 0 / 0', disabled=True)
        self.feet = gui.add_text('FK 발바닥 높이 L / R [mm]', initial_value='--', disabled=True)
        self.command = gui.add_text('송신 vx / vy / wz [m/s, m/s, rad/s]', initial_value='0 / 0 / 0', disabled=True)
        self.log = gui.add_text('보행 로그', initial_value='--', disabled=True)
        with gui.add_folder('걸음 감지 / 실험 설정', expand_by_default=False):
            gui.add_markdown('입력을 끈 상태에서 변경하고 다시 켜면 적용됩니다. '
                             '발바닥 높이는 낮은 쪽 발 기준 상대 높이입니다. '
                             '임계값은 실기 미검증 초기값입니다.')
            self.settings = {}
            for key, label, value, minimum, maximum, step in (
                ('forward_m_s','전후 속도 [m/s]',.25,.05,.8,.01),
                ('lateral_m_s','좌우 속도 [m/s]',.4,.05,.8,.01),
                ('yaw_rad_s','회전 속도 [rad/s]',.4,.05,1.,.01),
                ('lift_m','들림 높이 [m]',.015,.002,.1,.001),
                ('land_m','착지 높이 [m]',.006,.001,.08,.001),
                ('land_dwell_s','착지 확인 시간 [s]',.12,.02,.5,.01),
                ('zero_dwell_s','걸음 사이 zero 최소 시간 [s]',.4,.1,3.,.05),
                ('max_step_s','한 걸음 감지 제한 시간 [s]',4.,1.,10.,.5),
                ('max_sample_age_s','LowState 공백 → ZERO 대기 [s]',.3,.1,1.,.05),
            ):
                self.settings[key] = gui.add_number(label,initial_value=value,
                    min=minimum,max=maximum,step=step)

    def _enqueue(self, request, event):
        with self._lock:
            client = getattr(event,'client_id',None)
            if client not in self._disconnected or request == 'stop':
                self.requests.put((request,client))

    def disconnect(self, client):
        client_id = getattr(client,'client_id',getattr(client,'_client_id',None))
        with self._lock:
            if client_id is not None:
                self._disconnected.add(client_id)
            if self.owner is not None and client_id == self.owner:
                self.session.stop('operator_browser_disconnected')
                self.owner = None

    def update(self, packet):
        with self._lock:
            self._update(packet)

    def _update(self, packet):
        self.packet = packet
        self.session.heartbeat(packet)
        while not self.requests.empty():
            request, client = self.requests.get()
            try:
                if client in self._disconnected and request != 'stop':
                    continue  # Includes queued enable from a departed browser.
                if request == 'stop':
                    self.session.stop('user_zero')
                    self.owner = None
                elif request == 'enable':
                    if not self.allowed or not self.confirm.value or client is None:
                        raise RuntimeError('보행 송신 권한과 현장 확인이 필요합니다')
                    self.session.enable(packet,{key:float(h.value) for key,h in self.settings.items()})
                    self.owner = client
                    self.confirm.value = False
                elif client != self.owner or self.owner is None:
                    raise RuntimeError('보행 입력을 켠 브라우저에서 조작하세요')
                else:
                    self.session.request(request)
                self.error = ''
            except Exception as exc:
                self.error = str(exc)
        snapshot = self.session.snapshot()
        state = snapshot.get('state')
        alive = self.session.alive()
        readiness = walking_readiness(packet)
        accepting = (alive and snapshot.get('enabled') and snapshot.get('ready')
                     and state in ('IDLE','WAIT_LIFT','SWING','ZERO')
                     and readiness['allowed'])
        self.enable_button.disabled = not (self.allowed and self.confirm.value
                                           and not alive and readiness['allowed'])
        self.enable_button.label = ('보행 입력 ON · ZERO 대기' if alive and state == 'WAIT_INPUT'
                                    else '보행 입력 ON' if alive and snapshot.get('enabled')
                                    else '보행 연결 / 종료 처리 중' if alive
                                    else '보행 버튼 입력 켜기')
        self.confirm.disabled = alive
        for key, button in self.buttons.items():
            button.disabled = not (accepting and (state != 'WAIT_LIFT' or key == snapshot.get('direction')))
        for handle in self.settings.values():
            handle.disabled = alive
        self.zero_button.disabled = not alive
        self.permission.value, self.permission_details.content = permission_display(
            readiness, snapshot, allowed=self.allowed, confirmed=self.confirm.value,
            alive=alive, sample_limit=float(self.settings['max_sample_age_s'].value))
        reason = snapshot.get('reason') or ''
        if not alive and not readiness['allowed']:
            reason += ' · ' + readiness['reason']
        if state == 'WAIT_INPUT':
            self.status.value = self.error or (
                f'WAIT_INPUT | 입력 ON · ZERO 반복 송신 | {reason} · 수신·양발 안정 확인 후 새 클릭')
        else:
            self.status.value = self.error or f"{state} | {reason}"
        pending = snapshot.get('pending',0)
        if isinstance(pending,list):pending = len(pending)
        self.count.value = ' / '.join(str(v) for v in (
            snapshot.get('requested',0),snapshot.get('completed',0),pending,snapshot.get('cancelled',0)))
        heights = snapshot.get('heights_m')
        self.feet.value = ' / '.join(f'{v*1000:.1f}' for v in heights) if heights else '--'
        self.command.value = ' / '.join(f'{v:+.2f}' for v in snapshot.get('command',(0.,0.,0.)))
        self.log.value = snapshot.get('log_path',str(self.session.directory or '--'))

    def close(self):
        self.session.close()
