"""Viser settings/status only: never starts a session or sends robot commands."""
import math
import time
from pathlib import Path
from queue import SimpleQueue

from .simulator_ipc import read_packet
from .tow_load_governor import default_console_config


def status_view(packet, *, running, now):
    empty=dict(status='세션 없음 / 종료 — 현재 적용 상태 아님', applied='--',
               left='--', right='--', common='--')
    if not running:
        return empty
    if not isinstance(packet, dict):
        return dict(empty, status='적용 상태 수신 대기 — ON/OFF 확인 전')
    stamp=packet.get('at')
    if (not isinstance(stamp, (int,float)) or not math.isfinite(stamp)
            or not 0 <= now-stamp <= 1.):
        return dict(empty, status='상태 수신 지연 — 현재 적용 상태 미확인')
    if packet.get('enabled') is False:
        return dict(empty, status='OFF — 부하 필터 미적용', applied='OFF')
    if packet.get('enabled') is not True:
        return dict(empty, status='적용 상태 형식 오류')
    cfg=packet.get('settings') or {}
    prediction='ON' if cfg.get('prediction_enabled') is True else 'OFF'
    applied=(f"ON | 시작 {cfg.get('onset_nm','?')} / 차단 {cfg.get('full_nm','?')} / "
             f"복원 {cfg.get('release_nm','?')} N·m | 예측 {prediction}")
    reason=packet.get('reason','unknown')
    if not packet.get('active'):
        return dict(empty, applied=applied, status='ON · 대기 (정상 TOW3 추종에서만 작동) | '+reason)
    if packet.get('holding'):
        return dict(empty, applied=applied, status='ON · 양팔 목표 유지 | '+reason)
    tau=packet.get('motor_abs_tau_nm',[]); scales=packet.get('motor_scales',[])
    if len(tau)!=6 or len(scales)!=6:
        return dict(empty, applied=applied, status='ON · 진단값 없음 | '+reason)
    temperatures=packet.get('motor_temperature_c')
    if not isinstance(temperatures,list) or len(temperatures)!=6:
        temperatures=[None]*6
    def temperature(index):
        value=temperatures[index]
        return (f'{value:.1f} °C' if isinstance(value,(int,float))
                and not isinstance(value,bool) and math.isfinite(value) else 'N/A')
    raw_scales=packet.get('raw_motor_scales'); predicted=packet.get('predictive_motor_scales')
    forecast=packet.get('prediction_forecast_nm')
    extended=all(isinstance(x,list) and len(x)==6 for x in (raw_scales,predicted,forecast))
    def side(offset):
        if not extended:
            return '\n'.join(f'{name}: {tau[offset+i]:.2f} N·m / {temperature(offset+i)} / 허용 {100*scales[offset+i]:.0f}%'
                              for i,name in enumerate(('Yaw','Front','Back')))
        return '\n'.join(
            f'{name}: {tau[offset+i]:.2f} N·m / {temperature(offset+i)} / '
            f'허용 {100*scales[offset+i]:.0f}% (기존 {100*raw_scales[offset+i]:.0f}% · '
            f'예측 {100*predicted[offset+i]:.0f}%, {forecast[offset+i]:.2f} N·m)'
            for i,name in enumerate(('Yaw','Front','Back')))
    common=packet.get('proximal_common_scale',1.)
    limited=common<.999 or min(scales)<.999
    return dict(status=('ON · 부하 증가 방향 억제' if limited else 'ON · 정상 통과')+' | '+reason,
                applied=applied, left=side(0), right=side(3),
                common=(f'양팔 어깨·팔꿈치 허용 {common*100:.0f}% '
                    f'(원본 판정 전용; 예측 {packet.get("prediction_reason","legacy_packet")}, '
                    f'{packet.get("prediction_sample_count",0)} samples)'))


class TowLoadPanel:
    def __init__(self, server, session):
        self.session=session
        self.requests=SimpleQueue()
        config=session.active.load_governor_config if session else {'enabled':False}
        settings=config.get('settings') or default_console_config()['settings']
        self.notice='설정은 다음 제어 세션에만 적용됩니다. 실행 중인 세션은 변경하지 않습니다.'
        with server.gui.add_folder('TOW3 양손 부하 필터', expand_by_default=False):
            server.gui.add_markdown('**정상 TOW3 추종만 적용 · QP/READY/전환은 그대로.** '
                '실제 토크 상한이나 자동 압착 해제가 아닙니다. '
                '필터가 멈춰도 기존 과부하는 남을 수 있습니다.')
            self.enabled=server.gui.add_checkbox('다음 세션에 부하 필터 사용',config['enabled'])
            self.prediction=server.gui.add_checkbox('다음 세션에 상승 예측 사용 (실험값)',settings['prediction_enabled'])
            self.onset=server.gui.add_text('억제 시작 (N·m)', str(settings['onset_nm']))
            self.full=server.gui.add_text('부하 증가 차단 (N·m)', str(settings['full_nm']))
            self.release=server.gui.add_text('복원 시작 (N·m)', str(settings['release_nm']))
            server.gui.add_markdown('직접 입력: **0 < 복원 < 억제 시작 < 차단 ≤ 8**. '
                '8 N·m는 모터 참고값이며 검증된 운용 상한이 아닙니다.')
            self.apply=server.gui.add_button('다음 세션 설정 적용',disabled=session is None)
            self.apply.on_click(lambda _: self.requests.put(dict(enabled=bool(self.enabled.value),
                settings=dict(onset_nm=self.onset.value,full_nm=self.full.value,release_nm=self.release.value,
                              prediction_enabled=bool(self.prediction.value)))))
            self.pending=server.gui.add_text('설정 결과',self.notice,disabled=True,multiline=True)
            self.configured=server.gui.add_text('다음 세션 설정','ON' if config['enabled'] else 'OFF',disabled=True,multiline=True)
            self.applied=server.gui.add_text('현재 세션 적용값','--',disabled=True,multiline=True)
            self.status=server.gui.add_text('필터 상태','세션 없음',disabled=True,multiline=True)
            self.left=server.gui.add_text('왼손 #20–22','--',disabled=True,multiline=True)
            self.right=server.gui.add_text('오른손 #27–29','--',disabled=True,multiline=True)
            self.common=server.gui.add_text('양팔 공통 제한','--',disabled=True,multiline=True)
            server.gui.add_markdown('표시: 원본 LowState의 모터 추정 토크 절댓값 / 온도(°C) / 부하 증가 방향 허용률. '
                '온도는 표시 전용이며 미수신 값은 N/A입니다. 온도 기반 제어 제한은 추가하지 않습니다. '
                'Front·Back은 결합 구동 모터이며 손목 Roll·Pitch 축과 1:1 대응하지 않습니다. '
                '상태가 1초 이상 갱신되지 않으면 수치를 숨깁니다. 정지 버튼을 대신하지 않습니다.')
            server.gui.add_markdown('설정 변경: **제어 종료 → 값 수정 → 다음 세션 설정 적용 → '
                'LowCmd / WALK_LOW TOW3 연결**. 일시정지·재개는 새 세션이 아닙니다. '
                'GUI 재시작 시 기본 ON · 4.8 / 5.6 / 4.0 N·m · 상승 예측 OFF로 돌아갑니다.')

    def update(self, now=None):
        now=time.monotonic() if now is None else now
        s=self.session
        while not self.requests.empty():
            config=self.requests.get()
            try:
                if s is None:
                    raise RuntimeError('읽기 전용 GUI입니다')
                if config['enabled']:
                    config['settings']={k:(v if k=='prediction_enabled' else float(v))
                                        for k,v in config['settings'].items()}
                s.configure_load_governor(config)
                self.notice='설정 완료 — 다음 제어 세션 시작 시 적용 (현재 로봇 동작 변경 없음)'
            except (ValueError,TypeError,KeyError,RuntimeError) as exc:
                self.notice='설정 미반영: '+str(exc)
        busy=bool(s and s.busy())
        for field in (self.enabled,self.prediction,self.onset,self.full,self.release,self.apply):
            field.disabled=s is None or busy
        self.pending.value=self.notice+(' | 제어 중 설정 잠금' if busy else '')
        config=s.active.load_governor_config if s else {'enabled':False}
        cfg=config.get('settings',{})
        self.configured.value=(f"ON | 시작 {cfg['onset_nm']} / 차단 {cfg['full_nm']} / 복원 {cfg['release_nm']} N·m"
                               f" | 예측 {'ON' if cfg.get('prediction_enabled') is True else 'OFF'}"
                               if config['enabled'] else 'OFF')
        running=bool(s and s.active.process and s.active.process.is_alive())
        packet=read_packet(Path(s.directory)/'tow_load_filter_status.json') if running and s.directory else None
        view=status_view(packet,running=running,now=now)
        for name,value in view.items():
            getattr(self,name).value=value
