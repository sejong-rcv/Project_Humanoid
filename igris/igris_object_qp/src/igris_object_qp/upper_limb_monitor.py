"""Read-only upper-limb tables. Joint torque is NOT a PJS motor rating."""
import math

from .motor_torque_reference import motor_load_ratio
from .motor_load_plot import MotorLoadPlots


def _finite(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)


def _at(data, key, index):
    values=data.get(key,[])
    if not isinstance(values,(list,tuple)) or index>=len(values):
        return None
    value=values[index]
    return value if _finite(value) else None


def _format(value, *, signed=False):
    if value is None:return 'N/A'
    return f'{value:+.2f}' if signed else f'{value:.1f}'


def receive_diagnostics(packet):
    """Monitor-reader measurements, never the separate motion worker's rate."""
    result=dict(rate='N/A',sample_age='N/A',delivery_age='N/A')
    if not isinstance(packet,dict):return result
    if packet.get('kind')=='MOCK':
        return dict.fromkeys(result,'MOCK — DDS 실측 아님')
    ipc_age=packet.get('ipc_age_s')
    if not _finite(ipc_age) or isinstance(ipc_age,bool) or ipc_age<0:return result
    result['delivery_age']=f'{ipc_age*1000:.1f} ms'
    if ipc_age>1.:
        result.update(rate='N/A — 모니터 전달 지연',sample_age='N/A — 모니터 전달 지연')
        result['delivery_age']+=' · 갱신 지연'
        return result
    raw=packet.get('lowstate')
    if not isinstance(raw,dict):return result
    sample_age=raw.get('snapshot_ages_s',{}).get('lowstate')
    if _finite(sample_age) and not isinstance(sample_age,bool) and sample_age>=0:
        result['sample_age']=f'{sample_age*1000:.1f} ms'
    stats=raw.get('receive_stats')
    if not isinstance(stats,dict):
        result['rate']='미계측 — 수신기 업데이트 필요'
        return result
    hz=stats.get('hz')
    if hz is None:
        result['rate']='집계 중 — 첫 1초'
    elif _finite(hz) and not isinstance(hz,bool) and hz>=0:
        result['rate']=f'{hz:.1f} Hz'
    return result


def monitoring_tables(packet):
    """Use only monitor IPC + LowState age; no dependency on governor/mode."""
    data={};status='미연결 / LowState 없음'
    if isinstance(packet,dict) and isinstance(packet.get('lowstate'),dict):
        raw=packet['lowstate']
        age=raw.get('ages_s',{}).get('lowstate')
        ipc_age=packet.get('ipc_age_s')
        if all(_finite(v) and 0<=v<=1. for v in (age,ipc_age)):
            data=raw
            status=f"{'MOCK · ' if packet.get('kind')=='MOCK' else ''}표시 데이터 나이 {age*1000:.0f} ms · 읽기 전용"
        else:
            status='LowState 수신 지연 / 나이 미확인 — 수치 숨김'
    tables={}
    for side,base in (('left',15),('right',22)):
        rows=['| 관절 축 | τ̂ [N·m] | 온도 [°C] | 모터 부하 [%] |',
              '| :-- | --: | --: | --: |']
        for group,axes in (
            ('Shoulder',(('Pitch',0),('Roll',1),('Yaw',2))),
            ('Elbow',(('Pitch',3),)),
            ('Wrist',(('Pitch',6),('Roll',5),('Yaw',4)))):
            rows.append(f'| **{group}** | | | |')
            for axis,offset in axes:
                index=base+offset
                torque=_format(_at(data,'joint_tau_est',index),signed=True)
                paired=group=='Wrist' and axis in ('Pitch','Roll')
                motor_ids=(base+5,base+6) if paired else (index,)
                temps=[];loads=[]
                for k,motor in enumerate(motor_ids):
                    prefix=('F: ' if k==0 else 'B: ') if paired else ''
                    temps.append(prefix+_format(_at(data,'motor_temperature_c',motor)))
                    ratio=motor_load_ratio(motor,_at(data,'motor_tau_est',motor))
                    percentage=_format(None if ratio is None else 100*ratio)
                    if ratio is not None and ratio>=1:
                        percentage='**'+percentage+'**'
                    loads.append(prefix+percentage)
                rows.append(f"| {axis}{' †' if paired else ''} | {torque} | {' / '.join(temps)} | {' / '.join(loads)} |")
        tables[side]='\n'.join(rows)
    return dict(status=status,**tables)


class UpperLimbMonitorPanel:
    def __init__(self,server):
        with server.gui.add_folder('최근 30초 · 물리 모터 부하 추세',expand_by_default=True):
            server.gui.add_markdown('**L=왼쪽, R=오른쪽.** 약 10 Hz 표시 샘플이라 500 Hz DDS 순간 피크를 보장하지 않습니다. '
                '샘플 점으로 표시하며 결측 구간은 비워 둡니다. 100% 참고선은 안전 인증·제한이 아닙니다. '
                '부하율 자체이며 미분·제어 출력이 아닙니다.')
            self.load_plots=MotorLoadPlots(server.gui)
        initial=monitoring_tables(None)
        with server.gui.add_folder('왼팔',expand_by_default=True):
            self.left=server.gui.add_markdown(initial['left'])
        with server.gui.add_folder('오른팔',expand_by_default=True):
            self.right=server.gui.add_markdown(initial['right'])
        server.gui.add_markdown('**τ̂**: LowState 관절 추정 토크(부호 유지). '
            '**모터 부하[%] = |모터 추정 토크| ÷ 토크 참고값 × 100**. '
            'Shoulder/Elbow 60 N·m, Wrist 각 모터 8 N·m 기준이며 100% 초과도 그대로 표시합니다. '
            '필터의 움직임 허용률이나 남은 여유율이 아닙니다.')
        server.gui.add_markdown('**† 손목 Pitch·Roll**은 Front(F)·Back(B) 모터를 공유합니다. '
            '두 행의 온도·부하율은 동일한 모터 쌍의 값이며, 관절 토크를 8 N·m로 나누지 않습니다. '
            '참고값의 연속/피크 정격 구분은 미확인입니다. 표시만 하며 제어·안전 제한은 변경하지 않습니다.')
        with server.gui.add_folder('수신 상태 / 진단',expand_by_default=False):
            self.status=server.gui.add_text('상지 모니터','미연결 / LowState 없음',disabled=True)
            self.receive_rate=server.gui.add_text('DDS 수신률 · 최근 1초','N/A',disabled=True)
            self.sample_age=server.gui.add_text('DDS 수신 경과 · 계측 시점','N/A',disabled=True)
            self.delivery_age=server.gui.add_text('GUI 전달 대기 · IPC','N/A',disabled=True)
            server.gui.add_markdown('위의 **상태 연결 (읽기 전용)**으로 수신합니다. '
                '**모니터 전용 수신기**의 실측이며, 별도 **Core 제어 수신기**의 Hz가 아닙니다. '
                '수신률은 최근 1초 동안 읽은 DDS 샘플 수입니다. '
                '수신 경과는 스냅샷 작성 시점 기준, GUI 전달 대기는 스냅샷 → GUI 서버까지입니다. '
                '둘의 합이 표시 데이터 나이이며 로봇 → PC 통신 지연이나 브라우저 렌더링 지연은 아닙니다. '
                '화면 갱신은 약 10 Hz, 1초 이상 지난 관절 수치는 N/A입니다.')

    def update(self,packet):
        view=monitoring_tables(packet)
        timing=receive_diagnostics(packet)
        self.status.value=view['status']
        self.receive_rate.value=timing['rate']
        self.sample_age.value=timing['sample_age']
        self.delivery_age.value=timing['delivery_age']
        self.load_plots.update(packet)
        self.left.content=view['left']
        self.right.content=view['right']
