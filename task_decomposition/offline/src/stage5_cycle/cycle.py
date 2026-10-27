"""Stage 5 판정 규칙: 잡음/놓음 이벤트로 작업 사이클과 프레임별 작업 단계를 정한다.

단계(phase):
    APPROACH      첫 잡음 전 (박스로 접근)
    TRANSPORT     잡음 ~ 놓음 (들고 이송)
    MOVE_TO_NEXT  놓음 후 ~ 다음 잡음 전 (다음 박스로 이동)
사이클: 잡음 -> 놓음 한 쌍. 놓을 때마다 사이클 하나가 끝난다 (연속 시나리오에서 계속 반복).
성공: 놓은 곳이 ROLLTAINER이고 집은 곳이 롤테이너가 아님.
박스 ID는 들고 있는 동안 바뀔 수 있어서(추적 끊김) 성공 판정에 쓰지 않고 기록만 한다.
들고 있는 동안 3단계가 GRASP_UNSTABLE(잡은 박스가 손 사이에 제대로 안 끼어 있음)을 낸 적이 있으면 기록만 한다.
과거 이벤트만 쓰므로 실시간에도 쓸 수 있다.
"""


class CycleObserver:
    def __init__(self, start_s):
        self.phase = 'APPROACH'
        self.cycles = []
        self.current = None
        # 이번 사이클의 접근이 시작된 시각 (첫 사이클은 스트림 시작, 이후는 직전 놓음)
        self.approach_s = start_s

    def step(self, time_s, event=None, unstable=False):
        # event: dict(kind='GRASP' 또는 'RELEASE', box, location) 또는 None
        # unstable: 이번 프레임 3단계 상태가 GRASP_UNSTABLE인지
        if event and event['kind'] == 'GRASP' and self.current is None:
            self.current = dict(cycle=len(self.cycles) + 1, approach_s=self.approach_s, grasp_s=time_s,
                                grasp_box=event['box'], pick_location=event['location'])
            self.phase = 'TRANSPORT'
        elif event and event['kind'] == 'RELEASE' and self.current is not None:
            self.current.update(release_s=time_s, release_box=event['box'], place_location=event['location'])
            self._close()
            self.approach_s, self.phase = time_s, 'MOVE_TO_NEXT'
        if unstable and self.current is not None:
            self.current['unstable'] = True
        cycle = self.current['cycle'] if self.current else (len(self.cycles) if self.phase == 'MOVE_TO_NEXT' else None)
        return dict(phase=self.phase, cycle=cycle)

    def finish(self):
        # 스트림이 들고 있는 상태로 끝나면 놓음 없는 사이클로 기록
        if self.current is not None:
            self.current.update(release_s=None, release_box=None, place_location=None)
            self._close()

    def _close(self):
        c = self.current
        issues = []
        if c['place_location'] is None:
            issues.append('NOT_RELEASED')
        elif c['place_location'] != 'ROLLTAINER':
            issues.append('PLACED_OUTSIDE_ROLLTAINER')
        if c['pick_location'] == 'ROLLTAINER':
            issues.append('PICKED_FROM_ROLLTAINER')
        if c['release_box'] is not None and c['release_box'] != c['grasp_box']:
            issues.append('BOX_ID_CHANGED')  # 추적 끊김, 성공 판정에는 영향 없음
        if c.pop('unstable', False):
            issues.append('UNSTABLE_GRIP')  # 불안정하게 들고 감, 성공 판정에는 영향 없음
        c.update(issues=issues, success=not [i for i in issues if i not in ('BOX_ID_CHANGED', 'UNSTABLE_GRIP')])
        self.cycles.append(c)
        self.current = None
