"""Stage 3 판정 규칙: 관절 조임 상태 + 영상 후보로 잡은 박스를 정하고 추적한다.

- 잡고 있는지 / 언제 잡고 놓았는지: 1단계 관절 조임 상태(GRASP/FREE)가 정한다.
- 무엇을 잡았는지: 관절이 GRASP인 동안 두 손 사이에 붙어 있는 박스 후보(fusion_visual_tracks)를 골라 ID를 유지한다.
- 제대로 들고 있는지: 잡은 박스(ID)의 21줄 검사에서 빨간 줄 비율이 기준 이상인 상태가 이어지면 불안정.

상태: NO_CONFIRMED_GRASP(안 잡음), GRASP_PENDING(관절은 GRASP인데 박스를 아직 못 찾음),
      GRASPED_CANDIDATE(잡은 박스가 보임), UNKNOWN_VISUAL(잡고 있지만 박스가 안 보임),
      GRASP_UNSTABLE(잡은 박스가 두 손 사이에 제대로 끼어 있지 않은 상태가 unstable_s 넘게 이어짐),
      RELEASED_CANDIDATE(이번 프레임에 놓음)
이벤트: FUSED_GRASP_CANDIDATE(잡은 박스를 처음 정함), FUSED_RELEASE_CANDIDATE(놓음)
기준값은 configs/fusion.yaml의 fusion 항목(cfg)에서 읽는다.
"""


class GraspObserver:
    def __init__(self, cfg, max_gap_px=10):
        self.cfg = cfg
        # 손-박스 거리가 이 값 이하인 후보만 '손 사이에 붙어 있음'으로 봄 (640 폭 기준 픽셀)
        self.max_gap_px = max_gap_px
        self.target = None
        # 잡은 박스가 불안정해지기 시작한 시각 (불안정이 아니면 None)
        self.unstable_since = None

    def step(self, time_s, joint_state, candidates):
        # 관절이 FREE면 놓음: 잡고 있던 박스가 있으면 이번 프레임에 놓음 이벤트
        if joint_state != 'GRASP':
            released, self.target, self.unstable_since = self.target, None, None
            if released is None:
                return dict(state='NO_CONFIRMED_GRASP', event=None, target_id=None)
            return dict(state='RELEASED_CANDIDATE', event='FUSED_RELEASE_CANDIDATE', target_id=released)
        visible = [c for c in candidates if c['fresh']]
        current = next((c for c in visible if c['id'] == self.target), None)
        # 두 손 사이에 붙어 있는 박스 후보
        eligible = [c for c in visible if c['between'] and max(c['gaps']) <= self.max_gap_px]
        # 잡은 박스가 아직 없거나 안 보이는데 손 사이 후보가 있으면 그 박스로 정함 (ID가 끊긴 경우 이어받기)
        if current is None and eligible:
            first = self.target is None
            self.target, self.unstable_since = max(eligible, key=lambda c: c['rank'])['id'], None
            return dict(state='GRASPED_CANDIDATE', event='FUSED_GRASP_CANDIDATE' if first else None, target_id=self.target)
        if self.target is None:
            return dict(state='GRASP_PENDING', event=None, target_id=None)
        # 잡은 박스가 보이고 21줄 판단이 되면 불안정 여부 갱신, 안 보이거나 판단 불가면 이전 상태 유지
        if current is not None and current['red'] is not None:
            if current['red'] < self.cfg.unstable_red:
                self.unstable_since = None
            elif self.unstable_since is None:
                self.unstable_since = time_s
        if self.unstable_since is not None and time_s - self.unstable_since > self.cfg.unstable_s:
            return dict(state='GRASP_UNSTABLE', event=None, target_id=self.target)
        return dict(state='GRASPED_CANDIDATE' if current is not None else 'UNKNOWN_VISUAL', event=None, target_id=self.target)
