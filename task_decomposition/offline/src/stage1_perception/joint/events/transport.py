"""Stage 1 이벤트: 잡은 박스를 들어올림 (LIFT), 놓기 시작 (RELEASE_START).

원리 (8상태 분석에서 쓴 규칙 그대로):
    LIFT: 잡은(GRASP 시작) 뒤 팔 자세(양팔 어깨 pitch + 팔꿈치 pitch)가 arm_move_deg 넘게 바뀌면 박스를 들어 옮기기 시작한 것.
    RELEASE_START: 놓은(FREE) 순간 직전 peak_s 동안(LIFT 이후만)의 조임 점수 최고값을 찾고,
        최고값 - drop_nm 이상이었던 마지막 프레임을 놓기 시작으로 본다. 최고값에서 힘이 빠지기 시작한 시점.

- TransportObserver.step(): 프레임마다 관절 상태·조임 점수·팔 자세를 넣으면
  ('LIFT', 0) 또는 ('RELEASE_START', 몇 프레임 전인지)를 돌려준다.
  RELEASE_START는 FREE가 된 뒤에야 정해지므로 실시간이 아니다 (FREE 시점에 과거 프레임을 표시).
기준값은 configs/joint.yaml의 joint.transport 항목(cfg)에서 읽는다.
"""
from collections import deque

import numpy as np


class TransportObserver:
    def __init__(self, cfg, fps):
        self.cfg = cfg
        self.peak = round(cfg.peak_s * fps)
        self.prev = 'FREE'
        self.arm0 = None
        # LIFT 이후 조임 점수 (최근 peak_s + 현재 프레임)
        self.squeezes = None

    def step(self, state, squeeze, arm):
        prev, self.prev = self.prev, state
        # 잡기 시작한 순간의 팔 자세를 기준으로
        if state == 'GRASP' and prev == 'FREE':
            self.arm0, self.squeezes = arm, None
        if state == 'GRASP' and self.squeezes is None and np.linalg.norm(arm - self.arm0) > self.cfg.arm_move_deg:
            self.squeezes = deque([squeeze], maxlen=self.peak + 1)
            return 'LIFT', 0
        if self.squeezes is not None:
            self.squeezes.append(squeeze)
        if state == 'FREE' and prev == 'GRASP':
            # 들어올리지 않고 놓았으면 놓은 순간이 놓기 시작
            window = list(self.squeezes) if self.squeezes is not None else [squeeze]
            self.squeezes = None
            top = max(window)
            last = max(i for i, s in enumerate(window) if s >= top - self.cfg.drop_nm)
            return 'RELEASE_START', len(window) - 1 - last
        return None
