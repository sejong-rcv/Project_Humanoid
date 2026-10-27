"""Stage 1 판정 규칙: 관절 토크로 양팔이 박스를 조이고 있는지(GRASP/FREE) 판정한다.

원리:
    텔레옵은 위치 명령이라, 손을 박스 안쪽까지 넣으라고 명령해도 박스에 막혀 못 들어가면
    모터가 계속 안쪽으로 밀어서 토크가 커진다. 손가락 없이 양 손바닥으로 박스 양옆을 누르므로
    팔을 안쪽으로 모으는 어깨 roll/yaw 토크에 이 조이는 힘이 나타난다.
    좌우 팔은 대칭이라 같은 '안쪽'이 부호가 반대로 나오므로 왼쪽에 -1을 곱해 맞춘다.
    잡기 전·놓은 뒤 약 -2~0 Nm, 조이는 동안 약 +5~12 Nm.

- squeeze_score(): 어깨 roll/yaw 토크에 부호를 곱해 평균한 조임 점수 (Nm)
- SqueezeObserver.step(): 값이 들어올 때마다 평활화한 점수와 상태를 돌려준다.
  과거 값만 쓰므로 녹화 데이터와 실시간 입력 모두에 쓸 수 있다.

박스 무게가 아니라 양팔로 조이는 힘을 본다 (무게는 노이즈 수준이라 안 보임).
조이는 세기는 조작자마다 달라서(2~18 Nm) 크기 대신 낮은 기준으로 '확실히 양수인가'를 판정한다.
무엇을 조이는지는 모른다 (영상과 결합해서 확인).
기준값은 configs/joint.yaml의 joint 항목(cfg)에서 읽는다.
"""
from collections import deque
import numpy as np


def squeeze_score(torque, indices, signs):
    # 한 프레임의 31개 관절 토크 중 조임 관절만 골라 부호를 곱하고 평균 (양팔이 안쪽으로 조이면 +)
    # import pdb; pdb.set_trace()
    return float(np.dot(np.asarray(torque)[indices], signs) / len(signs))


class SqueezeObserver:
    def __init__(self, cfg):
        self.cfg = cfg
        # 최근 smooth_frames개 점수 (평균으로 순간적인 튐 제거)
        self.history = deque(maxlen=cfg.smooth_frames)
        self.state = 'FREE'
        # 지금 상태와 반대 조건이 몇 프레임 연속인지
        self.count = 0

    def step(self, score):
        self.history.append(score)
        squeeze = float(np.mean(self.history))
        # on_nm 초과면 GRASP 쪽, off_nm 미만이면 FREE 쪽, 사이 값이면 지금 상태 유지 (경계 깜빡임 방지)
        want = 'GRASP' if squeeze > self.cfg.on_nm else 'FREE' if squeeze < self.cfg.off_nm else self.state
        # 반대 조건이 dwell_frames 연속이어야 상태를 바꿈 (짧은 변화 무시)
        self.count = self.count + 1 if want != self.state else 0
        if self.count >= self.cfg.dwell_frames:
            self.state, self.count = want, 0
        return dict(state=self.state, squeeze=squeeze)
