"""Stage 1 이벤트: 꽉 쥔 채로 박스가 손에서 갑자기 빠짐 (SUDDEN_SLIP).

원리:
    박스를 조이는 동안 팔은 박스에 막혀 멈춰 있고, 모터는 계속 안쪽으로 민다.
    박스가 빠지면 막던 것이 없어져 팔이 안쪽으로 팍 튀고(어깨 안쪽 각도 급증), 누르던 힘이 사라진다(조임 점수 급락).
    튀기 직전 팔이 평평하게 멈춰 있었으면 풀던 중이 아니라 꽉 쥔 채로 빠진 것이다.
    (풀면서 놓을 때는 튀기 전에 팔이 천천히 안으로 들어온다)

- SuddenSlipObserver.step(): 프레임마다 관절 상태·조임 점수·어깨 각도를 넣으면 이벤트가 난 프레임에 'SUDDEN_SLIP'을 돌려준다.
  과거 값만 쓰므로 녹화 데이터와 실시간 입력 모두에 쓸 수 있다. 한 번 잡을 때마다 한 번만 낸다.
기준값은 configs/joint.yaml의 joint.sudden_slip 항목(cfg)에서 읽는다.
"""
from collections import deque


class SuddenSlipObserver:
    def __init__(self, cfg, fps):
        self.cfg = cfg
        # 초 단위 기준을 프레임 수로 (데이터마다 fps가 달라도 같은 의미)
        self.window = round(cfg.window_s * fps)
        self.flat = round(cfg.flat_s * fps)
        # 최근 (상태, 조임 점수, 어깨 각도): 평평 구간 + 튐 구간
        self.history = deque(maxlen=self.flat + self.window + 1)
        self.fired = False

    def step(self, state, squeeze, angle):
        self.history.append((state, squeeze, angle))
        if len(self.history) < self.history.maxlen:
            return None
        # 튐 구간 시작 프레임과 그보다 flat_s 앞 프레임
        before, (start_state, start_squeeze, start_angle) = self.history[0], self.history[self.flat]
        # 놓은 뒤(FREE)부터 다음 잡기에서 다시 낼 수 있음
        if start_state == 'FREE':
            self.fired = False
            return None
        jump = angle - start_angle            # 팔이 안으로 튄 양 (도)
        drop = start_squeeze - squeeze        # 조임 점수가 떨어진 양 (Nm)
        moved = abs(start_angle - before[2])  # 튀기 직전 팔 움직임 (도)
        # 박스가 빠진 첫 순간(팔이 튀고 힘이 사라짐)만 보고, 그때 직전이 평평했으면 SUDDEN_SLIP
        if self.fired or jump < self.cfg.jump_deg or drop < self.cfg.drop_nm:
            return None
        self.fired = True
        return 'SUDDEN_SLIP' if moved <= self.cfg.flat_deg else None
