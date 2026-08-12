"""``UpperBodyRetargeter``의 정지 감지 캘리브레이션 게이트 (sim 비의존).

``scripts/teleop_common.py``는 kit 앱 없이도 import되므로(isaaclab import만 필요) 일반
pytest로 돈다. env는 매퍼 구성에 필요한 필드만 흉내 낸 더미다.
"""

import warnings

import numpy as np
import pytest
import torch

with warnings.catch_warnings():
    # pink_cfg·teleop_common은 isaaclab / isaaclab_tasks(태스크 등록)를 끌어오고, 그 과정에서
    # 상류 Kit·torch의 DeprecationWarning 50여 개가 import 시점에 터진다. 이 패키지 코드와
    # 무관한 잡음이라 이 import 블록에서만 눌러 둔다 (테스트 실행 중 경고는 그대로 보고된다).
    warnings.simplefilter("ignore", DeprecationWarning)
    from igris_c_teleop.ik.pink_cfg import HAND_JOINT_NAMES, WAIST_JOINT_NAMES
    from scripts.teleop_common import (
        GRIP_L,
        GRIP_R,
        HEAD,
        L_EE,
        POSE_SENTINEL,
        R_EE,
        UpperBodyRetargeter,
    )

DT = 0.05
STILL_S = 1.5
IDENTITY = (0.0, 0.0, 0.0, 1.0)
HEAD_POS = (0.10, -0.20, 1.60)
CALIB_LOG = "캘리브레이션 완료"


# --- 더미 env (UpperBodyRetargeter.__init__이 읽는 것만) ------------------------------


class _Wrapped:
    """Isaac Lab 3.0 데이터 버퍼의 ``.torch`` 접근자를 흉내 낸다."""

    def __init__(self, tensor):
        self.torch = tensor


class _FakeEnv:
    device = "cpu"

    def __init__(self):
        names = list(WAIST_JOINT_NAMES) + list(HAND_JOINT_NAMES)
        limits = torch.zeros(1, len(names), 2)
        limits[..., 0] = -1.5
        limits[..., 1] = 1.5

        robot = type("Robot", (), {})()
        robot.joint_names = names
        robot.data = type("Data", (), {})()
        robot.data.joint_pos_limits = _Wrapped(limits)

        ik_term = type("IkTerm", (), {})()
        ik_term._hand_joint_ids = [names.index(n) for n in HAND_JOINT_NAMES]

        self.scene = {"robot": robot}
        self.action_manager = type("ActionManager", (), {})()
        self.action_manager.get_term = lambda _name: ik_term


@pytest.fixture
def retargeter():
    return UpperBodyRetargeter(_FakeEnv(), calib_still_time_s=STILL_S)


# --- 23D 스트림 합성 --------------------------------------------------------------


def quat_roll(angle):
    return (np.sin(angle / 2), 0.0, 0.0, np.cos(angle / 2))


def stream(head_pos=HEAD_POS, head_quat=IDENTITY, sentinel_head=False):
    s = torch.zeros(23)
    s[L_EE] = torch.tensor([0.3, 0.2, 1.0, 0.0, 0.0, 0.0, 1.0])
    s[R_EE] = torch.tensor([0.3, -0.2, 1.0, 0.0, 0.0, 0.0, 1.0])
    s[GRIP_L] = 1.0
    s[GRIP_R] = 1.0
    s[HEAD] = torch.tensor(POSE_SENTINEL if sentinel_head else [*head_pos, *head_quat]).float()
    return s


def feed(rt, seconds, **kw):
    """``seconds``만큼 같은 프레임을 먹이고 마지막 액션을 돌려준다."""
    out = None
    for _ in range(int(round(seconds / DT))):
        out = rt.action(stream(**kw), DT)
    return out


# --- 테스트 ----------------------------------------------------------------------


def test_moving_head_never_calibrates(retargeter):
    """3 s 동안 허용오차를 넘게 표류하면 캘리브레이션되지 않는다 (액션도 계속 None).

    멈추면 곧바로 통과하는 것까지 확인한다 — None이 게이트 때문임을 확정하는 대조군.
    """
    last_pos = HEAD_POS
    for i in range(int(3.0 / DT)):
        last_pos = (HEAD_POS[0] + 0.005 * i, HEAD_POS[1], HEAD_POS[2])   # 0.1 m/s
        assert retargeter.action(stream(head_pos=last_pos), DT) is None
    assert not retargeter.calibrated

    assert feed(retargeter, STILL_S + 3 * DT, head_pos=last_pos) is not None
    assert retargeter.calibrated


def test_rotating_head_never_calibrates(retargeter):
    """위치가 고정이어도 자세가 계속 돌면(> 2°/창) 캘리브레이션되지 않는다."""
    for i in range(int(3.0 / DT)):
        assert retargeter.action(stream(head_quat=quat_roll(0.01 * i)), DT) is None
    assert not retargeter.calibrated


def test_still_head_calibrates_once(retargeter, capsys):
    """1.5 s 정지하면 캘리브레이션되고 그 뒤로 액션이 흐른다. 로그는 한 번뿐."""
    assert feed(retargeter, STILL_S - 3 * DT) is None      # 아직 창이 안 참
    assert not retargeter.calibrated

    action = feed(retargeter, 5 * DT)                      # 창이 차는 순간
    assert retargeter.calibrated
    assert action is not None and action.shape == (1, 39)

    assert feed(retargeter, 1.0) is not None               # 계속 흐른다
    assert capsys.readouterr().out.count(CALIB_LOG) == 1   # 래치 — 재캘리브레이션 없음


def test_sentinel_interruption_restarts_window(retargeter):
    """센티널이 끼면 앞뒤 정지 구간이 이어붙지 않는다 (1.0 + 1.0 s ≠ 통과)."""
    assert feed(retargeter, 1.0) is None
    assert retargeter.action(stream(sentinel_head=True), DT) is None
    assert feed(retargeter, 1.0) is None                   # 이어붙었다면 2.0 s로 통과했을 구간
    assert not retargeter.calibrated

    assert feed(retargeter, 0.6) is not None               # 센티널 이후로만 1.6 s
    assert retargeter.calibrated


def test_reset_rearms_gate(retargeter):
    """RESET 후에는 게이트가 다시 무장한다 — 정지 구간을 새로 채워야 움직인다."""
    assert feed(retargeter, STILL_S + 3 * DT) is not None
    assert retargeter.calibrated

    retargeter.reset()
    assert not retargeter.calibrated
    assert feed(retargeter, STILL_S - 3 * DT) is None
    assert not retargeter.calibrated

    assert feed(retargeter, 5 * DT) is not None
    assert retargeter.calibrated


def test_slow_drift_below_frame_tolerance_still_blocks(retargeter):
    """프레임 간에는 미세해도(0.001 m) 창 전체로 허용오차를 넘는 표류는 걸러진다."""
    for i in range(int(3.0 / DT)):
        pos = (HEAD_POS[0] + 0.001 * i, HEAD_POS[1], HEAD_POS[2])
        retargeter.action(stream(head_pos=pos), DT)
    assert not retargeter.calibrated
