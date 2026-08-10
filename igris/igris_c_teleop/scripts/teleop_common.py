"""``teleop.py``·``record.py`` 공용 부품 (디바이스 텐서 레이아웃, env cfg, 리타게팅 상태).

**AppLauncher로 앱을 띄운 뒤에 import해야 한다** — ``isaaclab``/``isaaclab_teleop``에 의존한다.
"""

import numpy as np
import torch

from igris_c_teleop.ik.pink_cfg import HAND_JOINT_NAMES, WAIST_JOINT_NAMES
from igris_c_teleop.retargeting.mappers import HeadWaistMapper, TriggerHandMapper
from isaaclab_teleop import CLOUDXR_AVP_ENV, CLOUDXR_JS_ENV, remove_camera_configs
from isaaclab_tasks.utils import parse_env_cfg

# Task 8 파이프라인의 23D 디바이스 텐서 레이아웃
L_EE = slice(0, 7)
R_EE = slice(7, 14)
GRIP_L, GRIP_R = 14, 15
HEAD = slice(16, 23)
HEAD_QUAT = slice(19, 23)

# 트래킹 첫 유효 프레임 전(그리고 device.reset() 직후)까지 파이프라인이 내보내는 7D 포즈
# (월드 원점 + 단위 쿼터니언). 헤드(HeadPassthroughRetargeter)와 양팔 EE(Se3AbsRetargeter)가
# 같은 값을 쓴다. 이 센티널로 캘리브레이션하면 허리 기준자세가 엉뚱한 곳에 잡히고, EE 타겟으로
# 그대로 흘리면 팔이 월드 원점으로 내리꽂힌다 — 반드시 건너뛴다.
POSE_SENTINEL = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])

# 핸드 닫힘 = 닫히는 방향 관절 리밋의 80% (2026-08-10 사용자 결정)
CLOSE_FRACTIONS = np.full(len(HAND_JOINT_NAMES), 0.8)


def resolve_cloudxr_env(value: str) -> str | None:
    """``--cloudxr_env`` 축약어를 실제 .env 경로로 푼다. 'none'/빈 문자열은 None."""
    if value is None or value.strip() == "" or value.lower() == "none":
        return None
    return {"cloudxrjs": CLOUDXR_JS_ENV, "avp": CLOUDXR_AVP_ENV}.get(value.lower(), value)


def prepare_env_cfg(task: str, device: str):
    """teleop·녹화 공통 env cfg (XR 스트리밍 성능 세팅 + 자동 리셋 해제)."""
    env_cfg = parse_env_cfg(task, device=device, num_envs=1)
    # XR 스트리밍 성능: 카메라 제거 + DLSS (teleop_se3_agent.py와 동일)
    env_cfg = remove_camera_configs(env_cfg)
    env_cfg.sim.render.antialiasing_mode = "DLSS"
    # 자유 조작 세션은 시간으로 끊지 않는다. 두지 않으면 episode_length_s(600 s)에서 자동 리셋이
    # 걸려 M3의 "10분 무크래시" 판정과 겹친다. 에피소드 경계는 클라이언트 RESET으로만 만든다.
    env_cfg.terminations.time_out = None
    return env_cfg


class UpperBodyRetargeter:
    """23D 디바이스 텐서 → 39D env 액션. 허리·핸드 매퍼와 캘리브레이션 상태를 소유한다."""

    def __init__(self, env):
        robot = env.scene["robot"]
        ik_term = env.action_manager.get_term("upper_body_ik")
        limits = robot.data.joint_pos_limits.torch[0]  # (num_joints, 2)
        waist_ids = [robot.joint_names.index(n) for n in WAIST_JOINT_NAMES]
        # IgrisPinkInverseKinematicsAction._hand_joint_ids: preserve_order=True로 풀린 HAND_JOINT_NAMES
        # 순서(Task 5 서브클래스). TriggerHandMapper가 기대하는 22칸 레이아웃과 같은 순서다.
        hand_ids = ik_term._hand_joint_ids
        assert len(hand_ids) == len(HAND_JOINT_NAMES), f"hand joint 수 불일치: {len(hand_ids)}"

        self._device = env.device
        self._waist_limits = limits[waist_ids].cpu().numpy()
        # 닫히는 방향 리밋(부호 유지). 오른손 엄지처럼 축이 미러링된 관절은 범위가 (-1.73, 0)이라
        # 상한을 쓰면 close 타겟이 0(= 열린 자세)이 되어 영영 닫히지 않는다.
        lo = limits[hand_ids, 0].cpu().numpy()
        hi = limits[hand_ids, 1].cpu().numpy()
        self._hand_closed_limits = np.where(np.abs(lo) > np.abs(hi), lo, hi)
        self.reset()

    def reset(self) -> None:
        """매퍼를 새로 만든다 — 두 매퍼 모두 rate-limit 상태(``_out``)를 들고 있어서, 리셋된
        로봇 자세(전부 0)와 어긋난 값에서 출발하면 첫 스텝에 튄다."""
        self._head_mapper = HeadWaistMapper(waist_limits=self._waist_limits)
        self._hand_mapper = TriggerHandMapper(close_fractions=CLOSE_FRACTIONS)
        self._last_ee = [None, None]  # [좌, 우] 마지막 유효 7D EE 블록
        self.calibrated = False

    def _hold_ee(self, block: torch.Tensor, side: int) -> torch.Tensor | None:
        """센티널 EE 블록(컨트롤러 미추적)을 직전 유효값으로 대체한다.

        ``Se3AbsRetargeter``는 컨트롤러가 추적되지 않으면 마지막 포즈를 내보내는데, 그 값이
        ``device.reset()`` 직후에는 센티널(월드 원점)이다. 그대로 흘리면 해당 팔이 원점으로
        내리꽂힌다. 아직 한 번도 유효값을 못 받았으면 None(세션 미준비).
        """
        if np.allclose(block.cpu().numpy(), POSE_SENTINEL):
            return self._last_ee[side]
        # stream 버퍼는 프레임마다 재사용될 수 있으므로 복사해 둔다.
        self._last_ee[side] = block.clone()
        return block

    def action(self, stream: torch.Tensor, dt: float) -> torch.Tensor | None:
        """(1, 39) 액션을 만든다. 아직 유효한 헤드/EE 프레임이 오지 않았으면 None."""
        l_ee = self._hold_ee(stream[L_EE], 0)
        r_ee = self._hold_ee(stream[R_EE], 1)
        if l_ee is None or r_ee is None:
            return None

        head_pose = stream[HEAD].cpu().numpy()
        if not self.calibrated:
            # 센티널(첫 유효 헤드 프레임 전)로는 캘리브레이션하지 않는다.
            if np.allclose(head_pose, POSE_SENTINEL):
                return None
            self._head_mapper.calibrate(head_pose[3:7])
            self.calibrated = True
            print("[teleop] 허리 매퍼 캘리브레이션 완료 (현재 HMD 자세 = 중립)")

        waist_cmd = self._head_mapper.update(head_pose[3:7], dt)
        hand_cmd = self._hand_mapper.update(
            float(stream[GRIP_L]), float(stream[GRIP_R]), self._hand_closed_limits, dt
        )
        # 액션 = [pink 36(좌EE 7 + 우EE 7 + 핸드 22) | waist 3] = 39D.
        # EE 타겟은 env-local 좌표계인데 num_envs=1이라 월드와 동일하다 —
        # 멀티 env로 가면 scene.env_origins 차감 필요.
        return torch.cat([
            l_ee,
            r_ee,
            torch.as_tensor(hand_cmd, dtype=torch.float32, device=self._device),
            torch.as_tensor(waist_cmd, dtype=torch.float32, device=self._device),
        ]).unsqueeze(0)
