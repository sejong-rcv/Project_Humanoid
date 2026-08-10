"""IGRIS-C 상체 pink IK 설정. IK 체인 = 양팔 14관절 (허리·다리는 sim 상태로 잠금, 목은 fixed)."""

from isaaclab.controllers.pink_ik import LocalFrameTaskCfg, NullSpacePostureTaskCfg, PinkIKControllerCfg
from isaaclab.envs.mdp.actions.pink_actions_cfg import PinkInverseKinematicsActionCfg
from isaaclab.envs.mdp.actions.pink_task_space_actions import PinkInverseKinematicsAction
from isaaclab.utils.configclass import configclass

# 핸드 22관절 액션 순서 (active 12 -> distal 10). Task 6 TriggerHandMapper와 동일 순서.
HAND_JOINT_NAMES = [
    "l_0_joint_thumb_proximal", "l_1_joint_thumb_middle", "l_3_joint_index_middle",
    "l_5_joint_middle_middle", "l_7_joint_ring_middle", "l_9_joint_little_middle",
    "r_0_joint_thumb_proximal", "r_1_joint_thumb_middle", "r_3_joint_index_middle",
    "r_5_joint_middle_middle", "r_7_joint_ring_middle", "r_9_joint_little_middle",
    "l_2_joint_thumb_distal", "l_4_joint_index_distal", "l_6_joint_middle_distal",
    "l_8_joint_ring_distal", "l_10_joint_little_distal",
    "r_2_joint_thumb_distal", "r_4_joint_index_distal", "r_6_joint_middle_distal",
    "r_8_joint_ring_distal", "r_10_joint_little_distal",
]

WAIST_JOINT_NAMES = [
    "Joint_Waist_Yaw", "Joint_Waist_Roll", "Joint_Waist_Pitch",
]

ARM_JOINT_NAMES = [
    "Joint_Shoulder_Pitch_Left", "Joint_Shoulder_Roll_Left", "Joint_Shoulder_Yaw_Left",
    "Joint_Elbow_Pitch_Left",
    "Joint_Wrist_Yaw_Left", "Joint_Wrist_Roll_Left", "Joint_Wrist_Pitch_Left",
    "Joint_Shoulder_Pitch_Right", "Joint_Shoulder_Roll_Right", "Joint_Shoulder_Yaw_Right",
    "Joint_Elbow_Pitch_Right",
    "Joint_Wrist_Yaw_Right", "Joint_Wrist_Roll_Right", "Joint_Wrist_Pitch_Right",
]

EEF_LINK_NAMES = {
    "left_wrist": "Link_Wrist_Pitch_Left",
    "right_wrist": "Link_Wrist_Pitch_Right",
}


class IgrisPinkInverseKinematicsAction(PinkInverseKinematicsAction):
    """핸드 관절을 :data:`HAND_JOINT_NAMES` 순서로 재해석하는 pink IK 액션 항.

    업스트림 :class:`PinkInverseKinematicsAction`은 핸드 관절을
    ``find_joints(names)``(=``preserve_order=False``)로 해석하므로, 액션 뒤쪽 22칸이 cfg 리스트
    순서가 아니라 Isaac 내부 관절 순서에 매핑된다. IGRIS-C는 두 순서가 다르므로(트리 BFS 대
    active/distal 그룹핑) 그대로 두면 손가락이 조용히 뒤섞인다. 여기서만 순서를 보존해
    액션 규약(핸드 22 = ``HAND_JOINT_NAMES`` 순서)을 실제로 성립시킨다.
    """

    def _initialize_joint_info(self) -> None:
        super()._initialize_joint_info()
        self._hand_joint_ids, self._hand_joint_names = self._asset.find_joints(
            self.cfg.hand_joint_names, preserve_order=True
        )
        self._controlled_joint_ids = self._isaaclab_controlled_joint_ids + self._hand_joint_ids
        self._controlled_joint_names = self._isaaclab_controlled_joint_names + self._hand_joint_names


@configclass
class IgrisPinkInverseKinematicsActionCfg(PinkInverseKinematicsActionCfg):
    """:class:`IgrisPinkInverseKinematicsAction`을 쓰는 pink IK 액션 설정."""

    class_type: type[PinkInverseKinematicsAction] | str = IgrisPinkInverseKinematicsAction


IGRIS_UPPER_BODY_IK_CONTROLLER_CFG = PinkIKControllerCfg(
    articulation_name="robot",
    # base_link = URDF 루트이자 articulation 루트(몸통). pink 모델의 베이스 프레임과
    # 액션 항이 매 스텝 읽는 라이브 베이스 포즈가 같은 링크를 가리켜야 허리 굽힘을 팔이 보상한다.
    base_link_name="base_link",
    num_hand_joints=len(HAND_JOINT_NAMES),
    show_ik_warnings=True,
    fail_on_joint_limit_violation=False,
    variable_input_tasks=[
        LocalFrameTaskCfg(
            frame="Link_Wrist_Pitch_Left",
            base_link_frame_name="base_link",
            position_cost=8.0, orientation_cost=4.0, lm_damping=75, gain=0.075,
        ),
        LocalFrameTaskCfg(
            frame="Link_Wrist_Pitch_Right",
            base_link_frame_name="base_link",
            position_cost=8.0, orientation_cost=4.0, lm_damping=75, gain=0.075,
        ),
        NullSpacePostureTaskCfg(
            cost=0.05, lm_damping=75,
            controlled_frames=["Link_Wrist_Pitch_Left", "Link_Wrist_Pitch_Right"],
            controlled_joints=[
                "Joint_Shoulder_Pitch_Left", "Joint_Shoulder_Roll_Left", "Joint_Shoulder_Yaw_Left",
                "Joint_Shoulder_Pitch_Right", "Joint_Shoulder_Roll_Right", "Joint_Shoulder_Yaw_Right",
            ],
            gain=0.075,
        ),
    ],
    fixed_input_tasks=[],
)

IGRIS_UPPER_BODY_IK_ACTION_CFG = IgrisPinkInverseKinematicsActionCfg(
    pink_controlled_joint_names=ARM_JOINT_NAMES,
    hand_joint_names=HAND_JOINT_NAMES,
    target_eef_link_names=EEF_LINK_NAMES,
    asset_name="robot",
    controller=IGRIS_UPPER_BODY_IK_CONTROLLER_CFG,
)
