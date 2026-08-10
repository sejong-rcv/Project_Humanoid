"""Quest 3 컨트롤러+HMD -> 23D 디바이스 텐서 파이프라인.

isaacteleop import는 전부 함수 내부에 둔다 — 이 모듈은 env cfg가 모듈 레벨에서
import하므로, kit 없이 cfg를 import하는 경로를 깨지 않기 위해서다.
"""

# 디바이스 텐서 레이아웃 (Task 9의 remap이 의존하는 하드 인터페이스)
#   [0:7]   left_ee_pose   [x, y, z, qx, qy, qz, qw]
#   [7:14]  right_ee_pose  [x, y, z, qx, qy, qz, qw]
#   [14]    grip_left      (-1.0 닫힘 / +1.0 열림)
#   [15]    grip_right     (-1.0 닫힘 / +1.0 열림)
#   [16:23] head_pose      [x, y, z, qx, qy, qz, qw]
DEVICE_TENSOR_DIM = 23


def build_igris_pipeline():
    """IGRIS-C teleop 리타게팅 파이프라인을 만든다.

    Returns:
        ``OutputCombiner`` — 단일 출력 ``"action"``이 위 레이아웃의 23D 텐서.
    """
    from isaacteleop.retargeters import (
        GripperRetargeter,
        GripperRetargeterConfig,
        Se3AbsRetargeter,
        Se3RetargeterConfig,
        TensorReorderer,
    )
    from isaacteleop.retargeting_engine.deviceio_source_nodes import ControllersSource, HeadSource
    from isaacteleop.retargeting_engine.interface import OutputCombiner, ValueInput
    from isaacteleop.retargeting_engine.tensor_types import TransformMatrix

    from igris_c_teleop.retargeting.head_passthrough import HeadPassthroughRetargeter

    controllers = ControllersSource(name="controllers")
    head = HeadSource(name="head")

    # 이름은 반드시 "world_T_anchor" — TeleopSessionLifecycle이 이 이름으로 앵커 변환을
    # 주입한다. 다른 이름을 쓰면 "Unrecognized external leaf node" 경고만 남고 값이 안 들어온다.
    transform_input = ValueInput("world_T_anchor", TransformMatrix())
    transformed_controllers = controllers.transformed(transform_input.output(ValueInput.VALUE))
    transformed_head = head.transformed(transform_input.output(ValueInput.VALUE))

    # 회전 오프셋 초기값은 G1 것을 차용 — M3에서 IGRIS 손목 프레임에 맞게 튜닝한다.
    left_se3 = Se3AbsRetargeter(
        Se3RetargeterConfig(
            input_device=ControllersSource.LEFT,
            zero_out_xy_rotation=False,
            use_wrist_rotation=False,
            use_wrist_position=False,
            target_offset_roll=45.0,
            target_offset_pitch=180.0,
            target_offset_yaw=-90.0,
        ),
        name="left_ee_pose",
    ).connect({ControllersSource.LEFT: transformed_controllers.output(ControllersSource.LEFT)})

    right_se3 = Se3AbsRetargeter(
        Se3RetargeterConfig(
            input_device=ControllersSource.RIGHT,
            zero_out_xy_rotation=False,
            use_wrist_rotation=False,
            use_wrist_position=False,
            target_offset_roll=-135.0,
            target_offset_pitch=0.0,
            target_offset_yaw=90.0,
        ),
        name="right_ee_pose",
    ).connect({ControllersSource.RIGHT: transformed_controllers.output(ControllersSource.RIGHT)})

    # hand_* 입력은 연결하지 않는다(Optional) — 컨트롤러 트리거만으로 개폐를 판정한다.
    grip_left = GripperRetargeter(GripperRetargeterConfig(hand_side="left"), name="grip_left").connect(
        {ControllersSource.LEFT: transformed_controllers.output(ControllersSource.LEFT)}
    )
    grip_right = GripperRetargeter(GripperRetargeterConfig(hand_side="right"), name="grip_right").connect(
        {ControllersSource.RIGHT: transformed_controllers.output(ControllersSource.RIGHT)}
    )

    head_passthrough = HeadPassthroughRetargeter(name="head_passthrough").connect(
        {"head": transformed_head.output("head")}
    )

    pose_elements = ["pos_x", "pos_y", "pos_z", "quat_x", "quat_y", "quat_z", "quat_w"]
    left_ee_elements = [f"l_{e}" for e in pose_elements]
    right_ee_elements = [f"r_{e}" for e in pose_elements]
    head_elements = [f"h_{e}" for e in pose_elements]

    reorderer = TensorReorderer(
        input_config={
            "left_ee_pose": left_ee_elements,
            "right_ee_pose": right_ee_elements,
            "grip_left": ["grip_l"],
            "grip_right": ["grip_r"],
            "head_pose": head_elements,
        },
        output_order=(
            left_ee_elements + right_ee_elements + ["grip_l", "grip_r"] + head_elements
        ),
        name="action_reorderer",
        input_types={
            "left_ee_pose": "array",
            "right_ee_pose": "array",
            "grip_left": "scalar",
            "grip_right": "scalar",
            "head_pose": "array",
        },
    )
    connected_reorderer = reorderer.connect(
        {
            "left_ee_pose": left_se3.output("ee_pose"),
            "right_ee_pose": right_se3.output("ee_pose"),
            "grip_left": grip_left.output("gripper_command"),
            "grip_right": grip_right.output("gripper_command"),
            "head_pose": head_passthrough.output("head_pose"),
        }
    )

    return OutputCombiner({"action": connected_reorderer.output("output")})
