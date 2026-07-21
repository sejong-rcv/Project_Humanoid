"""rcv_worker URDF(assets/rcv_worker/rcv_worker.urdf)에서 추출한 관절 한계.

패키지 독립성(ai_worker 타 패키지 비의존)을 위해 상수로 내장. URDF 가 바뀌면
tools/check_rcv_worker_kinematics.py 로 대조 후 갱신할 것.
"""
ARM_L_JOINTS = [f"arm_l_joint{i}" for i in range(1, 8)]
ARM_R_JOINTS = [f"arm_r_joint{i}" for i in range(1, 8)]
EXPECTED_JOINT_NAMES = ARM_L_JOINTS + ARM_R_JOINTS

POSITION_LIMITS = {
    "arm_l_joint1": (-3.14, 3.14),
    "arm_l_joint2": (0.0, 3.14),
    "arm_l_joint3": (-3.14, 3.14),
    "arm_l_joint4": (-2.9361, 1.0786),
    "arm_l_joint5": (-3.14, 3.14),
    "arm_l_joint6": (-1.57, 1.57),
    "arm_l_joint7": (-1.8201, 1.5804),
    "arm_r_joint1": (-3.14, 3.14),
    "arm_r_joint2": (-3.14, 0.0),
    "arm_r_joint3": (-3.14, 3.14),
    "arm_r_joint4": (-2.9361, 1.0786),
    "arm_r_joint5": (-3.14, 3.14),
    "arm_r_joint6": (-1.57, 1.57),
    "arm_r_joint7": (-1.5804, 1.8201),
}

LOCKED_LIMITS = {
    "lift_joint": (-0.5, 0.0),
    "head_joint1": (-0.2317, 0.6951),
    "head_joint2": (-0.35, 0.35),
}

MAX_JOINT_VEL = 2.5  # rad/s — umi_verifier tier1.max_joint_vel 과 동일
