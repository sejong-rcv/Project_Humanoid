"""로브로스 DelayedDCMotor(WithSlack) 를 Isaac Lab 3.0 으로 이식(원본 그대로 — IdealPDActuator API 동일).

배포 정책(student_130)이 학습된 동역학: 지연(0~max_delay 물리스텝) + 토크-속도 포락선(torque_limit@0속도 →
torque_rated@velocity_rated) + 피드백측 슬랙(백래시). MVP 의 암시/explicit PD 로는 이 균형점을 못 맞춰
sim_local 에서 붕괴했다(README 검토 참조). 원본: igris_c_isaacsim_public/.../robros_lab/actuators/.
"""
from .delayed_dc_motor import DelayedDCMotor  # noqa: F401
from .delayed_dc_motor_cfg import DelayedDCMotorCfg  # noqa: F401
from .delayed_dc_motor_with_slack import DelayedDCMotorWithSlack  # noqa: F401
from .delayed_dc_motor_with_slack_cfg import DelayedDCMotorWithSlackCfg  # noqa: F401
