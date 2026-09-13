"""Native SDK message conversion probe. Does not initialize DDS or send commands."""
import json
import math
import igris_c_sdk as sdk
from igris_capture_control.dds import DdsTransport


def main():
    channel = sdk.ChannelFactory.Instance()
    assert not channel.IsInitialized(), 'Probe requires an uninitialized process'
    transport = DdsTransport(0, 'OFFLINE_NO_DDS', sdk_module=sdk)
    low = sdk.LowState()
    joints, motors = [], []
    for i in range(31):
        joint, motor = sdk.JointState(), sdk.MotorState()
        joint.q(.01 * i)
        motor.q(100.)
        joints.append(joint)
        motors.append(motor)
    low.joint_state(joints)
    low.motor_state(motors)
    transport._on_low(low)
    robot = sdk.RobotState()
    robot.state(sdk.RobotControlState.ROBOT_STATE_HIGH_MOTION_ACTIVE)
    robot.environment(sdk.RobotEnvironment.ROBOT_ENV_SIM)
    transport._on_robot(robot)
    robot.state(sdk.RobotControlState.ROBOT_STATE_HIGH_MOTION_STANDBY)
    transport._on_robot(robot)
    snap = transport.snapshot()
    record = transport.telemetry_record()
    assert math.isclose(snap.q[22], .22, abs_tol=1e-6)
    assert math.isclose(record['joints_rad']['r_shoulder_pitch'], .22, abs_tol=1e-6)
    assert snap.last_motion_active_s is not None
    assert snap.mode == 'ROBOT_STATE_HIGH_MOTION_STANDBY'
    assert record['measurement_clock_verified'] is False
    assert not channel.IsInitialized()
    print(json.dumps(dict(kind='OFFLINE_NATIVE_SDK_MESSAGE_PROBE', passed=True,
                          dds_initialized=False, commands_sent=0,
                          joint_state_mapping='PJS SDK31 -> named URDF joints',
                          sdk_path=sdk.__file__), indent=2))


if __name__ == '__main__': main()
