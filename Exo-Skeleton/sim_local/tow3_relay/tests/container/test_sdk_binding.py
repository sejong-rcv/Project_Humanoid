import igris_c_sdk


def test_official_wheel_exposes_all_relay_types():
    required = [
        "ChannelFactory", "LowCmd", "LowCmdPublisher", "LowCmdSubscriber",
        "LowState", "LowStatePublisher", "LowStateSubscriber",
        "WalkTwist", "WalkTwistPublisher", "WalkTwistSubscriber",
        "ControlModeCommandRequest", "ControlModeCommandRequestPublisher",
        "ControlModeCommandRequestSubscriber", "ServiceResponse",
        "ServiceResponsePublisher", "ServiceResponseSubscriber",
    ]
    assert [name for name in required if not hasattr(igris_c_sdk, name)] == []


def test_lowcmd_snapshot_round_trip_preserves_every_field():
    from tow3_relay.sdk_bridge import lowcmd_from_sdk, lowcmd_to_sdk
    source = igris_c_sdk.LowCmd()
    source.header().seq(8)
    source.header().sec(12)
    source.header().nanosec(34)
    source.header().frame_id(list("test") + ["\x00"] * 252)
    source.kinematic_modes([igris_c_sdk.KinematicMode.PJS] * 5)
    for i, motor in enumerate(source.motors()):
        motor.id(i); motor.q(i * 0.1); motor.dq(i * 0.2)
        motor.tau(i * 0.3); motor.kp(100 + i); motor.kd(10 + i)
    snapshot = lowcmd_from_sdk(source)
    assert lowcmd_from_sdk(lowcmd_to_sdk(snapshot, igris_c_sdk)) == snapshot
