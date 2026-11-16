from __future__ import annotations

import copy

import pytest

from rcv_hand import (
    DEFAULT_HAND_JOINTS,
    DEFAULT_HAND_POSE_DEG,
    DEFAULT_MCP_URDF_JOINTS,
    HandConfig,
    HandController,
    HandParameterError,
    HandRebootError,
    HandSafetyError,
)
from rcv_hand.remote import SshHandTransport


class FakeBus:
    def __init__(self):
        self.is_open = False
        self.calls: list[tuple] = []
        self._motors = {
            motor_id: {
                "id": motor_id,
                "torque_enabled": False,
                "operating_mode": 5,
                "current_limit_mA": 910,
                "position_p_gain": 1100,
                "goal_current_mA": 0,
                "goal_position": 0,
                "present_current_mA": 0,
                "present_position": 0,
                "present_voltage_V": 11.9,
                "present_temperature_C": 30,
                "hardware_error_status": 0,
                "hardware_error_flags": [],
            }
            for motor_id in DEFAULT_HAND_JOINTS.values()
        }
        self.reboot_result = None
        self.clear_on_reboot = True
        self.present_drift_on_enable: dict[int, int] = {}
        self.present_position_sequence: list[dict[int, int]] = []

    @property
    def state(self):
        if self.present_position_sequence:
            positions = self.present_position_sequence.pop(0)
            for motor_id, position in positions.items():
                self._motors[motor_id]["present_position"] = position
        return {
            "connected": self.is_open,
            "device": "/dev/fake",
            "baud_rate": 2_000_000,
            "motor_ids": list(self._motors),
            "motors": copy.deepcopy(self._motors),
            "hardware_error_ids": [
                motor_id
                for motor_id, motor in self._motors.items()
                if motor["hardware_error_status"]
            ],
        }

    def connect(self):
        self.calls.append(("connect",))
        self.is_open = True

    def close(self):
        self.calls.append(("close",))
        self.is_open = False

    def torque(self, enabled, ids=None):
        selected = tuple(self._motors if ids is None else ((ids,) if isinstance(ids, int) else ids))
        self.calls.append(("torque", enabled, selected))
        for motor_id in selected:
            self._motors[motor_id]["torque_enabled"] = enabled
            if enabled:
                self._motors[motor_id]["present_position"] += (
                    self.present_drift_on_enable.get(motor_id, 0)
                )
        return {motor_id: enabled for motor_id in selected}

    def operating_mode(self, mode, ids=None):
        selected = tuple(self._motors if ids is None else ((ids,) if isinstance(ids, int) else ids))
        self.calls.append(("operating_mode", mode, selected))
        for motor_id in selected:
            self._motors[motor_id]["operating_mode"] = mode
        return {motor_id: mode for motor_id in selected}

    def current_limit(self, value, ids=None):
        selected = tuple(self._motors if ids is None else ((ids,) if isinstance(ids, int) else ids))
        self.calls.append(("current_limit", value, selected))
        for motor_id in selected:
            self._motors[motor_id]["current_limit_mA"] = value
        return {motor_id: value for motor_id in selected}

    def position_p_gain(self, value, ids=None):
        selected = tuple(self._motors if ids is None else ((ids,) if isinstance(ids, int) else ids))
        self.calls.append(("position_p_gain", value, selected))
        for motor_id in selected:
            self._motors[motor_id]["position_p_gain"] = value
        return {motor_id: value for motor_id in selected}

    def goal_current(self, value, ids=None):
        selected = tuple(self._motors if ids is None else ((ids,) if isinstance(ids, int) else ids))
        self.calls.append(("goal_current", value, selected))
        for motor_id in selected:
            self._motors[motor_id]["goal_current_mA"] = value
        return {motor_id: value for motor_id in selected}

    def goal_position(self, value, ids=None):
        selected = tuple(self._motors if ids is None else ((ids,) if isinstance(ids, int) else ids))
        self.calls.append(("goal_position", value, selected))
        for motor_id in selected:
            self._motors[motor_id]["goal_position"] = value[motor_id]
        return {motor_id: self._motors[motor_id]["goal_position"] for motor_id in selected}

    def reboot(self, ids=None):
        selected = tuple(self._motors if ids is None else ids)
        self.calls.append(("reboot", selected))
        if self.clear_on_reboot:
            for motor_id in selected:
                self._motors[motor_id]["hardware_error_status"] = 0
                self._motors[motor_id]["hardware_error_flags"] = []
        if self.reboot_result is not None:
            return self.reboot_result
        return {
            "requested_ids": list(selected),
            "rebooted_ids": list(selected),
            "remaining_errors": {},
        }


def test_default_semantic_mapping_matches_current_hand():
    config = HandConfig()

    assert config.joints == DEFAULT_HAND_JOINTS
    assert config.target_pose_deg == DEFAULT_HAND_POSE_DEG
    assert config.operating_mode == 5
    assert config.mcp_urdf_joints == DEFAULT_MCP_URDF_JOINTS


def test_over_ssh_factory_is_io_free():
    controller = HandController.over_ssh(host="igrisc@192.168.99.17")

    assert isinstance(controller._bus, SshHandTransport)
    assert controller.is_open is False


def test_recover_without_state_errors_is_a_noop():
    bus = FakeBus()
    controller = HandController(bus=bus)
    controller.connect()

    result = controller.recover()

    assert result["action"] == "none"
    assert result["error_ids_before"] == []
    assert result["recovered_ids"] == []
    assert not any(call[0] == "reboot" for call in bus.calls)


def test_recover_selects_state_error_ids_and_reports_flags():
    bus = FakeBus()
    bus._motors[1]["hardware_error_status"] = 0x20
    bus._motors[1]["hardware_error_flags"] = ["overload"]
    controller = HandController(bus=bus)
    controller.connect()

    result = controller.recover()

    assert bus.calls[-1] == ("reboot", (1,))
    assert result["error_ids_before"] == [1]
    assert result["error_details_before"] == {
        1: {"status": 0x20, "flags": ["overload"]}
    }
    assert result["recovered_ids"] == [1]
    assert result["remaining_error_ids"] == []


def test_recover_raises_when_state_error_persists():
    bus = FakeBus()
    bus._motors[1]["hardware_error_status"] = 0x20
    bus.clear_on_reboot = False
    controller = HandController(bus=bus)
    controller.connect()

    with pytest.raises(HandRebootError, match="left hardware errors"):
        controller.recover()


def test_activate_applies_named_pose_and_safe_sequence():
    bus = FakeBus()
    controller = HandController(bus=bus)
    controller.connect()

    result = controller.activate(pose_deg={"right_mcp": 60.0})

    assert result["torque"] == {motor_id: True for motor_id in DEFAULT_HAND_JOINTS.values()}
    assert bus.calls[:7] == [
        ("connect",),
        ("torque", False, tuple(DEFAULT_HAND_JOINTS.values())),
        ("operating_mode", 5, tuple(DEFAULT_HAND_JOINTS.values())),
        ("position_p_gain", 1100, tuple(DEFAULT_HAND_JOINTS.values())),
        ("current_limit", 500, tuple(DEFAULT_HAND_JOINTS.values())),
        ("goal_current", 500, tuple(DEFAULT_HAND_JOINTS.values())),
        ("torque", True, tuple(DEFAULT_HAND_JOINTS.values())),
    ]
    assert bus.calls[7] == ("goal_position", {1: 683}, (1,))
    assert result["pose_after_torque"] is True


@pytest.mark.parametrize('drive_mode', [None, 0, 8])
def test_activate_always_enables_torque_before_goal(drive_mode):
    bus = FakeBus()
    if drive_mode is not None:
        for motor in bus._motors.values():
            motor['drive_mode'] = drive_mode
    controller = HandController(bus=bus)
    controller.connect()
    controller.activate(pose_deg={'right_mcp': -49.306640625})
    on_index = next(i for i,c in enumerate(bus.calls) if c[0]=='torque' and c[1] is True)
    goal_index = next(i for i,c in enumerate(bus.calls) if c[0]=='goal_position')
    assert on_index < goal_index
    assert bus.calls[goal_index][1] == {1: -561}


def test_activate_no_target_if_torque_readback_is_off():
    class NoTorqueBus(FakeBus):
        def torque(self,enabled,ids=None):
            result=super().torque(enabled,ids)
            self._motors[1]['torque_enabled']=False
            return result
    bus=NoTorqueBus()
    controller=HandController(bus=bus)
    controller.connect()
    with pytest.raises(HandSafetyError,match='Torque ON readback failed'):
        controller.activate(pose_deg={'right_mcp': -49.306640625})
    assert not any(c[0]=='goal_position' for c in bus.calls)


def test_activate_places_goal_after_torque_for_drive_mode_zero():
    bus = FakeBus()
    for motor in bus._motors.values():
        motor["drive_mode"] = 0
    controller = HandController(bus=bus)
    controller.connect()

    result = controller.activate(pose_deg={"right_mcp": 60.0})

    assert result["pose_after_torque"] is True
    assert bus.calls[:8] == [
        ("connect",),
        ("torque", False, tuple(DEFAULT_HAND_JOINTS.values())),
        ("operating_mode", 5, tuple(DEFAULT_HAND_JOINTS.values())),
        ("position_p_gain", 1100, tuple(DEFAULT_HAND_JOINTS.values())),
        ("current_limit", 500, tuple(DEFAULT_HAND_JOINTS.values())),
        ("goal_current", 500, tuple(DEFAULT_HAND_JOINTS.values())),
        ("torque", True, tuple(DEFAULT_HAND_JOINTS.values())),
        ("goal_position", {1: 683}, (1,)),
    ]


def test_named_pose_rejects_unknown_joint_and_bad_unit():
    controller = HandController(bus=FakeBus())

    with pytest.raises(HandParameterError, match="unknown joints"):
        controller.set_pose({"right_index": 0.0})
    with pytest.raises(HandParameterError, match="unit"):
        controller.set_pose({"right_mcp": 0.0}, unit="radians")


def test_on_refuses_hardware_errors_and_recover_is_explicit():
    bus = FakeBus()
    bus._motors[1]["hardware_error_status"] = 0x20
    controller = HandController(bus=bus)
    controller.connect()

    with pytest.raises(HandSafetyError, match="hardware errors"):
        controller.on()

    bus.reboot_result = {"requested_ids": [1], "rebooted_ids": [1], "remaining_errors": {}}
    assert controller.recover(ids=[1])["reboot"]["rebooted_ids"] == [1]
    assert bus.calls[-1] == ("reboot", (1,))


def test_mcp_compliance_holds_current_positions_and_leaves_thumbs_off():
    bus = FakeBus()
    bus._motors[4]["present_position"] = 1342
    bus._motors[1]["present_position"] = 5213
    controller = HandController(bus=bus)
    controller.connect()

    result = controller.enable_mcp_compliance(current_limit_mA=100)

    assert result["ids"] == [4, 1]
    assert result["hold_positions_raw"] == {4: 1342, 1: 5213}
    assert bus.calls[1:] == [
        ("torque", False, tuple(DEFAULT_HAND_JOINTS.values())),
        ("operating_mode", 5, (4, 1)),
        ("current_limit", 100, (4, 1)),
        ("goal_current", 20, (4, 1)),
        ("goal_position", {4: 1342, 1: 5213}, (4, 1)),
        ("torque", True, (4, 1)),
        ("goal_position", {4: 1342, 1: 5213}, (4, 1)),
        ("goal_current", 100, (4, 1)),
    ]
    assert bus._motors[4]["torque_enabled"] is True
    assert bus._motors[1]["torque_enabled"] is True
    assert all(
        not motor["torque_enabled"]
        for motor_id, motor in bus._motors.items()
        if motor_id not in (4, 1)
    )

    stopped = controller.disable_mcp_compliance()

    assert stopped["state"]["joints"]["left_mcp"]["torque_enabled"] is False
    assert stopped["state"]["joints"]["right_mcp"]["torque_enabled"] is False
    assert bus._motors[4]["current_limit_mA"] == 500
    assert bus._motors[1]["goal_current_mA"] == 500


def test_mcp_compliance_accepts_2kg_trial_current_cap():
    bus = FakeBus()
    controller = HandController(bus=bus)
    controller.connect()

    result = controller.enable_mcp_compliance(current_limit_mA=600)

    assert result["current_limit_mA"] == 600
    assert bus._motors[4]["current_limit_mA"] == 600
    assert bus._motors[1]["goal_current_mA"] == 600


def test_free_mode_turns_torque_off_for_all_joints():
    bus = FakeBus()
    for motor in bus._motors.values():
        motor["torque_enabled"] = True
    controller = HandController(bus=bus)
    controller.connect()

    result = controller.free()

    assert result["mode"] == "free"
    assert all(not motor["torque_enabled"] for motor in bus._motors.values())
    assert result["state"]["ready"] is True


def test_removed_free_drive_profile_is_rejected():
    controller = HandController(bus=FakeBus())

    with pytest.raises(HandParameterError, match="must be 'mcc'"):
        controller.compliant(profile="free_drive")


def test_save_default_pose_persists_present_position_and_activate_uses_it(tmp_path):
    path = tmp_path / "default_pose.json"
    config = HandConfig(default_pose_path=path)
    bus = FakeBus()
    bus._motors[1]["present_position"] = 683
    controller = HandController(config=config, bus=bus)
    controller.connect()

    saved = controller.save_default_pose()

    assert saved["mode"] == "default_pose_saved"
    assert saved["pose_raw"]["right_mcp"] == 683
    assert saved["pose_deg"]["right_mcp"] == pytest.approx(60.0293, abs=1e-4)
    assert path.exists()

    reloaded = HandController(config=config, bus=FakeBus())
    assert reloaded.default_pose["right_mcp"] == pytest.approx(60.0293, abs=1e-4)
    reloaded.connect()
    activated = reloaded.activate()
    assert activated["pose_raw"]["right_mcp"] == 683


def test_state_estimates_mcp_torque_in_rcv_hand_joint_coordinates():
    bus = FakeBus()
    bus._motors[4].update(
        torque_enabled=True,
        present_position=0,
    )
    bus._motors[1].update(
        torque_enabled=True,
        present_position=0,
    )
    controller = HandController(bus=bus)
    controller.connect()
    controller.state  # Seed the consecutive-sample motion direction.
    bus._motors[4].update(goal_position=10, present_current_mA=117.842)
    bus._motors[1].update(goal_position=-10, present_current_mA=113.333)

    state = controller.state

    left = state["joints"]["left_mcp"]
    right = state["joints"]["right_mcp"]
    assert left["urdf_joint"] == "l_hand_dof_joint_mcp"
    assert left["free_current_direction"] == "positive"
    assert left["load_current_mA"] == pytest.approx(100.0)
    assert left["estimated_joint_torque_Nm"] == pytest.approx(0.115)
    assert right["urdf_joint"] == "r_hand_dof_joint_mcp"
    assert right["urdf_axis_sign"] == -1
    assert right["free_current_direction"] == "negative"
    assert right["load_current_mA"] == pytest.approx(100.0)
    assert right["estimated_joint_torque_Nm"] == pytest.approx(-0.115)
    assert state["joints"]["left_thumb_cmc"].get("estimated_joint_torque_Nm") is None


def test_state_does_not_report_phantom_mcp_torque_when_torque_is_off():
    controller = HandController(bus=FakeBus())
    controller.connect()

    mcp = controller.state["joints"]["right_mcp"]

    assert mcp["estimated_joint_torque_Nm"] is None
    assert mcp["torque_estimate_unavailable_reason"] == "torque_off"


def test_two_hand_friction_clamp_requirement_for_arm_driven_palm_contact():
    controller = HandController(bus=FakeBus())

    requirement = controller.friction_clamp_requirement()

    assert requirement["required_vertical_force_N"] == pytest.approx(39.227)
    assert requirement["required_normal_force_per_hand_N"] == pytest.approx(39.227)


def test_mcp_friction_clamp_budget_exposes_100mA_shortfall():
    controller = HandController(bus=FakeBus())

    budget = controller.mcp_friction_clamp_budget(
        mass_kg=2.0,
        friction_coefficient=0.5,
        contact_moment_arm_m=0.04,
        safety_factor=2.0,
        current_limit_mA=100,
    )

    assert budget["required_normal_force_per_hand_N"] == pytest.approx(39.227)
    assert budget["required_mcp_torque_per_hand_Nm"] == pytest.approx(1.569064)
    assert budget["required_motor_current_per_hand_mA"] == pytest.approx(1364.404)
    assert budget["available_mcp_torque_per_hand_Nm"] == pytest.approx(0.115)
    assert budget["available_normal_force_per_hand_N"] == pytest.approx(2.875)
    assert budget["maximum_supported_mass_kg"] == pytest.approx(0.146584)
    assert budget["meets_requirement"] is False

    full_budget = controller.mcp_friction_clamp_budget(
        mass_kg=2.0,
        friction_coefficient=0.8,
        contact_moment_arm_m=0.034,
        safety_factor=1.5,
        current_limit_mA=910,
    )
    assert full_budget["required_motor_current_per_hand_mA"] == pytest.approx(543.63)
    assert full_budget["meets_requirement"] is True
