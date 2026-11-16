from igris_object_qp.cli import composition_check


def test_all_four_submodules_compose_without_commands():
    result = composition_check()
    assert result["ok"]
    assert result["joint_count"] == 31
    assert not result["robot_command_sent"]
    assert not result["hand_command_sent"]
