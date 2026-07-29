from action_msgs.msg import GoalStatus

from rcv_worker_replay.replay_node_lift import monitor_decision_multi

EXE = GoalStatus.STATUS_EXECUTING
OK = GoalStatus.STATUS_SUCCEEDED
AB = GoalStatus.STATUS_ABORTED


def test_wait_while_executing():
    assert monitor_decision_multi({"arm_l": EXE, "arm_r": EXE, "lift": EXE}, 0.0) == "wait"


def test_watchdog_cancels():
    assert monitor_decision_multi({"arm_l": EXE, "arm_r": EXE, "lift": EXE}, 1.0) == "cancel_all"


def test_partial_abort_cancels():
    assert monitor_decision_multi({"arm_l": AB, "arm_r": EXE, "lift": EXE}, 0.0) == "cancel_all"
    assert monitor_decision_multi({"arm_l": EXE, "arm_r": EXE, "lift": AB}, 0.0) == "cancel_all"


def test_all_succeeded():
    assert monitor_decision_multi({"arm_l": OK, "arm_r": OK, "lift": OK}, 0.0) == "done_ok"


def test_all_done_one_aborted():
    assert monitor_decision_multi({"arm_l": OK, "arm_r": AB, "lift": OK}, 0.0) == "done_abort"
