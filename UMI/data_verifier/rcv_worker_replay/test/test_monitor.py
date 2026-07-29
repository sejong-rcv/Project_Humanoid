from action_msgs.msg import GoalStatus

from rcv_worker_replay.replay_node import monitor_decision

EXE = GoalStatus.STATUS_EXECUTING
OK = GoalStatus.STATUS_SUCCEEDED
AB = GoalStatus.STATUS_ABORTED
CA = GoalStatus.STATUS_CANCELED


def test_wait_while_both_executing():
    assert monitor_decision(EXE, EXE, js_age_s=0.1) == "wait"


def test_watchdog_trips():
    assert monitor_decision(EXE, EXE, js_age_s=0.6) == "cancel_all"


def test_one_abort_cancels_other():
    assert monitor_decision(AB, EXE, js_age_s=0.1) == "cancel_all"
    assert monitor_decision(EXE, AB, js_age_s=0.1) == "cancel_all"


def test_both_done_ok():
    assert monitor_decision(OK, OK, js_age_s=0.1) == "done_ok"


def test_both_done_mixed_is_abort():
    assert monitor_decision(OK, AB, js_age_s=0.1) == "done_abort"
    assert monitor_decision(CA, CA, js_age_s=0.1) == "done_abort"


def test_one_ok_one_running_waits():
    assert monitor_decision(OK, EXE, js_age_s=0.1) == "wait"
