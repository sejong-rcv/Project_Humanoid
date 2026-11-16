"""LowCmd handoff buttons: no DDS, mode service, or physical motion."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from igris_object_qp.console_panel import ConsolePanel
from igris_object_qp.console_session import ConsoleSession, lowcmd_resume_ready
from test_walk_low_session import packet


def session(tmp_path):
    root = Path(__file__).parents[1]
    return ConsoleSession(root/'config/ig17.hoist_object_qp.toml', 'xml', tmp_path, {})


@pytest.mark.parametrize('mode', ['LOW', 'WALK_LOW'])
def test_stop_releases_mailbox_then_resume_attaches_without_home_or_ready(tmp_path, mode):
    control = session(tmp_path)
    control.mode = '호이스트' if mode == 'LOW' else '보행 모드'
    active = control.active
    active.directory = tmp_path
    active.process = SimpleNamespace(is_alive=lambda: True)
    control._launch = Mock(side_effect=AssertionError('No vendor command allowed'))
    control.stop_lowcmd()
    assert (tmp_path/'stop').exists()
    state = packet(mode=mode, other_writer=False, input_lowcmd_hz=0)
    with pytest.raises(RuntimeError, match='기존 세션 종료'):
        control.resume_lowcmd(state)
    active.process = None
    active.start = Mock()
    control.resume_lowcmd(state)
    if mode == 'LOW':
        active.start.assert_called_once_with(state, trial='resume')
    else:
        active.start.assert_called_once_with(state)
    control._launch.assert_not_called()


@pytest.mark.parametrize('mode', ['LOW', 'WALK_LOW'])
@pytest.mark.parametrize('changes', [
    {'other_writer': True}, {'input_lowcmd_hz': 100}, {'input_lowcmd_hz': None},
    {'fresh': False}, {'real': False}, {'estop': True}, {'torque_on': False},
    {'mode': 'NOT_READY'},
])
def test_resume_rejects_competing_writer_and_unready_telemetry(tmp_path, mode, changes):
    control = session(tmp_path)
    state = packet(**({'mode': mode, 'other_writer': False, 'input_lowcmd_hz': 0} | changes))
    control.start_mode = Mock()
    assert not lowcmd_resume_ready(state)
    with pytest.raises(RuntimeError, match='다른 LowCmd 송신 정지'):
        control.resume_lowcmd(state)
    control.start_mode.assert_not_called()


def test_resume_rejects_stale_ipc_and_stop_does_not_interrupt_mode_command(tmp_path):
    control = session(tmp_path)
    state = packet(other_writer=False, input_lowcmd_hz=0)
    state['ipc_age_s'] = 1.0
    assert not lowcmd_resume_ready(state)
    control.command_process = SimpleNamespace(is_alive=lambda: True)
    control.stop = Mock()
    with pytest.raises(RuntimeError, match='모드 전환 완료'):
        control.stop_lowcmd()
    control.stop.assert_not_called()


def test_button_dispatch_stops_sender_and_walk_input_then_requires_clear_for_resume():
    control = SimpleNamespace(stop_lowcmd=Mock(), resume_lowcmd=Mock(), mode='보행 모드')
    panel = SimpleNamespace(session=control, real_buttons=Mock(),
                            walk_steps=SimpleNamespace(session=Mock()),
                            clear_confirm=SimpleNamespace(value=False),
                            mode=SimpleNamespace(value='호이스트'))
    ConsolePanel._request(panel, 'stop_lowcmd', {})
    control.stop_lowcmd.assert_called_once()
    panel.walk_steps.session.stop.assert_called_once_with('console_stop_lowcmd')
    panel.real_buttons.set_active.assert_called_once_with(False)
    with pytest.raises(RuntimeError, match='장애물'):
        ConsolePanel._request(panel, 'resume_lowcmd', {})
    control.resume_lowcmd.assert_not_called()
    panel.clear_confirm.value = True
    state = packet(other_writer=False, input_lowcmd_hz=0)
    ConsolePanel._request(panel, 'resume_lowcmd', state)
    control.resume_lowcmd.assert_called_once_with(state)
    assert panel.mode.value == '보행 모드' and panel.clear_confirm.value is False
    panel.real_buttons.set_enabled.assert_called_once_with(False)
