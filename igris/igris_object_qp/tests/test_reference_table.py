from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from igris_object_qp.workflow_preview import add_reference_table


@pytest.mark.parametrize('env', [{}, {'table_height_m': .86}, {'table_front_x_m': .2}])
def test_incomplete_environment_does_not_crash_or_invent_table_position(env):
    server = SimpleNamespace(scene=Mock(), gui=Mock())
    add_reference_table(server, env)
    server.scene.add_box.assert_not_called()


def test_table_uses_provided_front_even_if_zero():
    server = SimpleNamespace(scene=Mock(), gui=Mock())
    add_reference_table(server, {'table_front_x_m': 0., 'table_height_m': .86})
    assert server.scene.add_box.call_args.kwargs['position'] == (.4, 0., .43)
