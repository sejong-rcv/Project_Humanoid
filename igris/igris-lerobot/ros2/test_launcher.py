"""Check message overlay selection without ROS discovery or hardware access."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class MessageOverlayTest(unittest.TestCase):
    def test_installed_six_sensor_overlay_and_explicit_override(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ros2 = root / 'repo/ros2'
            ros2.mkdir(parents=True)
            (ros2 / 'run.sh').symlink_to(Path(__file__).with_name('run.sh'))
            python = root / 'repo/lerobot/.venv/bin/python'
            python.parent.mkdir(parents=True)
            python.symlink_to(sys.executable)
            commands = root / 'commands'
            commands.mkdir()
            (commands / 'sysctl').write_text('#!/bin/sh\ncase "$*" in *high_thresh*) echo 134217728;; *) echo 3;; esac\n')
            (commands / 'pixi').write_text('#!/bin/sh\nshift 4\nexec "$@"\n')
            for command in commands.iterdir():
                command.chmod(0o755)
            home = root / 'home'
            old = home / 'workspace/five_sensor_ws/install/five_sensor_msgs'
            six = home / 'workspace/five_sensor_ws/install_igris6/five_sensor_msgs'
            custom = root / 'custom/five_sensor_msgs'
            module = 'lib/python3.12/site-packages/five_sensor_msgs'
            for prefix in (old, six, custom):
                (prefix / module / 'msg').mkdir(parents=True)
            environment = {**os.environ, 'HOME': str(home), 'PATH': str(commands) + os.pathsep + os.environ['PATH']}
            environment.pop('FIVE_SENSOR_MSGS_PREFIX', None)
            script = 'import os,json; print(json.dumps({k:os.environ.get(k) for k in ["PYTHONPATH","AMENT_PREFIX_PATH"]}))'

            def check(expected, overrides=None):
                result = subprocess.run(['bash', str(ros2 / 'run.sh'), sys.executable, '-c', script],
                                        env={**environment, **(overrides or {})}, text=True, capture_output=True, check=True)
                values = json.loads(result.stdout)
                self.assertEqual(values['AMENT_PREFIX_PATH'].split(os.pathsep)[0], str(expected))
                self.assertIn(str(expected / 'lib/python3.12/site-packages'), values['PYTHONPATH'].split(os.pathsep))

            check(old)
            (six / module / 'msg/_camera_tactile_bundle6.py').touch()
            check(six)
            check(custom, {'FIVE_SENSOR_MSGS_PREFIX': str(custom)})
            check(old, {'FIVE_SENSOR_MSGS_PREFIX': str(old)})


if __name__ == '__main__':
    unittest.main()
