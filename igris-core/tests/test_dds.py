import unittest
from types import SimpleNamespace

from igris_capture_control.dds import DdsTransport, URDF_NAMES


class Response:
    def __init__(self, success=True):
        self.ok = success
    def success(self): return self.ok
    def message(self): return 'test response'
    def error_code(self): return 0 if self.ok else 1


class Client:
    def __init__(self): self.calls = []; self.ok = True
    def SetTorque(self, *args): self.calls.append(args); return Response(self.ok)
    def SendControlModeCommand(self, *args): self.calls.append(args); return Response(self.ok)


class DdsTests(unittest.TestCase):
    def transport(self, enabled):
        sdk = SimpleNamespace(
            TorqueType=SimpleNamespace(TORQUE_ON='torque_on'),
            ControlModeCommandType=SimpleNamespace(
                CONTROL_MODE_CMD_MOTION_PRESET='motion_preset',
                CONTROL_MODE_CMD_HIGH_LEVEL_JOINT_CONTROL='high_level',
                CONTROL_MODE_CMD_LOW_LEVEL_JOINT_CONTROL='low_level'))
        result = DdsTransport(0, 'test_only', execute_services=enabled, sdk_module=sdk)
        result.client = Client()
        result.connected = True
        return result

    def test_monitor_refuses_services(self):
        t = self.transport(False)
        with self.assertRaises(RuntimeError): t.call('TORQUE_ON')
        self.assertEqual(t.client.calls, [])

    def test_exact_vendor_calls(self):
        t = self.transport(True)
        for action in ('TORQUE_ON', 'HIGH_LEVEL', 'HOME', 'LOW_LEVEL'): t.call(action)
        self.assertEqual(t.client.calls, [('torque_on', 5000),
                         ('high_level', '', False, 5000),
                         ('motion_preset', 'HOME', False, 5000),
                         ('low_level', '', False, 5000)])

    def test_negative_ack_raises(self):
        t = self.transport(True)
        t.client.ok = False
        with self.assertRaises(RuntimeError): t.call('HOME')

    def test_unknown_action_cannot_fall_through_to_low_level(self):
        t = self.transport(True)
        with self.assertRaises(ValueError): t.call('HOM')
        self.assertEqual(t.client.calls, [])

    def test_sdk_order_is_not_urdf_tree_order(self):
        self.assertEqual(URDF_NAMES[:3], ('waist_yaw', 'waist_roll', 'waist_pitch'))
        self.assertEqual(URDF_NAMES[22:29], ('r_shoulder_pitch', 'r_shoulder_roll',
                         'r_shoulder_yaw', 'r_elbow_pitch', 'r_wrist_yaw',
                         'r_wrist_roll', 'r_wrist_pitch'))
        self.assertEqual(len(set(URDF_NAMES)), 31)


if __name__ == '__main__': unittest.main()
