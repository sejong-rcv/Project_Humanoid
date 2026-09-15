"""ROS connectivity check: subscribe and query parameters; never call actuator services."""
import argparse
import json
import time

import rclpy
from rcl_interfaces.srv import GetParameters
from rclpy.qos import qos_profile_sensor_data
from igris_c_sdk.msg import LowCmd, LowState, RobotState, WalkTwist
from igris_c_sdk.srv import ControlModeCommandRequest, TorqueCmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--namespace', default='igris_c_IG17')
    args = parser.parse_args()
    rclpy.init()
    node = rclpy.create_node('igris_ros_readonly_probe')
    # Like the GUI's graphics startup, let peer discovery precede subscriptions.
    discovery_deadline = time.monotonic() + 1
    while time.monotonic() < discovery_deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    counts, last, subscriptions = {}, {}, []

    def callback(topic):
        def receive(_message):
            counts[topic] += 1
            last[topic] = time.monotonic()
        return receive

    for topic, message in [('lowstate', LowState), ('robotstate', RobotState),
                           ('lowcmd', LowCmd), ('cmd_vel', WalkTwist)]:
        counts[topic] = 0
        subscriptions.append(node.create_subscription(
            message, f'/{args.namespace}/rt/{topic}', callback(topic), qos_profile_sensor_data))
    clients = {name: node.create_client(message, f'/{args.namespace}/rt/service/{name}')
               for name, message in [('torque', TorqueCmd),
                                     ('control_mode', ControlModeCommandRequest)]}
    parameters = node.create_client(GetParameters, '/igris_c_bridge/get_parameters')
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    response_received = False
    if parameters.service_is_ready():
        request = GetParameters.Request()
        request.names = ['robot_namespace']
        future = parameters.call_async(request)
        rclpy.spin_until_future_complete(node, future, timeout_sec=3)
        response_received = future.done() and future.exception() is None
    ready = {name: client.service_is_ready() for name, client in clients.items()}
    age = {topic: time.monotonic() - received for topic, received in last.items()}
    # Parameter service availability does not gate the SDK's actuator services.
    passed = (all(ready.values()) and
              all(age.get(topic, float('inf')) < 0.3 for topic in ('lowstate', 'robotstate')))
    print(json.dumps(dict(namespace=args.namespace, samples=counts, age_seconds=age,
                          actuator_services_ready=ready, parameter_response=response_received,
                          actuator_requests_sent=0, commands_sent=0, passed=passed), indent=2))
    node.destroy_node()
    rclpy.shutdown()
    return 0 if passed else 2


if __name__ == '__main__':
    raise SystemExit(main())
