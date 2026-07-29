#!/usr/bin/env python3
# 테스트 전용 mock bringup — Humble spawner 에 --controller-ros-args 가 없어
# stock launch(ffw_bg2_follower_ai.launch.py)를 dev 호스트에서 못 쓰는 것의 우회.
# 로봇 PC(Jazzy)는 stock ffw_bg2_follower_ai.launch.py 를 그대로 사용한다.
# 리맵이 없으므로 topic 인터페이스가 기본 이름으로 노출된다는 차이만 있음
# (액션 인터페이스는 동일 — replay 검증 대상).
#
# 사용 (설치 불필요, 경로 실행):
#   ros2 launch $PH/ai_worker/rcv_worker_replay/test/integration/mock_bringup.launch.py

from launch import LaunchDescription
from launch.substitutions import Command, FindExecutable, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    # stock xacro 를 mock 하드웨어로 확장 (model/ros2_control_type 은 기본값)
    robot_description_content = ParameterValue(
        Command([
            PathJoinSubstitution([FindExecutable(name='xacro')]),
            ' ',
            PathJoinSubstitution([FindPackageShare('ffw_description'),
                                  'urdf',
                                  'ffw_bg2_rev4_follower',
                                  'ffw_bg2_follower.urdf.xacro']),
            ' ',
            'use_mock_hardware:=true',
            ' ',
            'mock_sensor_commands:=false',
        ]),
        value_type=str,
    )
    robot_description = {'robot_description': robot_description_content}

    # stock controller 설정 그대로 사용
    controller_manager_config = PathJoinSubstitution([
        FindPackageShare('ffw_bringup'), 'config', 'ffw_bg2_rev4_follower',
        'ffw_bg2_follower_ai_hardware_controller.yaml'
    ])

    control_node = Node(
        package='controller_manager',
        executable='ros2_control_node',
        parameters=[robot_description, controller_manager_config],
        output='both',
    )

    robot_state_pub_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[robot_description],
        output='screen',
    )

    # 리맵 없는 평범한 spawner (Humble spawner 호환)
    spawners = [
        Node(
            package='controller_manager',
            executable='spawner',
            arguments=[name],
            output='screen',
        )
        for name in ['joint_state_broadcaster', 'arm_l_controller',
                     'arm_r_controller', 'head_controller', 'lift_controller']
    ]

    return LaunchDescription([control_node, robot_state_pub_node] + spawners)
