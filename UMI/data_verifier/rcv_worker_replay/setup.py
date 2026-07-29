from setuptools import find_packages, setup

package_name = 'rcv_worker_replay'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='rcv',
    maintainer_email='kimyg911@gmail.com',
    description='검증 통과 joint 궤적(rcv_worker_traj/v1)의 rcv_worker 실기 재생 CLI',
    license='Apache 2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'replay_episode = rcv_worker_replay.replay_node:main',
            'replay_episode_lift = rcv_worker_replay.replay_node_lift:main',
            'replay_player = rcv_worker_replay.player:main',
            'rollout_recorder = rcv_worker_replay.rollout_recorder:main',
        ],
    },
)
