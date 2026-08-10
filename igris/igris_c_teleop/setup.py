from setuptools import find_packages, setup

setup(
    name="igris_c_teleop",
    version="0.1.0",
    packages=find_packages(exclude=["tests"]),
    include_package_data=True,
    package_data={"igris_c_teleop": ["data/**/*"]},
    description="IGRIS-C upper-body teleoperation with IsaacTeleop (Isaac Lab 3.0)",
)
