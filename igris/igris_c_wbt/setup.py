from setuptools import find_packages, setup

setup(
    name="igris_c_wbt",
    version="0.1.0",
    packages=find_packages(exclude=["tests"]),
    description="IGRIS-C whole-body motion tracking: teacher PPO + student distillation (Isaac Lab 3.0)",
)
