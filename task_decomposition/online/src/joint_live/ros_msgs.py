"""ROS2 표준 메시지 sensor_msgs/CompressedImage, Image의 DDS 타입 정의 (ROS 설치 없이 cyclonedds로 구독).

ROS2 노드가 발행하면 DDS에는 토픽 'rt/<ROS 토픽>', 타입 '<패키지>::msg::dds_::<메시지>_' 이름으로 나가므로 그대로 맞춘다.
"""
from dataclasses import dataclass

from cyclonedds.idl import IdlStruct, types


@dataclass
class Time(IdlStruct, typename='builtin_interfaces::msg::dds_::Time_'):
    sec: types.int32
    nanosec: types.uint32


@dataclass
class Header(IdlStruct, typename='std_msgs::msg::dds_::Header_'):
    stamp: Time
    frame_id: str


@dataclass
class CompressedImage(IdlStruct, typename='sensor_msgs::msg::dds_::CompressedImage_'):
    header: Header
    format: str
    # JPEG bytes
    data: types.sequence[types.uint8]


@dataclass
class Image(IdlStruct, typename='sensor_msgs::msg::dds_::Image_'):
    header: Header
    height: types.uint32
    width: types.uint32
    encoding: str
    is_bigendian: types.uint8
    step: types.uint32
    # 픽셀 bytes (tactile은 32FC1 = float32 height x width)
    data: types.sequence[types.uint8]
