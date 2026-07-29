#!/usr/bin/env python3
"""통합 테스트용 mock 카메라 5대 — /mock_cams/<이름>/image_raw 에 15Hz rgb8 발행.

프레임 카운터를 (0,0) 픽셀 R 채널에 실어 stale 검출을 가능하게 한다.
사용: ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1 python3 mock_cameras.py
"""
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

NAMES = ["head", "left_wrist_a", "left_wrist_b", "right_wrist_a",
         "right_wrist_b"]
H, W, FPS = 64, 64, 15.0


class MockCameras(Node):
    def __init__(self):
        super().__init__("mock_cameras")
        self.pubs = {n: self.create_publisher(
            Image, f"/mock_cams/{n}/image_raw", qos_profile_sensor_data)
            for n in NAMES}
        self.i = 0
        self.create_timer(1.0 / FPS, self._tick)

    def _tick(self):
        msg = Image()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.height, msg.width = H, W
        msg.encoding, msg.step = "rgb8", W * 3
        buf = bytearray(H * W * 3)
        buf[0] = self.i % 256          # (0,0) R = 프레임 카운터
        msg.data = bytes(buf)
        for p in self.pubs.values():
            p.publish(msg)
        self.i += 1


def main():
    rclpy.init()
    node = MockCameras()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
