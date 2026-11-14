"""Read the robot's existing JPEG publisher; preserve its capture timestamp and bytes."""

import os

from sensor_msgs.msg import CompressedImage

from sensor_dds import set_header


def ros_message(sample, name):
    sec, nanosec = sample.header.sec, sample.header.nanosec
    if sec < 0 or not 0 <= nanosec < 1_000_000_000 or sec * 10**9 + nanosec <= 0:
        raise ValueError("Invalid IGRIS camera timestamp")
    message = CompressedImage()
    set_header(message, sec * 10**9 + nanosec, name)
    message.format = sample.format
    message.data = bytes(sample.image_data)
    return message


class IgrisCameraInput:
    def __init__(self, config, receive):
        from cyclonedds.core import Policy, Qos
        from cyclonedds.domain import DomainParticipant
        from cyclonedds.sub import DataReader
        from cyclonedds.topic import Topic
        from igris_c_msgs_generated import CompressedMessage

        self.receive, self.name = receive, config["name"]
        self.entities = []
        os.environ["CYCLONEDDS_URI"] = (
            '<CycloneDDS><Domain><General><Interfaces>'
            f'<NetworkInterface name="{config["interface"]}"/>'
            '</Interfaces></General></Domain></CycloneDDS>'
        )
        try:
            participant = DomainParticipant(config.get("domain_id", 0))
            self.entities.append(participant)
            topic = Topic(participant, config["topic"], CompressedMessage)
            self.entities.append(topic)
            qos = Qos(Policy.Reliability.BestEffort, Policy.Durability.Volatile, Policy.History.KeepLast(5))
            self.reader = DataReader(participant, topic, qos=qos)
            self.entities.append(self.reader)
        except BaseException:
            self.close()
            raise

    def poll(self):
        for sample in self.reader.take(N=8):
            if sample.sample_info.valid_data:
                self.receive(ros_message(sample, self.name))

    def close(self):
        for entity in reversed(self.entities):
            entity.__del__()
        self.entities.clear()
