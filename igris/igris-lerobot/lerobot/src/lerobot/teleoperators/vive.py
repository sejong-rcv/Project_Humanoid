"""Record Vive poses as actions; no robot command publisher or lowcmd subscription."""
from dataclasses import dataclass

import numpy as np

from lerobot.robots.igris_c.vive import ACTION_FEATURES, POSE_FIELDS, ROLES, ViveSubscriber

from .config import TeleoperatorConfig
from .teleoperator import Teleoperator


@TeleoperatorConfig.register_subclass("vive")
@dataclass
class ViveTeleopConfig(TeleoperatorConfig):
    endpoint: str = "tcp://223.195.39.197:5555"
    timeout_s: float = 1.0


class ViveTeleop(Teleoperator):
    config_class = ViveTeleopConfig
    name = "vive"

    def __init__(self, config: ViveTeleopConfig):
        super().__init__(config)
        self.config = config
        self._rx = ViveSubscriber(config.endpoint, config.timeout_s)
        self._connected = False

    @property
    def action_features(self) -> dict:
        return dict(ACTION_FEATURES)

    @property
    def feedback_features(self) -> dict:
        return {}

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self, calibrate: bool = True) -> None:
        try:
            self._rx.connect()
            self._rx.get()
        except BaseException:
            self.disconnect()
            raise
        self._connected = True

    def get_action(self) -> dict:
        poses = self._rx.get()
        return {f"{role}.{field}": float(poses[role][i])
                for role in ROLES for i, field in enumerate(POSE_FIELDS)}

    @staticmethod
    def observation_from_action(action: dict) -> dict:
        """Reconstruct observations from this exact sample, with no second ZMQ read."""
        return {role: np.array([action[f"{role}.{field}"] for field in POSE_FIELDS], dtype=np.float32)
                for role in ROLES}

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def send_feedback(self, feedback: dict) -> None:
        pass

    def disconnect(self) -> None:
        self._rx.disconnect()
        self._connected = False
