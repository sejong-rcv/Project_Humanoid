"""Source-independent object pose and rigid bimanual grasp-lock state."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

from igris_pyroki.geometry import HandPoses, Pose
from igris_pyroki.realtime.transforms import compose_pose, inverse_pose, relative_pose


class ObjectTeleopState(str, Enum):
    UNLOCKED = "UNLOCKED"
    LOCKED = "LOCKED"
    FAULT_LOCKED = "FAULT_LOCKED"


@dataclass(frozen=True)
class ObjectPoseSample:
    marker: Pose
    source_timestamp_s: float
    received_at_s: float
    sequence: int
    valid: bool = True
    source: str = "viser"

    def __post_init__(self) -> None:
        if not isinstance(self.marker, Pose):
            raise ValueError("marker must be a Pose")
        for name in ("source_timestamp_s", "received_at_s"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, value)
        if isinstance(self.sequence, bool) or not isinstance(self.sequence, int):
            raise ValueError("sequence must be a non-negative integer")
        if self.sequence < 0:
            raise ValueError("sequence must be a non-negative integer")
        if type(self.valid) is not bool:
            raise ValueError("valid must be bool")
        if not isinstance(self.source, str) or not self.source:
            raise ValueError("source must be a non-empty string")


@dataclass(frozen=True)
class GraspLockRecord:
    session_id: int
    locked_at_s: float
    source_sequence: int
    source_timestamp_s: float
    received_at_s: float
    pose_age_s: float
    configuration_id: str
    world_marker: Pose
    marker_object: Pose
    world_object: Pose
    world_hands: HandPoses
    object_hands: HandPoses

    def __post_init__(self) -> None:
        if isinstance(self.session_id, bool) or self.session_id <= 0:
            raise ValueError("session_id must be a positive integer")
        if isinstance(self.source_sequence, bool) or self.source_sequence < 0:
            raise ValueError("source_sequence must be a non-negative integer")
        for name in (
            "locked_at_s",
            "source_timestamp_s",
            "received_at_s",
            "pose_age_s",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, value)
        if not isinstance(self.configuration_id, str) or not self.configuration_id:
            raise ValueError("configuration_id must be a non-empty string")
        if not all(
            isinstance(value, Pose)
            for value in (self.world_marker, self.marker_object, self.world_object)
        ):
            raise ValueError("record transforms must be Pose values")
        if not isinstance(self.world_hands, HandPoses) or not isinstance(
            self.object_hands, HandPoses
        ):
            raise ValueError("record hands must be HandPoses values")


class ObjectTeleopFault(RuntimeError):
    def __init__(self, reason: str) -> None:
        if not isinstance(reason, str) or not reason:
            raise ValueError("reason must be a non-empty string")
        self.reason = reason
        super().__init__(reason)


class RigidBimanualGrasp:
    """Capture and preserve object-relative left/right hand transforms."""

    def __init__(self, marker_object: Pose) -> None:
        if not isinstance(marker_object, Pose):
            raise ValueError("marker_object must be a Pose")
        self.marker_object = marker_object
        self.state = ObjectTeleopState.UNLOCKED
        self.record: GraspLockRecord | None = None
        self._session_counter = 0
        self._last_sequence: int | None = None

    def object_pose(self, sample: ObjectPoseSample) -> Pose:
        if not isinstance(sample, ObjectPoseSample):
            raise ValueError("sample must be an ObjectPoseSample")
        if not sample.valid:
            raise ObjectTeleopFault("invalid_object_pose")
        return compose_pose(sample.marker, self.marker_object)

    def place_marker_between_hands(self, hands: HandPoses) -> Pose:
        if not isinstance(hands, HandPoses):
            raise ValueError("hands must be a HandPoses value")
        world_object = Pose(
            0.5 * (hands.left.position + hands.right.position),
            [1.0, 0.0, 0.0, 0.0],
        )
        return compose_pose(world_object, inverse_pose(self.marker_object))

    def capture(
        self,
        sample: ObjectPoseSample,
        hands: HandPoses,
        *,
        configuration_id: str,
    ) -> GraspLockRecord:
        if not isinstance(configuration_id, str) or not configuration_id:
            raise ValueError("configuration_id must be a non-empty string")
        if not isinstance(hands, HandPoses):
            raise ValueError("hands must be a HandPoses value")
        if self.state is ObjectTeleopState.FAULT_LOCKED:
            raise ObjectTeleopFault("fault_locked")
        if self.state is ObjectTeleopState.LOCKED:
            raise ObjectTeleopFault("already_locked")
        try:
            world_object = self.object_pose(sample)
        except ObjectTeleopFault:
            self.state = ObjectTeleopState.FAULT_LOCKED
            raise
        self._session_counter += 1
        pose_age_s = max(0.0, sample.received_at_s - sample.source_timestamp_s)
        object_hands = HandPoses(
            relative_pose(world_object, hands.left),
            relative_pose(world_object, hands.right),
        )
        self.record = GraspLockRecord(
            session_id=self._session_counter,
            locked_at_s=sample.received_at_s,
            source_sequence=sample.sequence,
            source_timestamp_s=sample.source_timestamp_s,
            received_at_s=sample.received_at_s,
            pose_age_s=pose_age_s,
            configuration_id=configuration_id,
            world_marker=sample.marker,
            marker_object=self.marker_object,
            world_object=world_object,
            world_hands=hands,
            object_hands=object_hands,
        )
        self._last_sequence = sample.sequence
        self.state = ObjectTeleopState.LOCKED
        return self.record

    def targets(self, sample: ObjectPoseSample) -> HandPoses:
        if self.state is ObjectTeleopState.UNLOCKED:
            raise ObjectTeleopFault("object_not_locked")
        if self.state is ObjectTeleopState.FAULT_LOCKED:
            raise ObjectTeleopFault("fault_locked")
        assert self.record is not None
        try:
            world_object = self.object_pose(sample)
        except ObjectTeleopFault:
            self.state = ObjectTeleopState.FAULT_LOCKED
            raise
        if self._last_sequence is None or sample.sequence <= self._last_sequence:
            self.state = ObjectTeleopState.FAULT_LOCKED
            raise ObjectTeleopFault("out_of_order_object_pose")
        self._last_sequence = sample.sequence
        return HandPoses(
            compose_pose(world_object, self.record.object_hands.left),
            compose_pose(world_object, self.record.object_hands.right),
        )

    def unlock(self) -> None:
        self.record = None
        self._last_sequence = None
        self.state = ObjectTeleopState.UNLOCKED

    def fault(self, reason: str) -> ObjectTeleopFault:
        """Enter fault-lock explicitly for a controller-level session fault."""

        fault = ObjectTeleopFault(reason)
        self.state = ObjectTeleopState.FAULT_LOCKED
        return fault
