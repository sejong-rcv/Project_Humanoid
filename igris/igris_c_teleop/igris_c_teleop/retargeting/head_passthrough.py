"""HMD 헤드 포즈 패스스루 리타게터.

isaacteleop를 모듈 레벨에서 import한다. ``pipeline.build_igris_pipeline()`` 안에서만
import되므로 cfg 모듈의 kit-비의존 import는 영향을 받지 않는다.
"""

import numpy as np
from isaacteleop.retargeting_engine.interface import (
    BaseRetargeter,
    RetargeterIOType,
)
from isaacteleop.retargeting_engine.interface.retargeter_core_types import RetargeterIO
from isaacteleop.retargeting_engine.interface.tensor_group_type import (
    OptionalType,
    TensorGroupType,
)
from isaacteleop.retargeting_engine.tensor_types import (
    DLDataType,
    HeadPose,
    HeadPoseIndex,
    NDArrayType,
)

# 트래킹 시작 전 초기값: 원점 + 단위 쿼터니언 (xyzw)
_IDENTITY_POSE = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)


class HeadPassthroughRetargeter(BaseRetargeter):
    """``HeadPose``(pos 3 + quat xyzw 4 + is_valid)를 7D 배열로 평탄화해 그대로 내보낸다.

    head 입력이 absent이거나 ``is_valid``가 False면 직전 유효값을 유지한다 — 트래킹이
    한 프레임 끊겨도 다운스트림(허리 매핑)이 원점으로 튀지 않도록.
    """

    def __init__(self, name: str) -> None:
        self._last_pose = np.array(_IDENTITY_POSE, dtype=np.float32)
        super().__init__(name=name)

    def input_spec(self) -> RetargeterIOType:
        """HeadSource / HeadTransform의 Optional 헤드 포즈를 받는다."""
        return {"head": OptionalType(HeadPose())}

    def output_spec(self) -> RetargeterIOType:
        """7D [x, y, z, qx, qy, qz, qw] 배열."""
        return {
            "head_pose": TensorGroupType(
                "head_pose",
                [NDArrayType("pose", shape=(7,), dtype=DLDataType.FLOAT, dtype_bits=32)],
            )
        }

    def _compute_fn(self, inputs: RetargeterIO, outputs: RetargeterIO, context) -> None:
        """유효한 헤드 포즈면 갱신, 아니면 직전 값을 유지해 출력한다."""
        if context.execution_events.reset:
            self._last_pose = np.array(_IDENTITY_POSE, dtype=np.float32)

        head = inputs["head"]
        if not head.is_none and bool(head[HeadPoseIndex.IS_VALID]):
            # 매 갱신마다 새 배열을 할당한다 — 출력 텐서가 이 배열을 그대로 참조하므로
            # in-place로 덮어쓰면 이전 스텝의 출력까지 오염된다.
            pose = np.empty(7, dtype=np.float32)
            pose[0:3] = np.from_dlpack(head[HeadPoseIndex.POSITION])
            pose[3:7] = np.from_dlpack(head[HeadPoseIndex.ORIENTATION])
            self._last_pose = pose

        outputs["head_pose"][0] = self._last_pose
