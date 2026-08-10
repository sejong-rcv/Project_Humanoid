"""리타게팅 파이프라인 빌드 + 헤드 패스스루 동작 테스트.

isaacteleop import가 kit 앱 없이도 되므로 일반 pytest로 돈다
(`./isaaclab.sh -p -m pytest tests/test_pipeline_build.py`).
"""

import numpy as np
import pytest

from igris_c_teleop.retargeting.pipeline import DEVICE_TENSOR_DIM, build_igris_pipeline


@pytest.fixture(scope="module")
def pipeline():
    return build_igris_pipeline()


def test_pipeline_builds(pipeline):
    assert pipeline is not None
    assert set(pipeline.output_types().keys()) == {"action"}


def test_action_tensor_is_23d(pipeline):
    action_type = pipeline.output_types()["action"]
    (tensor_type,) = action_type.types
    assert tensor_type.shape == (DEVICE_TENSOR_DIM,) == (23,)


def test_leaf_nodes_cover_anchor_and_devices(pipeline):
    # world_T_anchor는 TeleopSessionLifecycle이 앵커 변환을 주입하는 예약 이름이다.
    leaf_names = {leaf.name for leaf in pipeline.get_leaf_nodes()}
    assert {"world_T_anchor", "controllers", "head"} <= leaf_names


def _head_group(position=None, orientation=None, is_valid=None):
    """position이 None이면 absent(트래킹 없음) 그룹을 돌려준다."""
    from isaacteleop.retargeting_engine.interface.tensor_group import OptionalTensorGroup
    from isaacteleop.retargeting_engine.tensor_types import HeadPose, HeadPoseIndex

    group = OptionalTensorGroup(HeadPose())
    if position is None:
        return group
    group[HeadPoseIndex.POSITION] = np.array(position, dtype=np.float32)
    group[HeadPoseIndex.ORIENTATION] = np.array(orientation, dtype=np.float32)
    group[HeadPoseIndex.IS_VALID] = is_valid
    return group


def test_head_passthrough_flattens_and_holds_last_valid():
    from isaacteleop.retargeting_engine.interface.retargeter_core_types import ComputeContext

    from igris_c_teleop.retargeting.head_passthrough import HeadPassthroughRetargeter

    retargeter = HeadPassthroughRetargeter(name="head_passthrough")
    context = ComputeContext()

    # 트래킹 전: 원점 + 단위 쿼터니언
    out = retargeter({"head": _head_group()}, context)
    np.testing.assert_allclose(out["head_pose"][0], [0, 0, 0, 0, 0, 0, 1])

    valid = _head_group([1.0, 2.0, 3.0], [0.0, 0.0, 0.7071068, 0.7071068], True)
    out = retargeter({"head": valid}, context)
    np.testing.assert_allclose(
        out["head_pose"][0], [1.0, 2.0, 3.0, 0.0, 0.0, 0.7071068, 0.7071068], rtol=1e-6
    )

    # is_valid=False면 직전 유효값 유지
    invalid = _head_group([9.0, 9.0, 9.0], [1.0, 0.0, 0.0, 0.0], False)
    out = retargeter({"head": invalid}, context)
    np.testing.assert_allclose(
        out["head_pose"][0], [1.0, 2.0, 3.0, 0.0, 0.0, 0.7071068, 0.7071068], rtol=1e-6
    )

    # head 자체가 absent여도 유지
    out = retargeter({"head": _head_group()}, context)
    np.testing.assert_allclose(
        out["head_pose"][0], [1.0, 2.0, 3.0, 0.0, 0.0, 0.7071068, 0.7071068], rtol=1e-6
    )
