import numpy as np
from umi_verifier.config import load_config
from umi_verifier.types import Pose, JOINT_ORDER

def test_default_config_loads():
    cfg = load_config()
    assert cfg["scene"]["box"]["dims"] == [0.19, 0.22, 0.12]   # 실측 박스 (2026-07-10 사용자 축 교정: y=0.22 가 파지폭)
    assert cfg["tier2"]["place_xy_tol"] == 0.03
    assert len(JOINT_ORDER) == 14

def test_pose_array_roundtrip():
    p = Pose(pos=np.array([1., 2., 3.]), quat=np.array([1., 0., 0., 0.]))
    assert np.allclose(Pose.from_array7(p.to_array7()).pos, p.pos)
