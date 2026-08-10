import xml.etree.ElementTree as ET
from pathlib import Path

SRC = Path(
    "/home/rcv/workspace/Project_Humanoid/igris/igris_c_isaacsim_public/source/robros_lab"
    "/robros_lab/assets/robots/robros/igris_c/from_urdf/urdf/igris_c_v2_wrist_hand_isaac.urdf"
)


def _generate(tmp_path):
    from scripts.make_teleop_full_urdf import make_teleop_full_urdf

    dst = tmp_path / "igris_c_teleop_full.urdf"
    make_teleop_full_urdf(SRC, dst)
    return ET.parse(dst).getroot()


def test_neck_joints_stay_fixed(tmp_path):
    root = _generate(tmp_path)
    types = {j.get("name"): j.get("type") for j in root.findall("joint")}
    assert types["Joint_Neck_Yaw"] == "fixed"
    assert types["Joint_Neck_Pitch"] == "fixed"


def test_mesh_paths_absolute_and_exist(tmp_path):
    root = _generate(tmp_path)
    filenames = [m.get("filename") for m in root.iter("mesh")]
    assert len(filenames) > 0
    for f in filenames:
        assert f.startswith("/"), f
        assert Path(f).is_file(), f


def test_joint_census_unchanged(tmp_path):
    root = _generate(tmp_path)
    types = {j.get("name"): j.get("type") for j in root.findall("joint")}
    # 원본 XML 파싱 기준: 관절 55개 = revolute 51 + fixed 4(Left/Right_Hand + 목 2).
    # (grep '<joint name=' 은 56을 세지만, 그중 1개는 원본 1293행의 주석 처리된
    #  <!-- <joint name="Joint_" type="revolute"> --> 템플릿이라 XML 파서는 세지 않는다.)
    assert len(root.findall("joint")) == 55
    assert sum(1 for t in types.values() if t == "revolute") == 51
    assert types["Left_Hand"] == "fixed"
    assert types["Right_Hand"] == "fixed"
