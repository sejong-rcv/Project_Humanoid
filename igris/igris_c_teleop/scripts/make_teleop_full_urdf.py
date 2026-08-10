"""igris_c_v2_wrist_hand_isaac.urdf -> teleop_full URDF.

메시 filename을 절대경로로 재작성한 이식 가능한 사본만 만든다.
관절 타입 등 기구학은 원본 그대로 유지한다(목 2관절은 fixed 유지).
"""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path


def make_teleop_full_urdf(src: Path, dst: Path) -> None:
    tree = ET.parse(src)
    root = tree.getroot()
    urdf_dir = src.resolve().parent
    for mesh in root.iter("mesh"):
        f = mesh.get("filename")
        if f and not f.startswith("/"):
            mesh.set("filename", str((urdf_dir / f).resolve()))
    dst.parent.mkdir(parents=True, exist_ok=True)
    tree.write(dst, encoding="unicode", xml_declaration=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    args = parser.parse_args()
    make_teleop_full_urdf(args.src, args.dst)
