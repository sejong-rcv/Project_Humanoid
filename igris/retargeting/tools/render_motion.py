"""Render a retargeted GMR motion .pkl to mp4, offscreen.

Upstream scripts/vis_robot_motion.py opens an interactive passive viewer and loops
forever, so it can neither run headless nor finish a recording. This renders with
mujoco.Renderer instead: no window, terminates at the end of the clip.

The robot XML is IK-only (no floor, no lights), so a ground plane and lights are
added to a temporary copy that sits next to the original file, keeping its relative
meshdir valid.

Note the pkl stores root_rot as xyzw (smplx_to_robot_dataset.py reorders it on the
way out); MuJoCo qpos wants wxyz.
"""

import argparse
import os
import pickle
import tempfile
import xml.etree.ElementTree as ET

import imageio.v2 as imageio
import mujoco
import numpy as np

SCENERY = """
  <statistic center="0 0 0.9" extent="2.2"/>
  <visual>
    <headlight ambient="0.5 0.5 0.5" diffuse="0.45 0.45 0.45" specular="0 0 0"/>
    <rgba haze="0.55 0.60 0.66 1"/>
    <global azimuth="140" elevation="-18" offwidth="{width}" offheight="{height}"/>
  </visual>
"""


MARK_COLORS = ("1 0 1 1", "0 1 1 1", "1 1 0 1", "1 0.5 0 1")


def add_markers(root, bodies):
    """지정 바디 원점에 구(바디별 색) + RGB 축(x/y/z, 12 cm) 을 그린다. 첫 바디에서 나머지 바디로 잇는 선은
    자세에 따라 변하므로 캡슐만 만들어 두고 main 루프에서 매 프레임 갱신한다."""
    wb = root.find("worldbody")
    for g in wb.iter("geom"):                       # 마커가 메시 안에 묻히지 않게 로봇 메시를 반투명으로
        if g.get("type") == "mesh":
            rgba = (g.get("rgba") or "0.85 0.85 0.85 1").split()
            g.set("rgba", " ".join(rgba[:3] + ["0.35"]))
    common = dict(contype="0", conaffinity="0", density="0", group="1")
    for k, name in enumerate(bodies):
        body = next((b for b in wb.iter("body") if b.get("name") == name), None)
        if body is None:
            raise SystemExit(f"--mark: 바디 없음 {name}")
        body.append(ET.Element("geom", name=f"_mark_{name}", type="sphere", size="0.045", rgba=MARK_COLORS[k % len(MARK_COLORS)], **common))
        for axis, rgba in (("0.16 0 0", "1 0 0 1"), ("0 0.16 0", "0 1 0 1"), ("0 0 0.16", "0 0 1 1")):
            body.append(ET.Element("geom", type="capsule", size="0.008", fromto="0 0 0 " + axis, rgba=rgba, **common))
    first = next(b for b in wb.iter("body") if b.get("name") == bodies[0])
    for k in range(1, len(bodies)):
        first.append(ET.Element("geom", name=f"_link_{k}", type="capsule", size="0.012 0.01", rgba="1 1 1 1", **common))


def build_scene_xml(robot_xml, width, height, marks=()):
    """씬 XML 을 문자열로 만든다.

    바닥 지오메트리는 넣지 않는다. 원본 XML 의 directional light 두 개는 그림자 볼륨이
    바닥보다 훨씬 커서 어떤 형태의 바닥(plane / box)을 놓아도 shadow acne 가 가로 줄무늬로
    남았고, 리타게팅 확인용 영상에는 바닥이 필요하지 않다. 접지는 발의 절대 높이로 판단한다.
    """
    tree = ET.parse(robot_xml)
    root = tree.getroot()
    for light in root.find("worldbody").iter("light"):
        light.set("castshadow", "false")
        light.set("specular", "0 0 0")
    for geom in root.find("worldbody").iter("geom"):      # 클래스 없이 인라인으로 둔 충돌 geom(Unitree 식) 은 숨긴다
        if "class" not in geom.attrib and geom.get("contype", "1") != "0" and "group" not in geom.attrib:
            geom.set("group", "3")
    scenery = ET.fromstring("<root>" + SCENERY.format(width=width, height=height) + "</root>")
    for child in list(scenery):
        root.insert(1, child)
    wb = root.find("worldbody")
    if not any(g.get("type") == "plane" for g in wb.iter("geom")):   # 바닥·하늘·조명이 없는 XML(Unitree 식) 에만 보탠다
        asset = root.find("asset")
        if asset is None:
            asset = ET.SubElement(root, "asset")
        asset.append(ET.fromstring('<texture type="skybox" builtin="gradient" rgb1="0.55 0.60 0.66" rgb2="0.25 0.28 0.32" width="256" height="256"/>'))
        asset.append(ET.fromstring('<texture name="_grid" type="2d" builtin="checker" rgb1="0.82 0.82 0.82" rgb2="0.9 0.9 0.9" width="256" height="256"/>'))
        asset.append(ET.fromstring('<material name="_grid" texture="_grid" texrepeat="6 6" reflectance="0.1"/>'))
        wb.insert(0, ET.fromstring('<geom name="_floor" type="plane" size="0 0 0.05" material="_grid" group="0" contype="0" conaffinity="0"/>'))
        wb.insert(0, ET.fromstring('<light directional="true" castshadow="false" pos="0 0 3" dir="0.2 0.3 -1" diffuse="0.6 0.6 0.6" specular="0 0 0"/>'))
    if marks:
        add_markers(root, marks)
    return ET.tostring(root, encoding="unicode")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot_xml", required=True)
    ap.add_argument("--motion", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=640)
    ap.add_argument("--distance", type=float, default=2.5)
    ap.add_argument("--azimuth", type=float, default=135.0)
    ap.add_argument("--elevation", type=float, default=-12.0)
    ap.add_argument("--max_seconds", type=float, default=0.0, help="0 이면 전체")
    ap.add_argument("--start", type=int, default=0, help="시작 프레임 (QC segment 재생용)")
    ap.add_argument("--end", type=int, default=0, help="끝 프레임(제외), 0 이면 끝까지")
    ap.add_argument("--mark", default="", help="원점을 표시할 바디 이름(쉼표). 예: base_link,Link_Waist_Yaw (골반,몸통)")
    args = ap.parse_args()
    marks = [m for m in args.mark.split(",") if m]

    with open(args.motion, "rb") as f:
        motion = pickle.load(f)
    fps = float(motion["fps"])
    root_pos, root_rot, dof_pos = motion["root_pos"], motion["root_rot"], motion["dof_pos"]

    scene = build_scene_xml(args.robot_xml, args.width, args.height, marks)   # 기본 오프스크린 버퍼는 640x480
    holder = os.path.dirname(os.path.abspath(args.robot_xml))   # 상대 meshdir 유지
    with tempfile.NamedTemporaryFile("w", suffix=".xml", dir=holder, delete=False) as fh:
        fh.write(scene)
        scene_path = fh.name
    try:
        model = mujoco.MjModel.from_xml_path(scene_path)
    finally:
        os.remove(scene_path)

    if model.nq - 7 != dof_pos.shape[1]:
        raise SystemExit(f"관절 수 불일치: 모델 {model.nq - 7} vs 모션 {dof_pos.shape[1]}")

    data = mujoco.MjData(model)
    # 로봇 XML 은 group 1 = 시각 메시, group 2 = 충돌 메시(주황). 기본 씬은 둘 다 그려서
    # 충돌 메시가 위에 덮인다.
    options = mujoco.MjvOption()
    options.geomgroup[:] = 0
    options.geomgroup[0] = 1   # 바닥
    for g in range(model.ngeom):   # 비충돌(시각 전용) geom 이 든 그룹만 켠다 — IGRIS 는 group 1, GMR G1 xml 은 group 2
        if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
            options.geomgroup[model.geom_group[g]] = 1
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = args.distance, args.azimuth, args.elevation

    lo = args.start
    hi = args.end or len(root_pos)
    if args.max_seconds:
        hi = min(hi, lo + int(args.max_seconds * fps))
    n = hi - lo

    links = []                                   # (geom id, 기준 바디 id, 대상 바디 id) — 마커 연결선
    for k in range(1, len(marks)):
        links.append((mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"_link_{k}"),
                      mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, marks[0]),
                      mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, marks[k])))

    def update_links():
        for gid, a, b in links:
            Ra = data.xmat[a].reshape(3, 3)
            v = Ra.T @ (data.xpos[b] - data.xpos[a])          # 대상 원점을 기준 바디 프레임으로
            model.geom_pos[gid] = v / 2
            model.geom_size[gid][1] = max(np.linalg.norm(v) / 2, 1e-3)
            mujoco.mju_quatZ2Vec(model.geom_quat[gid], v / max(np.linalg.norm(v), 1e-9))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    with imageio.get_writer(args.out, fps=fps, macro_block_size=1) as writer:
        for i in range(lo, hi):
            data.qpos[:3] = root_pos[i]
            data.qpos[3:7] = root_rot[i][[3, 0, 1, 2]]      # xyzw -> wxyz
            data.qpos[7:] = dof_pos[i]
            mujoco.mj_forward(model, data)
            if links:
                update_links()
                mujoco.mj_forward(model, data)
            camera.lookat[:] = [root_pos[i][0], root_pos[i][1], 0.85]
            renderer.update_scene(data, camera, options)
            writer.append_data(renderer.render())
    renderer.close()
    print(f"{args.out}  [{lo}:{hi}] {n} frames @ {fps:.2f} fps  ({n / fps:.1f} s)")


if __name__ == "__main__":
    main()
