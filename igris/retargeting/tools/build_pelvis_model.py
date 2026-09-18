"""pelvis-base IGRIS-C 모델 빌더 (멱등).

  1. description xacro(base_type=pelvis, parallel=false, end_effector=none) 전개 + RCV hand 서브트리 이식
     → igris_c_description_public/urdf/igris_c_rcv_hand_pelvis.urdf   (description 이름, 손 8 dof 가동)
  2. 그 URDF → GMR 용 MJCF  GMR/assets/robros_igris_c_v2_pelvis/igris_c_v2_pelvis.xml
     루트 = pelvis(`base_link`), 배포 이름(Joint_*/Link_*), 손·목 용접(dof 29), 손은 시각 메시로 평탄화,
     액추에이터·keyframe 은 sync_mjcf_from_isaaclab 의 표 재사용
  3. IK config: 기존 torso config 에서 골반·몸통 링크 역할을 재매핑하고 FK 로 구한 프레임 차이(Δ) 반영

    python tools/build_pelvis_model.py
설계: ../docs/superpowers/specs/2026-08-25-igris-c-pelvis-base-model-design.md
"""
import argparse
import copy
import json
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parent.parent
DESC = ROOT.parent / "igris_c_description_public"
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "GMR" / "scripts"))
from sync_mjcf_from_isaaclab import ACTUATORS, INIT_JOINT, lookup  # noqa: E402  (armature, frictionloss, damping, torque)

XACRO_ARGS = {"base_type": "pelvis", "parallel": "false", "end_effector": "none"}
RCV_HAND_URDF = DESC / "urdf" / "igris_c_rcv_hand.urdf"
OUT_URDF = DESC / "urdf" / "igris_c_rcv_hand_pelvis.urdf"
ASSET = ROOT / "GMR" / "assets" / "robros_igris_c_v2_pelvis"
OUT_MJCF = ASSET / "igris_c_v2_pelvis.xml"
OLD_MJCF = ROOT / "GMR" / "assets" / "robros_igris_c_v2" / "igris_c_v2.xml"
IK_DIR = ROOT / "GMR" / "general_motion_retargeting" / "ik_configs"
OLD_CFG, NEW_CFG = IK_DIR / "smplx_to_robros_igris_c_v2.json", IK_DIR / "smplx_to_robros_igris_c_v2_pelvis.json"
WELD = ("neck_yaw", "neck_pitch")
HANDS = {"l_hand": "Left_Hand", "r_hand": "Right_Hand"}
PKG = "package://igris_c_description/meshes/"
# 물리 부위 대응: 옛 torso 모델 링크 → 새 pelvis 모델 링크 (나머지는 이름 동일)
PHYS = {"Link_Waist_Pitch": "base_link", "base_link": "Link_Waist_Yaw"}
MOVABLE = ("revolute", "continuous", "prismatic")


def fmt(v):
    return " ".join(f"{x:.10g}" for x in np.atleast_1d(v))


def origin_T(el):
    o = el.find("origin")
    xyz = np.fromstring(o.get("xyz", "0 0 0") if o is not None else "0 0 0", sep=" ")
    rpy = np.fromstring(o.get("rpy", "0 0 0") if o is not None else "0 0 0", sep=" ")
    T = np.eye(4)
    T[:3, :3] = R.from_euler("xyz", rpy).as_matrix()
    T[:3, 3] = xyz
    return T


def set_origin(el, T):
    o = el.find("origin")
    if o is None:
        o = ET.SubElement(el, "origin")
    o.set("xyz", fmt(T[:3, 3]))
    o.set("rpy", fmt(R.from_matrix(T[:3, :3]).as_euler("xyz")))


def index(root):
    links = {l.get("name"): l for l in root.iter("link")}
    joints = {j.get("name"): j for j in root.iter("joint")}
    return links, joints


def descendants(joints, link):
    """link 아래 모든 조인트 (깊이 우선, 부모 먼저)."""
    out, stack = [], [link]
    while stack:
        l = stack.pop()
        for j in joints.values():
            if j.find("parent").get("link") == l:
                out.append(j)
                stack.append(j.find("child").get("link"))
    return out


def deploy_joint(name):
    """description 관절명 → 배포 관절명. l_hip_pitch → Joint_Hip_Pitch_Left, waist_yaw → Joint_Waist_Yaw"""
    side = {"l": "_Left", "r": "_Right"}.get(name[0], "") if name[1:2] == "_" else ""
    core = name[2:] if side else name
    return "Joint_" + "_".join(p.capitalize() for p in core.split("_")) + side


# ----------------------------------------------------------------------------- 1. URDF
def build_urdf():
    # gmr env 의 xacro 모듈은 $(arg) 치환에 yaml 이 없어 실패 → 시스템 xacro CLI 사용
    out = subprocess.run(["xacro", str(DESC / "urdf" / "igris_c_v2.urdf.xacro")] + [f"{k}:={v}" for k, v in XACRO_ARGS.items()],
                         capture_output=True, text=True, check=True, env={**__import__("os").environ, "PATH": "/home/rcv/.local/bin:" + __import__("os").environ["PATH"]})
    root = ET.fromstring(out.stdout)
    root.set("name", "igris_c_rcv_hand_pelvis")
    hl, hj = index(ET.parse(RCV_HAND_URDF).getroot())
    for att in HANDS:
        for j in [hj[att]] + descendants(hj, hj[att].find("child").get("link")):
            root.append(copy.deepcopy(hl[j.find("child").get("link")]))
            root.append(copy.deepcopy(j))
    links, joints = index(root)
    refs = {j.find(k).get("link") for j in joints.values() for k in ("parent", "child")}
    assert refs <= set(links), refs - set(links)
    roots = set(links) - {j.find("child").get("link") for j in joints.values()}
    assert roots == {"base_link"}, roots
    ET.indent(root)
    OUT_URDF.write_text('<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode") + "\n")
    print(f"URDF: {OUT_URDF}  links {len(links)} joints {len(joints)} "
          f"movable {sum(j.get('type') in MOVABLE for j in joints.values())}")
    return root


# ----------------------------------------------------------------------------- 2. MJCF
def flatten_hand(root, att, new_name):
    """부착 조인트 att 아래 손 서브트리를 시각 메시만 가진 링크 하나로 평탄화 (관절은 0 으로 고정)."""
    links, joints = index(root)
    j0 = joints[att]
    hand_root = j0.find("child").get("link")
    sub = descendants(joints, hand_root)
    T = {hand_root: np.eye(4)}
    for j in sub:                                   # 부모 먼저 나오므로 누적 가능
        T[j.find("child").get("link")] = T[j.find("parent").get("link")] @ origin_T(j)
    new = ET.Element("link", name=new_name)
    for lname, Tl in T.items():
        for vis in links[lname].findall("visual"):
            v = copy.deepcopy(vis)
            set_origin(v, Tl @ origin_T(vis))
            new.append(v)
    for j in sub:
        root.remove(links[j.find("child").get("link")])
        root.remove(j)
    root.remove(links[hand_root])
    root.append(new)
    j0.set("name", new_name)
    j0.find("child").set("link", new_name)


def to_mjcf_urdf(root):
    """description URDF 트리를 MJCF 용으로 손질: pelvis 루트 승격, 배포 이름, 손 평탄화, 목 용접, 메시 경로."""
    root = copy.deepcopy(root)
    links, joints = index(root)
    root.remove(joints["base_joint"])                # 항등 원점·질량 없음 → pelvis 를 루트로
    root.remove(links["base_link"])
    rename = {"pelvis": "base_link"}
    for j in joints.values():
        if j.get("type") in MOVABLE and not j.get("name").endswith(("_cmc", "_dip", "_mcp", "_mcp_thumb")):
            new = deploy_joint(j.get("name"))
            rename[j.find("child").get("link")] = "Link_" + new[len("Joint_"):]
            j.set("name", new)
    for att, new_name in HANDS.items():
        flatten_hand(root, att, new_name)
    links, joints = index(root)
    for old, new in rename.items():
        links[old].set("name", new)
    for j in joints.values():
        for k in ("parent", "child"):
            j.find(k).set("link", rename.get(j.find(k).get("link"), j.find(k).get("link")))
        if j.get("name") in tuple(deploy_joint(w) for w in WELD):
            j.set("type", "fixed")
            for k in ("axis", "limit", "dynamics"):
                el = j.find(k)
                if el is not None:
                    j.remove(el)
    (ASSET / "meshes").mkdir(parents=True, exist_ok=True)
    for m in root.iter("mesh"):
        rel = m.get("filename")[len(PKG):]
        dst = ASSET / "meshes" / rel
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(DESC / "meshes" / rel, dst)
        m.set("filename", rel)
    mj = ET.SubElement(root, "mujoco")
    ET.SubElement(mj, "compiler", meshdir=str(ASSET / "meshes"), balanceinertia="true",
                  discardvisual="false", fusestatic="false", strippath="false")
    return root


def build_mjcf(urdf_root):
    from smplx_to_robot_dataset import ground_support_points, lowest_geom_heights

    root = to_mjcf_urdf(urdf_root)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False) as fh:
        tmp = fh.name
    mujoco.mj_saveLastXML(tmp, model)
    x = ET.parse(tmp).getroot()
    x.set("model", "igris_c_v2_pelvis")
    comp = x.find("compiler")
    comp.attrib.clear()
    comp.set("angle", "radian")
    comp.set("meshdir", "meshes/")
    for m in x.iter("mesh"):
        m.set("file", str(Path(m.get("file")).relative_to(ASSET / "meshes")) if m.get("file", "").startswith("/") else m.get("file"))
    base = x.find("worldbody").find("body")            # URDF 임포트는 루트를 월드에 고정 → 자유조인트 추가
    assert base.get("name") == "base_link", base.get("name")
    base.insert(0, ET.fromstring('<freejoint name="floating_base" />'))
    x.insert(1, ET.fromstring('<size njmax="8000" nconmax="4000" />'))
    x.insert(2, ET.fromstring('<option timestep="0.002" iterations="500" tolerance="1e-7" solver="Newton" '
                              'jacobian="dense" cone="elliptic" noslip_iterations="100" noslip_tolerance="1e-7" />'))
    for g in x.iter("geom"):                          # 시각(group 1, 비충돌) / 충돌(group 2) — 기존 MJCF 규약
        visual = g.get("contype", "1") == "0" and g.get("conaffinity", "1") == "0"
        g.set("group", "1" if visual else "2")
        g.set("contype", "0")
        g.set("conaffinity", "0" if visual else "1")
        if visual:
            g.set("density", "0")
            if g.get("mesh") and not g.get("mesh", "").startswith(("Left_Hand", "Right_Hand")) and "material" not in g.attrib:
                g.set("rgba", "0.85 0.85 0.85 1")           # URDF material 색이 안 넘어와 검게 나옴
    for j in x.iter("joint"):
        if j.get("type") == "free":
            continue
        armature, friction, damping, _ = lookup(ACTUATORS, j.get("name"))
        j.set("armature", fmt(armature))
        j.set("frictionloss", fmt(friction))
        j.set("damping", fmt(damping))
    act = ET.SubElement(x, "actuator")
    order = [j.get("name") for j in x.iter("joint") if j.get("type") != "free"]
    for n in order:
        torque = lookup(ACTUATORS, n)[3]
        ET.SubElement(act, "motor", name=n, joint=n, ctrllimited="true", ctrlrange=f"-{torque:g} {torque:g}")
    # keyframe: INIT_JOINT 자세로 최저 충돌 geom 이 바닥에 닿는 높이
    ET.indent(x)
    OUT_MJCF.write_text(ET.tostring(x, encoding="unicode") + "\n")
    model = mujoco.MjModel.from_xml_path(str(OUT_MJCF))
    names = [model.joint(i).name for i in range(1, model.njnt)]
    q = np.array([lookup(INIT_JOINT, n)[0] for n in names])
    pts, bodies = ground_support_points(model, str(OUT_MJCF))
    z = -lowest_geom_heights(model, np.zeros((1, 3)), np.array([[0, 0, 0, 1.0]]), q[None], pts, bodies)[0]
    key = ET.SubElement(x, "keyframe")
    ET.SubElement(key, "key", name="init", qpos=fmt(np.concatenate([[0, 0, z, 1, 0, 0, 0], q])))
    ET.indent(x)
    OUT_MJCF.write_text(ET.tostring(x, encoding="unicode") + "\n")
    model = mujoco.MjModel.from_xml_path(str(OUT_MJCF))
    print(f"MJCF: {OUT_MJCF}  nq={model.nq} joints={model.njnt - 1} bodies={model.nbody - 1} "
          f"mass={model.body_subtreemass[1]:.2f} kg  keyframe z={z:.3f}")
    return model


# ----------------------------------------------------------------------------- 3. IK config
def frame(model, data, name):
    b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    T = np.eye(4)
    T[:3, :3] = data.xmat[b].reshape(3, 3)
    T[:3, 3] = data.xpos[b]
    return T


def link_deltas():
    """q=0 에서 옛/새 모델의 링크 프레임 차이 Δ(새 = 옛·Δ). 사지 링크(변하지 않았다고 가정)로 골반·몸통 Δ 를 구하고
    좌우·상하 링크로 일관성을 검증한다."""
    mo, mn = mujoco.MjModel.from_xml_path(str(OLD_MJCF)), mujoco.MjModel.from_xml_path(str(OUT_MJCF))
    do, dn = mujoco.MjData(mo), mujoco.MjData(mn)
    do.qpos[:] = 0; do.qpos[3] = 1; mujoco.mj_forward(mo, do)
    dn.qpos[:] = 0; dn.qpos[3] = 1; mujoco.mj_forward(mn, dn)
    rel = lambda m, d, a, b: np.linalg.inv(frame(m, d, a)) @ frame(m, d, b)
    deltas = {}
    for old_link, new_link, refs in (("Link_Waist_Pitch", "base_link", ("Link_Hip_Pitch_Left", "Link_Hip_Pitch_Right", "Link_Knee_Pitch_Left")),
                                     ("base_link", "Link_Waist_Yaw", ("Link_Shoulder_Pitch_Left", "Link_Shoulder_Pitch_Right", "Link_Elbow_Pitch_Left"))):
        cands = [rel(mo, do, old_link, r) @ np.linalg.inv(rel(mn, dn, new_link, r)) for r in refs]   # Δ = T_old(p→r)·T_new(p→r)⁻¹
        spread = max(np.abs(c - cands[0]).max() for c in cands)
        assert spread < 1e-2, f"{old_link}: Δ 가 기준 링크마다 다름 (spread {spread:.4f}) — q=0 자세가 두 모델에서 다른가?"
        print(f"  (기준 링크 간 Δ 편차 {spread * 1000:.1f} mm — 배포 USD 와 description 의 형상 차)")
        deltas[old_link] = cands[0]
        d = cands[0]
        print(f"Δ {old_link:16s}→{new_link:15s} rot {np.degrees(R.from_matrix(d[:3, :3]).magnitude()):5.1f}°  t {np.round(d[:3, 3], 4)}")
    # 사지 링크: 골반 기준 상대 프레임이 동일해야 한다 (Δ_p 로 보정 후)
    Dp = deltas["Link_Waist_Pitch"]
    worst = 0.0
    for l in ("Link_Hip_Roll_Left", "Link_Knee_Pitch_Left", "Link_Ankle_Roll_Left", "Link_Hip_Roll_Right", "Link_Ankle_Roll_Right",
              "Link_Shoulder_Yaw_Left", "Link_Elbow_Pitch_Left", "Link_Wrist_Pitch_Left", "Link_Wrist_Pitch_Right", "Link_Neck_Pitch"):
        err = rel(mo, do, "Link_Waist_Pitch", l) - Dp @ rel(mn, dn, "base_link", l)
        worst = max(worst, np.abs(err).max())
    print(f"사지·목 링크 프레임 일치 (골반 기준, 최대 오차): {worst:.2e}")
    assert worst < 1e-2
    return deltas


def build_ik_config(deltas):
    cfg = json.load(open(OLD_CFG))
    for tbl in ("ik_match_table1", "ik_match_table2"):
        new = {}
        for link, e in cfg[tbl].items():
            e = list(e)
            if link in deltas:
                D = deltas[link]
                q_old = R.from_quat(np.array(e[4])[[1, 2, 3, 0]])
                q_new = q_old * R.from_matrix(D[:3, :3])
                e[4] = [round(v, 8) for v in q_new.as_quat(scalar_first=True).tolist()]
                e[3] = [round(v, 6) for v in (D[:3, :3].T @ (np.array(e[3]) + D[:3, 3])).tolist()]
            new[PHYS.get(link, link)] = e
        cfg[tbl] = new
    json.dump(cfg, open(NEW_CFG, "w"), indent=2)
    print(f"IK config: {NEW_CFG}")
    for tbl in ("ik_match_table1", "ik_match_table2"):
        for link in ("base_link", "Link_Waist_Yaw"):
            print(f"  {tbl} {link}: {cfg[tbl][link]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-urdf", action="store_true")
    a = ap.parse_args()
    urdf_root = ET.parse(OUT_URDF).getroot() if a.skip_urdf else build_urdf()
    build_mjcf(urdf_root)
    build_ik_config(link_deltas())


if __name__ == "__main__":
    main()
