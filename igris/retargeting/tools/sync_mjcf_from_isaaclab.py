"""Rebuild the GMR IGRIS-C MJCF from the model IsaacLab actually trains and deploys.

Source of truth is the articulation the student policy ran on:

    igris_c_isaacsim_public/.../from_urdf/usd/extras/wrist_hand_independent/igris_c.usd
    (IGRIS_C_WRIST_HAND_INDEPENDENT_CFG -> logs/rsl_rl/igris_c_tracking/student_108.pt
                                        -> igris_c_gmt_public/models/wbc_teleop/student_126.onnx)

Link frames, joint axes, joint limits and inertias are read from that USD. Joint
armature / dry friction / viscous damping / torque limits and the initial pose come
from IGRIS_C_WRIST_HAND_INDEPENDENT_CFG in robros_lab/assets/robots/robros.py and are
mirrored in ACTUATORS / INIT_STATE below.

Note: GMR retargeting is pure IK, so only the link frames and joint limits change the
retargeted output. Inertias, actuator parameters and the keyframe are carried over so
the MJCF is a faithful mirror of the deployed articulation for playback and sim2sim.

Idempotent: values are set absolutely, so re-running on its own output is a no-op.
"""

import argparse
import xml.etree.ElementTree as ET

import numpy as np
from pxr import Usd

AXES = {"X": np.array([1.0, 0, 0]), "Y": np.array([0, 1.0, 0]), "Z": np.array([0, 0, 1.0])}

# IGRISC_EXPLICIT_ACTUATOR + IGRISC_WRIST_IMPLICIT_ACTUATOR, matched in order.
# (armature, dry friction -> frictionloss, viscous_friction -> damping, torque limit)
ACTUATORS = [
    ("Hip_Pitch",     0.3,   0.5,  2.4,  150.0),
    ("Knee",          0.18,  0.5,  2.2,  150.0),
    ("Hip_Roll",      0.06,  0.1,  3.0,  120.0),
    ("Hip_Yaw",       0.02,  1.01, 1.8,   60.0),
    ("Waist_Yaw",     0.02,  1.01, 1.8,   60.0),
    ("Shoulder",      0.02,  1.01, 1.8,   60.0),
    ("Elbow",         0.02,  1.01, 1.8,   60.0),
    ("Waist_Roll",    0.114, 3.6,  7.5,  217.0253),
    ("Waist_Pitch",   0.047, 1.2,  2.5,  120.0),
    ("Ankle_Pitch",   0.14,  0.5,  0.1,  163.1163),
    ("Ankle_Roll",    0.12,  0.5,  0.1,  148.7251),
    # Wrists keep the drive authored in the USD (stiffness=None, damping=None).
    ("Wrist",         0.0,   0.0,  0.0, 1000.0),
]

# IGRIS_C_WRIST_HAND_INDEPENDENT_CFG.init_state
INIT_ROOT_Z = 0.961
INIT_JOINT = [
    ("Hip_Pitch", -0.2), ("Hip_Roll", 0.0), ("Hip_Yaw", 0.0),
    ("Knee_Pitch", 0.3), ("Ankle_Pitch", -0.1), ("Ankle_Roll", 0.0),
    ("Waist_", 0.0),
    ("Shoulder_Pitch_Left", 0.13), ("Shoulder_Roll_Left", 0.13),
    ("Shoulder_Yaw_Left", 0.0), ("Elbow_Pitch_Left", -0.3),
    ("Shoulder_Pitch_Right", 0.13), ("Shoulder_Roll_Right", -0.13),
    ("Shoulder_Yaw_Right", -0.0), ("Elbow_Pitch_Right", -0.3),
    ("Wrist_Yaw_", 0.0), ("Wrist_Pitch_", 0.0),
    ("Wrist_Roll_Left", 0.523598776), ("Wrist_Roll_Right", -0.523598776),
]


def lookup(table, joint):
    for key, *rest in table:
        if key in joint:
            return rest
    raise KeyError(joint)


def fmt(v):
    return " ".join(f"{x:.10g}" for x in np.atleast_1d(v))


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def read_usd(path):
    stage = Usd.Stage.Open(path)
    joints, bodies = {}, {}
    for prim in stage.Traverse():
        kind = prim.GetTypeName()
        if kind in ("PhysicsRevoluteJoint", "PhysicsFixedJoint"):
            get = lambda k: prim.GetAttribute(k).Get()
            def quat(name):
                v = prim.GetAttribute(name).Get()
                return np.array([v.GetReal(), *v.GetImaginary()]) if v is not None else np.array([1.0, 0, 0, 0])
            rot = quat_to_mat(quat("physics:localRot0")) @ quat_to_mat(quat("physics:localRot1")).T
            pos = np.array(get("physics:localPos0") or (0, 0, 0)) - rot @ np.array(get("physics:localPos1") or (0, 0, 0))
            lo, hi = get("physics:lowerLimit"), get("physics:upperLimit")
            joints[prim.GetName()] = dict(
                fixed=(kind == "PhysicsFixedJoint"),
                body_pos=pos, body_rot=rot,
                axis=(quat_to_mat(quat("physics:localRot1")).T @ AXES[get("physics:axis")]
                      if not kind.endswith("FixedJoint") else None),
                range=(np.radians([lo, hi]) if lo is not None else None),
            )
        mass = prim.GetAttribute("physics:mass")
        if mass and mass.Get():
            axes = prim.GetAttribute("physics:principalAxes").Get()
            bodies[prim.GetName()] = dict(
                mass=float(mass.Get()),
                com=np.array(prim.GetAttribute("physics:centerOfMass").Get() or (0, 0, 0)),
                inertia=np.array(prim.GetAttribute("physics:diagonalInertia").Get()),
                quat=(np.array([axes.GetReal(), *axes.GetImaginary()]) if axes else np.array([1.0, 0, 0, 0])),
            )
    return joints, bodies


def mat_to_quat(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-8:
        return np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])
    i = int(np.argmax(np.diag(R)))
    q = np.zeros(4)
    j, k = (i + 1) % 3, (i + 2) % 3
    q[i + 1] = np.sqrt(max(0.0, 1 + R[i, i] - R[j, j] - R[k, k])) / 2
    q[j + 1] = (R[j, i] + R[i, j]) / (4 * q[i + 1])
    q[k + 1] = (R[k, i] + R[i, k]) / (4 * q[i + 1])
    q[0] = (R[k, j] - R[j, k]) / (4 * q[i + 1])
    return q


def sync(src, usd_joints, usd_bodies):
    tree = ET.parse(src)
    root = tree.getroot()
    world = root.find("worldbody")

    for body in world.iter("body"):
        name = body.get("name")
        joint = body.find("joint")
        spec = usd_joints.get(joint.get("name")) if joint is not None else None
        if spec is None and joint is not None:
            raise KeyError(f"{joint.get('name')} not in USD")

        if spec is not None:
            body.set("pos", fmt(spec["body_pos"]))
            body.set("quat", fmt(mat_to_quat(spec["body_rot"])))
            if spec["fixed"]:                       # welded in the deployed articulation
                body.remove(joint)
            else:
                joint.set("range", fmt(spec["range"]))
                joint.set("axis", fmt(spec["axis"]))
                armature, friction, damping, _ = lookup(ACTUATORS, joint.get("name"))
                joint.set("armature", f"{armature:.10g}")
                joint.set("frictionloss", f"{friction:.10g}")
                joint.set("damping", f"{damping:.10g}")

        if name in usd_bodies:
            b = usd_bodies[name]
            inertial = body.find("inertial")
            inertial.attrib.clear()
            inertial.set("pos", fmt(b["com"]))
            inertial.set("quat", fmt(b["quat"]))
            inertial.set("mass", f"{b['mass']:.10g}")
            inertial.set("diaginertia", fmt(b["inertia"]))

    live = {j.get("name") for j in world.iter("joint")}
    actuator = root.find("actuator")
    for motor in list(actuator):
        if motor.get("joint") not in live:
            actuator.remove(motor)
        else:
            torque = lookup(ACTUATORS, motor.get("joint"))[3]
            motor.set("ctrlrange", f"{-torque:.10g} {torque:.10g}")
    return tree


def write_keyframe(tree, order, root_pos, root_quat):
    qpos = [fmt(root_pos), fmt(root_quat)] + [f"{lookup(INIT_JOINT, j)[0]:g}" for j in order]
    tree.getroot().find("keyframe").find("key").set("qpos", " ".join(qpos))




def joint_order(tree):
    return [j.get("name") for j in tree.getroot().find("worldbody").iter("joint")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--usd", required=True)
    ap.add_argument("--src", required=True, help="기존 MJCF (구조/메시/geom/contact 유지)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    usd_joints, usd_bodies = read_usd(args.usd)
    model = sync(args.src, usd_joints, usd_bodies)
    order = joint_order(model)
    write_keyframe(model, order, [0.0, 0.0, INIT_ROOT_Z], [1.0, 0, 0, 0])
    ET.indent(model, space="  ")
    model.write(args.out, encoding="unicode")
    print(f"{args.out}  ({len(order)} joints)")


if __name__ == "__main__":
    main()
