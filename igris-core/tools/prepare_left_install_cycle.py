"""Rehearse the same physical V2 print on the left hand; never mirror its mesh."""
import copy
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from igris_capture_control.dds import URDF_NAMES


def left_pose(right_q, home):
    """Sagittal arm reflection for this URDF's XYZ axes; keep other joints home."""
    q = np.array(home, dtype=float).copy()
    for suffix in ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow_pitch',
                   'wrist_yaw', 'wrist_roll', 'wrist_pitch'):
        sign = 1 if suffix.endswith('pitch') else -1
        q[URDF_NAMES.index('l_' + suffix)] = sign * right_q[URDF_NAMES.index('r_' + suffix)]
    q[URDF_NAMES.index('neck_yaw')] = -right_q[URDF_NAMES.index('neck_yaw')]
    q[URDF_NAMES.index('neck_pitch')] = right_q[URDF_NAMES.index('neck_pitch')]
    return q


def main():
    out = ROOT / 'artifacts/install_cycle_left'
    out.mkdir(parents=True, exist_ok=True)
    base = json.loads((ROOT / 'artifacts/install_cycle/plan.json').read_text())
    tree = ET.parse(base['loaded_scene'])
    root = tree.getroot()
    right = root.find(".//body[@name='r_wrist_connector']")
    left = root.find(".//body[@name='l_wrist_connector']")
    # URDF housing section at wrist Z=-40..-60 mm:
    # right Y=[-30.65,9.35], left Y=[-9.35,30.65] mm. Retain the
    # SAME asymmetrical print and translate its saddle to the left housing.
    # Strap seating is not measured: this is a nominal fit, not calibration.
    offset = np.array([0., .0213, 0.])
    names = ('calibration_board', 'printed_integrated_mount', 'printed_printed_backing')
    for name in names:
        body = right.find(f"body[@name='{name}']")
        if body is None:
            raise ValueError(f'Missing right-arm assembly body: {name}')
        right.remove(body)
        pos = np.fromstring(body.get('pos', '0 0 0'), sep=' ') + offset
        body.set('pos', ' '.join(map(str, pos)))
        left.append(body)
    loaded = out / 'loaded.xml'
    tree.write(loaded)
    unloaded_tree = copy.deepcopy(tree)
    parent = unloaded_tree.getroot().find(".//body[@name='l_wrist_connector']")
    for name in names:
        parent.remove(parent.find(f"body[@name='{name}']"))
    unloaded = out / 'unloaded.xml'
    unloaded_tree.write(unloaded)
    home = np.array(base['home_q'])
    install = left_pose(base['installation_q'], home)
    captures = [dict(id=p['id'], q=left_pose(p['q'], home).tolist()) for p in base['captures']]
    model = mujoco.MjModel.from_xml_path(str(loaded))
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    data = mujoco.MjData(model)
    adr = [model.joint(n).qposadr[0] for n in URDF_NAMES]
    limits = np.array([model.jnt_range[model.joint(n).id] for n in URDF_NAMES])
    wrist = model.body('l_wrist_connector').id
    attached = set()
    for b in range(model.nbody):
        p = b
        while p:
            if p == wrist:
                attached.add(b)
                break
            p = int(model.body_parentid[p])
    targets = [g for g in range(model.ngeom) if model.geom_bodyid[g] not in attached]
    cad = [model.geom(n).id for n in ('integrated_mount', 'printed_backing')]
    route = [install] + [np.array(p['q']) for p in captures] + [install]
    clearance = []
    for a, b in zip(route, route[1:]):
        gap = .2
        for u in np.linspace(0, 1, 61):
            q = (1-u)*a + u*b
            if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
                raise RuntimeError('Left-arm candidate exceeds URDF joint limits')
            data.qpos[adr] = q
            mujoco.mj_forward(model, data)
            gap = min(gap, min(mujoco.mj_geomDistance(model, data, x, y, .2, None)
                               for x in cad for y in targets))
        clearance.append(float(gap))
    if min(clearance) < .005:
        raise RuntimeError(f'Left loaded CAD route blocked: {clearance}')
    plan = dict(base, scene=str(unloaded), loaded_scene=str(loaded), unloaded_scene=str(unloaded),
                arm='left', wrist_link='l_wrist_connector', installation_q=install.tolist(),
                installation_source='Left-arm URDF reflection of candidate_06; nominal seating offset',
                captures=captures, route_clearance_m=clearance, mounted_cad_ids=cad,
                obstacle_geom_ids=targets, joint_limit_ranges=limits.tolist(),
                mount_translation_from_right_local_m=offset.tolist(),
                board_front_center_wrist_m=[.1002, .0213, -.11],
                printed_face_axis_wrist=[1, 0, 0], pattern_top_axis_wrist=[0, 0, -1],
                mount_geometry_verified=False,
                model_limitations=base['model_limitations'] + [
                    'Left mounting orientation user-confirmed; 21.3 mm lateral seating offset from nominal URDF housing',
                    'Same physical printed meshes translated without reflection; actual strap seating unmeasured'])
    (out / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    print(json.dumps(dict(plan=str(out/'plan.json'), route_clearance_m=clearance), indent=2))


if __name__ == '__main__':
    main()
