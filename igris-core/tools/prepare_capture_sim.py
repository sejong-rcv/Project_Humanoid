"""Prepare a local copy of the existing MuJoCo scene with the actual V2 CAD."""
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import itertools

import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = Path('/home/tjkim/Documents/Codex/2026-09-09-igris-c-ego-view')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PREVIOUS))
from igris_ego_calib.sim_view import build_scene
from igris_capture_control.dds import URDF_NAMES


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--home-reference', choices=['zero','sim-default'], default='zero')
    args=parser.parse_args()
    out = ROOT/('artifacts/capture_sim' if args.home_reference=='zero' else 'artifacts/capture_sim_default')
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((PREVIOUS/'configs/d435_sim.json').read_text())
    scene, _, _, k, spec = build_scene(config, out)
    tree = ET.parse(scene)
    root = tree.getroot()
    # Existing scene's 125x175 mm board is replaced by printed 145x195 mm CAD.
    board = root.find(".//body[@name='calibration_board']")
    board.remove(board.find("geom[@name='board_white']"))
    # Pattern lies on nominal plastic front at wrist X=100 mm plus 0.2 mm
    # illustrative paper+adhesive thickness. Black boxes' front faces at X=100.2.
    for g in board.findall('geom'):
        pos = g.get('pos').split(); pos[2] = '-0.00019'; g.set('pos', ' '.join(pos))
        size = g.get('size').split(); size[2] = '.00001'; g.set('size', ' '.join(size))
        g.set('mass', '0')
    ET.SubElement(board, 'geom', name='paper', type='box', pos='.0625 .0875 -.0001',
                  size='.0725 .0975 .00009', rgba='1 1 1 1', mass='0', contype='0', conaffinity='0')
    wrist = root.find(".//body[@name='r_wrist_connector']")
    info = json.loads((ROOT/'cad/charuco_bracket/printed_panel_v2/output/verification.json').read_text())
    masses = {}
    rotation = np.array([[0,1,0],[0,0,-1],[-1,0,0]])
    for name, color in [('integrated_mount','.15 .55 .7 1'), ('printed_backing','.9 .85 .65 1')]:
        path = ROOT/f'cad/charuco_bracket/printed_panel_v2/output/{name}.stl'
        mesh = trimesh.load_mesh(path)
        bounds = np.array(info['parts'][name]['wrist_bounds_mm'])
        corners = np.array(list(itertools.product(*zip(bounds[0],bounds[1]))))
        rotated_min = (corners @ rotation.T).min(axis=0)
        mesh.vertices = (mesh.vertices + rotated_min) @ rotation * .001
        mesh.density = 1240.  # Assumed solid PLA; actual slicer infill/mass unknown.
        path_out = out/(name+'_wrist.obj'); mesh.export(path_out)
        ET.SubElement(root.find('asset'), 'mesh', name=name, file=str(path_out))
        body = ET.SubElement(wrist, 'body', name='printed_'+name)
        inertia, axes = np.linalg.eigh(mesh.moment_inertia)
        if np.linalg.det(axes) < 0: axes[:,0] *= -1
        quat = Rotation.from_matrix(axes).as_quat()[[3,0,1,2]]
        ET.SubElement(body, 'inertial', pos=' '.join(map(str,mesh.center_mass)),
                      mass=str(mesh.mass), diaginertia=' '.join(map(str,inertia)),
                      quat=' '.join(map(str,quat)))
        ET.SubElement(body, 'geom', name=name, type='mesh', mesh=name, rgba=color,
                      contype='0', conaffinity='0', mass='0')
        masses[name] = float(mesh.mass)
    ET.indent(tree); tree.write(scene, encoding='utf-8', xml_declaration=True)
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    joint_ids = [model.joint(n).id for n in URDF_NAMES]
    addresses = model.jnt_qposadr[joint_ids]
    # Explicit simulation surrogate, not a statement about the vendor HOME.
    home = np.zeros(31)
    home_source='SIM_ONLY_ZERO_REFERENCE_NOT_VENDOR_HOME'
    if args.home_reference=='sim-default':
        default_path=Path('/home/tjkim/workspaces/Project2026.Humanoid/igris/igris_mit_sim/config/default_pose.json')
        values=json.loads(default_path.read_text())
        home=np.array([values[n] for n in URDF_NAMES])
        home_source=str(default_path)
    candidates = json.loads((PREVIOUS/'artifacts/d435_collection/collection.json').read_text())['poses']
    candidates.sort(key=lambda p: sum((v-home[URDF_NAMES.index(n)])**2 for n,v in p['joints_rad'].items()))
    cad_ids = [model.geom(n).id for n in masses]
    hand_root = model.body('r_wrist_connector').id
    attached = set()
    for b in range(model.nbody):
        parent = b
        while parent > 0:
            if parent == hand_root: attached.add(b); break
            parent = int(model.body_parentid[parent])
    targets = [i for i in range(model.ngeom) if model.geom_bodyid[i] not in attached]
    reviewed = []
    for candidate in candidates:
        target = home.copy()
        for name, val in candidate['joints_rad'].items(): target[URDF_NAMES.index(name)] = val
        clearance, worst = .2, None
        for alpha in np.linspace(0,1,61):
            data.qpos[addresses] = home + alpha*(target-home)
            mujoco.mj_forward(model,data)
            for a in cad_ids:
                for b in targets:
                    dist = mujoco.mj_geomDistance(model,data,a,b,.2,None)
                    if dist < clearance:
                        clearance = float(dist)
                        worst = dict(alpha=float(alpha), part=model.geom(a).name,
                                     robot_geom=model.geom(b).name, body=model.body(model.geom_bodyid[b]).name)
        reviewed.append(dict(id=candidate['id'], clearance_m=clearance, worst=worst))
        if clearance >= .005:
            selected = dict(candidate, q_sdk=target.tolist()); break
    else:
        selected = None
    report = dict(kind='SIMULATION_SCENE_PREPARATION', scene=str(scene), home_q=home.tolist(),
                  home_source=home_source, vendor_home_verified=False,
                  masses_kg=masses, density_assumption_kg_m3=1240., paper_adhesive_assumption_m=.0002,
                  selected=selected, reviewed=reviewed, K=k.tolist(), board_spec=spec,
                  joint_names=list(URDF_NAMES), joint_limit_ranges=model.jnt_range[joint_ids].tolist(),
                  model_sha256=hashlib.sha256(scene.read_bytes()).hexdigest(),
                  collision_scope='CAD convex-hull distance against non-attached robot/floor; no full self-collision validation',
                  model_limitations=['Fixed pelvis approximates hoist; no strap/swing dynamics',
                      'Serial PJS actuators; no physical parallel-link actuator mapping',
                      'Full solid PLA mass assumption, actual printed mass unknown',
                      'Robot self contacts disabled by source model; no full collision pass'])
    (out/'scene_manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(selected=None if selected is None else selected['id'],
                         masses_kg=masses, reviewed=reviewed),indent=2))


if __name__ == '__main__': main()
