"""Seven explicit capsule proxies and their signed-distance Jacobians.

These are deliberately approximate, not a mesh-enclosing collision model.
MuJoCo is used only for geometry/FK; no simulation step is executed.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


def load_capsule_model(path):
    """Add torso, upper-arm, forearm and hand capsules to a torso MJCF."""
    path = Path(path).resolve()
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    root = ET.parse(path).getroot()
    # Resolve relative assets before loading the modified XML from a string.
    compiler = root.find('compiler')
    for asset in root.findall('asset/*'):
        file = asset.get('file')
        if file and not Path(file).is_absolute():
            directory = compiler.get('meshdir' if asset.tag == 'mesh' else 'texturedir', '')
            asset.set('file', str((path.parent/directory/file).resolve()))
    bodies = {b.get('name'): b for b in root.iter('body')}
    if model.body('torso').parentid[0] != 0:
        raise ValueError('expected torso as the root body')
    proxies = []

    def add(name, body, a, b, radius):
        ET.SubElement(bodies[body], 'geom', name='qp_'+name, type='capsule',
                      fromto=' '.join(map(str, np.r_[a, b])), size=str(radius),
                      contype='0', conaffinity='0', mass='0', group='3',
                      rgba='.15 .7 .95 .24')
        proxies.append(dict(name=name, body=body, a=list(a), b=list(b), radius_m=radius))

    # Dimensions informed by the configured torso sphere AABB, including its top.
    # A capsule is still not a certified enclosing fit of those source spheres.
    add('torso', 'torso', [0, 0, .025], [0, 0, .27], .125)
    for side, ee in [('l', 'end_effector_left'), ('r', 'end_effector_right')]:
        def local(body, other):
            i = model.body(body).id
            return data.xmat[i].reshape(3, 3).T@(data.xpos[model.body(other).id]-data.xpos[i])

        body = side+'_upper_arm'
        end = local(body, side+'_elbow_bracket')
        add(side+'_upper', body, .20*end, end, .045)
        body = side+'_forearm'
        end = local(body, side+'_wrist_connector')
        add(side+'_forearm', body, -.10*end, .95*end, .045)
        body = side+'_hand_root'
        end = local(body, ee)
        add(side+'_hand', body, .10*end, end, .055)
    result = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    return result, proxies


class CapsuleGeometry:
    def __init__(self, model, proxies):
        self.model = model
        self.proxies = proxies
        names = [p['name'] for p in proxies]
        # Adjacent same-arm capsules intentionally overlap at physical joints.
        self.pair_names = [('torso', n) for n in names if n != 'torso']
        self.pair_names += [(a, b) for a in names for b in names
                            if a.startswith('l_') and b.startswith('r_')]
        self.pair_names += [(s+'_upper', s+'_hand') for s in ('l', 'r')]
        self.pairs = [(model.geom('qp_'+a).id, model.geom('qp_'+b).id)
                      for a, b in self.pair_names]

    def distances(self, data):
        witness = np.empty(6)
        return np.array([mujoco.mj_geomDistance(self.model, data, a, b, 10., witness)
                         for a, b in self.pairs])

    def linearize(self, data, dof_indices):
        distance = np.empty(len(self.pairs))
        gradient = np.zeros((len(self.pairs), len(dof_indices)))
        witness = np.empty(6)
        ja = np.zeros((3, self.model.nv))
        jb = np.zeros_like(ja)
        for k, (a, b) in enumerate(self.pairs):
            distance[k] = mujoco.mj_geomDistance(self.model, data, a, b, 10., witness)
            if abs(distance[k]) < 1e-10:
                continue  # Seeds at or inside the safety margin are rejected.
            normal = (witness[3:]-witness[:3])/distance[k]
            mujoco.mj_jac(self.model, data, ja, None, witness[:3], int(self.model.geom_bodyid[a]))
            mujoco.mj_jac(self.model, data, jb, None, witness[3:], int(self.model.geom_bodyid[b]))
            gradient[k] = normal@(jb-ja)[:, dof_indices]
        return distance, gradient
