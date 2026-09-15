"""CPU full-body FK and the same buffered sphere pairs used by cuRobo."""
import threading

import numpy as np
from scipy.spatial.distance import cdist
import yaml

from igris_ik.assets import load_visual_urdf, urdf_configuration
from igris_ik.configuration import RobotConfiguration
from igris_ik.constants import DEFAULT_SELF_COLLISION_BUFFER_M, UPPER_BODY_SDK_INDICES, URDF_JOINT_NAMES
from igris_ik.model import model_yaml


class RobotGeometry:
    def __init__(self, buffer_m=DEFAULT_SELF_COLLISION_BUFFER_M):
        self.urdf = load_visual_urdf()
        self.buffer_m = buffer_m
        self._lock = threading.Lock()
        k = yaml.safe_load(model_yaml().read_text())['kinematics']
        self.spheres = {name: np.array([v['center'] + [v['radius']] for v in values])
                        for name, values in k['collision_spheres'].items()}
        # Reuse URDF edge transforms, composing each shared ancestor once. Asking
        # the scene graph for every root-to-link path repeats matrix-chain planning.
        parents = {joint.child: joint.parent for joint in self.urdf.joint_map.values()}
        seen = {'base_link'}
        self._fk_edges = []
        def visit(link):
            if link not in seen:
                parent = parents[link]
                visit(parent)
                self._fk_edges.append((parent, link))
                seen.add(link)
        for name in self.spheres:
            visit(name)
        names = k['collision_link_names']
        self.pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]
                      if b not in k['self_collision_ignore'].get(a, [])
                      and a not in k['self_collision_ignore'].get(b, [])]
        affected = {self.urdf.joint_map[URDF_JOINT_NAMES[i]].child for i in UPPER_BODY_SDK_INDICES}
        while True:
            children = {joint.child for joint in self.urdf.joint_map.values() if joint.parent in affected}
            if children <= affected:
                break
            affected |= children
        # The teleop controller owns upper-body joints. Leg-vs-pelvis/leg checks
        # belong to WALK_LOW; retain every upper-body-vs-leg/pelvis pair here.
        self.command_pairs = [(a, b) for a, b in self.pairs if a in affected or b in affected]

    def update(self, q):
        self.urdf.update_cfg(urdf_configuration(self.urdf, RobotConfiguration.from_sdk(q)))

    def clearance(self, *, collision_only=False, pairs=None):
        """Closest clearance, or only the first penetrating pair when collision_only."""
        spheres, boxes = {}, {}
        transforms = {'base_link': np.eye(4)}
        for parent, child in self._fk_edges:
            transforms[child] = transforms[parent] @ self.urdf.get_transform(child, parent)
        for name, s in self.spheres.items():
            transform = transforms[name]
            p = s[:, :3] @ transform[:3, :3].T + transform[:3, 3]
            radius = s[:, 3] + self.buffer_m
            spheres[name] = (p, radius)
            boxes[name] = ((p-radius[:, None]).min(axis=0), (p+radius[:, None]).max(axis=0))
        closest = None
        for a, b in self.pairs if pairs is None else pairs:
            lo_a, hi_a = boxes[a]; lo_b, hi_b = boxes[b]
            bound = float(np.maximum(lo_a-hi_b, lo_b-hi_a).max())
            if bound >= (0. if collision_only else closest['margin_m'] if closest else float('inf')):
                continue
            pa, ra = spheres[a]; pb, rb = spheres[b]
            if collision_only:
                # A penetrating sphere must overlap the other link's buffered AABB.
                # Cull only impossible contacts; retain every sphere for nearest-gap feedback.
                keep_a = ((pa+ra[:, None] >= lo_b) & (pa-ra[:, None] <= hi_b)).all(axis=1)
                keep_b = ((pb+rb[:, None] >= lo_a) & (pb-rb[:, None] <= hi_a)).all(axis=1)
                if not keep_a.any() or not keep_b.any():
                    continue
                pa, ra, pb, rb = pa[keep_a], ra[keep_a], pb[keep_b], rb[keep_b]
            # Compute the same distances in compiled code without an NxMx3 temporary.
            gap = cdist(pa, pb)
            gap -= ra[:, None]
            gap -= rb[None]
            i, j = np.unravel_index(gap.argmin(), gap.shape)
            margin = float(gap[i, j])
            if closest is None or margin < closest['margin_m']:
                closest = dict(pair=[a, b], margin_m=margin, centers=[pa[i].tolist(), pb[j].tolist()])
            if collision_only and margin < 0:
                return closest
        return None if collision_only else closest

    def command_guard(self, previous, candidate):
        """Return a stop reason, never modify arms to compensate for waist rotation.

        Inputs are full physical output angles (motor q + measured offsets).
        ponytail: sampled corridor at <= 0.01 rad; no continuous collision proof.
        """
        with self._lock:
            delta = candidate-previous
            steps = max(1, int(np.ceil(np.max(np.abs(delta[UPPER_BODY_SDK_INDICES]))/.01)))
            samples = [1.] if np.max(np.abs(delta)) < 1e-12 else np.linspace(0., 1., steps+1)
            for alpha in samples:
                self.update(previous+alpha*delta)
                closest = self.clearance(collision_only=True, pairs=self.command_pairs)
                if closest is not None and closest['margin_m'] < 0:
                    return 'full_body_collision'
        return None
