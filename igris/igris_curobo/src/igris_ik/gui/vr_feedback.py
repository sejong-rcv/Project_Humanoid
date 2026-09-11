"""Read-only robot/target feedback for the existing Vuer WebXR publisher.

All geometry is in pelvis coordinates, metres, wxyz. This socket cannot command
the robot. CPU FK and visualization run outside the IK and command threads.
"""
import json
from pathlib import Path
import shutil
import struct
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import yaml
import zmq

from igris_ik.assets import (HAND_TOOL_FRAMES, PACKAGE_PREFIX, freeze_hand_joints,
                             load_visual_urdf, urdf_configuration)
from igris_ik.configuration import RobotConfiguration
from igris_ik.constants import URDF_JOINT_NAMES, UPPER_BODY_SDK_INDICES
from igris_ik.gui.realtime_benchmark import _LatestRenderWorker
from igris_ik.model import model_yaml, source_urdf
from igris_ik.vendor_limits import coupled_halfspaces


def export_assets(directory):
    """Serve only this generated description directory, not the source workspace."""
    directory = Path(directory).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    source = source_urdf()
    tree = ET.parse(source)
    freeze_hand_joints(tree.getroot())
    # Display copy only: opaque surfaces make measured posture legible in the headset.
    for link in tree.findall('link'):
        for visual in link.findall('visual'):
            material = visual.find('material')
            if material is None:
                material = ET.SubElement(visual, 'material')
            color = material.find('color')
            if color is None:
                color = ET.SubElement(material, 'color')
            color.set('rgba', '0.18 0.22 0.28 1' if 'hand' in link.get('name') else '0.72 0.78 0.84 1')
    for mesh in tree.findall('.//mesh'):
        relative = mesh.get('filename').removeprefix(PACKAGE_PREFIX)
        path = source.parent.parent / relative
        target = directory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        mesh.set('filename', relative)  # URDFLoader resolves relative to /workspace/robot.urdf.
    tree.write(directory / 'robot.urdf', encoding='utf-8', xml_declaration=True)


def pose_dict(transform):
    return dict(position=transform[:3, 3].tolist(),
                wxyz=Rotation.from_matrix(transform[:3, :3]).as_quat()[[3, 0, 1, 2]].tolist())


def pose_matrix(pose):
    result = np.eye(4)
    result[:3, 3] = pose['position']
    result[:3, :3] = Rotation.from_quat(np.asarray(pose['wxyz'])[[1, 2, 3, 0]]).as_matrix()
    return result


def simulator_guide(spec):
    """Latest complete native recorder row; never simulate or write physics state."""
    with Path(spec['physics_path']).open('rb') as stream:
        nq, nv = struct.unpack('ii', stream.read(8))
        width = 2 + nq + nv + 7
        size = stream.seek(0, 2)
        count = (size - 8) // (8 * width)
        if count < 1:
            return None
        stream.seek(8 + (count - 1) * 8 * width)
        row = np.frombuffer(stream.read(8 * width), np.float64)
    if (nq, nv) != tuple(spec['nq_nv']) or not np.isfinite(row).all():
        raise ValueError('guide recorder does not match the exported scene')
    q = row[2:2 + nq]
    transforms = []
    for key in ('base_qposadr', 'box_qposadr'):
        value = q[spec[key]:spec[key] + 7]
        transforms.append(pose_matrix(dict(position=value[:3], wxyz=value[3:])))
    box = np.linalg.inv(transforms[0]) @ transforms[1]
    return dict(t_wall=float(row[0]), box=pose_dict(box), size=spec['size'],
                poses={side: pose_dict(box @ pose_matrix(pose))
                       for side, pose in spec['poses_in_box'].items()},
                label='SIM contact guide (no squeeze preload)')


class FeedbackGeometry:
    def __init__(self, buffer_m=.005, joint_limits=None):
        self.urdf = load_visual_urdf()
        self.buffer_m = buffer_m
        if joint_limits is None:
            joints = self.urdf.joint_map
            joint_limits = ([joints[n].limit.lower for n in URDF_JOINT_NAMES],
                            [joints[n].limit.upper for n in URDF_JOINT_NAMES])
        self.lower, self.upper = np.asarray(joint_limits)
        self.limit_a, self.limit_b = coupled_halfspaces(list(URDF_JOINT_NAMES))
        k = yaml.safe_load(model_yaml().read_text())['kinematics']
        self.spheres = {name: np.array([v['center'] + [v['radius']] for v in values])
                        for name, values in k['collision_spheres'].items()}
        names = k['collision_link_names']
        self.pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]
                      if b not in k['self_collision_ignore'].get(a, [])
                      and a not in k['self_collision_ignore'].get(b, [])]

    def fk(self, q):
        self.urdf.update_cfg(urdf_configuration(self.urdf, RobotConfiguration.from_sdk(q)))
        return {side: pose_dict(self.urdf.get_transform(link, 'base_link'))
                for side, link in zip(('left', 'right'), HAND_TOOL_FRAMES)}

    def clearance(self):
        """Sphere proxy clearance at the last FK, including the configured pair buffer."""
        spheres = {}
        for name, s in self.spheres.items():
            transform = self.urdf.get_transform(name, 'base_link')
            spheres[name] = (s[:, :3] @ transform[:3, :3].T + transform[:3, 3], s[:, 3])
        closest = None
        for a, b in self.pairs:
            pa, ra = spheres[a]; pb, rb = spheres[b]
            gap = np.linalg.norm(pa[:, None] - pb[None], axis=2) - ra[:, None] - rb[None]
            i, j = np.unravel_index(gap.argmin(), gap.shape)
            margin = float(gap[i, j] - 2 * self.buffer_m)
            if closest is None or margin < closest['margin_m']:
                closest = dict(pair=[a, b], margin_m=margin,
                               centers=[pa[i].tolist(), pb[j].tolist()])
        return closest

    def packet(self, state, q_ik, q_cmd, status, requested, accepted, progress):
        offsets = np.zeros(31) if state.joint_offsets is None else state.joint_offsets
        actual = self.fk(state.q + offsets)
        # Match the hold checker: WALK_LOW/neck joints come from current measurements.
        command_q, solved_q = state.q.copy(), state.q.copy()
        command_q[UPPER_BODY_SDK_INDICES] = q_cmd[UPPER_BODY_SDK_INDICES]
        solved_q[UPPER_BODY_SDK_INDICES] = q_ik[UPPER_BODY_SDK_INDICES]
        command = self.fk(command_q + offsets)
        solved = self.fk(solved_q + offsets)
        clearance = self.clearance()
        targets = lambda value: {} if value is None else {
            side: dict(position=getattr(value, side).position.tolist(),
                       wxyz=getattr(value, side).wxyz.tolist()) for side in ('left', 'right')}
        request = targets(requested)
        errors = {side: float(np.linalg.norm(np.array(request[side]['position']) - actual[side]['position']))
                  for side in request}
        orientation_errors = {side: float((Rotation.from_matrix(pose_matrix(request[side])[:3, :3]).inv() *
                                           Rotation.from_matrix(pose_matrix(actual[side])[:3, :3])).magnitude())
                              for side in request}
        indices = UPPER_BODY_SDK_INDICES
        distances = np.minimum(q_ik - self.lower, self.upper - q_ik)
        j = int(indices[np.argmin(distances[indices])])
        limit = dict(joints=[URDF_JOINT_NAMES[j]], margin_rad=float(distances[j]))
        polygon = self.limit_b - self.limit_a @ q_ik
        j = int(polygon.argmin())
        if polygon[j] < limit['margin_rad']:
            limit = dict(joints=[n for n, a in zip(URDF_JOINT_NAMES, self.limit_a[j]) if a != 0],
                         margin_rad=float(polygon[j]))
        return dict(version=1, frame='robot_base', t_wall=time.time(), state_t_wall=state.t_wall,
                    offsets_t_wall=state.joint_offsets_t_wall,
                    joints=dict(zip(URDF_JOINT_NAMES, (state.q + offsets).tolist())),
                    mode=status['mode'], trip=status['last_trip'],
                    requested=request, accepted=targets(accepted), solved=solved,
                    command=command, actual=actual, request_error_m=errors,
                    request_orientation_error_rad=orientation_errors, joint_limit=limit,
                    clearance=clearance, progress=progress,
                    waist_actual_rad=float(state.q[0]), waist_command_rad=float(q_cmd[0]))


class VrFeedback:
    def __init__(self, endpoint, *, buffer_m=.005, joint_limits=None, guide_path=None, log_path=None):
        self.endpoint = endpoint
        self.geometry = FeedbackGeometry(buffer_m, joint_limits)
        self.guide = None if guide_path is None else json.loads(Path(guide_path).expanduser().read_text())
        self.socket = None
        self.log = None
        if log_path is not None:
            path = Path(log_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.log = path.open('a', buffering=1)
        self.worker = _LatestRenderWorker(self._send, max_hz=10.)

    def submit(self, monitor, requested, accepted, progress):
        state, q_ik, q_cmd, status = monitor.visual_feedback_state()
        if state is not None:
            self.worker.submit((state, q_ik, q_cmd, status, requested, accepted, dict(progress)))

    def _send(self, value):
        if self.socket is None:
            self.socket = zmq.Context.instance().socket(zmq.PUB)
            self.socket.setsockopt(zmq.LINGER, 0)
            self.socket.setsockopt(zmq.SNDHWM, 1)
            self.socket.bind(self.endpoint)
        packet = self.geometry.packet(*value)
        if self.guide is not None:
            packet['guide'] = simulator_guide(self.guide)
        if self.log is not None:
            self.log.write(json.dumps(packet, allow_nan=False) + '\n')
        self.socket.send_json(packet, flags=zmq.DONTWAIT)

    def close(self):
        try:
            self.worker.close()
        finally:
            if self.socket is not None:
                self.socket.close(0)
            if self.log is not None:
                self.log.close()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Export the current fixed-hand URDF for Vuer')
    parser.add_argument('directory')
    export_assets(parser.parse_args().directory)
