"""Read-only robot/target feedback for the existing Vuer WebXR publisher.

All geometry is in pelvis coordinates, metres, wxyz. This socket cannot command
the robot. CPU FK and visualization run outside the IK and command threads.
"""
import json
from concurrent.futures import Future
from pathlib import Path
import shutil
import struct
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import zmq

from igris_ik.assets import HAND_TOOL_FRAMES, PACKAGE_PREFIX, freeze_hand_joints
from igris_ik.constants import DEFAULT_SELF_COLLISION_BUFFER_M, URDF_JOINT_NAMES, UPPER_BODY_SDK_INDICES
from igris_ik.gui.realtime_benchmark import _LatestRenderWorker
from igris_ik.model import source_urdf
from igris_ik.vendor_limits import coupled_halfspaces
from igris_ik.robot_geometry import RobotGeometry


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


class FeedbackGeometry(RobotGeometry):
    def __init__(self, buffer_m=DEFAULT_SELF_COLLISION_BUFFER_M, joint_limits=None):
        super().__init__(buffer_m)
        if joint_limits is None:
            joints = self.urdf.joint_map
            joint_limits = ([joints[n].limit.lower for n in URDF_JOINT_NAMES],
                            [joints[n].limit.upper for n in URDF_JOINT_NAMES])
        self.lower, self.upper = np.asarray(joint_limits)
        self.limit_a, self.limit_b = coupled_halfspaces(list(URDF_JOINT_NAMES))
    def fk(self, q):
        self.update(q)
        return {side: pose_dict(self.urdf.get_transform(link, 'base_link'))
                for side, link in zip(('left', 'right'), HAND_TOOL_FRAMES)}

    def packet(self, state, q_ik, q_cmd, status, requested, accepted, progress, target_frame="base_link"):
        offsets = np.zeros(31) if state.joint_offsets is None else state.joint_offsets
        actual = self.fk(state.q + offsets)
        target_transform = (self.urdf.get_transform("torso", "base_link").copy()
                            if target_frame == "torso" else np.eye(4))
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
        def display_targets(value):
            return {side: pose_dict(target_transform @ pose_matrix(pose))
                    for side, pose in targets(value).items()}
        request = display_targets(requested)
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
        return dict(version=1, frame='robot_base', target_frame=target_frame, t_wall=time.time(), state_t_wall=state.t_wall,
                    offsets_t_wall=state.joint_offsets_t_wall,
                    joints=dict(zip(URDF_JOINT_NAMES, (state.q + offsets).tolist())),
                    mode=status['mode'], trip=status['last_trip'],
                    requested=request, accepted=display_targets(accepted), solved=solved,
                    command=command, actual=actual, request_error_m=errors,
                    request_orientation_error_rad=orientation_errors, joint_limit=limit,
                    clearance=clearance, progress=progress,
                    waist_actual_rad=float(state.q[0]), waist_command_rad=float(q_cmd[0]))


class VrFeedback:
    def __init__(self, endpoint, *, buffer_m=DEFAULT_SELF_COLLISION_BUFFER_M, joint_limits=None, guide_path=None, log_path=None, target_frame="base_link"):
        self.endpoint = endpoint
        self.geometry = FeedbackGeometry(buffer_m, joint_limits)
        self.target_frame = target_frame
        self.guide = None if guide_path is None else json.loads(Path(guide_path).expanduser().read_text())
        self.socket = None
        self.log = None
        if log_path is not None:
            path = Path(log_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.log = path.open('a', buffering=1)
        self._ready = Future()
        self.worker = _LatestRenderWorker(self._send, max_hz=10.)
        # Bind on the socket's worker thread, before the caller starts control.
        self.worker.submit(())  # Empty tuple requests startup; None means idle to the worker.
        try:
            self._ready.result(timeout=5.)
        except BaseException:
            self.close()
            raise

    def submit(self, monitor, requested, accepted, progress):
        state, q_ik, q_cmd, status = monitor.visual_feedback_state()
        if state is not None:
            self.worker.submit((state, q_ik, q_cmd, status, requested, accepted, dict(progress), self.target_frame))

    def _send(self, value):
        if not value:
            try:
                self.socket = zmq.Context.instance().socket(zmq.PUB)
                self.socket.setsockopt(zmq.LINGER, 0)
                self.socket.setsockopt(zmq.SNDHWM, 1)
                self.socket.bind(self.endpoint)
            except zmq.ZMQError as error:
                self._ready.set_exception(RuntimeError(
                    f'VR feedback cannot bind {self.endpoint}: {error}. '
                    'If occupied, stop the previous VR process before restarting.'))
            else:
                self._ready.set_result(None)
            return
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
