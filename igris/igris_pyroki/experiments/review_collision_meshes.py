"""Offline saved-pose collision editor. No SDK/DDS connections or publishers."""
import argparse
import json
from pathlib import Path
import time

from igris_pyroki.collision_editor import CollisionEnvelope
from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.gui.real_palm_align import RealPalmAlignmentViewer
from igris_pyroki.gui.collision_review import MeshCoverageOverlay
from igris_pyroki.robot.state_monitor import LowStateSnapshot
from igris_pyroki.solver import BimanualIK
from igris_pyroki.wrist_orientation import WristAxisAlignmentIK, WristOrientationIK


class OfflinePoseMonitor:
    """Clock-zero replay fixture, explicitly not live telemetry."""
    def __init__(self, q):
        self.q = q
    def latest_lowstate(self):
        return LowStateSnapshot(self.q, 0., imu_wxyz=[1, 0, 0, 0])
    def close(self):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=Path('artifacts/collision_refit_2026-09-10'))
    parser.add_argument('--port', type=int, default=8094)
    args = parser.parse_args()
    report = json.loads((args.directory/'report.json').read_text())
    poses = report['poses']
    envelopes = {name: CollisionEnvelope.load_json(args.directory/f'{name}.json') for name in report['models']}
    initial = 'side_focused'
    monitor = OfflinePoseMonitor(poses['old_approach_final'])
    ground, wrist, ik = WristAxisAlignmentIK(), WristOrientationIK(), BimanualIK()
    ik.replace_collision_spheres(envelopes[initial].to_pyroki())
    viewer = RealPalmAlignmentViewer(ground, wrist, ik, monitor, port=args.port, clock=lambda: 0.,
        collision_envelope=envelopes[initial], view_mode='collision_editor',
        collision_output_path=args.directory/f'edited_{initial}.json')
    @viewer.server.on_client_connect
    def focus_upper_body(client):
        client.camera.position = (.95, .85, 1.35)
        client.camera.look_at = (.08, 0., 1.05)
        client.camera.up_direction = (0., 0., 1.)
    viewer.server.gui.add_markdown('## OFFLINE collision review\nSaved joint poses · upright link frame · **no live IMU, no DDS, no LowCmd**. '
        'Candidates are not installed in the planning GUI. Save JSON writes only `edited_<candidate>.json`.')
    model_control = viewer.server.gui.add_dropdown('Candidate model', tuple(envelopes), initial_value=initial)
    pose_control = viewer.server.gui.add_dropdown('Saved joint pose', tuple(poses), initial_value='old_approach_final')
    clearance = viewer.server.gui.add_text('Applied model clearance', 'waiting', disabled=True)
    overlay = MeshCoverageOverlay(viewer)
    viewer._refresh_collision_editor_selection(preferred_link='torso')
    selected = initial
    last_model = None
    print(f'OFFLINE REVIEW http://localhost:{args.port} | no SDK/DDS transport', flush=True)
    try:
        while not viewer._closed:
            label = str(model_control.value)
            if label != selected:
                with viewer._collision_editor_lock:
                    viewer.collision_envelope = envelopes[label]
                    viewer.collision_output_path = (args.directory/f'edited_{label}.json').resolve()
                    viewer._rebuild_collision_sphere_handles()
                    viewer._refresh_collision_editor_selection(preferred_link='torso')
                    viewer._apply_collision_envelope()
                selected = label
            monitor.q = poses[str(pose_control.value)]
            viewer.tick()
            q = RobotConfiguration(monitor.q)
            overlay.refresh(q)
            key = (str(pose_control.value), json.dumps(ik.collision_spheres, sort_keys=True))
            if key != last_model:
                value = ik.minimum_self_collision_distance(q)
                clearance.value = f'{value*1000:.2f} mm | {"BLOCKED" if value < .005 else "clear"} | active model, not pending edits'
                last_model = key
            time.sleep(.1)
    finally:
        viewer.close()


if __name__ == '__main__':
    main()
