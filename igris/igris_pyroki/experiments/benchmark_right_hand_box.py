"""Synthetic 90 Hz right-hand input -> checked object IK; no DDS or hardware."""
import argparse
import json
import math
from pathlib import Path
import threading
import time
import numpy as np
import jax
from igris_pyroki.collision_editor import CollisionEnvelope
from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.solver import BimanualIK
from igris_pyroki.geometry import Pose
from igris_pyroki.palm_facing import palm_center_poses
from igris_pyroki.palm_alignment import _quaternion_from_matrix
from igris_pyroki._rigid import rotate_vector
from igris_pyroki.right_hand_teleop import (create_right_hand_preview, LatestHandInput, HandInput)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duration', type=float, default=10.)
    parser.add_argument('--output', type=Path, default=Path('artifacts/right_hand_teleop/benchmark.json'))
    args = parser.parse_args()
    jax.config.update('jax_default_device',jax.devices('cpu')[0])
    directory = Path('artifacts/collision_refit_2026-09-10')
    specs = json.loads((directory/'minimal_primitives.json').read_text())['links']
    start = RobotConfiguration(json.loads((directory/'report.json').read_text())['poses']['facing'])
    ik = BimanualIK()
    ik.replace_collision_spheres(CollisionEnvelope.load_json(directory/'baseline.json').to_pyroki())
    ik.replace_collision_primitives(specs)
    palms = palm_center_poses(ik.forward(start))
    y = palms.left.position-palms.right.position
    gap = np.linalg.norm(y); y /= gap
    up = rotate_vector(ik.forward_upper_body(start).torso.wxyz,[0,0,1])
    z = up-np.dot(up,y)*y; z /= np.linalg.norm(z)
    rotation = _quaternion_from_matrix(np.column_stack((np.cross(y,z),y,z)))
    begin = time.monotonic()
    preview = create_right_hand_preview(ik,start,specs,[.25,gap,.12],rotation)
    warmup = time.monotonic()-begin
    mailbox = LatestHandInput()
    epoch = time.monotonic()
    origin = Pose([0,0,0],[1,0,0,0])
    mailbox.put(HandInput('synthetic',0,epoch,pose=origin))
    preview.capture(mailbox.latest())
    stop = threading.Event()
    def produce():
        i = 1
        while not stop.is_set():
            stamp = time.monotonic()
            t = stamp-epoch
            # Continuous start, 2 cm input excursions / 5 deg wrist rotation.
            p = [.02*math.sin(t),.02*math.sin(.7*t),.02*math.sin(.5*t)]
            angle = math.radians(5)*math.sin(.8*t)
            hand = Pose(p,[math.cos(angle/2),0,math.sin(angle/2),0])
            mailbox.put(HandInput('synthetic',i,stamp,pose=hand))
            i += 1
            stop.wait(max(0.,epoch+i/90-time.monotonic()))
    thread = threading.Thread(target=produce,daemon=True)
    thread.start()
    rows=[]
    try:
        while time.monotonic()-epoch < args.duration:
            tick = time.monotonic()
            r = preview.step(mailbox.latest())
            rows.append(dict(sequence=r.sequence, accepted=r.accepted,reasons=r.reasons,
                solve_ms=1000*r.solve_s, input_to_checked_ms=1000*r.input_age_s,
                fixed_unchanged=bool(np.array_equal(r.configuration.q_sdk[:15],start.q_sdk[:15])
                                    and np.array_equal(r.configuration.q_sdk[29:],start.q_sdk[29:])),
                object_position=r.object_pose.position.tolist()))
            stop.wait(max(0,1/30-(time.monotonic()-tick)))
    finally:
        stop.set(); thread.join()
    elapsed = time.monotonic()-epoch
    active = [r for r in rows if r['accepted'] or r['solve_ms'] > 1]
    report = dict(synthetic_input=True,hardware_commands=False, warmup_s=warmup,
        duration_s=elapsed,input_received=mailbox.received,steps=len(rows),
        accepted=sum(r['accepted'] for r in rows),
        accepted_hz=sum(r['accepted'] for r in rows)/elapsed,
        solve_ms_percentiles=dict(zip(('p50','p95','max'),np.percentile([r['solve_ms'] for r in active],[50,95,100]).tolist())),
        input_to_checked_ms_percentiles=dict(zip(('p50','p95','max'),np.percentile([r['input_to_checked_ms'] for r in active],[50,95,100]).tolist())),
        fixed_joints_unchanged=all(r['fixed_unchanged'] for r in rows), rows=rows,
        limitations=['not measured from TOW3 sensor','excludes browser presentation latency','nominal collision proxies only'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))


if __name__ == '__main__':
    main()
