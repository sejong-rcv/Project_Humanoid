"""Replay the saved shoulder failure through the complete hybrid acceptance path."""
import json
from dataclasses import asdict
from pathlib import Path
import time

import jax
import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.hybrid_approach import HybridPalmApproach
from igris_pyroki.palm_facing import solve_ground_aligned_facing_palms
from igris_pyroki.solver import BimanualIK
from igris_pyroki.wrist_orientation import WristAxisAlignmentIK, WristOrientationIK


def main():
    folder = Path('artifacts/shoulder_probe_2026-09-10')
    source = json.loads((folder/'lowstate.json').read_text())
    baseline = json.loads((folder/'iterations.json').read_text())
    gpu = jax.devices('gpu')[0]
    jax.config.update('jax_default_device', jax.devices('cpu')[0])
    ground, wrist, ik = WristAxisAlignmentIK(), WristOrientationIK(), BimanualIK()
    facing = solve_ground_aligned_facing_palms(ground, wrist,
        RobotConfiguration(source['captured_q']), source['imu_wxyz'],
        elbow_pitch_rad=np.radians(baseline['elbows_deg']))
    assert facing.success
    start = RobotConfiguration(baseline['start_q'])
    ik.warmup(start)
    planner = HybridPalmApproach(ik, candidate_count=16, max_iterations=16,
                                 deadline_s=30, device=gpu)
    planner.warmup()
    rows = []
    for iteration in range(-1, 3):
        planner.deadline_s = 30 if iteration == -1 else 2
        ik.reset(start)
        begin = time.perf_counter()
        route = planner.solve(facing, approach_ratio=baseline['failed_ratio'], start_configuration=start)
        elapsed = time.perf_counter()-begin
        assert route.success and route.mode == 'detour'
        assert route.min_collision_distance_m >= .005
        if iteration >= 0:
            assert elapsed < 2
        rows.append(dict(iteration=iteration, elapsed_s=elapsed, mode=route.mode,
            clearance_m=route.min_collision_distance_m, offset_m=route.elbow_outward_offset_m,
            motion_rad=route.total_arm_motion_rad, timing=asdict(route.timing),
            q_sdk=route.configuration.q_sdk.tolist()))
        print({k:v for k,v in rows[-1].items() if k != 'q_sdk'}, flush=True)
    output = folder/'deadline16.json'
    output.write_text(json.dumps(dict(hardware_commands=False, source=str(folder/'lowstate.json'),
        baseline=str(folder/'iterations.json'), candidates=16, max_iterations=16,
        rows=rows), indent=2)+'\n')
    print('PASS', output, flush=True)


if __name__ == '__main__':
    main()
