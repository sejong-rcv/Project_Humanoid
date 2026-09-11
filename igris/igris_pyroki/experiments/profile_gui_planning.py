"""Matched frozen-input GUI/worker contention probe; no DDS or commands."""
import argparse
import cProfile
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import jax
import numpy as np

from igris_pyroki.gui.real_palm_align import RealPalmAlignmentViewer, _BackgroundApproachAnchor
from igris_pyroki.robot import LowStateSnapshot
from igris_pyroki.solver import BimanualIK
from igris_pyroki.wrist_orientation import WristAxisAlignmentIK, WristOrientationIK


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--compare-render', action='store_true',
                        help='A/B unchanged and cached rendering in one process, without cProfile')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    jax.config.update('jax_default_device', jax.devices('cpu')[0])
    data = json.loads(Path('artifacts/mujoco_palm_campaign_2026-09-08/mujoco-elbow-75-approach80-plan.json').read_text())
    state = LowStateSnapshot(data['captured_q'], 1.0, imu_wxyz=[1, 0, 0, 0])
    monitor = SimpleNamespace(latest_lowstate=lambda: state, close=lambda: None)
    ground, wrist, ik = WristAxisAlignmentIK(), WristOrientationIK(), BimanualIK()
    viewer = RealPalmAlignmentViewer(ground, wrist, ik, monitor, port=0,
        clock=lambda: 1.0, view_mode='alignment', enable_background_planning=True,
        approach_backend='hybrid', detour_candidate_count=16,
        approach_planning_deadline_s=30.0)
    planner = viewer.approach_planner
    records, gui_records, trials = [], [], []
    profile = cProfile.Profile()
    original_solve = planner._solve_route
    def solve(anchor, start, ratio):
        begin, cpu = time.perf_counter(), time.thread_time()
        if not args.compare_render:
            profile.enable()
        try:
            route = original_solve(anchor, start, ratio)
        finally:
            if not args.compare_render:
                profile.disable()
        records.append(dict(begin=begin, end=time.perf_counter(), cpu_s=time.thread_time()-cpu,
            ratio=ratio, inner_s=route.timing.total_s, mode=route.mode,
            success=route.success, clearance=route.min_collision_distance_m,
            q=route.configuration.q_sdk.tolist()))
        return route
    planner._solve_route = solve
    original_twist = viewer._refresh_twist
    for name in ('_refresh_twist', '_refresh_approach'):
        original = getattr(viewer, name)
        def timed(*a, _fn=original, _name=name, **kw):
            begin = time.perf_counter()
            result = _fn(*a, **kw)
            gui_records.append(dict(name=_name, elapsed_s=time.perf_counter()-begin))
            return result
        setattr(viewer, name, timed)
    timed_twist = viewer._refresh_twist
    cached_render = viewer._update_robot_configuration
    try:
        viewer.left_elbow_seed_deg.value = -69
        viewer.right_elbow_seed_deg.value = -73
        viewer.approach_ratio.value = 20
        viewer.palm_rotation_deg.value = 9
        viewer.tick()
        # Finish initial warmup and asynchronous control callbacks before trials.
        while planner.snapshot().planning:
            viewer.tick()
            time.sleep(.01)
        viewer.tick()
        facing = viewer.last_facing_solution
        assert facing.success, facing.reasons
        for repeat in range(args.repeats):
            modes = ('legacy_gui', 'gui') if args.compare_render else ('idle', 'gui', 'no_twist')
            for mode in (modes if repeat%2 == 0 else tuple(reversed(modes))):
                records.clear(); gui_records.clear()
                viewer._update_robot_configuration = (
                    (lambda robot, q: robot.update_cfg(q)) if mode == 'legacy_gui' else cached_render)
                viewer._refresh_twist = (lambda: None) if mode == 'no_twist' else timed_twist
                planner.rebuild(_BackgroundApproachAnchor(facing, ik.collision_spheres),
                                initial_configuration=facing.configuration, requested_ratio=.20)
                begin = time.perf_counter()
                ticks = []
                while planner.snapshot().planning:
                    tick_start = time.perf_counter()
                    if mode != 'idle':
                        viewer.tick()
                    ticks.append(time.perf_counter()-tick_start)
                    time.sleep(max(.001, 1/30-(time.perf_counter()-tick_start)))
                    if time.perf_counter()-begin > 45:
                        raise TimeoutError('probe exceeded 45 seconds')
                snap = planner.snapshot()
                row = dict(mode=mode, repeat=repeat, wall_s=snap.planning_elapsed_s,
                    route_wall_s=sum(r['end']-r['begin'] for r in records),
                    route_cpu_s=sum(r['cpu_s'] for r in records),
                    inner_s=sum(r['inner_s'] for r in records),
                    ticks=len(ticks), max_tick_s=max(ticks),
                    gui_timings={n: sum(r['elapsed_s'] for r in gui_records if r['name']==n)
                                 for n in ('_refresh_twist','_refresh_approach')},
                    safe_max=snap.safe_max_ratio, error=snap.last_error,
                    routes=list(records))
                trials.append(row)
                print({k:v for k,v in row.items() if k!='routes'}, flush=True)
        if args.compare_render:
            baseline = trials[0]['routes']
            for trial in trials:
                assert len(trial['routes']) == len(baseline)
                for ref, observed in zip(baseline, trial['routes']):
                    assert (ref['mode'], ref['success'], ref['ratio']) == (observed['mode'], observed['success'], observed['ratio'])
                    np.testing.assert_allclose(ref['q'], observed['q'], atol=1e-7, rtol=0)
        else:
            profile.dump_stats(str(args.output/'worker.prof'))
        (args.output/'results.json').write_text(json.dumps(dict(
            hardware_commands=False, dds=False, hashseed=os.environ.get('PYTHONHASHSEED'),
            spheres=sum(len(v['centers']) for v in ik.collision_spheres.values()),
            compare_render=args.compare_render,
            candidates=16, trials=trials), indent=2)+'\n')
    finally:
        viewer._refresh_twist = original_twist
        viewer.close()


if __name__ == '__main__':
    main()
