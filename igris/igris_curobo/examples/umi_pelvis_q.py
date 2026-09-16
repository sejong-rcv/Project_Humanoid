"""Offline UMI pelvis-target IK with a previously inferred waist yaw; no robot I/O.

Run in the cuRobo environment with PYTHONPATH=igris/igris_curobo/src.
Every frame is retained. These are kinematic visualization candidates, not commands.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from igris_ik import IKConfig
from igris_ik.assets import HAND_TOOL_FRAMES, load_visual_urdf, urdf_configuration
from igris_ik.configuration import RobotConfiguration
from igris_ik.constants import URDF_JOINT_NAMES
from igris_ik.geometry import Pose, UpperBodyTargets
from igris_ik.realtime.torso_arms import TorsoArmIK
from scipy.spatial.transform import Rotation


def transforms(poses):
    poses = np.asarray(poses)
    if poses.ndim != 2 or poses.shape[1] != 7 or not np.isfinite(poses).all():
        raise ValueError("Expected finite (N,7) xyz + xyzw poses")
    if not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, atol=1e-5):
        raise ValueError("Expected unit xyzw quaternions")
    result = np.tile(np.eye(4), (len(poses), 1, 1))
    result[:, :3, :3] = Rotation.from_quat(poses[:, 3:]).as_matrix()
    result[:, :3, 3] = poses[:, :3]
    return result


def torso_targets(pelvis_targets, pelvis_from_torso):
    local = np.linalg.inv(pelvis_from_torso) @ pelvis_targets
    np.testing.assert_allclose(pelvis_from_torso @ local, pelvis_targets, atol=1e-10)
    return UpperBodyTargets(
        **{
            side: Pose(
                matrix[:3, 3],
                Rotation.from_matrix(matrix[:3, :3]).as_quat()[[3, 0, 1, 2]],
            )
            for side, matrix in zip(("left", "right"), local, strict=True)
        }
    )


def scaled_poses(poses, scale):
    if not np.isfinite(scale) or not 0 < scale <= 1:
        raise ValueError("Position scale must be in (0,1]")
    result = np.array(poses, copy=True)
    result[..., :3] = result[0, :, :3] + scale * (result[..., :3] - result[0, :, :3])
    return result


def solve(args):
    source = np.load(args.poses, allow_pickle=False)
    yaw_recording = np.load(args.yaw_recording, allow_pickle=False)
    np.testing.assert_array_equal(source["frame_index"], yaw_recording["frame_index"])
    np.testing.assert_allclose(source["host_elapsed"], yaw_recording["source_t"], atol=1e-6)
    if str(source["frame"]) != "pelvis":
        raise ValueError("Targets must be expressed in pelvis coordinates")
    poses = np.stack([source[side] for side in ("left", "right")], axis=1)
    initial = json.loads(args.reference_pose.read_text())
    q0 = np.array([initial[name] for name in URDF_JOINT_NAMES])
    yaw = args.yaw_sign * np.asarray(yaw_recording["inferred_hmd_yaw_rad"], dtype=float)
    if yaw.shape != (len(poses),) or not np.isfinite(yaw).all():
        raise ValueError("Expected one finite inferred yaw per source frame")
    # Positive SDK waist_yaw turns right: the URDF joint axis is -Z.
    requested_waist = q0[0] - (yaw - yaw[0])
    waist = np.clip(requested_waist, *np.deg2rad(IKConfig().waist_limits_deg["waist_yaw"]))
    count = len(poses) if args.max_frames is None else min(args.max_frames, len(poses))
    args.output.mkdir(parents=True, exist_ok=False)
    config = IKConfig(
        control_dt_s=1 / 30,
        # Keep the previous arm branch when an unreachable target persists.
        recovery_after_frames=0,
        local_num_iters=80,
        null_space_weight={**IKConfig().null_space_weight, "arm": 0.016},
        rest_weight=5 / 64,
        local_acceleration_weight=0.001 / 64,
        local_joint_limit_weight=100000.0,
        self_collision_cost_margin_m=0.001,
        hand_axes_weight=(1, 1, 1, 0.5, 0.5, 0.5),
    )
    ik = TorsoArmIK(config)
    ik.lock_to(q0, joint_offsets=np.zeros(31))
    ik.warmup(q0)
    urdf = load_visual_urdf()
    if args.compare_scales:
        comparisons = []
        sample_indices = np.unique(np.linspace(0, len(poses) - 1, 101).astype(int))
        for scale in args.compare_scales:
            sample = scaled_poses(poses, scale)
            sample = np.stack([transforms(sample[:, j]) for j in range(2)], axis=1)
            successes, costs = [], []
            for index in sample_indices:
                seed = q0.copy()
                seed[0] = waist[index]
                urdf.update_cfg(urdf_configuration(urdf, RobotConfiguration.from_sdk(seed)))
                goal = torso_targets(sample[index], urdf.get_transform("torso", "pelvis"))
                ik.reset()
                result = ik.solve(seed, goal)
                successes.append(result.success)
                costs.append(
                    result.diagnostics.max_hand_position_error_m / config.max_hand_position_error_m
                    + result.diagnostics.max_hand_orientation_error_rad
                    / config.max_hand_orientation_error_rad
                )
            comparisons.append(
                dict(
                    scale=scale,
                    sampled_frames=len(sample_indices),
                    passed=int(sum(successes)),
                    median_normalized_pose_error=float(np.median(costs)),
                )
            )
            print("SCALE " + json.dumps(comparisons[-1]), flush=True)
        best = max(
            comparisons, key=lambda row: (row["passed"], -row["median_normalized_pose_error"], row["scale"])
        )
        args.position_scale = best["scale"]
        (args.output / "scale_comparison.json").write_text(
            json.dumps(
                dict(
                    sampling="101 evenly spaced frames for choosing scale; selected scale is then checked on every frame",
                    frames=sample_indices.tolist(),
                    candidates=comparisons,
                    selected=args.position_scale,
                ),
                indent=2,
            )
            + "\n"
        )
    poses = scaled_poses(poses, args.position_scale)
    matrices = np.stack([transforms(poses[:, j]) for j in range(2)], axis=1)
    ik.reset()
    q = q0.copy()
    q_rows, fk_rows, position_rows, rotation_rows, successes, reasons = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    start = time.monotonic()
    with (args.output / "frames.jsonl").open("w", buffering=1) as log:
        for index in range(count):
            q[0] = waist[index]
            urdf.update_cfg(urdf_configuration(urdf, RobotConfiguration.from_sdk(q)))
            goal = torso_targets(matrices[index], urdf.get_transform("torso", "pelvis"))
            if index == 0:
                checked = ik.check_configuration(q, goal, update_warm_start=True)
                assert checked.success, checked.reasons
            result = ik.solve(q, goal)
            candidate_reasons = result.reasons
            candidate_rejected = not result.feasible
            if candidate_rejected:
                # A failed pose fit can still move; a joint/collision violation cannot.
                result = ik.check_configuration(q, goal)
            q = result.q_sdk.copy()
            np.testing.assert_allclose(q[[0, 1, 2]], [waist[index], q0[1], q0[2]], atol=1e-10)
            assert np.isfinite(q).all()
            urdf.update_cfg(urdf_configuration(urdf, RobotConfiguration.from_sdk(q)))
            actual = np.stack([urdf.get_transform(tool, "pelvis") for tool in HAND_TOOL_FRAMES])
            position = np.linalg.norm(actual[:, :3, 3] - matrices[index, :, :3, 3], axis=1)
            angle = Rotation.from_matrix(
                np.swapaxes(actual[:, :3, :3], -1, -2) @ matrices[index, :, :3, :3]
            ).magnitude()
            np.testing.assert_allclose(
                position,
                [
                    result.diagnostics.left_position_error_m,
                    result.diagnostics.right_position_error_m,
                ],
                atol=2e-6,
            )
            fk = np.column_stack([actual[:, :3, 3], Rotation.from_matrix(actual[:, :3, :3]).as_quat()])
            q_rows.append(q.copy())
            fk_rows.append(fk)
            position_rows.append(position)
            rotation_rows.append(angle)
            successes.append(result.success)
            reasons.append("; ".join(result.reasons))
            log.write(
                json.dumps(
                    dict(
                        frame_index=index,
                        success=result.success,
                        reasons=result.reasons,
                        waist_yaw_rad=float(q[0]),
                        position_error_m=position.tolist(),
                        orientation_error_rad=angle.tolist(),
                        used_global=result.diagnostics.used_global,
                        candidate_rejected=candidate_rejected,
                        candidate_reasons=candidate_reasons,
                    )
                )
                + "\n"
            )
            if index % 200 == 0 or index + 1 == count:
                print(
                    f"IK {index + 1}/{count}: accepted={sum(successes)}, elapsed={time.monotonic() - start:.1f}s",
                    flush=True,
                )
    positions, rotations, qs = (
        np.array(position_rows),
        np.array(rotation_rows),
        np.array(q_rows),
    )
    np.savez_compressed(
        args.output / "q_trajectory.npz",
        q_sdk=qs,
        joint_names=np.array(URDF_JOINT_NAMES),
        targets_xyzw=poses[:count],
        fk_xyzw=fk_rows,
        position_error_m=positions,
        orientation_error_rad=rotations,
        success=successes,
        reasons=np.array(reasons),
        inferred_world_yaw_rad=yaw[:count],
        waist_yaw_rad=waist[:count],
        frame_index=source["frame_index"][:count],
        host_elapsed=source["host_elapsed"][:count],
        execution_ready=False,
        position_scale=args.position_scale,
        source_yaw_sign=args.yaw_sign,
    )
    np.savetxt(
        args.output / "q_position.csv",
        np.column_stack([source["frame_index"][:count], qs]),
        delimiter=",",
        header="frame_index," + ",".join(URDF_JOINT_NAMES),
        comments="",
    )
    report = dict(
        frames=count,
        success_count=int(sum(successes)),
        frame="pelvis",
        mode="offline kinematic IK",
        position_scale=args.position_scale,
        source_yaw_sign=args.yaw_sign,
        source_poses_sha256=hashlib.sha256(args.poses.read_bytes()).hexdigest(),
        yaw_source=str(args.yaw_recording.resolve()),
        yaw_source_sha256=hashlib.sha256(args.yaw_recording.read_bytes()).hexdigest(),
        inferred_world_yaw_range_deg=np.rad2deg([yaw.min(), yaw.max()]).tolist(),
        waist_yaw_range_deg=np.rad2deg([waist.min(), waist.max()]).tolist(),
        waist_clipped_frames=int(np.count_nonzero(waist != requested_waist)),
        position_error_m_p50_p95_max=np.percentile(positions, [50, 95, 100], axis=0).tolist(),
        orientation_error_deg_p50_p95_max=np.percentile(
            np.rad2deg(rotations), [50, 95, 100], axis=0
        ).tolist(),
        execution_ready=False,
        hardware_commands_sent=0,
        physics_steps=0,
    )
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--reference-pose", type=Path, required=True)
    parser.add_argument("--yaw-recording", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--position-scale", type=float, default=1.0)
    parser.add_argument(
        "--yaw-sign",
        type=int,
        choices=(-1, 1),
        default=1,
        help="Map saved yaw bearing into the current pelvis vertical-axis convention",
    )
    parser.add_argument(
        "--compare-scales",
        type=float,
        nargs="+",
        help="Compare on 101 frames, then solve the best scale on all frames",
    )
    solve(parser.parse_args())
