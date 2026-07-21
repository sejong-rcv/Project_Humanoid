import numpy as np
from umi_verifier.types import TierResult
from umi_verifier.geometry import tilt_angle_rad

def _finite_snap(s):
    arrs = [s.cmd_left.pos, s.cmd_right.pos, s.meas_left.pos, s.meas_right.pos,
            s.joint_pos, s.box_front_pose.pos, s.box_front_pose.quat, s.box_front_linvel,
            s.box_rear_pose.pos, s.box_rear_pose.quat]
    return all(np.all(np.isfinite(a)) for a in arrs)

def check(snaps, cfg) -> TierResult:
    c2 = cfg["tier2"]
    box_h = cfg["scene"]["box"]["dims"][2]
    table_top = cfg["scene"]["table"]["center"][2] + cfg["scene"]["table"]["dims"][2] / 2
    flags, codes, metrics = {}, [], {}

    for i, s in enumerate(snaps):
        if not _finite_snap(s):
            return TierResult(tier=2, passed=False, fail_codes=["SIM_UNSTABLE"],
                              metrics={"unstable_frame": i}, frame_flags={"nan": [i]})

    lift_z = table_top + box_h / 2 + c2["lift_clearance"]
    grasp_i = None
    for i, s in enumerate(snaps):
        if s.left_pad_contact and s.right_pad_contact:
            horizon = [x for x in snaps[i:] if x.t - s.t <= 0.5]
            if any(x.box_front_pose.pos[2] > lift_z for x in horizon):
                grasp_i = i
                break
    if grasp_i is None:
        codes.append("GRASP_FAIL")
    else:
        metrics["grasp_time"] = snaps[grasp_i].t

    max_slip, peak_z, dropped = 0.0, 0.0, False
    if grasp_i is not None:
        s0 = snaps[grasp_i]
        mid0 = (s0.meas_left.pos + s0.meas_right.pos) / 2
        rel0 = s0.box_front_pose.pos - mid0
        for offset, s in enumerate(snaps[grasp_i:]):
            idx = grasp_i + offset
            peak_z = max(peak_z, s.box_front_pose.pos[2])
            if s.front_on_rear:
                break
            mid = (s.meas_left.pos + s.meas_right.pos) / 2
            slip = float(np.linalg.norm((s.box_front_pose.pos - mid) - rel0))
            max_slip = max(max_slip, slip)
            no_contact = not (s.left_pad_contact or s.right_pad_contact)
            if no_contact and peak_z > lift_z and \
               s.box_front_pose.pos[2] < peak_z - c2["drop_z_margin"]:
                dropped = True
                flags.setdefault("drop", []).append(idx)
                break
    if dropped:
        codes.append("DROP")
    metrics["max_slip"] = max_slip

    last = snaps[-1]
    rear_top = last.box_rear_pose.pos[2] + box_h / 2
    xy_off = float(np.linalg.norm(last.box_front_pose.pos[:2] - last.box_rear_pose.pos[:2]))
    tilt = tilt_angle_rad(last.box_front_pose.quat)
    z_err = abs((last.box_front_pose.pos[2] - box_h / 2) - rear_top)
    speed = float(np.linalg.norm(last.box_front_linvel))
    metrics.update({"final_xy_offset": xy_off, "final_tilt_rad": float(tilt)})
    place_ok = (xy_off <= c2["place_xy_tol"] and tilt <= c2["place_tilt_tol_rad"]
                and z_err <= c2["place_z_tol"] and speed <= c2["place_max_speed"]
                and last.front_on_rear)
    if not place_ok and "DROP" not in codes and "GRASP_FAIL" not in codes:
        codes.append("PLACE_MISS")

    max_err, run_start = 0.0, None
    diverged = False
    for i, s in enumerate(snaps):
        err = max(float(np.linalg.norm(s.cmd_left.pos - s.meas_left.pos)),
                  float(np.linalg.norm(s.cmd_right.pos - s.meas_right.pos)))
        max_err = max(max_err, err)
        if err > c2["track_pos_tol"]:
            if run_start is None:
                run_start = s.t
            if s.t - run_start >= c2["track_sustain_s"]:
                diverged = True
                flags.setdefault("track", []).append(i)
        else:
            run_start = None
    if diverged:
        codes.append("TRACKING_DIVERGE")
    metrics["max_track_err"] = max_err

    return TierResult(tier=2, passed=len(codes) == 0, fail_codes=codes,
                      metrics=metrics, frame_flags=flags)
