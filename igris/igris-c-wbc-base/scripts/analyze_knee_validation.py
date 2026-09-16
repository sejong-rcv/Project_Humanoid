#!/usr/bin/env python3
"""Compare full stored knee/foot trajectories, retaining first-failure counts."""
import argparse
import json
from pathlib import Path

import numpy as np


def percentile(values, p):
    return float(np.percentile(values, p)) if np.size(values) else None


def recovery_time(t, stable):
    start = None
    for i, ok in enumerate(stable):
        if not ok or (i and t[i] - t[i-1] > .04):
            start = None
        if ok:
            start = i if start is None else start
            if t[i] - t[start] >= 1.0:
                return float(t[i])
    return None


def qualified_touchdowns(t, contact):
    """Reject contact flicker: >=60ms observed air, then >=60ms stable contact."""
    result = []
    for foot in range(2):
        air_start = None
        for i in range(1,len(t)):
            if not contact[i,foot] and contact[i-1,foot]:
                air_start = i
            if contact[i,foot] and not contact[i-1,foot] and air_start is not None:
                end = np.searchsorted(t,t[i]+.06-1e-9)
                if t[i]-t[air_start] >= .06-1e-9 and end < len(t) and contact[i:end+1,foot].all():
                    result.append((i,foot))
                air_start = None
    return sorted(result)


def motion_metrics(t, q, z, xy, contact, alive, speed, step_spans, velocity=None):
    move = (t >= 5) & (t < 20) & alive
    stand = ((t < 5) | (t >= 20)) & alive
    valid_q = q[move]
    stance_angles = valid_q[contact[move]]
    indices = np.flatnonzero(move)
    stop = np.flatnonzero((t >= 20) & alive)
    vx = np.gradient(xy[:, 0], t) if velocity is None else velocity
    return {
        "speed_command_m_s": speed,
        "observed_seconds": float(t[-1]),
        "moving_valid_seconds": float(move.sum() * np.median(np.diff(t))),
        "forward_m": float(xy[indices[-1], 0] - xy[indices[0], 0]) if len(indices) > 1 else None,
        "velocity_mae_m_s": float(np.abs(vx[move] - speed).mean()) if move.any() else None,
        "stop_drift_m": float(np.linalg.norm(xy[stop[-1]] - xy[stop[0]])) if len(stop) > 1 else None,
        "startup_drift_m": float(np.linalg.norm(xy[min(np.searchsorted(t, 5),len(t)-1)] - xy[0])),
        "knee_left_median_deg": percentile(np.rad2deg(valid_q[:, 0]), 50),
        "knee_right_median_deg": percentile(np.rad2deg(valid_q[:, 1]), 50),
        "stance_knee_p95_deg": percentile(np.rad2deg(stance_angles), 95),
        "stance_knee_over_0_4_rad_fraction": float((stance_angles > .4).mean()) if stance_angles.size else None,
        "both_knees_over_0_6_rad_fraction": float((valid_q > .6).all(axis=1).mean()) if valid_q.size else None,
        "stand_knee_difference_rms_deg": float(np.rad2deg(np.sqrt(np.mean(np.diff(q[stand],axis=1)**2)))) if stand.any() else None,
        "torso_height_p05_m": percentile(z[move], 5),
        "torso_below_0_90_m_fraction": float((z[move] < .9).mean()) if move.any() else None,
        "single_support_fraction": float((contact[move].sum(axis=1) == 1).mean()) if move.any() else None,
        "touchdown_count": len(step_spans),
        "touchdown_span_median_m": percentile(step_spans, 50),
        "touchdown_span_p95_m": percentile(step_spans, 95),
        "touchdown_span_over_0_08_m_fraction": float((np.asarray(step_spans) > .08).mean()) if len(step_spans) else None,
    }


def isaac_metrics(directory):
    data = np.load(directory / "rollout.npz")
    names = data["joint_names"].tolist()
    knees = [names.index("Joint_Knee_Pitch_" + side) for side in ("Left", "Right")]
    speeds = data["command"].max(axis=0)
    result = []
    for i, speed in enumerate(speeds):
        events = data["step_events"]
        event_mask = (events[:, 1] == i) & (events[:, 0] >= 5) & (events[:, 0] < 20) & (events[:, 5] > 0)
        item = motion_metrics(data["t"], data["joint_pos"][:, i][:, knees], data["root_pos"][:, i, 2],
                              data["pelvis_pos"][:, i, :2], data["feet_contact"][:, i], data["alive"][:, i],
                              float(speed), abs(events[event_mask, 3]), data["pelvis_vel"][:, i, 0])
        item.update(environment=i, survived=bool(np.isnan(data["first_failure_s"][i])),
                    first_failure_s=float(data["first_failure_s"][i]) if np.isfinite(data["first_failure_s"][i]) else None)
        result.append(item)
    groups = {}
    qualified_groups = {}
    for speed in np.unique(speeds):
        group = [x for x in result if np.isclose(x["speed_command_m_s"], speed)]
        groups[f"{speed:.2f}"] = {"n":len(group), "survived":sum(x["survived"] for x in group)}
        for key in group[0]:
            if key in ("environment", "survived", "first_failure_s"): continue
            values = [x[key] for x in group if x[key] is not None]
            groups[f"{speed:.2f}"][key + "_env_mean"] = float(np.mean(values)) if values else None
        spans = [[],[]]; alternation = []
        for i in np.flatnonzero(np.isclose(speeds,speed)):
            qualified = set(qualified_touchdowns(data["t"], data["feet_contact"][:,i] & data["alive"][:,i,None]))
            events = data["step_events"]
            events = events[(events[:,1]==i)&(events[:,0]>=5)&(events[:,0]<20)&(events[:,5]>0)]
            selected = [row for row in events if (round(row[0]/.02),int(row[2])) in qualified]
            for row in selected: spans[int(row[2])].append(abs(row[3]))
            alternation.extend(np.diff([row[2] for row in selected]) != 0)
        all_spans = spans[0]+spans[1]
        qualified_groups[f"{speed:.2f}"] = {
            "count":len(all_spans),"count_by_foot":[len(x) for x in spans],
            "median_by_foot_m":[percentile(x,50) for x in spans],
            "median_m":percentile(all_spans,50),"p95_m":percentile(all_spans,95),
            "over_0_08_m_fraction":float(np.mean(np.asarray(all_spans) > .08)) if all_spans else None,
            "alternating_fraction":float(np.mean(alternation)) if len(alternation) else None}
    return {"directory":str(directory), "groups":groups, "qualified_touchdowns":qualified_groups, "environments":result}


def vendor_metrics(directory):
    data = np.load(directory / "rollout.npz")
    summary = json.loads((directory / "summary.json").read_text())
    t, body = data["t"], data["body_pose"]
    contact = data["foot_force"] > 5
    event = contact[1:] & ~contact[:-1]
    spans = []
    for i, foot in np.argwhere(event):
        i += 1
        if not 5 <= t[i] < 20: continue
        w, x, y, z = body[i, 0, 3:]
        yaw = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        delta = body[i, foot+2, :3] - body[i, 3-foot, :3]
        spans.append(abs(np.cos(yaw)*delta[0]+np.sin(yaw)*delta[1]))
    metrics = motion_metrics(t, data["q"][:, [6,12]], body[:, 1, 2], body[:, 0, :2], contact,
                             np.ones(len(t),dtype=bool), summary["speed_m_s"], spans)
    metrics.update(directory=str(directory), stop_reason=summary["stop_reason"],
                   startup=summary["startup"],
                   policy_hz=summary["policy_hz"], policy_interval_p99_ms=summary["policy_interval_p99_ms"],
                   max_state_age_ms=summary["max_state_age_ms"],
                   physics_elapsed_s=float(data["physics_sim"][-1]-data["physics_sim"][0]),
                   onnx_sha256=summary["onnx_sha256"])
    preflight = json.loads((directory / "preflight.json").read_text())
    metrics["ready_knees_deg"] = np.rad2deg(np.asarray(preflight["ready_q"])[[6,12]]).tolist()
    q = data["q"][:, [6,12]]
    upright = (q <= .4).all(axis=1) & (body[:,1,2] >= .9)
    metrics["crouch_recovery_verified_after_1s_hold_s"] = recovery_time(t,upright)
    metrics["qualified_touchdown_count"] = int(sum(5 <= t[i] < 20 for i,_ in qualified_touchdowns(t,contact)))
    return metrics


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--baseline-isaac",type=Path,required=True)
    args = parser.parse_args()
    results = {"isaac_baseline":isaac_metrics(args.baseline_isaac), "vendor":{}}
    for name in ("isaac_final", "isaac_randomized"):
        if (args.root/name/"rollout.npz").exists(): results[name] = isaac_metrics(args.root/name)
    for directory in sorted((args.root/"hil").iterdir()):
        if (directory/"summary.json").exists() and (directory/"rollout.npz").exists():
            results["vendor"][directory.name] = vendor_metrics(directory)
    (args.root/"knee_analysis.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    fig, axes = plt.subplots(3,1,figsize=(11,10),layout="constrained",sharex=True)
    for name, color in (("baseline_v05_r2", "tab:blue"), ("candidate_v05", "tab:orange")):
        path = args.root/"hil"/name/"rollout.npz"
        if not path.exists(): continue
        d = np.load(path); t = d["t"]
        axes[0].plot(t,d["body_pose"][:,0,0]-d["body_pose"][0,0,0],label=name,color=color)
        for slot, side, style in ((6,"left","-"),(12,"right","--")):
            axes[1].plot(t,np.rad2deg(d["q"][:,slot]),style,label=name+" "+side,color=color)
        axes[2].plot(t,d["body_pose"][:,1,2],label=name,color=color)
    axes[0].plot([0,5,20,30],[0,0,.75,.75],"k:",label="requested displacement")
    axes[0].set(ylabel="forward displacement (m)",title="RCV hand vendor: full stand / walk / stop trajectory")
    axes[1].axhline(np.rad2deg(.4),color="gray",ls=":",label="stance knee soft upper bound")
    axes[1].set(ylabel="knee flexion (degrees)")
    axes[2].axhline(.94,color="gray",ls=":",label="training torso target")
    axes[2].set(ylabel="torso height (m)",xlabel="seconds")
    for ax in axes:
        ax.axvspan(5,20,color="green",alpha=.05); ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.savefig(args.root/"vendor_knee_comparison.png",dpi=160)
    print(json.dumps({"vendor":results["vendor"]},indent=2))


if __name__ == "__main__":
    main()
