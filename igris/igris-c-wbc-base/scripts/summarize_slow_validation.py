#!/usr/bin/env python3
"""Summarize actual motion and timing separately from mere survival."""
import argparse
import csv
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root", type=Path, required=True)
parser.add_argument("--isaac", default="isaac_final")
parser.add_argument("--vendor", default="hil/eval_final_home")
args = parser.parse_args()
root = args.root
training = []
text = re.sub(r"\x1b\[[0-9;]*m", "", (root/"train.log").read_text())
for block in text.split("Learning iteration ")[1:]:
    values = {"iteration": int(block.split("/")[0])}
    for label, key in (("Total steps", "steps"), ("Mean reward", "reward"),
                       ("Mean episode length", "episode_steps"), ("Mean value loss", "value_loss")):
        match = re.search(label+r":\s*([-\d.e+]+)",block)
        values[key] = float(match.group(1)) if match else None
    training.append(values)
with (root/"training_curve.csv").open("w") as file:
    writer = csv.DictWriter(file,fieldnames=training[0].keys()); writer.writeheader(); writer.writerows(training)

isaac = np.load(root/args.isaac/"rollout.npz")
vendor = np.load(root/args.vendor/"rollout.npz")
it, vt = isaac["t"], vendor["t"]
speeds = isaac["command"].max(axis=0)
results = {"training":training[-1],"isaac":{},"vendor":{}}
for speed in np.unique(speeds):
    ids = np.flatnonzero(np.isclose(speeds,speed))
    move = (it>=5)&(it<20)
    p = isaac["pelvis_pos"]
    displacement = p[move][:,ids,0][-1]-p[move][:,ids,0][0]
    survived = ~np.isfinite(isaac["first_failure_s"][ids])
    results["isaac"][f"{speed:.2f}"] = {
        "n":int(len(ids)),"survived":int(survived.sum()),"expected_forward_m":float(speed*15),
        "forward_displacement_mean_m":float(displacement.mean()),
        "measured_forward_velocity_mean_m_s":float(isaac["pelvis_vel"][move][:,ids,0].mean()),
    }
body = vendor["body_pose"]
v_move = (vt>=5)&(vt<20)
contact = vendor["foot_force"]>5
touch = contact[1:] & ~contact[:-1]
vendor_summary = json.loads((root/args.vendor/"summary.json").read_text())
results["vendor"] = dict(vendor_summary)
results["vendor"].update({
    "forward_displacement_m":float(body[v_move,0,0][-1]-body[v_move,0,0][0]) if v_move.any() else None,
    "moving_touchdowns":touch[v_move[1:]].sum(axis=0).tolist(),
    "minimum_pelvis_height_m":float(body[:,0,2].min()),
    "physics_elapsed_s":float(vendor["physics_sim"][-1]-vendor["physics_sim"][0]),
    "stop_displacement_m":float(np.linalg.norm(body[-1,0,:2]-body[np.searchsorted(vt,20),0,:2])) if vt[-1]>20 else None,
})
(root/"comparison.json").write_text(json.dumps(results,indent=2))
fig, axes = plt.subplots(2,2,figsize=(13,8),layout="constrained")
x=[row["iteration"] for row in training]
axes[0,0].plot(x,[row["reward"] for row in training]); axes[0,0].set(title="PPO training return",xlabel="update",ylabel="mean episode return")
axes[0,1].plot(x,[row["episode_steps"]*.02 for row in training]); axes[0,1].set(title="Training survival (randomized plant)",xlabel="update",ylabel="mean episode seconds",ylim=(0,51))
env_id=int(np.argmin(abs(speeds-.05)))
axes[1,0].plot(it,isaac["command"][:,env_id],"k--",label="command")
axes[1,0].plot(it,isaac["pelvis_vel"][:,env_id,0],label=f"Isaac env {env_id}")
vx=np.gradient(body[:,0,0],vendor["physics_sim"])
axes[1,0].plot(vt,np.convolve(vx,np.ones(10)/10,mode="same"),label="vendor HIL (0.2 s average)",alpha=.8)
axes[1,0].set(title="Forward speed under the same command",xlabel="seconds",ylabel="m/s"); axes[1,0].legend(fontsize=8)
p=isaac["pelvis_pos"]
axes[1,1].plot(it,p[:,env_id,0]-p[0,env_id,0],label=f"Isaac env {env_id}")
axes[1,1].plot(vt,body[:,0,0]-body[0,0,0],label="vendor HIL")
axes[1,1].plot(it,np.clip(it-5,0,15)*.05,"k--",label="requested displacement")
axes[1,1].set(title="0.05 m/s command: 0.75 m requested",xlabel="seconds",ylabel="forward displacement (m)"); axes[1,1].legend(fontsize=8)
for ax in axes.flat: ax.grid(alpha=.2)
fig.savefig(root/"validation.png",dpi=160)
print(json.dumps(results,indent=2))
