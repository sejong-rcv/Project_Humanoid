"""Kinematic codec-accuracy QC: render G1 source vs IGRIS retarget vs codec-decoded IGRIS side by side.

Dynamics EXCLUDED — every frame just writes joint angles to the MuJoCo model (mujoco.Renderer, no PD,
no gravity). This isolates the per-joint affine codec's fidelity from any control/physics gap.

Three panels for one paired clip (retargeting/phi/{g1,igris}/<clip>.pkl — the SAME human motion
retargeted to both robots, i.e. the corpus the codec was fitted on):

  1. G1 source        : the g1 pkl joint angles on the G1 model (what SONIC natively knows).
  2. IGRIS retarget   : the igris pkl joint angles on the IGRIS model (the CORRECT igris pose).
  3. IGRIS codec dec  : g1 angles -> phi_dec (IGRIS = a*G1 + b, per joint by NAME) -> IGRIS model.

Panel 2 vs 3 = the codec's fit residual. High-R2 joints overlap; low-R2 joints (ankle-roll, waist,
right shoulder) visibly diverge — exactly the structural mismatch the affine cannot capture.

The codec panel reuses the igris ground-truth root (root_pos/root_rot) so ONLY joint differences show.

Run in the `gmr` conda env (mujoco + imageio). Delegates each panel's render to render_motion.py.
"""

import argparse
import os
import pickle
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
IG_REPO = os.path.dirname(os.path.dirname(HERE))  # .../igris
sys.path.insert(0, HERE)  # motion_common / igris_codec live next to this file
import motion_common as mc  # noqa: E402
import igris_codec as ic  # noqa: E402

# The pkls in retargeting/phi/{g1,igris}/ are in the retargeting's own model conventions — the IGRIS
# PELVIS model (mc.MJCF_PATH) and g1_29dof_with_hand. Using any other IGRIS model reorders the joints
# and makes the codec look ~10x worse than it is (2.4 deg -> 21 deg). Always index/render via mc/ic.
IG_XML = str(mc.MJCF_PATH)                                   # robros_igris_c_v2_pelvis/igris_c_v2_pelvis.xml
G1_XML = str(mc.ROOT / "GMR" / "assets" / "unitree_g1" / "g1_mocap_29dof_with_hands.xml")
PHI_DEC = os.path.join(IG_REPO, "retargeting/phi/phi_igris_29dof.json")
PAIR_DIR = os.path.join(IG_REPO, "retargeting/phi")
RENDER = os.path.join(HERE, "render_motion.py")


def make_codec_pkl(g1_pkl, ig_pkl, out_pkl):
    """Write an IGRIS pkl whose dof = the AUTHORITATIVE codec ic.PhiDecoder(G1 angles); root = IGRIS gt.

    This is the exact deploy/training decoder (per-joint affine + closed-form waist/shoulder + wrist
    extras), so panel 3 shows what the codec really produces — not a hand-rolled affine.
    """
    g1 = pickle.load(open(g1_pkl, "rb"))
    ig = pickle.load(open(ig_pkl, "rb"))
    ig_names = mc.mjcf_joint_names(mc.load_model(mc.MJCF_PATH)[0])   # pkl igris col order (29)
    g1_names = mc.mjcf_joint_names(mc.load_model(mc.ROOT / "g1_urdf" / "g1_29dof_with_hand.xml")[0])
    assert ig["dof_pos"].shape[1] == len(ig_names), (ig["dof_pos"].shape, len(ig_names))
    g1_cols29 = mc.index_map(g1_names, ic.G1_MJ29)   # pkl g1 cols -> G1_MJ29 order the decoder expects

    T = min(len(g1["dof_pos"]), len(ig["dof_pos"]))
    q_g1_29 = g1["dof_pos"][:T][:, g1_cols29]
    out_joints = ic.PhiDecoder(PHI_DEC).joints(q_g1_29)   # {igris_name: (T,) angle}
    codec = ig["dof_pos"][:T].copy()                       # joints the decoder does not cover keep gt
    applied = 0
    for j, ign in enumerate(ig_names):
        if ign in out_joints:
            codec[:, j] = np.asarray(out_joints[ign])[:T]
            applied += 1
    out = {"fps": float(ig["fps"]), "root_pos": ig["root_pos"][:T].copy(),
           "root_rot": ig["root_rot"][:T].copy(), "dof_pos": codec}
    pickle.dump(out, open(out_pkl, "wb"))
    return applied, T


def render(xml, pkl, out, **cam):
    args = ["python", "-u", RENDER, "--robot_xml", xml, "--motion", pkl, "--out", out,
            "--width", str(cam.get("width", 640)), "--height", str(cam.get("height", 720)),
            "--distance", str(cam.get("distance", 3.0)), "--elevation", str(cam.get("elevation", -8.0)),
            "--azimuth", str(cam.get("azimuth", 135.0))]
    if cam.get("max_seconds"):
        args += ["--max_seconds", str(cam["max_seconds"])]
    subprocess.run(args, check=True)


def label_font():
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
        if os.path.exists(f):
            return f
    return None


def stitch(panels, labels, out):
    """hstack the 3 panel mp4s with a caption bar per panel (falls back to plain hstack sans font)."""
    font = label_font()
    inputs = []
    for p in panels:
        inputs += ["-i", p]
    if font:
        # drawtext a title bar at the top of each panel, then hstack
        filt = ""
        for k, lab in enumerate(labels):
            filt += (f"[{k}:v]drawtext=fontfile={font}:text='{lab}':x=(w-tw)/2:y=8:"
                     f"fontsize=22:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=6[v{k}];")
        filt += "".join(f"[v{k}]" for k in range(len(panels))) + f"hstack=inputs={len(panels)}[out]"
    else:
        filt = "".join(f"[{k}:v]" for k in range(len(panels))) + f"hstack=inputs={len(panels)}[out]"
    subprocess.run(["ffmpeg", "-y", *inputs, "-filter_complex", filt, "-map", "[out]",
                    "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "20", out], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True, help="pair name, e.g. ACCAD/Female1Walking_c3d/B1_-_stand_to_walk_stageii")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_seconds", type=float, default=0.0)
    args = ap.parse_args()

    g1_pkl = os.path.join(PAIR_DIR, "g1", args.clip + ".pkl")
    ig_pkl = os.path.join(PAIR_DIR, "igris", args.clip + ".pkl")
    tmp = tempfile.mkdtemp(prefix="codec_cmp_")
    codec_pkl = os.path.join(tmp, "codec.pkl")
    applied, T = make_codec_pkl(g1_pkl, ig_pkl, codec_pkl)
    print(f"codec pkl: {applied} joints via phi_dec, {T} frames")

    p1, p2, p3 = (os.path.join(tmp, f"{n}.mp4") for n in ("g1", "igris_gt", "igris_codec"))
    cam = {"max_seconds": args.max_seconds} if args.max_seconds else {}
    render(G1_XML, g1_pkl, p1, **cam)
    render(IG_XML, ig_pkl, p2, **cam)
    render(IG_XML, codec_pkl, p3, **cam)
    stitch([p1, p2, p3],
           ["1. G1 source", "2. IGRIS retarget (correct)", "3. IGRIS codec dec(G1)"], args.out)
    print(f"WROTE {args.out}")


if __name__ == "__main__":
    main()
