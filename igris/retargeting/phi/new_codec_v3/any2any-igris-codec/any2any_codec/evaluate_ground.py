"""Ground / foot-stability evaluation of the motion pipeline (GMR-inspired steps), ablated step by step.

    python -m any2any_codec.evaluate_ground --big 100 --out results/ground

Reports, per variant: lowest sole height, penetration fraction, float on contact, sliding on contact, sole tilt on
contact, max joint velocity — for the G1 source, the IGRIS IK ground truth, and the codec pipeline variants.
Contact flags always come from the G1 source (same frames for every variant).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import ground as G
from .codec import Codec, Structure
from .data import load_pair10, sample_big

VARIANTS = [
    ("codec plain (pelvis xy/z)", dict(xy_scale="pelvis", ground="none", foot_flat=False, foot_lock=None, vel_limit=0)),
    ("+ leg-ratio xy", dict(xy_scale="leg", ground="none", foot_flat=False, foot_lock=None, vel_limit=0)),
    ("+ ground global (GMR)", dict(xy_scale="leg", ground="global", foot_flat=False, foot_lock=None, vel_limit=0)),
    ("+ ground track", dict(xy_scale="leg", ground="track", foot_flat=False, foot_lock=None, vel_limit=0)),
    ("+ foot flat on contact", dict(xy_scale="leg", ground="track", foot_flat=True, foot_lock=None, vel_limit=0)),
    ("+ velocity limit 3π", dict(xy_scale="leg", ground="track", foot_flat=True, foot_lock=None, vel_limit=3 * np.pi)),
    ("+ stance-foot IK lock (full)", dict(xy_scale="leg", ground="track", foot_flat=True, foot_lock="onset", vel_limit=3 * np.pi)),
    ("full but leg-scaled root", dict(xy_scale="leg", ground="leg", foot_flat=True, foot_lock="onset", vel_limit=3 * np.pi)),
]
KEYS = ["sole_min_mm", "penetration_frac", "float_on_contact_mm", "float_on_contact_p90_mm", "slide_on_contact_mm_s",
        "tilt_on_contact_deg", "max_joint_vel_rad_s", "vel_over_3pi_frac"]


def _agg(rows):
    """Frame-weighted mean of per-clip metric dicts (min for sole_min)."""
    out = {}
    w = np.array([r["_T"] for r in rows], float)
    for k in KEYS:
        v = np.array([r.get(k, np.nan) for r in rows], float)
        m = ~np.isnan(v)
        if k == "sole_min_mm":
            out[k] = float(np.nanmin(v))
        else:
            out[k] = float((v[m] * w[m]).sum() / w[m].sum()) if m.any() else float("nan")
    return out


def _vel(q, fps):
    v = np.abs(np.diff(q, axis=0)) * fps
    return {"max_joint_vel_rad_s": float(v.max()) if len(v) else 0.0, "vel_over_3pi_frac": float((v > 3 * np.pi).any(1).mean()) if len(v) else 0.0}


def evaluate(pairs, codec):
    per = {"G1 source": [], "IGRIS IK GT": []}
    for name, _ in VARIANTS:
        per[name] = []
    for p in pairs:
        sole_g1 = G.g1_sole(p.q_g1, p.root_g1, p.rot_g1)
        contact = G.contact_from_source(sole_g1, p.fps)
        m = G.foot_metrics(sole_g1, contact, p.fps)
        m.update(_vel(p.q_g1, p.fps))
        per["G1 source"].append({**m, "_T": p.T})
        m = G.foot_metrics(G.igris_sole(p.q_ig, p.root_ig, p.rot_ig), contact, p.fps)
        m.update(_vel(p.q_ig, p.fps))
        per["IGRIS IK GT"].append({**m, "_T": p.T})
        for name, kw in VARIANTS:
            q, pos, rot, _ = codec.decode_motion(p.q_g1, p.root_g1, p.rot_g1, p.fps, clip=True, **kw)
            m = G.foot_metrics(G.igris_sole(q, pos, rot), contact, p.fps)
            m.update(_vel(q, p.fps))
            per[name].append({**m, "_T": p.T})
    return {k: _agg(v) for k, v in per.items()}, per


def md_table(agg, title):
    lines = [f"\n### {title}\n", "| variant | sole min (mm) | penetr. frames | float@contact mean / p90 (mm) | slide@contact (mm/s) | tilt@contact (deg) | max joint vel (rad/s) | frames >3π |",
             "|---|---|---|---|---|---|---|---|"]
    for k, v in agg.items():
        lines.append(f"| {k} | {v['sole_min_mm']:.0f} | {100 * v['penetration_frac']:.1f}% | {v['float_on_contact_mm']:.1f} / {v['float_on_contact_p90_mm']:.1f} | "
                     f"{v['slide_on_contact_mm_s']:.0f} | {v['tilt_on_contact_deg']:.1f} | {v['max_joint_vel_rad_s']:.1f} | {100 * v['vel_over_3pi_frac']:.1f}% |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--big", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/ground")
    a = ap.parse_args()
    codec = Codec("exact", Structure.from_assets(), stance="foot")
    p10 = load_pair10()
    big = sample_big(a.big, seed=a.seed, exclude={p.name for p in p10}, max_frames=1500) if a.big else []
    res = {}
    md = ["# Ground / foot stability evaluation (GMR-inspired pipeline)", "",
          "Contact = G1 source sole lowest corner < 2 cm and foot speed < 0.25 m/s. Sole geometry from the assets "
          "(G1 collision spheres z=-0.035; IGRIS foot_original.stl z=-0.071)."]
    for sname, pairs in (("pair_10", p10), ("big_heldout", big)):
        if not pairs:
            continue
        agg, per = evaluate(pairs, codec)
        res[sname] = agg
        md.append(md_table(agg, f"{sname} ({len(pairs)} clips, {sum(p.T for p in pairs)} frames)"))
        print(md_table(agg, sname))
        if sname == "pair_10":
            md += ["", "#### per clip — full pipeline (slide@contact mm/s, float@contact mm, tilt deg)", "| clip | G1 slide | GT slide | codec slide | codec float | codec tilt |", "|---|---|---|---|---|---|"]
            full = per["+ stance-foot IK lock (full)"]
            for p, g, t, c in zip(pairs, per["G1 source"], per["IGRIS IK GT"], full):
                md.append(f"| {p.name} | {g['slide_on_contact_mm_s']:.0f} | {t['slide_on_contact_mm_s']:.0f} | {c['slide_on_contact_mm_s']:.0f} | {c['float_on_contact_mm']:.1f} | {c['tilt_on_contact_deg']:.1f} |")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    out.with_suffix(".md").write_text("\n".join(md))
    print("wrote", out.with_suffix(".md"))


if __name__ == "__main__":
    main()
