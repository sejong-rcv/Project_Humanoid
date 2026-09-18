"""Evaluate the G1→IGRIS-C alignment codec against retargeted ground truth.

    python -m any2any_codec.evaluate --big 200 --fit 300 --out results/eval

Variants: S (signed permutation + offset), linear (paper D), exact (closed-form D), each optionally
"+resid" = per-joint OLS residual affine fitted on a *disjoint* training sample of the large set.
Metrics on IGRIS side: joint RMSE / corr, FK MPJPE (34 bodies, root frame), hand & foot position error,
limit-violation rate; encoder direction: G1 joint RMSE of encode(q_igris_gt) vs q_g1_gt; root scale fit.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import robots as rb
from .codec import Codec, Structure
from .data import concat, load_pair10, sample_big
from .fk import igris_tree

EE = {"L_hand": "Left_Hand", "R_hand": "Right_Hand", "L_foot": "Link_Ankle_Roll_Left", "R_foot": "Link_Ankle_Roll_Right"}
EE_IDX = {k: rb.IGRIS_LINK_BODY_LIST.index(v) for k, v in EE.items()}


def fit_residual(codec, pairs):
    """Per-joint OLS  q_gt ≈ a · decode(q_g1) + b  on the given pairs (diagnostic; not part of the paper)."""
    x = codec.decode(concat(pairs, "q_g1"))
    y = concat(pairs, "q_ig")
    a, b = np.ones(29), np.zeros(29)
    for j in range(29):
        X = np.stack([x[:, j], np.ones(len(x))], 1)
        sol, *_ = np.linalg.lstsq(X, y[:, j], rcond=None)
        a[j], b[j] = sol
    return a, b


def joint_metrics(pred, gt):
    err = pred - gt
    rmse = np.sqrt((err ** 2).mean(0))
    corr = np.array([np.corrcoef(pred[:, j], gt[:, j])[0, 1] if gt[:, j].std() > 1e-6 and pred[:, j].std() > 1e-6 else np.nan
                     for j in range(gt.shape[1])])
    return rmse, corr, np.abs(err).mean(0)


LFOOT, RFOOT = rb.IGRIS_LINK_BODY_LIST.index("Link_Ankle_Roll_Left"), rb.IGRIS_LINK_BODY_LIST.index("Link_Ankle_Roll_Right")


def fk_metrics(tree, q_pred, lbp_gt, lbp_g1=None):
    lbp = tree.local_body_pos(q_pred, rb.IGRIS_TARGET_LINKS)
    d = np.linalg.norm(lbp - lbp_gt, axis=-1)          # (T,34) metres
    out = {"mpjpe_mm": float(d.mean() * 1000), "mpjpe_p95_mm": float(np.percentile(d.mean(1), 95) * 1000)}
    w = lbp[:, LFOOT, 1] - lbp[:, RFOOT, 1]             # lateral foot spacing (pelvis frame)
    w_gt = lbp_gt[:, LFOOT, 1] - lbp_gt[:, RFOOT, 1]
    out["stance_mm"] = float(w.mean() * 1000)
    out["stance_gt_mm"] = float(w_gt.mean() * 1000)
    out["stance_p10_mm"] = float(np.percentile(w, 10) * 1000)
    out["feet_crossed_frac"] = float((w < 0).mean())
    if lbp_g1 is not None:
        lg, rg = rb.G1_LINK_BODY_LIST.index("left_ankle_roll_link"), rb.G1_LINK_BODY_LIST.index("right_ankle_roll_link")
        out["stance_g1_mm"] = float((lbp_g1[:, lg, 1] - lbp_g1[:, rg, 1]).mean() * 1000)
    for k, i in EE_IDX.items():
        out[f"{k}_mm"] = float(d[:, i].mean() * 1000)
    for grp, key in (("legs", ("Hip", "Knee", "Ankle")), ("arms", ("Shoulder", "Elbow", "Wrist", "Hand")), ("torso", ("Waist", "Neck"))):
        idx = [i for i, n in enumerate(rb.IGRIS_LINK_BODY_LIST) if any(k in n for k in key)]
        out[f"{grp}_mm"] = float(d[:, idx].mean() * 1000)
    return out, d


def limit_violation(codec, q_pred):
    lo, hi = codec.ig_lim[:, 0], codec.ig_lim[:, 1]
    viol = (q_pred < lo - 1e-6) | (q_pred > hi + 1e-6)
    return float(viol.any(1).mean()), viol.mean(0)


def evaluate_variant(codec, pairs, tag):
    q_g1, q_ig, lbp = concat(pairs, "q_g1"), concat(pairs, "q_ig"), concat(pairs, "lbp_ig")
    pred = codec.decode(q_g1)
    rmse, corr, mae = joint_metrics(pred, q_ig)
    fkm, d = fk_metrics(igris_tree(), codec.clip_igris(pred), lbp, concat(pairs, "lbp_g1"))
    frac, per = limit_violation(codec, pred)
    enc = codec.encode(q_ig)
    rmse_enc, corr_enc, _ = joint_metrics(enc, q_g1)
    per_clip = []
    t0 = 0
    for p in pairs:
        sl = slice(t0, t0 + p.T)
        per_clip.append({"name": p.name, "rank": p.rank, "T": p.T,
                         "joint_rmse": float(np.sqrt(((pred[sl] - q_ig[sl]) ** 2).mean())),
                         "mpjpe_mm": float(d[sl].mean() * 1000)})
        t0 += p.T
    res = {
        "variant": tag, "frames": int(len(q_g1)), "clips": len(pairs),
        "joint_rmse_mean": float(rmse.mean()), "joint_mae_mean": float(mae.mean()),
        "joint_corr_mean": float(np.nanmean(corr)),
        "per_joint": {n: {"rmse": float(rmse[j]), "corr": float(corr[j]), "mae": float(mae[j]), "limit_viol": float(per[j])}
                      for j, n in enumerate(rb.IGRIS_JOINTS)},
        "limit_violation_frame_frac": frac,
        "encode_g1_rmse_mean": float(rmse_enc.mean()), "encode_g1_corr_mean": float(np.nanmean(corr_enc)),
        "encode_per_joint_rmse": {n: float(rmse_enc[j]) for j, n in enumerate(rb.G1_JOINTS)},
        **fkm, "per_clip": per_clip,
    }
    return res


def root_metrics(codec, pairs):
    zg, zi = concat(pairs, "root_g1")[:, 2], concat(pairs, "root_ig")[:, 2]
    X = np.stack([zg, np.ones_like(zg)], 1)
    (za, zb), *_ = np.linalg.lstsq(X, zi, rcond=None)
    r2 = 1 - ((zi - (za * zg + zb)) ** 2).sum() / ((zi - zi.mean()) ** 2).sum()
    ratios = []
    for p in pairs:
        lg = np.linalg.norm(np.diff(p.root_g1[:, :2], axis=0), axis=1).sum()
        li = np.linalg.norm(np.diff(p.root_ig[:, :2], axis=0), axis=1).sum()
        if lg > 0.5:
            ratios.append(li / lg)
    pred_z = codec.st.pelvis_scale * zg
    return {"z_fit": {"a": float(za), "b": float(zb), "r2": float(r2)},
            "z_structural_scale": codec.st.pelvis_scale, "z_structural_rmse_m": float(np.sqrt(((pred_z - zi) ** 2).mean())),
            "z_fit_rmse_m": float(np.sqrt(((za * zg + zb - zi) ** 2).mean())),
            "z_mean_ratio": float(zi.mean() / zg.mean()),
            "xy_pathlen_ratio_median": float(np.median(ratios)) if ratios else None, "xy_clips": len(ratios),
            "xy_structural_scale": codec.st.pelvis_scale, "leg_length_ratio": codec.st.leg_scale}


def md_table(results, sets):
    lines = []
    for sname in sets:
        rs = [r for r in results if r["set"] == sname]
        if not rs:
            continue
        lines.append(f"\n### {sname}  ({rs[0]['clips']} clips, {rs[0]['frames']} frames)\n")
        lines.append("| variant | joint RMSE (rad) | joint corr | MPJPE (mm) | legs | arms | torso | L/R hand | L/R foot | stance mm (G1 / GT) | crossed | limit viol | enc G1 RMSE |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rs:
            lines.append(f"| {r['variant']} | {r['joint_rmse_mean']:.4f} | {r['joint_corr_mean']:.3f} | {r['mpjpe_mm']:.1f} | "
                         f"{r['legs_mm']:.1f} | {r['arms_mm']:.1f} | {r['torso_mm']:.1f} | {r['L_hand_mm']:.0f}/{r['R_hand_mm']:.0f} | "
                         f"{r['L_foot_mm']:.0f}/{r['R_foot_mm']:.0f} | {r['stance_mm']:.0f} ({r['stance_g1_mm']:.0f} / {r['stance_gt_mm']:.0f}) | "
                         f"{100 * r['feet_crossed_frac']:.1f}% | {100 * r['limit_violation_frame_frac']:.1f}% | {r['encode_g1_rmse_mean']:.4f} |")
    return "\n".join(lines)


def md_per_joint(r):
    lines = ["| IGRIS joint | ← G1 joint | RMSE | corr | limit viol |", "|---|---|---|---|---|"]
    for n in rb.IGRIS_JOINTS:
        pj = r["per_joint"][n]
        lines.append(f"| {n} | {rb.IGRIS_TO_G1[n]} | {pj['rmse']:.3f} | {pj['corr']:.2f} | {100 * pj['limit_viol']:.1f}% |")
    return "\n".join(lines)


def md_per_clip(r):
    lines = ["| rank | clip | frames | joint RMSE | MPJPE (mm) |", "|---|---|---|---|---|"]
    for c in r["per_clip"]:
        lines.append(f"| {c['rank']} | {c['name']} | {c['T']} | {c['joint_rmse']:.3f} | {c['mpjpe_mm']:.1f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--big", type=int, default=200, help="held-out clips sampled from the 131k set")
    ap.add_argument("--fit", type=int, default=300, help="disjoint clips used to fit the diagnostic residual affine")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/eval")
    a = ap.parse_args()

    st = Structure.from_assets()
    p10 = load_pair10()
    names10 = {p.name for p in p10}
    fit_pairs = sample_big(a.fit, seed=a.seed + 1000, exclude=names10) if a.fit else []
    big = sample_big(a.big, seed=a.seed, exclude=names10 | {p.name for p in fit_pairs}) if a.big else []
    print(f"pair_10: {len(p10)}  big(held-out): {len(big)}  fit: {len(fit_pairs)}")

    results, codecs = [], {}
    VARIANTS = (("S", "roll", None, "S"), ("linear", "roll", None, "linear"), ("exact", "roll", None, "exact"),
                ("exact", "foot", 1.0, "exact+foot"), ("exact", "foot", st.pelvis_scale, "exact+foot1126"), ("linear", "foot", 1.0, "linear+foot"))
    for mode, stance, sc, tag0 in VARIANTS:
        base = Codec(mode, st, stance=stance, stance_scale=1.0 if sc is None else sc)
        codecs[tag0] = base
        variants = [(tag0, base)]
        if fit_pairs and stance == "roll":
            ra, rb_ = fit_residual(base, fit_pairs)
            codecs[f"{tag0}+resid"] = Codec(mode, st, stance=stance, res_a=ra, res_b=rb_)
            variants.append((f"{tag0}+resid", codecs[f"{tag0}+resid"]))
        for tag, c in variants:
            for sname, pairs in (("pair_10", p10), ("big_heldout", big)):
                if pairs:
                    r = evaluate_variant(c, pairs, tag)
                    r["set"] = sname
                    results.append(r)
                    print(f"{sname:12s} {tag:18s} jRMSE {r['joint_rmse_mean']:.4f} corr {r['joint_corr_mean']:.3f} "
                          f"MPJPE {r['mpjpe_mm']:.1f} (legs {r['legs_mm']:.0f} arms {r['arms_mm']:.0f}) "
                          f"hands {r['L_hand_mm']:.0f}/{r['R_hand_mm']:.0f} feet {r['L_foot_mm']:.0f}/{r['R_foot_mm']:.0f} "
                          f"viol {100 * r['limit_violation_frame_frac']:.1f}%  stance {r['stance_mm']:.0f} (G1 {r['stance_g1_mm']:.0f}, GT {r['stance_gt_mm']:.0f}) "
                          f"crossed {100 * r['feet_crossed_frac']:.1f}%")

    root = root_metrics(codecs["exact"], p10 + big)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"structure": st.__dict__, "root": root, "results": results}, indent=1))
    best = [r for r in results if r["set"] == "pair_10" and r["variant"] == "exact+foot"][0]
    md = ["# Any2Any G1→IGRIS-C codec — evaluation", "",
          f"Structure (from assets): `{json.dumps({k: (round(v, 4) if isinstance(v, float) else [round(x, 4) for x in v]) for k, v in st.__dict__.items()})}`", "",
          "## Summary", md_table(results, ("pair_10", "big_heldout")), "",
          "## Root", f"```\n{json.dumps(root, indent=1)}\n```", "",
          f"Segment offsets (rad): `{json.dumps({k: round(v, 4) for k, v in st.segment_offsets().items()})}`", "",
          "## Per joint (exact+foot, pair_10)", md_per_joint(best), "",
          "## Per clip (exact+foot, pair_10)", md_per_clip(best)]
    if any(r["variant"] == "exact+resid" for r in results):
        rr = [r for r in results if r["set"] == "pair_10" and r["variant"] == "exact+resid"][0]
        c = codecs["exact+resid"]
        md += ["", "## Residual affine fitted on disjoint clips (exact+resid) — a, b per IGRIS joint",
               "| joint | a | b |", "|---|---|---|"] + [f"| {n} | {c.res_a[j]:.3f} | {c.res_b[j]:+.3f} |" for j, n in enumerate(rb.IGRIS_JOINTS)]
        md += ["", "## Per joint (exact+resid, pair_10)", md_per_joint(rr)]
    out.with_suffix(".md").write_text("\n".join(md))
    for tag, c in codecs.items():
        c.save(Path("codec") / f"phi_g1_to_igris_{tag.replace('+', '_').replace('.', '')}.json")
    print("wrote", out.with_suffix(".md"))


if __name__ == "__main__":
    main()
