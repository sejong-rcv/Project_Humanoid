"""P2.1 GATE — zero-shot equivalence: loaded trainable actor == deployed SONIC ONNX pipeline.

Builds representative g1-mode obs (standing G1 reference + random proprio) with the deployed
`sonic_obs`/`sonic_engine` primitives, then asserts:

  1. encoder+FSQ tokens         (actor.encode_g1)  ==  model_encoder.onnx           -> exact (FSQ is deterministic)
  2. g1_dyn decoder on same obs  (actor.decode_g1)  ==  model_decoder.onnx           -> <=1e-4 (fp64 vs fp32)
  3. full actor g1 path          (actor.forward_g1) ==  encode->decode ONNX pipeline -> <=1e-4

If tokens or action diverge, the numbers below localize it (encoder input slicing / FSQ / decoder).
Writes evidence to sonic_lora/parity_result.json.

Run: conda run -n env_isaaclab_2.3.2 python sonic_lora/test_actor_parity.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_REPO / "sim_local" / "tools" / "sonic"))

import sonic_obs as SO  # noqa: E402
from sonic_engine import SonicEngine, DEFAULT_ANGLES_ISAACLAB  # noqa: E402
from load_actor import load_actor, ENCODER_DIM, DECODER_DIM  # noqa: E402

TOK_TOL = 0.0      # FSQ deterministic -> exact
ACT_TOL = 1e-4     # fp64 torch vs fp32 ONNX; decoder-alone reference is 3.58e-6
N_SAMPLES = 8


def _make_sample(rng):
    """One representative (enc_obs 1762, dec_obs 994) pair + the ONNX tokens/action.

    Reference = standing G1 (DEFAULT_ANGLES) + small motion noise; proprio = 10 pushed frames of
    default-relative jpos, random jvel/angvel, gravity near [0,0,-1], random last_action.
    """
    default = DEFAULT_ANGLES_ISAACLAB  # (29,) IsaacLab order, absolute
    # --- encoder window (absolute jpos, jvel, near-identity anchor) ---
    jpos = default[None, :] + 0.05 * rng.standard_normal((SO.HISTORY, 29))
    jvel = 0.10 * rng.standard_normal((SO.HISTORY, 29))
    a6 = np.tile([1.0, 0, 0, 1.0, 0, 0], (SO.HISTORY, 1)) + 0.02 * rng.standard_normal((SO.HISTORY, 6))
    window = SO.MotionRefWindow(joint_positions=jpos, joint_velocities=jvel, anchor6=a6)
    enc_obs = SO.assemble_encoder_obs(window)  # (1762,) float32

    # --- proprio history (10 frames) ---
    log = SO.StateLog()
    last_action = np.zeros(29)
    for _ in range(SO.HISTORY):
        jpos_rel = 0.05 * rng.standard_normal(29)          # default-relative
        jvel_p = 0.10 * rng.standard_normal(29)
        angvel = 0.05 * rng.standard_normal(3)
        grav = np.array([0.0, 0.0, -1.0]) + 0.02 * rng.standard_normal(3)
        log.push(jpos_rel, jvel_p, angvel, grav, last_action)
        last_action = 0.1 * rng.standard_normal(29)
    return enc_obs, window, log


def run_parity():
    actor, info = load_actor(dtype=torch.float64)
    engine = SonicEngine()  # CPU/GPU ONNX
    rng = np.random.default_rng(20260827)

    enc_list, dec_list = [], []
    tok_onnx_list, act_onnx_list = [], []
    for _ in range(N_SAMPLES):
        enc_obs, _win, log = _make_sample(rng)
        tok_onnx = engine.encode(enc_obs)                       # (64,)
        dec_obs = SO.assemble_decoder_obs(tok_onnx, log)        # (994,) with tokens in [:64]
        act_onnx = engine.decode(dec_obs)                       # (29,)
        enc_list.append(enc_obs)
        dec_list.append(dec_obs)
        tok_onnx_list.append(tok_onnx)
        act_onnx_list.append(act_onnx)

    enc_b = np.stack(enc_list).astype(np.float32)   # (N,1762)
    dec_b = np.stack(dec_list).astype(np.float32)   # (N,994)
    tok_onnx = np.stack(tok_onnx_list)              # (N,64)
    act_onnx = np.stack(act_onnx_list)              # (N,29)

    with torch.no_grad():
        tok_torch = actor.encode_g1(enc_b).cpu().numpy()               # (N,64)
        act_dec_torch = actor.decode_g1(dec_b).cpu().numpy()           # (N,29) decoder-only, same tokens
        act_full_torch = actor.forward_g1(enc_b, dec_b).cpu().numpy()  # (N,29) full actor path

    tok_err = float(np.abs(tok_torch - tok_onnx).max())
    dec_err = float(np.abs(act_dec_torch - act_onnx).max())
    full_err = float(np.abs(act_full_torch - act_onnx).max())
    # consistency: full path (actor tokens) vs decoder-only (onnx tokens) — equal iff tokens match
    tok_consistency = float(np.abs(act_full_torch - act_dec_torch).max())

    result = {
        "env": "env_isaaclab_2.3.2",
        "n_samples": N_SAMPLES,
        "load": {
            "loaded_tensors": info["loaded"],
            "missing_keys": info["missing"],
            "unexpected_keys": info["unexpected"],
        },
        "encoder_fsq_token_max_abs_err": tok_err,
        "decoder_only_action_max_abs_err": dec_err,
        "full_path_action_max_abs_err": full_err,
        "full_vs_deconly_consistency": tok_consistency,
        "tolerances": {"tokens": TOK_TOL, "action": ACT_TOL},
        "pass": bool(tok_err <= TOK_TOL and dec_err <= ACT_TOL and full_err <= ACT_TOL),
    }
    return result


def test_actor_parity():
    r = run_parity()
    assert r["load"]["unexpected_keys"] == [], r["load"]
    assert r["encoder_fsq_token_max_abs_err"] <= TOK_TOL, f"encoder tokens diverge: {r}"
    assert r["decoder_only_action_max_abs_err"] <= ACT_TOL, f"decoder diverges: {r}"
    assert r["full_path_action_max_abs_err"] <= ACT_TOL, f"full path diverges: {r}"


if __name__ == "__main__":
    r = run_parity()
    out = _HERE / "parity_result.json"
    out.write_text(json.dumps(r, indent=2))
    print(json.dumps(r, indent=2))
    print(f"\n[parity] evidence -> {out}")
    print("[parity] GATE:", "PASS" if r["pass"] else "FAIL")
    sys.exit(0 if r["pass"] else 1)
