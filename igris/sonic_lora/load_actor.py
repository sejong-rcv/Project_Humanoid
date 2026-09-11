"""Load the trainable SONIC actor (g1 path) from `sonic_release/last.pt` (S3 P2.1).

Reconstructs the *real* gear_sonic modules (`BaseModule` MLPs + `vector_quantize_pytorch.FSQ`)
exactly as `all_mlp_v1.yaml` / `sonic_release.yaml` build them, then loads the checkpoint's
`policy_state_dict.actor_module.*` weights into them. Exposes the g1-mode forward so Phase 2 can
LoRA the `g1_dyn` decoder while freezing the encoder + FSQ.

Why not `torch.load(...)` the object directly: the checkpoint pickles `trl.trainer.{utils,ppo_config}`
classes the shipped `gear_sonic/trl` lacks, so a naive load raises. We only need the *tensors*, so a
stub-unpickler injects a placeholder class for any missing import and we keep only the state_dict.

Design authority: docs/superpowers/specs/2026-08-27-s3-any2any-lora-design.md §2, §3 P2.1.
Env: run under conda `env_isaaclab_2.3.2` (has torch, tensordict, vector_quantize_pytorch, onnxruntime).

Established facts baked in here (see spec + P2.1 report):
  - g1 encoder MLP: 640 -> 2048 -> 1024 -> 512 -> 512 -> 64 (SiLU), output viewed (B,2,32).
  - FSQ(levels=[32]*32): parameter-free, deterministic; quantizes each 32-dim token.
  - g1_dyn decoder MLP: 994 -> 2048 -> 2048 -> 1024 -> 1024 -> 512 -> 512 -> 29 (SiLU).
  - encoder-obs (1762, g1 mode) -> 640 encoder input:
      jpos = obs[4:294], jvel = obs[294:584], anchor = obs[601:661]
      command_nonflat = cat([jpos, jvel]).reshape(10,58)      # == command_multi_future_nonflat
      enc_in = cat([command_nonflat, anchor.reshape(10,6)], -1) -> (10,64)   # frame-major
    -> reproduces model_encoder.onnx tokens to 0.0 (FSQ deterministic).
  - decoder-obs (994) = [token_flattened(64), proprioception(930)].
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# --- repo layout -------------------------------------------------------------
_HERE = Path(__file__).resolve().parent            # .../igris/sonic_lora
_REPO = _HERE.parent                               # .../igris
_GEAR_SONIC_ROOT = _REPO / "GR00T-WholeBodyControl"  # holds the `gear_sonic` package
if str(_GEAR_SONIC_ROOT) not in sys.path:
    sys.path.insert(0, str(_GEAR_SONIC_ROOT))

from omegaconf import OmegaConf  # noqa: E402

from gear_sonic.trl.modules.base_module import BaseModule  # noqa: E402  (real module class)
from vector_quantize_pytorch.finite_scalar_quantization import FSQ  # noqa: E402

DEFAULT_CKPT = _GEAR_SONIC_ROOT / "sonic_release" / "last.pt"

# --- fixed dims (spec §2 / observation_config, verified against last.pt shapes) ---
NUM_JOINTS = 29
NUM_FUTURE_FRAMES = 10
TOKEN_DIM = 32
MAX_NUM_TOKENS = 2
TOKEN_TOTAL_DIM = TOKEN_DIM * MAX_NUM_TOKENS  # 64
ENCODER_DIM = 1762
DECODER_DIM = 994

# encoder-obs (1762) g1-mode block offsets (mirror sim_local/tools/sonic/sonic_obs.py)
_ENC_MJPOS = 4      # motion_joint_positions_10frame_step5   (290)
_ENC_MJVEL = 294    # motion_joint_velocities_10frame_step5  (290)
_ENC_ANCHOR = 601   # motion_anchor_orientation_10frame_step5 (60)


# --- stub-unpickler checkpoint load -----------------------------------------
class _StubClass:
    """Placeholder for pickled classes the local trl package lacks (args/config objects)."""

    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        self.__dict__.update(state if isinstance(state, dict) else {})

    def __reduce__(self):
        return (_StubClass, ())


class _StubUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except Exception:
            return type(name, (_StubClass,), {})


class _StubPickleModule:
    Unpickler = _StubUnpickler

    @staticmethod
    def load(f, **kwargs):
        return _StubUnpickler(f).load()


def load_checkpoint(path=DEFAULT_CKPT):
    """Load last.pt via the stub-unpickler. Returns the top dict.

    Keys: policy_state_dict, value_state_dict, optimizer_state_dict, lr_scheduler_state_dict,
    state, args, env_state_dict. Actor weights live under policy_state_dict['actor_module.*'].
    """
    return torch.load(
        str(path), map_location="cpu", weights_only=False, pickle_module=_StubPickleModule
    )


# --- real-module builders (BaseModule with explicit dims == the yaml build) ---
def _MLP_LC(hidden):
    # BaseModule uses attribute access (module_config_dict.layer_config) -> needs OmegaConf.
    return OmegaConf.create(
        {"layer_config": {"type": "MLP", "hidden_dims": list(hidden), "activation": "SiLU"}}
    )


def _base_mlp(input_dim, output_dim, hidden, n_in_temporal=None, n_out_temporal=None):
    """Instantiate the real gear_sonic BaseModule as an MLP with explicit dims.

    input_dim/output_dim are the *per-step* dims; BaseModule multiplies them by the temporal
    counts, so the resulting nn.Sequential matches the checkpoint's Linear shapes exactly.
    """
    return BaseModule(
        obs_dim_dict={},
        module_config_dict=_MLP_LC(hidden),
        input_dim=input_dim,
        output_dim=output_dim,
        num_input_temporal_dims=n_in_temporal,
        num_output_temporal_dims=n_out_temporal,
    )


class SonicActorG1(nn.Module):
    """The trainable SONIC actor restricted to the g1 encoder path + both decoders.

    Submodule names mirror the checkpoint (`encoders.{g1,teleop,smpl}`, `decoders.{g1_dyn,g1_kin}`,
    `quantizer`) so `policy_state_dict['actor_module.*']` loads by name. teleop/smpl/g1_kin are
    built (and their weights loaded) only so the load is complete + strict-checkable; the g1
    deterministic action path uses just `encoders.g1` -> `quantizer` -> `decoders.g1_dyn`.
    """

    def __init__(self):
        super().__init__()
        enc_hidden = [2048, 1024, 512, 512]
        # g1 encoder: per-frame 64 (58 command + 6 anchor) x10 -> 640; out 32 x2 -> 64.
        self.encoders = nn.ModuleDict(
            {
                "g1": _base_mlp(64, TOKEN_DIM, enc_hidden, NUM_FUTURE_FRAMES, MAX_NUM_TOKENS),
                "teleop": _base_mlp(267, TOKEN_DIM, enc_hidden, None, MAX_NUM_TOKENS),
                "smpl": _base_mlp(840, TOKEN_DIM, enc_hidden, None, MAX_NUM_TOKENS),
            }
        )
        self.quantizer = FSQ(levels=[TOKEN_DIM] * TOKEN_DIM)  # parameter-free, deterministic
        self.decoders = nn.ModuleDict(
            {
                # g1_dyn: [token_flattened(64) + proprioception(930)] = 994 -> 29
                "g1_dyn": _base_mlp(DECODER_DIM, NUM_JOINTS, [2048, 2048, 1024, 1024, 512, 512]),
                # g1_kin: token(64) -> 640 (kinematic recon head; unused on the action path)
                "g1_kin": _base_mlp(TOKEN_TOTAL_DIM, 640, enc_hidden),
            }
        )

    # -- frozen encoder + FSQ -> tokens (Phase 2 freezes this) ---------------
    def encode_g1(self, enc_obs_1762):
        """(B,1762) or (1762,) encoder-obs -> (B,64) FSQ tokens, matching model_encoder.onnx."""
        x = torch.as_tensor(enc_obs_1762, dtype=self._dtype).reshape(-1, ENCODER_DIM)
        b = x.shape[0]
        jpos = x[:, _ENC_MJPOS:_ENC_MJPOS + 290]
        jvel = x[:, _ENC_MJVEL:_ENC_MJVEL + 290]
        anchor = x[:, _ENC_ANCHOR:_ENC_ANCHOR + 60].reshape(b, NUM_FUTURE_FRAMES, 6)
        command = torch.cat([jpos, jvel], dim=1).reshape(b, NUM_FUTURE_FRAMES, 58)
        enc_in = torch.cat([command, anchor], dim=-1)  # (B,10,64), frame-major
        latent = self.encoders["g1"](enc_in)           # (B,2,32) via temporal reshape
        codes, _ = self.quantizer(latent)              # (B,2,32)
        return codes.reshape(b, TOKEN_TOTAL_DIM)        # (B,64)

    # -- g1_dyn decoder (Phase 2 LoRAs this) ---------------------------------
    def decode_g1(self, dec_obs_994):
        """(B,994) or (994,) decoder-obs -> (B,29) action, matching model_decoder.onnx.

        Uses whatever tokens are already in dec_obs[...,:64] (the deployed pipeline puts the
        encoder tokens there). For the true end-to-end actor path use forward_g1().
        """
        x = torch.as_tensor(dec_obs_994, dtype=self._dtype).reshape(-1, DECODER_DIM)
        return self.decoders["g1_dyn"](x)

    # -- full g1 deterministic action path (encoder feeds decoder) -----------
    def forward_g1(self, enc_obs_1762, dec_obs_994):
        """Actor g1 path: encode -> replace token block -> g1_dyn -> (B,29) action mean.

        The proprioception block (dec_obs[...,64:]) is taken as given; the token block is
        overwritten with this actor's own encoder tokens (that is what makes it the *actor*,
        not just the decoder replayed on deployed tokens).
        """
        tokens = self.encode_g1(enc_obs_1762)          # (B,64)
        dec = torch.as_tensor(dec_obs_994, dtype=self._dtype).reshape(-1, DECODER_DIM).clone()
        dec[:, :TOKEN_TOTAL_DIM] = tokens
        return self.decoders["g1_dyn"](dec)

    @property
    def _dtype(self):
        return next(self.parameters()).dtype


def load_actor(ckpt_path=DEFAULT_CKPT, dtype=torch.float64):
    """Build SonicActorG1 and load the checkpoint's actor weights.

    Returns (actor, info) where info = {
        'missing': [...], 'unexpected': [...], 'loaded': int, 'std': tensor|None
    }. `missing` is expected to contain ONLY the FSQ quantizer's deterministic buffers
    (they are recomputed from `levels`, not learned); `unexpected` must be empty.
    """
    ckpt = load_checkpoint(ckpt_path)
    psd = ckpt["policy_state_dict"]
    prefix = "actor_module."
    actor_sd = {k[len(prefix):]: v for k, v in psd.items() if k.startswith(prefix)}

    actor = SonicActorG1().to(dtype)
    actor.eval()
    actor_sd = {k: v.to(dtype) for k, v in actor_sd.items()}
    res = actor.load_state_dict(actor_sd, strict=False)

    info = {
        "missing": list(res.missing_keys),
        "unexpected": list(res.unexpected_keys),
        "loaded": len(actor_sd),
        "std": psd.get("std"),
    }
    # sanity: only quantizer buffers may be "missing"; nothing may be unexpected.
    bad_missing = [k for k in info["missing"] if not k.startswith("quantizer.")]
    assert not bad_missing, f"unexpected MISSING keys (not quantizer buffers): {bad_missing}"
    assert not info["unexpected"], f"unexpected keys in checkpoint: {info['unexpected']}"
    return actor, info


if __name__ == "__main__":
    actor, info = load_actor()
    print(f"[load_actor] loaded {info['loaded']} actor tensors")
    print(f"  missing (quantizer buffers, expected): {info['missing']}")
    print(f"  unexpected: {info['unexpected']}")
    # smoke: random obs -> finite tokens + action
    rng = np.random.default_rng(0)
    enc = rng.standard_normal(ENCODER_DIM).astype(np.float32)
    dec = rng.standard_normal(DECODER_DIM).astype(np.float32)
    with torch.no_grad():
        tok = actor.encode_g1(enc).numpy().reshape(-1)
        act = actor.forward_g1(enc, dec).numpy().reshape(-1)
    assert tok.shape == (64,) and act.shape == (29,)
    assert np.all(np.isfinite(tok)) and np.all(np.isfinite(act))
    print(f"  smoke OK: tokens[:4]={np.round(tok[:4], 4)} action[:4]={np.round(act[:4], 4)}")
