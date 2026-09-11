"""Any2Any LoRA policy module for the SONIC g1_dyn decoder (S3 P2.3).

Wraps the parity-verified `SonicActorG1` (P2.1) so the dynamics decoder `g1_dyn`'s 7 Linear
(Gemm) layers get LoRA adapters `W' = W + (alpha/r)*B*A`, while the encoder(s) + FSQ quantizer +
the g1_dyn base weights (and g1_kin) stay FROZEN. This is the Any2Any transfer recipe (strategy
doc 2026-08-25 §2.4, design doc 2026-08-27 §1): LoRA on D_c's 7 Gemm, r=16, alpha=16, zero-init B
(so LoRA-off == the pretrained decoder at init -> zero-shot preserved).

Only the LoRA A/B params train. At eval, `merge()` folds `W' = W + (alpha/r)*B*A` back into plain
Linears for ONNX export. Isaac-free, pure PyTorch.

Design authority: docs/superpowers/specs/2026-08-27-s3-any2any-lora-design.md §1, P2.3.
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn

from sonic_lora.load_actor import SonicActorG1


class LoRALinear(nn.Module):
    """`nn.Linear` wrapped with a low-rank adapter: y = base(x) + (alpha/r)*B(A(x)).

    `base` is the pretrained Linear, frozen. `A: Linear(in, r)` and `B: Linear(r, out)` (both
    bias-free) are the only trainable params. B is zero-initialized so at init the wrap is
    transparent (y == base(x) exactly), which is what preserves the zero-shot policy.
    """

    def __init__(self, base: nn.Linear, r: int = 16, alpha: int = 16):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        w = base.weight
        self.A = nn.Linear(base.in_features, r, bias=False).to(dtype=w.dtype, device=w.device)
        self.B = nn.Linear(r, base.out_features, bias=False).to(dtype=w.dtype, device=w.device)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))  # standard LoRA A init
        nn.init.zeros_(self.B.weight)  # zero-init B -> LoRA-off at init

    def forward(self, x):
        return self.base(x) + self.scaling * self.B(self.A(x))

    def merged_weight(self):
        """W' = W + (alpha/r)*B*A  (out, in)."""
        return self.base.weight + self.scaling * (self.B.weight @ self.A.weight)

    def merged_linear(self):
        """A plain `nn.Linear` carrying the merged weight (+ base bias); no adapter."""
        lin = nn.Linear(
            self.base.in_features, self.base.out_features, bias=self.base.bias is not None
        ).to(dtype=self.base.weight.dtype, device=self.base.weight.device)
        with torch.no_grad():
            lin.weight.copy_(self.merged_weight())
            if self.base.bias is not None:
                lin.bias.copy_(self.base.bias)
        return lin


class SonicLoRAActor(nn.Module):
    """`SonicActorG1` with LoRA on the g1_dyn decoder's 7 Linears; everything else frozen.

    Drop-in for the g1 action path: `encode_g1` / `decode_g1` / `forward_g1` delegate to the wrapped
    actor (whose g1_dyn now runs through LoRALinear). Only the LoRA A/B params have
    requires_grad=True.

    NOTE: wraps the passed `actor` IN PLACE (its g1_dyn Linears are replaced with LoRALinear). Pass a
    dedicated instance; deepcopy first if you also need the pristine actor.
    """

    def __init__(self, actor: SonicActorG1, r: int = 16, alpha: int = 16):
        super().__init__()
        self.actor = actor
        self.r = r
        self.alpha = alpha

        seq = actor.decoders["g1_dyn"].module  # nn.Sequential(Linear, SiLU, ...)
        for idx in [i for i, m in enumerate(seq) if isinstance(m, nn.Linear)]:
            seq[idx] = LoRALinear(seq[idx], r=r, alpha=alpha)

        # Freeze everything, then re-enable only the LoRA A/B params.
        for p in self.parameters():
            p.requires_grad_(False)
        for m in self.modules():
            if isinstance(m, LoRALinear):
                m.A.weight.requires_grad_(True)
                m.B.weight.requires_grad_(True)

    # -- drop-in g1 action-path delegates ------------------------------------
    def encode_g1(self, enc_obs_1762):
        return self.actor.encode_g1(enc_obs_1762)

    def decode_g1(self, dec_obs_994):
        return self.actor.decode_g1(dec_obs_994)

    def forward_g1(self, enc_obs_1762, dec_obs_994):
        return self.actor.forward_g1(enc_obs_1762, dec_obs_994)

    # -- LoRA param access / persistence -------------------------------------
    def lora_parameters(self):
        """Iterator over the trainable LoRA A/B params only."""
        return (p for p in self.parameters() if p.requires_grad)

    def lora_state_dict(self):
        return {n: p.detach().cpu().clone() for n, p in self.named_parameters() if p.requires_grad}

    def save_lora(self, path):
        torch.save(self.lora_state_dict(), path)

    def load_lora(self, path):
        sd = torch.load(path, map_location="cpu")
        self.load_state_dict(sd, strict=False)  # loads only the LoRA keys present in `sd`

    # -- eval-time merge (for ONNX export) -----------------------------------
    def merge(self) -> SonicActorG1:
        """Return a plain `SonicActorG1` with g1_dyn's LoRA folded into merged Linears.

        `W' = W + (alpha/r)*B*A` per Any2Any. The result has no adapters, so it exports/runs as the
        original decoder shape.
        """
        merged = copy.deepcopy(self.actor)
        seq = merged.decoders["g1_dyn"].module
        for idx, child in enumerate(seq):
            if isinstance(child, LoRALinear):
                seq[idx] = child.merged_linear()
        return merged

    @property
    def _dtype(self):
        return self.actor._dtype
