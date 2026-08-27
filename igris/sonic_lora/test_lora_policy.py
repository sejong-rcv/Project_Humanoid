"""Isaac-free unit tests for the g1_dyn LoRA policy module (S3 P2.3).

Uses random-init `SonicActorG1` (no 448M checkpoint needed): every property under test — wrap
transparency at init, freeze mask, gradient flow, merge fidelity — holds for any base weights.

Run from .../Project_Humanoid/igris:
  conda run -n env_isaaclab_2.3.2 python -m pytest sonic_lora/test_lora_policy.py -q
"""

from __future__ import annotations

import copy

import torch

from sonic_lora.load_actor import DECODER_DIM, ENCODER_DIM, NUM_JOINTS, SonicActorG1
from sonic_lora.lora_policy import LoRALinear, SonicLoRAActor

R, ALPHA = 16, 16


def _actor_pair(seed=0):
    """A pristine SonicActorG1 (float64) and a LoRA-wrapped deep copy of it."""
    torch.manual_seed(seed)
    ref = SonicActorG1().double().eval()
    lora = SonicLoRAActor(copy.deepcopy(ref), r=R, alpha=ALPHA).eval()
    return ref, lora


def test_lora_off_parity():
    """At init (B=0) the wrap is transparent: same action as the plain actor (<= 1e-6)."""
    ref, lora = _actor_pair()
    torch.manual_seed(1)
    enc = torch.randn(4, ENCODER_DIM, dtype=torch.float64)
    dec = torch.randn(4, DECODER_DIM, dtype=torch.float64)
    with torch.no_grad():
        a_ref = ref.forward_g1(enc, dec)
        a_lora = lora.forward_g1(enc, dec)
    diff = (a_ref - a_lora).abs().max().item()
    assert a_lora.shape == (4, NUM_JOINTS)
    assert diff <= 1e-6, f"LoRA-off parity broken: max|diff|={diff}"


def test_only_lora_trains():
    """requires_grad is True for exactly the LoRA A/B param-tensors (7 Linears * 2 = 14)."""
    _, lora = _actor_pair()
    n_trainable_tensors = sum(int(p.requires_grad) for p in lora.parameters())
    lora_tensors = [(n, p) for n, p in lora.named_parameters() if p.requires_grad]
    assert n_trainable_tensors == 14, f"expected 14 trainable tensors, got {n_trainable_tensors}"
    assert len(list(lora.lora_parameters())) == 14

    # everything else frozen
    for n, p in lora.named_parameters():
        if p.requires_grad:
            assert ".A.weight" in n or ".B.weight" in n, f"unexpected trainable param: {n}"

    # LoRA is a small fraction of the g1_dyn params (Any2Any-style low-rank adapter)
    g1_dyn = lora.actor.decoders["g1_dyn"].module
    base_params = sum(p.numel() for m in g1_dyn if isinstance(m, LoRALinear) for p in m.base.parameters())
    lora_params = sum(p.numel() for _, p in lora_tensors)
    frac = lora_params / base_params
    print(f"\nLoRA params: {lora_params:,} / g1_dyn base {base_params:,} = {frac:.2%}")
    assert 0.005 < frac < 0.10, f"LoRA fraction {frac:.2%} outside sane band"


def test_gradient_flows_to_B_not_base():
    """One backward step: LoRA B gets a nonzero grad; the frozen base gets none."""
    _, lora = _actor_pair()
    dec = torch.randn(2, DECODER_DIM, dtype=torch.float64)
    action = lora.decode_g1(dec)
    action.pow(2).sum().backward()

    b_grads = [m.B.weight.grad for m in lora.modules() if isinstance(m, LoRALinear)]
    assert all(g is not None for g in b_grads), "LoRA B got no grad"
    assert any(g.abs().max().item() > 0 for g in b_grads), "all LoRA B grads are zero"

    for m in lora.modules():
        if isinstance(m, LoRALinear):
            assert m.base.weight.grad is None, "frozen base weight received a grad"
            if m.base.bias is not None:
                assert m.base.bias.grad is None, "frozen base bias received a grad"


def test_merge_matches_lora_forward():
    """With B set nonzero, merge() (W'=W+(a/r)BA) reproduces the LoRA forward (<= 1e-5)."""
    _, lora = _actor_pair()
    torch.manual_seed(2)
    with torch.no_grad():
        for m in lora.modules():
            if isinstance(m, LoRALinear):
                m.B.weight.normal_(0, 0.02)  # make LoRA active

    merged = lora.merge()  # plain SonicActorG1, adapters folded in
    assert not any(isinstance(m, LoRALinear) for m in merged.decoders["g1_dyn"].module)

    dec = torch.randn(4, DECODER_DIM, dtype=torch.float64)
    with torch.no_grad():
        a_lora = lora.decode_g1(dec)
        a_merged = merged.decode_g1(dec)
    diff = (a_lora - a_merged).abs().max().item()
    assert diff <= 1e-5, f"merge unfaithful: max|diff|={diff}"


def test_save_load_lora_roundtrip(tmp_path):
    """save_lora/load_lora restores the adapter tensors exactly."""
    _, lora = _actor_pair()
    with torch.no_grad():
        for m in lora.modules():
            if isinstance(m, LoRALinear):
                m.B.weight.normal_(0, 0.02)
    dec = torch.randn(3, DECODER_DIM, dtype=torch.float64)
    before = lora.decode_g1(dec).detach()

    path = tmp_path / "adapter.pt"
    lora.save_lora(path)

    _, lora2 = _actor_pair()  # fresh (B=0)
    lora2.load_lora(path)
    after = lora2.decode_g1(dec).detach()
    assert (before - after).abs().max().item() <= 1e-12
