"""Fold g1_dyn LoRA into plain Linears while PRESERVING every other checkpoint key.

merge_lora_ckpt.py emits only {"policy_state_dict": ...}, which drops env_state_dict (observation
normalisation etc.). eval_agent_trl.py rebuilds the env from the checkpoint's sibling config.yaml and
needs those, so this variant keeps all top-level keys and rewrites policy_state_dict in place.

Usage: python merge_keep_env.py <training_ckpt.pt> <out.pt> [--scaling 1.0]
"""
import argparse
import torch
from merge_lora_ckpt import merge_lora_state_dict

ap = argparse.ArgumentParser()
ap.add_argument("ckpt"); ap.add_argument("out")
ap.add_argument("--scaling", type=float, default=1.0)
a = ap.parse_args()

ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
merged, n_merged, n_lora = merge_lora_state_dict(ck["policy_state_dict"], scaling=a.scaling)
leftover = [k for k in merged if (".A." in k or ".B." in k or ".base." in k)]
assert not leftover, f"leftover LoRA keys: {leftover[:4]}"
assert n_merged == n_lora == 7, f"expected 7 g1_dyn Linears, got {n_merged}/{n_lora}"
ck["policy_state_dict"] = merged
torch.save(ck, a.out)
print(f"merged {n_merged} g1_dyn LoRA layers; kept top-level keys: {sorted(ck.keys())}")
print(f"-> {a.out}")
