"""Merge trained IGRIS-C LoRA into g1_dyn and emit a plain (deployable) actor state_dict (S3 P2.5).

A gear_sonic training checkpoint stores the g1_dyn decoder as LoRA-wrapped Linears:
    actor_module.decoders.g1_dyn.module.{i}.base.weight / .base.bias   (frozen pretrained)
    actor_module.decoders.g1_dyn.module.{i}.A.weight                   (16, in)  trained
    actor_module.decoders.g1_dyn.module.{i}.B.weight                   (out, 16) trained
This folds each into a plain Linear `W' = W + (alpha/r)·B·A` (b' = base.bias), producing keys
    actor_module.decoders.g1_dyn.module.{i}.weight / .bias
so the result matches the ORIGINAL (pre-LoRA) SONIC actor structure — loadable into the config-built
Actor or the P2.1 SonicActorG1, and exportable to the S2 deployment ONNX.

Encoders / FSQ / g1_kin were frozen, so they pass through unchanged.

Usage: python merge_lora_ckpt.py <training_last.pt> <out_merged.pt> [--scaling 1.0]
Isaac-free (CPU). alpha/r = 16/16 -> scaling 1.0 (Any2Any default; override if r/alpha changed).
"""

import argparse

import torch


def merge_lora_state_dict(psd, scaling=1.0, dyn_prefix="actor_module.decoders.g1_dyn.module."):
    """Return a new policy_state_dict with g1_dyn LoRA folded into plain Linear weights."""
    out = {}
    # collect the LoRA-wrapped layer indices
    lora_idx = sorted({
        int(k[len(dyn_prefix):].split(".")[0])
        for k in psd if k.startswith(dyn_prefix) and (".A." in k or ".B." in k or ".base." in k)
    })
    merged_layers = 0
    for k, v in psd.items():
        if k.startswith(dyn_prefix):
            # e.g. "...module.0.base.weight" -> layer 0, sub "base.weight"
            rest = k[len(dyn_prefix):]
            i = int(rest.split(".")[0])
            sub = rest[len(str(i)) + 1:]
            if i in lora_idx:
                # handle only base.weight here; fold A/B; drop raw A/B/base keys
                if sub == "base.weight":
                    A = psd[f"{dyn_prefix}{i}.A.weight"]
                    B = psd[f"{dyn_prefix}{i}.B.weight"]
                    out[f"{dyn_prefix}{i}.weight"] = v + scaling * (B @ A)
                    merged_layers += 1
                elif sub == "base.bias":
                    out[f"{dyn_prefix}{i}.bias"] = v
                # A.weight / B.weight: dropped (folded)
                continue
        out[k] = v
    return out, merged_layers, len(lora_idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--scaling", type=float, default=1.0, help="alpha/r (16/16 -> 1.0)")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    psd = ck["policy_state_dict"]
    merged, n_merged, n_lora = merge_lora_state_dict(psd, scaling=args.scaling)

    # sanity: no LoRA/base keys remain; merged Linear count == LoRA layer count
    leftover = [k for k in merged if (".A." in k or ".B." in k or ".base." in k)]
    assert not leftover, f"leftover LoRA/base keys: {leftover[:4]}"
    assert n_merged == n_lora == 7, f"expected 7 merged g1_dyn Linears, got merged={n_merged} lora={n_lora}"
    # verify shapes match the original (994->2048 ... ->29)
    w0 = merged["actor_module.decoders.g1_dyn.module.0.weight"]
    w12 = merged["actor_module.decoders.g1_dyn.module.12.weight"]
    assert tuple(w0.shape) == (2048, 994) and tuple(w12.shape) == (29, 512), (w0.shape, w12.shape)

    torch.save({"policy_state_dict": merged}, args.out)
    print(f"merged {n_merged} g1_dyn LoRA layers (scaling={args.scaling}); "
          f"wrote plain actor state_dict -> {args.out}")


if __name__ == "__main__":
    main()
