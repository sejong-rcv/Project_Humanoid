#!/usr/bin/env python3
"""P4 sim2sim gate bridge: merged training ckpt -> deploy-format decoder ONNX.

Takes a checkpoint whose g1_dyn LoRA has been folded to plain Linears (merge_keep_env.py) and
exports JUST the g1_dyn decoder MLP (994 -> 2048 x2 -> 1024 x2 -> 512 x2 -> 29, SiLU) as an ONNX
matching gear_sonic_deploy/policy/release/model_decoder.onnx's interface exactly:
    input  obs_dict [1, 994] float32   ->   output  action [1, 29] float32
The deploy encoder (frozen, untouched by training) keeps using the release model_encoder.onnx.
sonic_engine reads SONIC_DEC_ONNX to swap the decoder path at runtime.

Usage: conda run -n env_isaaclab_2.3.2 python export_decoder_onnx.py <merged.pt> <out.onnx>
Parity context: test_actor_parity.py already proved this torch MLP == the release decoder ONNX at
zero-shot; a folded ckpt differs only in the 7 Linear weights.
"""
import sys
import torch
import torch.nn as nn

DECODER_DIM, NUM_JOINTS = 994, 29
HIDDEN = [2048, 2048, 1024, 1024, 512, 512]
PREFIX = "actor_module.decoders.g1_dyn.module."


def build_mlp():
    dims = [DECODER_DIM] + HIDDEN
    layers = []
    for i in range(len(HIDDEN)):
        layers += [nn.Linear(dims[i], dims[i + 1]), nn.SiLU()]
    layers += [nn.Linear(HIDDEN[-1], NUM_JOINTS)]
    return nn.Sequential(*layers)


def main():
    ckpt_path, out_path = sys.argv[1], sys.argv[2]
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    psd = ck["policy_state_dict"]
    keys = sorted(k for k in psd if k.startswith(PREFIX))
    assert keys, f"no {PREFIX}* keys — LoRA 폴드 전 ckpt인지 확인 (merge_keep_env.py 먼저)"
    assert not any(".A." in k or ".B." in k or ".base." in k for k in keys), "LoRA 미폴드 ckpt"
    mlp = build_mlp()
    sd = {k[len(PREFIX):]: v for k, v in psd.items() if k.startswith(PREFIX)}
    missing, unexpected = mlp.load_state_dict(sd, strict=True), None
    mlp.eval()

    class Dec(nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, obs_dict): return self.m(obs_dict)

    dec = Dec(mlp)
    dummy = torch.zeros(1, DECODER_DIM)
    torch.onnx.export(dec, dummy, out_path, input_names=["obs_dict"], output_names=["action"],
                      opset_version=17, dynamic_axes=None)
    # smoke: onnxruntime parity vs torch on random input
    import numpy as np, onnxruntime as ort
    x = np.random.randn(1, DECODER_DIM).astype(np.float32)
    with torch.no_grad():
        yt = dec(torch.from_numpy(x)).numpy()
    yo = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"]).run(None, {"obs_dict": x})[0]
    err = float(abs(yt - yo).max())
    print(f"exported {out_path}  parity(torch vs onnx) max|err|={err:.2e}")
    assert err < 1e-4


if __name__ == "__main__":
    main()
