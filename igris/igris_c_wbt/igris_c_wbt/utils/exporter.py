"""학생 MLPModel → 배포 ONNX (student_130.onnx 와 같은 계약: obs[1,1601] → actions[1,23], opset 18,
정규화가 그래프에 포함, 로브로스 메타데이터 키)."""
from __future__ import annotations

import copy
import os

import onnx
import torch
import torch.nn as nn


def csv(values, decimals: int = 3) -> str:
    return ",".join(f"{float(v):.{decimals}f}" for v in values)


class _StudentExport(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.norm = copy.deepcopy(model.obs_normalizer)
        self.mlp = copy.deepcopy(model.mlp)

    def forward(self, obs):
        return self.mlp(self.norm(obs))


def export_student_onnx(model, path: str, metadata: dict[str, str] | None = None, verbose: bool = False) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    wrapper = _StudentExport(model).to("cpu").eval()
    dummy = torch.zeros(1, model.obs_dim)
    torch.onnx.export(wrapper, dummy, path, export_params=True, opset_version=18, verbose=verbose,
                      input_names=["obs"], output_names=["actions"], dynamic_axes=None, dynamo=False)
    if metadata:
        g = onnx.load(path)
        for k, v in metadata.items():
            entry = g.metadata_props.add()
            entry.key, entry.value = k, str(v)
        onnx.save(g, path)
    return path


def build_metadata(env, run_path: str) -> dict[str, str]:
    """robros_lab attach_onnx_metadata 와 같은 키. env 는 학생 그룹이 있는 env(Distill/Eval)."""
    robot = env.scene["robot"]
    term = env.action_manager.get_term("joint_pos")
    jids = list(term._joint_ids)
    joint_names = [robot.joint_names[i] for i in jids]
    stiffness = robot.data.joint_stiffness.torch[0, jids].tolist()
    damping = robot.data.joint_damping.torch[0, jids].tolist()
    nominal = getattr(robot.data, "default_joint_pos_nominal", None)
    default = (nominal[jids] if nominal is not None else robot.data.default_joint_pos.torch[0, jids]).tolist()
    group = "student"
    obs_names = list(env.observation_manager.active_terms[group])
    cfgs = env.cfg.observations.student
    hist = [max(1, int(getattr(getattr(cfgs, n), "history_length", 0) or 1)) for n in obs_names]
    cmd_cfg = env.cfg.commands.motion
    scale = term._scale
    scale_str = f"{float(scale):.3g}" if not torch.is_tensor(scale) else csv(scale[0].tolist())
    return {
        "run_path": run_path,
        "joint_names": ",".join(joint_names),
        "joint_stiffness": csv(stiffness), "joint_damping": csv(damping),
        "default_joint_pos": csv(default),
        "command_names": "motion",
        "observation_group_names": group,
        "observation_names": ",".join(obs_names),
        "observation_history_lengths": csv(hist),
        "action_scale": scale_str,
        "anchor_body_name": cmd_cfg.anchor_body_name,
        "body_name_patterns": ",".join(cmd_cfg.body_names),
        "resolved_body_names": ",".join(cmd_cfg.body_names),
    }
