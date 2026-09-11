"""학습 NPZ(retargeting/tools/pkl_to_npz.py 산출, 로브로스 계약) → torch 다중 clip 모션.

NPZ 는 wxyz·34 바디·23 관절(STUDENT 순서)·50 Hz. 여기서 로봇 articulation 의 관절/바디 인덱스로 이름 매핑하고
xyzw 로 바꾸며, 추적 바디 14개만 남긴다. 학생 관측용 앵커 프레임 파생값(body_pos_b, anchor_*_vel_b)은
14 바디 기준으로 재계산한다(NPZ 의 body_*_b 와 같은 정의: R_anchorᵀ(p − p_anchor)).
"""
from __future__ import annotations

import numpy as np
import torch

from . import quat as Q


class MultiClipMotion:
    def __init__(self, npz_path, robot_joint_names, robot_body_names, track_body_names,
                 anchor_body_name="base_link", device="cpu", expected_fps=50.0,
                 joint_name_map=None, body_name_map=None, reset_root_body_name=None):
        """joint_name_map / body_name_map: NPZ(계약) 이름 → 로봇 articulation 이름 (다른 USD 자산용, 기본 항등).
        reset_root_body_name: 리셋 때 articulation root 에 쓸 NPZ 바디 (기본 = 앵커; 루트≠앵커인 골반 루트 USD 용)."""
        jm = dict(joint_name_map or {}); bm = dict(body_name_map or {})
        rj = lambda n: jm.get(n, n); rb = lambda n: bm.get(n, n)  # noqa: E731
        d = np.load(npz_path, allow_pickle=False)
        self.path = str(npz_path)
        self.fps = float(np.asarray(d["fps"]).reshape(-1)[0])
        if abs(self.fps - expected_fps) > 1e-6:
            raise ValueError(f"NPZ fps {self.fps} ≠ 정책 fps {expected_fps}: {npz_path}")
        joint_names = [str(x) for x in d["joint_names"]]
        body_names = [str(x) for x in d["body_names"]]
        robot_joint_names, robot_body_names = list(robot_joint_names), list(robot_body_names)
        missing = [rj(n) for n in joint_names if rj(n) not in robot_joint_names] + [rb(n) for n in track_body_names if rb(n) not in robot_body_names]
        if missing:
            raise ValueError(f"로봇에 없는 이름: {missing}")
        root_name = reset_root_body_name or anchor_body_name
        missing = [n for n in list(track_body_names) + [root_name] if n not in body_names]
        if missing:
            raise ValueError(f"NPZ 에 없는 추적 바디: {missing}")
        f32 = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=device)  # noqa: E731

        self.device = device
        self.joint_names = joint_names
        self.track_body_names = list(track_body_names)
        self.joint_ids = torch.tensor([robot_joint_names.index(rj(n)) for n in joint_names], dtype=torch.long, device=device)
        self.body_ids = torch.tensor([robot_body_names.index(rb(n)) for n in track_body_names], dtype=torch.long, device=device)
        self.anchor_idx = self.track_body_names.index(anchor_body_name)
        sel = [body_names.index(n) for n in track_body_names]

        self.joint_pos = f32(d["joint_pos"])
        self.joint_vel = f32(d["joint_vel"])
        self.body_pos_w = f32(d["body_pos_w"][:, sel])
        self.body_quat_w = Q.wxyz_to_xyzw(f32(d["body_quat_w"][:, sel]))
        self.body_lin_vel_w = f32(d["body_lin_vel_w"][:, sel])
        self.body_ang_vel_w = f32(d["body_ang_vel_w"][:, sel])
        ri = body_names.index(root_name)   # 리셋용 루트 바디 포즈/속도 (앵커와 같으면 body_*[:, anchor_idx] 와 동일)
        self.root_pos_w = f32(d["body_pos_w"][:, ri])
        self.root_quat_w = Q.wxyz_to_xyzw(f32(d["body_quat_w"][:, ri]))
        self.root_lin_vel_w = f32(d["body_lin_vel_w"][:, ri])
        self.root_ang_vel_w = f32(d["body_ang_vel_w"][:, ri])
        self.num_frames = int(self.joint_pos.shape[0])

        qa = self.body_quat_w[:, self.anchor_idx]
        pa = self.body_pos_w[:, self.anchor_idx]
        n_b = len(track_body_names)
        self.body_pos_b = Q.quat_apply_inverse(qa[:, None, :].expand(-1, n_b, -1), self.body_pos_w - pa[:, None, :])
        self.anchor_lin_vel_b = Q.quat_apply_inverse(qa, self.body_lin_vel_w[:, self.anchor_idx])
        self.anchor_ang_vel_b = Q.quat_apply_inverse(qa, self.body_ang_vel_w[:, self.anchor_idx])

        offsets = np.asarray(d["clip_offsets"], dtype=np.int64)
        if offsets[0] != 0 or offsets[-1] != self.num_frames:
            raise ValueError(f"clip_offsets {offsets.tolist()} vs T={self.num_frames}")
        weights = np.asarray(d["clip_weights"], dtype=np.float64)
        self.clip_names = [str(x) for x in d["clip_names"]]
        self.clip_offsets = torch.as_tensor(offsets, device=device)
        self.clip_weights = torch.as_tensor(weights / weights.sum(), dtype=torch.float32, device=device)
        lengths = np.diff(offsets)
        clip_of_frame = np.repeat(np.arange(len(lengths)), lengths)
        self.clip_of_frame = torch.as_tensor(clip_of_frame, device=device)
        self.clip_end = self.clip_offsets[self.clip_of_frame + 1]
