"""BeyondMimic 적응 샘플링의 다중 clip 확장.

전역 프레임 축을 clip 별로 bin_seconds 짜리 bin 으로 나눈다(clip 경계를 넘지 않음). bin 확률은
clip 가중(프레임 수 배율)을 bin 수로 나눈 기본값에 (실패 EMA + 균일 바닥) 을 곱한다. 실패 EMA 는
BeyondMimic 과 같이 alpha 로 갱신한다.
"""
from __future__ import annotations

import math

import torch


class AdaptiveClipSampler:
    def __init__(self, clip_offsets, clip_weights, fps, bin_seconds=1.0, uniform_ratio=0.1, alpha=0.001, device="cpu"):
        offsets = torch.as_tensor(clip_offsets, dtype=torch.long).cpu()
        weights = torch.as_tensor(clip_weights, dtype=torch.float32).cpu()
        weights = weights / weights.sum()
        frames_per_bin = max(1, int(round(fps * bin_seconds)))
        starts, ends, clips = [], [], []
        for c in range(len(offsets) - 1):
            s, e = int(offsets[c]), int(offsets[c + 1])
            n_bins = max(1, math.ceil((e - s) / frames_per_bin))
            for b in range(n_bins):
                starts.append(s + b * frames_per_bin)
                ends.append(min(e, s + (b + 1) * frames_per_bin))
                clips.append(c)
        self.device = device
        self.bin_start = torch.tensor(starts, dtype=torch.long, device=device)
        self.bin_end = torch.tensor(ends, dtype=torch.long, device=device)
        self.bin_clip = torch.tensor(clips, dtype=torch.long, device=device)
        self.num_bins = len(starts)
        bins_per_clip = torch.bincount(self.bin_clip.cpu(), minlength=len(weights)).float()
        self.bin_base = (weights[self.bin_clip.cpu()] / bins_per_clip[self.bin_clip.cpu()]).to(device)
        self.bin_of_frame = torch.repeat_interleave(torch.arange(self.num_bins, device=device), (self.bin_end - self.bin_start))
        self.uniform_ratio, self.alpha = uniform_ratio, alpha
        self.fail_ema = torch.zeros(self.num_bins, device=device)
        self._current_fail = torch.zeros(self.num_bins, device=device)

    def record_failures(self, frames):
        bins = self.bin_of_frame[torch.as_tensor(frames, device=self.device).long()]
        self._current_fail += torch.bincount(bins, minlength=self.num_bins).float()

    def update_ema(self):
        self.fail_ema = self.alpha * self._current_fail + (1.0 - self.alpha) * self.fail_ema
        self._current_fail.zero_()

    def probabilities(self):
        p = self.bin_base * (self.fail_ema + self.uniform_ratio / self.num_bins)
        return p / p.sum()

    def sample(self, n):
        p = self.probabilities()
        bins = torch.multinomial(p, n, replacement=True)
        span = (self.bin_end[bins] - self.bin_start[bins]).float()
        frames = self.bin_start[bins] + (torch.rand(n, device=self.device) * span).long()
        return torch.minimum(frames, self.bin_end[bins] - 1)

    def metrics(self):
        p = self.probabilities()
        entropy = -(p * (p + 1e-12).log()).sum() / math.log(max(self.num_bins, 2))
        return {"entropy": float(entropy), "top1_prob": float(p.max()), "top1_bin": float(p.argmax()) / self.num_bins}
