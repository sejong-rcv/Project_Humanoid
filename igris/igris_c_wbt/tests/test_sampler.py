import torch

from igris_c_wbt.motion.sampler import AdaptiveClipSampler


def make():
    # clip0: 100 frames (2 bins), clip1: 300 frames (6 bins) @ 50 Hz, 가중 0.25/0.75
    return AdaptiveClipSampler(torch.tensor([0, 100, 400]), torch.tensor([0.25, 0.75]), fps=50.0, bin_seconds=1.0)


def test_bins_respect_clip_boundaries():
    s = make()
    assert s.num_bins == 8
    assert s.bin_start.tolist() == [0, 50, 100, 150, 200, 250, 300, 350]
    assert s.bin_end.tolist() == [50, 100, 150, 200, 250, 300, 350, 400]
    assert s.bin_clip.tolist() == [0, 0, 1, 1, 1, 1, 1, 1]
    assert s.bin_of_frame[99].item() == 1 and s.bin_of_frame[100].item() == 2


def test_initial_probabilities_follow_clip_weights():
    s = make()
    p = s.probabilities()
    assert abs(p[:2].sum().item() - 0.25) < 1e-6 and abs(p[2:].sum().item() - 0.75) < 1e-6
    assert torch.allclose(p[:2], p[:2].mean().expand(2)) and torch.allclose(p[2:], p[2:].mean().expand(6))


def test_failures_raise_bin_probability_but_keep_floor():
    s = make()
    for _ in range(50):                                       # bin 3 에 매 갱신 실패 120건 × 50회 (EMA α=0.001)
        s.record_failures(torch.tensor([160, 170, 180] * 40))
        s.update_ema()
    p = s.probabilities()
    assert p[3].item() > 0.9
    assert (p > 0).all()
    torch.manual_seed(0)
    frames = s.sample(2000)
    assert ((frames >= 150) & (frames < 200)).float().mean().item() > 0.85
    assert frames.min().item() >= 0 and frames.max().item() < 400


def test_sample_within_bin_and_metrics():
    s = make()
    torch.manual_seed(1)
    frames = s.sample(500)
    assert frames.dtype == torch.long and (frames >= s.bin_start[s.bin_of_frame[frames]]).all() and (frames < s.bin_end[s.bin_of_frame[frames]]).all()
    m = s.metrics()
    assert 0.0 < m["entropy"] <= 1.0 and 0.0 < m["top1_prob"] <= 1.0 and 0.0 <= m["top1_bin"] < 1.0
