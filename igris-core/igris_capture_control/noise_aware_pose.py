"""Noise-aware observation and robust pose-set utilities.

This module is offline-only.  It transforms rendered BGR images, runs no
device or robot API, and scores already-computed per-view information.
"""
from dataclasses import asdict, dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class NoiseProfile:
    pixel_shift_x: float = 0.0
    pixel_shift_y: float = 0.0
    pixel_jitter_std: float = 8.0
    rotation_bias_deg: float = 0.0
    rotation_jitter_std_deg: float = 0.6
    scale_jitter_std: float = 0.012
    perspective_jitter_px: float = 1.5
    exposure_bias_ev: float = -0.8
    exposure_jitter_ev: float = 0.25
    gamma_min: float = 0.9
    gamma_max: float = 1.2
    contrast_min: float = 0.78
    contrast_max: float = 1.02
    blur_sigma_min: float = 0.35
    blur_sigma_max: float = 1.15
    read_noise_std_max: float = 3.0
    vignette_max: float = 0.16
    jpeg_quality_min: int = 72
    jpeg_quality_max: int = 94

    def to_dict(self):
        return asdict(self)


def _uniform(rng, lo, hi):
    return float(lo if lo == hi else rng.uniform(lo, hi))


def degrade_render(bgr, rng, profile):
    """Apply camera/model uncertainty before returning JPEG bytes.

    Geometry shift is an observation-space approximation of the unresolved
    camera/board mount residual. Photometric effects are deliberately modest;
    the exact detector remains the final visibility test.
    """
    image = np.asarray(bgr, dtype=np.uint8)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("BGR image must have shape HxWx3")
    h, w = image.shape[:2]
    angle = profile.rotation_bias_deg + rng.normal(0, profile.rotation_jitter_std_deg)
    scale = max(0.9, rng.normal(1.0, profile.scale_jitter_std))
    affine = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    affine[0, 2] += profile.pixel_shift_x + rng.normal(0, profile.pixel_jitter_std)
    affine[1, 2] += profile.pixel_shift_y + rng.normal(0, profile.pixel_jitter_std)
    warped = cv2.warpAffine(
        image, affine, (w, h), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    jitter = profile.perspective_jitter_px
    if jitter > 0:
        src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        dst = src + rng.normal(0, jitter, src.shape).astype(np.float32)
        homography = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(
            warped, homography, (w, h), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    x = warped.astype(np.float32) / 255.0
    x = np.clip(x * (2.0 ** (profile.exposure_bias_ev + rng.normal(0, profile.exposure_jitter_ev))), 0, 1)
    gamma = _uniform(rng, profile.gamma_min, profile.gamma_max)
    x = np.power(x, gamma)
    contrast = _uniform(rng, profile.contrast_min, profile.contrast_max)
    x = (x - 0.5) * contrast + 0.5

    vignette = _uniform(rng, 0, profile.vignette_max)
    if vignette:
        yy, xx = np.mgrid[-1:1:complex(h), -1:1:complex(w)]
        mask = np.clip(1 - vignette * (xx * xx + yy * yy), 0.55, 1.0)
        x *= mask[..., None]
    sigma = _uniform(rng, profile.blur_sigma_min, profile.blur_sigma_max)
    if sigma > 0:
        x = cv2.GaussianBlur(x, (0, 0), sigmaX=sigma, sigmaY=sigma)
    read_noise = _uniform(rng, 0, profile.read_noise_std_max) / 255.0
    if read_noise:
        x += rng.normal(0, read_noise, x.shape)
    degraded = np.rint(np.clip(x, 0, 1) * 255).astype(np.uint8)
    quality = int(rng.integers(profile.jpeg_quality_min, profile.jpeg_quality_max + 1))
    ok, jpeg = cv2.imencode(".jpg", degraded, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return jpeg.tobytes()


def camera_information(info):
    info = np.asarray(info, dtype=float)
    a, b, c = info[:6, :6], info[:6, 6:], info[6:, 6:]
    try:
        schur = a - b @ np.linalg.solve(c, b.T)
    except np.linalg.LinAlgError:
        return None
    return (schur + schur.T) / 2


def information_score(info, regularizer=0.0):
    info = np.asarray(info, dtype=float)
    schur = camera_information(info + regularizer * np.eye(12))
    if schur is None:
        return -math.inf
    eig = np.linalg.eigvalsh(schur)
    if eig[0] <= 1e-10:
        return -math.inf
    return float(np.log(eig).sum())


def robust_set_metrics(scenario_information, scenario_valid, indices, min_required=6):
    """Summarize a pose set under common Monte Carlo scenario indices."""
    infos = np.asarray(scenario_information, dtype=float)
    valid = np.asarray(scenario_valid, dtype=bool)
    indices = list(indices)
    if infos.ndim != 4 or infos.shape[2:] != (12, 12):
        raise ValueError("scenario_information must be candidate x scenario x 12 x 12")
    if valid.shape != infos.shape[:2] or not indices:
        raise ValueError("valid mask or selected indices are invalid")
    totals = infos[indices].sum(axis=0)
    scores = np.array([information_score(total) for total in totals])
    counts = valid[indices].sum(axis=0)
    finite = np.isfinite(scores)
    return {
        "selected_count": len(indices),
        "scenario_count": int(infos.shape[1]),
        "valid_pose_count_min": int(counts.min()),
        "valid_pose_count_median": float(np.median(counts)),
        "probability_at_least_required": float(np.mean(counts >= min_required)),
        "full_rank_probability": float(np.mean(finite)),
        "logdet_p10": None if not finite.any() else float(np.quantile(scores[finite], 0.1)),
        "logdet_median": None if not finite.any() else float(np.median(scores[finite])),
    }


def select_robust_pose_set(scenario_information, scenario_valid, budget, min_valid_rate=0.75):
    """Greedy plus exchange selection using lower-tail regularized logdet."""
    infos = np.asarray(scenario_information, dtype=float)
    valid = np.asarray(scenario_valid, dtype=bool)
    rates = valid.mean(axis=1)
    eligible = np.flatnonzero(rates >= min_valid_rate).tolist()
    if len(eligible) < budget:
        raise ValueError(f"Only {len(eligible)} candidates meet valid-rate gate {min_valid_rate:.3f}")

    def objective(indices):
        totals = infos[list(indices)].sum(axis=0)
        values = [information_score(total, regularizer=1e-8) for total in totals]
        return float(np.quantile(values, 0.1))

    chosen = []
    for _ in range(budget):
        remaining = [i for i in eligible if i not in chosen]
        chosen.append(max(remaining, key=lambda i: (objective(chosen + [i]), rates[i], -i)))
    for _ in range(4):
        changed = False
        for slot in range(budget):
            base = chosen[:slot] + chosen[slot + 1:]
            candidates = [i for i in eligible if i not in base]
            best = max(candidates, key=lambda i: (objective(base + [i]), rates[i], -i))
            if objective(base + [best]) > objective(chosen) + 1e-8:
                chosen[slot] = best
                changed = True
        if not changed:
            break
    return chosen


def grayscale_metrics(bgr):
    gray = cv2.cvtColor(np.asarray(bgr), cv2.COLOR_BGR2GRAY)
    return {
        "mean": float(gray.mean()),
        "std": float(gray.std()),
        "p05": float(np.percentile(gray, 5)),
        "p95": float(np.percentile(gray, 95)),
        "laplacian_variance": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
    }
