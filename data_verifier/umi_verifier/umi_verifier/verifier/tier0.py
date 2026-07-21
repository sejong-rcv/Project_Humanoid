import numpy as np
from umi_verifier.types import TierResult

def _flag(flags, key, idx):
    flags.setdefault(key, []).append(int(idx))

def check(frames, cfg) -> TierResult:
    c0 = cfg["tier0"]
    table = cfg["scene"]["table"]
    flags = {}
    n = len(frames)
    ts = np.array([f.t for f in frames])
    L = np.stack([f.left_pose.pos for f in frames])
    R = np.stack([f.right_pose.pos for f in frames])

    if not np.all(np.isfinite(ts)) or not np.all(np.isfinite(L)) or not np.all(np.isfinite(R)):
        bad = set(np.argwhere(~np.isfinite(L).all(axis=1)).ravel().tolist())
        bad |= set(np.argwhere(~np.isfinite(R).all(axis=1)).ravel().tolist())
        for i in sorted(bad):
            _flag(flags, "nan_pose", i)

    dts = np.diff(ts)
    med = np.median(dts[dts > 0]) if np.any(dts > 0) else 1.0
    for i, dt in enumerate(dts):
        if dt <= 0:
            _flag(flags, "non_monotonic_t", i + 1)
        elif abs(dt - med) / med > c0["dt_jitter_ratio"]:
            _flag(flags, "dt_jitter", i + 1)

    max_speed = 0.0
    for P in (L, R):
        with np.errstate(invalid="ignore"):
            v = np.linalg.norm(np.diff(P, axis=0), axis=1) / np.maximum(dts, 1e-6)
            a = np.abs(np.diff(v)) / np.maximum(dts[1:], 1e-6)
        finite_v = v[np.isfinite(v)]
        if finite_v.size:
            max_speed = max(max_speed, float(finite_v.max()))
        for i in np.argwhere(v > c0["max_ee_speed"]).ravel():
            _flag(flags, "ee_speed", i + 1)
        for i in np.argwhere(a > c0["max_ee_accel"]).ravel():
            _flag(flags, "ee_accel", i + 2)

    tx, ty, tz = table["center"]
    dx, dy, dz_ = table["dims"]
    top = tz + dz_ / 2
    for i in range(n):
        for P in (L[i], R[i]):
            if not np.all(np.isfinite(P)):
                continue
            if np.linalg.norm(P) > c0["workspace_radius"]:
                _flag(flags, "out_of_workspace", i)
            in_xy = (abs(P[0] - tx) < dx / 2) and (abs(P[1] - ty) < dy / 2)
            if in_xy and P[2] < top - c0["below_table_margin"]:
                _flag(flags, "below_table", i)

    with np.errstate(invalid="ignore"):
        hd = np.linalg.norm(L - R, axis=1)
    for i in range(1, n):
        if hd[i] < c0["grasp_enter_dist"] and abs(hd[i] - hd[i - 1]) > c0["grasp_dist_jump"]:
            _flag(flags, "grasp_dist_jump", i)

    passed = len(flags) == 0
    finite_hd = hd[np.isfinite(hd)]
    return TierResult(
        tier=0, passed=passed,
        fail_codes=[] if passed else ["DATA_GLITCH"],
        metrics={"num_frames": n, "max_ee_speed": max_speed,
                 "min_hand_dist": float(finite_hd.min()) if finite_hd.size else float("nan")},
        frame_flags=flags,
    )
