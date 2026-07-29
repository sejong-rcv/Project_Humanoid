"""실행 리포트: 명령 궤적(선형보간) vs /joint_states 기록의 per-joint 오차 + JSON 저장."""
import bisect
import json
import math
from pathlib import Path


def _command_at(times, col, t):
    """스케일된 시각 t 에서의 명령값 선형보간. 범위 밖은 양 끝값 유지."""
    if t <= times[0]:
        return col[0]
    if t >= times[-1]:
        return col[-1]
    i = bisect.bisect_right(times, t)
    t0, t1 = times[i - 1], times[i]
    w = (t - t0) / (t1 - t0)
    return col[i - 1] + (col[i] - col[i - 1]) * w


def tracking_errors(traj, samples, time_scale=1.0):
    """samples: [(t_exec, {joint: pos})] — t_exec 는 execute 시작 기준 경과초.

    반환: {joint: {"max": float, "rms": float}} (기록 없는 조인트는 생략)
    """
    t0 = traj.t[0]
    times = [(t - t0) * time_scale for t in traj.t]
    out = {}
    for j, name in enumerate(traj.joint_names):
        col = [row[j] for row in traj.q]
        errs = [abs(pos[name] - _command_at(times, col, t))
                for t, pos in samples if pos.get(name) is not None]
        if errs:
            out[name] = {"max": max(errs),
                         "rms": math.sqrt(sum(e * e for e in errs) / len(errs))}
    return out


def write_report(path, data):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    return p
