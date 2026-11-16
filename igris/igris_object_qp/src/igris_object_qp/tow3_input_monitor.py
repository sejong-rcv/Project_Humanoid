"""Read-only display of raw TOW3 joint and joystick input."""
import math
import time

import numpy as np

from igris_core import URDF_JOINT_NAMES


_GROUPS = (
    ("허리", (0, 1, 2)),
    ("왼팔", tuple(range(15, 22))),
    ("오른팔", tuple(range(22, 29))),
)


def tow3_input_view(q31, received_ns, axes=None, *, now_ns=None, sequence=None):
    """Format latest raw MasterArmState values; retain stale samples but label them."""
    now_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
    valid = False
    try:
        q = np.asarray(q31, dtype=float)
        valid = q.shape == (31,) and bool(np.isfinite(q).all())
    except (TypeError, ValueError):
        q = np.empty(0)

    age_s = None
    if isinstance(received_ns, int) and not isinstance(received_ns, bool) and received_ns > 0:
        age_s = (now_ns - received_ns) * 1e-9
    if not valid or age_s is None or age_s < 0:
        status = "TOW3 수신 대기 / 유효하지 않은 샘플"
    else:
        freshness = "LIVE" if age_s <= .5 else "STALE"
        seq = "" if sequence is None else f" | seq={sequence}"
        status = f"{freshness} · 수신 {age_s*1000:.0f} ms 전{seq} · 원본 DDS joint_state"

    def render(indices):
        rows = ["| 관절 | q [rad] | q [deg] |", "| :-- | --: | --: |"]
        for index in indices:
            if valid:
                value = float(q[index])
                rad = f"{value:+.4f}"
                deg = f"{math.degrees(value):+.1f}"
            else:
                rad = deg = "N/A"
            rows.append(f"| {URDF_JOINT_NAMES[index]} | {rad} | {deg} |")
        return "\n".join(rows)

    stick = "N/A"
    try:
        a = np.asarray(axes, dtype=float)
        if a.shape == (6,) and np.isfinite(a).all():
            stick = f"{float(a[0]):+.3f}"
    except (TypeError, ValueError):
        pass
    return dict(status=status, waist=render(_GROUPS[0][1]), left=render(_GROUPS[1][1]),
                right=render(_GROUPS[2][1]), yaw_stick=f"left horizontal axis[0] = {stick}")


class Tow3InputMonitorPanel:
    """Viser widgets for TOW3's raw waist and bilateral arm inputs."""

    def __init__(self, server, *, folder=True):
        container = (server.gui.add_folder("TOW3 입력 · 원본 DDS (읽기 전용)", expand_by_default=True)
                     if folder else None)
        self.status = server.gui.add_text("TOW3 joint_state", "TOW3 수신 대기", disabled=True)
        self.yaw_stick = server.gui.add_text("허리 yaw 조이스틱", "left horizontal axis[0] = N/A", disabled=True)
        initial = tow3_input_view(None, 0)
        if container is None:
            self.waist = server.gui.add_markdown("### 허리\n" + initial["waist"])
            self.left = server.gui.add_markdown("### 왼팔\n" + initial["left"])
            self.right = server.gui.add_markdown("### 오른팔\n" + initial["right"])
        else:
            with container:
                self.waist = server.gui.add_markdown("### 허리\n" + initial["waist"])
                self.left = server.gui.add_markdown("### 왼팔\n" + initial["left"])
                self.right = server.gui.add_markdown("### 오른팔\n" + initial["right"])
        server.gui.add_markdown("표시는 보정 전 TOW3 수신값입니다. 로봇 LowState와 제어 목표를 뜻하지 않으며, stale이면 마지막 수신값을 유지해 표시합니다.")

    def update(self, q31, received_ns, axes=None, *, now_ns=None, sequence=None):
        view = tow3_input_view(q31, received_ns, axes, now_ns=now_ns, sequence=sequence)
        self.status.value = view["status"]
        self.yaw_stick.value = view["yaw_stick"]
        self.waist.content = "### 허리\n" + view["waist"]
        self.left.content = "### 왼팔\n" + view["left"]
        self.right.content = "### 오른팔\n" + view["right"]
