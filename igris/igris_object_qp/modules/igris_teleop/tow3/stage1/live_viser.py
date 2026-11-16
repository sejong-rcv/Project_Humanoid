#!/usr/bin/env python3
"""Subscriber-only live TOW3 -> fixed-waist Stage-1 Viser preview.

The TOW3 input is received by the SDK-free CycloneDDS adapter in
``tow3.transport``.  This process has no DDS writer, LowCmd publisher,
simulator endpoint, or robot command path.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import threading
import time

import numpy as np

from tow3.transport.masterarm import MasterArmSample, MasterArmSubscriber

DEFAULT_DDS_XML = Path(__file__).with_name("tow3_cyclonedds.xml")
TOW3_PEER = "192.168.99.23"
PELVIS_WXYZ = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
Sample = MasterArmSample


class LatestSample:
    """Thread-safe newest-only mailbox for a faster DDS source."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sample: Sample | None = None
        self._previous_right_a_pressed: bool | None = None
        self._pending_right_a_capture: Sample | None = None
        self.received = 0
        self.invalid = 0
        self.out_of_order = 0
        self.feed_error = ""

    def put(self, sample: Sample) -> bool:
        with self._lock:
            if self._sample is not None and sample.sequence <= self._sample.sequence:
                self.out_of_order += 1
                return False
            if (
                self._previous_right_a_pressed is False
                and sample.right_a_pressed
                and self._pending_right_a_capture is None
            ):
                self._pending_right_a_capture = sample
            self._previous_right_a_pressed = sample.right_a_pressed
            self._sample = sample
            self.received += 1
            return True

    def consume_right_a_capture(self) -> Sample | None:
        with self._lock:
            sample = self._pending_right_a_capture
            self._pending_right_a_capture = None
            return sample

    def invalid_sample(self, reason: str) -> None:
        with self._lock:
            self.invalid += 1
            self.feed_error = reason

    def snapshot(self) -> tuple[Sample | None, int, int, int, str]:
        with self._lock:
            return (
                self._sample,
                self.received,
                self.invalid,
                self.out_of_order,
                self.feed_error,
            )


def fixed_waist_tow_follow(q31: np.ndarray, waist_anchor: np.ndarray) -> np.ndarray:
    """Copy the live TOW posture exactly while holding the captured waist."""

    source = np.asarray(q31, dtype=np.float64)
    waist = np.asarray(waist_anchor, dtype=np.float64)
    if source.shape != (31,) or waist.shape != (3,):
        raise ValueError("q31 and waist_anchor must have shapes (31,) and (3,)")
    if not np.isfinite(source).all() or not np.isfinite(waist).all():
        raise ValueError("q31 and waist_anchor must be finite")
    output = source.copy()
    output[:3] = waist
    return output


def visualized_tracker_configuration(result) -> np.ndarray:
    """Show only the accepted output, including last-valid hold on rejection."""

    return np.asarray(result.configuration.q_sdk, dtype=np.float64).copy()


def solve_current_palm_facing(ik, q31: np.ndarray, pelvis_wxyz: np.ndarray):
    """Solve the current TOW3 hand poses with fixed-waist palm-facing IK."""

    from igris_pyroki.palm_facing import palm_facing_hand_root_targets

    hands = ik.forward(q31)
    targets = palm_facing_hand_root_targets(hands, pelvis_wxyz=pelvis_wxyz)
    return ik.solve(q31, targets.left, targets.right)


class Viewer:
    def __init__(
        self,
        latest: LatestSample,
        *,
        port: int,
        rate_hz: float,
        stale_s: float,
    ) -> None:
        import viser
        from viser.extras import ViserUrdf

        from igris_pyroki import RealtimeBimanualIK
        from igris_pyroki.gui._viser_compat import viser_urdf_with_rgba
        from igris_pyroki.solver import load_pyroki_urdf

        self.latest = latest
        self.rate_hz = rate_hz
        self.stale_s = stale_s
        self.ik = RealtimeBimanualIK()
        self.tracker = None
        self.last_sequence: int | None = None
        self.output_q31: np.ndarray | None = None
        self.anchor_waist: np.ndarray | None = None
        self.reanchor_requested = threading.Event()
        self.accepted = 0
        self.held = 0
        self.solve_ms: list[float] = []
        self.last_reason = "FOLLOWING_TOW3 | press right A for palm-facing"
        self.last_anchor_failure = ""
        self.last_position_error_m = float("nan")
        self.last_facing_error_rad = float("nan")
        self.last_clearance_m = float("nan")

        self.server = viser.ViserServer(host="127.0.0.1", port=port)
        self.url = f"http://127.0.0.1:{self.server.get_port()}"
        self.server.scene.add_grid("/ground", width=3.0, height=3.0)
        self.server.scene.add_frame(
            "/tow3", position=(0.0, 0.62, 0.89064), show_axes=False
        )
        self.server.scene.add_frame(
            "/stage1", position=(0.0, -0.62, 0.89064), show_axes=False
        )
        urdf = load_pyroki_urdf(load_meshes=True)
        self.source_robot = viser_urdf_with_rgba(
            ViserUrdf,
            self.server,
            urdf,
            root_node_name="/tow3/robot",
            rgba=(65, 135, 245, 0.88),
        )
        self.output_robot = viser_urdf_with_rgba(
            ViserUrdf,
            self.server,
            urdf,
            root_node_name="/stage1/robot",
            rgba=(45, 205, 105, 0.88),
        )
        self.server.scene.add_label(
            "/tow3/label", "Live TOW3 input", position=(0.0, 0.0, 1.05)
        )
        self.server.scene.add_label(
            "/stage1/label",
            "Live fixed-waist Stage-1 output",
            position=(0.0, 0.0, 1.05),
        )

        self.server.gui.add_markdown(
            "## Live TOW3 → fixed-waist Stage-1\n"
            "**Blue:** newest TOW3 MasterArmState | **Green:** accepted arm-only "
            "palm-facing tracker output.  \n"
            "Before right A, Green follows TOW3 1:1 with only the waist held.  \n"
            f"DDS peer pinned to **{TOW3_PEER}** via local `enx00051bc1636f`.  \n"
            "Subscriber only — **no DDS writer, LowCmd, MuJoCo, or robot command.**"
        )
        self.stream_status = self.server.gui.add_text(
            "TOW3 stream", "WAITING", disabled=True
        )
        self.stage_status = self.server.gui.add_text(
            "Stage-1", "WAITING", disabled=True
        )
        self.waist_status = self.server.gui.add_text(
            "Waist", "WAITING", disabled=True
        )
        self.constraint_status = self.server.gui.add_text(
            "Residuals", "WAITING", disabled=True
        )
        self.timing_status = self.server.gui.add_text(
            "Warm tracking", "WAITING", disabled=True
        )
        self.reanchor = self.server.gui.add_button(
            "Capture now (same action as TOW3 right A)"
        )

        @self.reanchor.on_click
        def _request_reanchor(_event) -> None:
            self.reanchor_requested.set()

        @self.server.on_client_connect
        def _focus(client) -> None:
            client.camera.position = (3.2, 0.0, 1.45)
            client.camera.look_at = (0.0, 0.0, 0.95)
            client.camera.up_direction = (0.0, 0.0, 1.0)

    def _capture(self, sample: Sample, *, prewarm: bool) -> bool:
        source_q31 = fixed_waist_tow_follow(sample.q31, sample.q31[:3])
        started = time.perf_counter()
        facing = solve_current_palm_facing(self.ik, source_q31, PELVIS_WXYZ)
        planner_ms = 1000.0 * (time.perf_counter() - started)
        anchor_q31 = facing.configuration.q_sdk.copy()
        self.anchor_waist = source_q31[:3].copy()
        if not facing.success:
            reason = ",".join(facing.reasons) or "anchor_candidate_rejected"
            self.last_anchor_failure = reason
            self.tracker = None
            self.output_q31 = source_q31
            self.output_robot.update_cfg(self.ik.to_pyroki(source_q31))
            self.last_sequence = sample.sequence
            self.held += 1
            self.last_reason = f"ANCHOR_REJECTED:{reason} | following TOW3"
            print(
                f"ANCHOR_REJECTED sequence={sample.sequence} reasons={reason} "
                f"planner_ms={planner_ms:.2f}",
                flush=True,
            )
            self.stage_status.value = (
                f"{self.last_reason} | planner={planner_ms:.1f} ms"
            )
            return False

        if prewarm:
            self.stage_status.value = (
                f"COMPILING tracker | anchor solve={planner_ms:.1f} ms"
            )
            self.ik.warmup(anchor_q31)
            newest = self.latest.snapshot()[0]
            if newest is not None and newest.sequence > sample.sequence:
                newest_age_s = max(
                    0.0,
                    (time.monotonic_ns() - newest.received_ns) * 1.0e-9,
                )
                if newest_age_s <= self.stale_s:
                    sample = newest
        self.tracker = True
        self.output_q31 = anchor_q31
        self.last_anchor_failure = ""
        self.last_sequence = sample.sequence
        self.last_reason = "ANCHORED"
        self.source_robot.update_cfg(self.ik.to_pyroki(sample.q31))
        self.output_robot.update_cfg(self.ik.to_pyroki(anchor_q31))
        self.stage_status.value = (
            f"ANCHORED | source sequence={sample.sequence} | planner={planner_ms:.1f} ms"
        )
        return True

    def _track(self, sample: Sample) -> None:
        assert self.tracker is not None
        assert self.anchor_waist is not None
        source_q31 = fixed_waist_tow_follow(sample.q31, self.anchor_waist)
        started = time.perf_counter()
        result = solve_current_palm_facing(self.ik, source_q31, PELVIS_WXYZ)
        wall_ms = 1000.0 * (time.perf_counter() - started)
        self.solve_ms.append(wall_ms)
        if len(self.solve_ms) > 500:
            del self.solve_ms[:-500]
        self.output_q31 = visualized_tracker_configuration(result)
        self.last_sequence = sample.sequence
        diagnostics = result.diagnostics
        from igris_pyroki.palm_facing import palm_facing_diagnostics

        facing = palm_facing_diagnostics(
            self.ik.forward(result.configuration), pelvis_wxyz=PELVIS_WXYZ
        )
        self.last_position_error_m = diagnostics.max_position_error_m
        self.last_facing_error_rad = max(
            facing.left_facing_error_rad, facing.right_facing_error_rad
        )
        self.last_clearance_m = diagnostics.min_collision_distance_m
        if result.success:
            self.accepted += 1
            self.last_reason = "TRACKING"
        else:
            self.held += 1
            reason = ",".join(result.reasons) or "candidate_rejected"
            self.last_reason = f"HOLD_LAST_VALID:{reason}"
        self.output_robot.update_cfg(self.ik.to_pyroki(self.output_q31))

    def run(self) -> None:
        period = 1.0 / self.rate_hz
        next_tick = time.monotonic()
        next_gui = next_tick
        next_log = next_tick
        compiled = False
        while True:
            now = time.monotonic()
            if now < next_tick:
                time.sleep(min(0.002, next_tick - now))
                continue
            next_tick = max(next_tick + period, now)
            sample, received, invalid, out_of_order, feed_error = self.latest.snapshot()
            age_s = (
                float("inf")
                if sample is None
                else max(0.0, (time.monotonic_ns() - sample.received_ns) * 1.0e-9)
            )
            fresh = sample is not None and age_s <= self.stale_s
            right_a_sample = self.latest.consume_right_a_capture()
            right_a_fresh = (
                right_a_sample is not None
                and max(
                    0.0,
                    (time.monotonic_ns() - right_a_sample.received_ns) * 1.0e-9,
                )
                <= self.stale_s
            )
            if fresh and (
                sample.sequence != self.last_sequence or right_a_fresh
            ):
                self.source_robot.update_cfg(self.ik.to_pyroki(sample.q31))
                try:
                    capture_requested = self.reanchor_requested.is_set()
                    if capture_requested or right_a_fresh:
                        self.reanchor_requested.clear()
                        self.stage_status.value = "CAPTURING/COMPILING"
                        capture_sample = (
                            right_a_sample if right_a_fresh else sample
                        )
                        assert capture_sample is not None
                        compiled = (
                            self._capture(capture_sample, prewarm=not compiled)
                            or compiled
                        )
                    elif self.tracker is not None:
                        self._track(sample)
                    else:
                        if self.anchor_waist is None:
                            self.anchor_waist = sample.q31[:3].copy()
                        self.output_q31 = fixed_waist_tow_follow(
                            sample.q31, self.anchor_waist
                        )
                        self.output_robot.update_cfg(
                            self.ik.to_pyroki(self.output_q31)
                        )
                        self.last_reason = "FOLLOWING_TOW3_1_TO_1"
                        if self.last_anchor_failure:
                            self.last_reason += (
                                " | last anchor rejected:"
                                + self.last_anchor_failure
                            )
                        else:
                            self.last_reason += " | press right A for palm-facing"
                        self.last_sequence = sample.sequence
                except Exception as exc:
                    self.held += 1
                    self.last_sequence = sample.sequence
                    self.last_reason = f"HOLD:{type(exc).__name__}:{exc}"

            if sample is not None and not fresh:
                self.last_reason = f"HOLD:stale_input:{age_s:.3f}s"

            if now >= next_gui:
                next_gui = now + 0.25
                state = "LIVE" if fresh else "WAITING/STALE"
                self.stream_status.value = (
                    f"{state} | received={received} | invalid={invalid} | "
                    f"out-of-order={out_of_order} | age={age_s:.3f}s"
                    + (f" | {feed_error}" if feed_error else "")
                )
                self.stage_status.value = (
                    f"{self.last_reason} | accepted={self.accepted} | held={self.held}"
                )
                if self.output_q31 is not None and self.anchor_waist is not None:
                    waist_delta = float(
                        np.max(np.abs(self.output_q31[:3] - self.anchor_waist))
                    )
                    self.waist_status.value = (
                        f"anchor-held | max |delta|={waist_delta:.9f} rad"
                    )
                    self.constraint_status.value = (
                        f"position={1000.0 * self.last_position_error_m:.2f} mm | "
                        f"facing={self.last_facing_error_rad:.4f} rad | "
                        f"clearance={1000.0 * self.last_clearance_m:.2f} mm"
                    )
                if self.solve_ms:
                    values = np.asarray(self.solve_ms)
                    self.timing_status.value = (
                        f"p50={np.percentile(values, 50):.2f} ms | "
                        f"p95={np.percentile(values, 95):.2f} ms | "
                        f"max={np.max(values):.2f} ms | UI loop={self.rate_hz:g} Hz"
                    )
                else:
                    self.timing_status.value = "waiting for first tracking update"
            if now >= next_log:
                next_log = now + 1.0
                print(
                    "LIVE_STATUS "
                    f"received={received} invalid={invalid} out_of_order={out_of_order} "
                    f"age_s={age_s:.4f} accepted={self.accepted} held={self.held} "
                    f"state={self.last_reason}",
                    flush=True,
                )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dds-xml", type=Path, default=DEFAULT_DDS_XML)
    parser.add_argument("--domain", type=int, default=0)
    parser.add_argument("--namespace", default="igris_c_IG18")
    parser.add_argument("--port", type=int, default=8098)
    parser.add_argument("--rate-hz", type=float, default=20.0)
    parser.add_argument("--stale-s", type=float, default=0.25)
    args = parser.parse_args()
    if args.rate_hz <= 0.0 or args.stale_s <= 0.0:
        raise ValueError("rate-hz and stale-s must be positive")
    dds_xml_path = args.dds_xml.expanduser().resolve()
    latest = LatestSample()
    subscriber = MasterArmSubscriber(
        latest.put,
        dds_xml=dds_xml_path,
        domain=args.domain,
        namespace=args.namespace,
        on_error=latest.invalid_sample,
    )
    subscriber.start()
    viewer = Viewer(
        latest,
        port=args.port,
        rate_hz=args.rate_hz,
        stale_s=args.stale_s,
    )
    print(
        f"LIVE TOW3 STAGE-1 VISER READY {viewer.url} | domain={args.domain} "
        f"namespace={args.namespace} | peer={TOW3_PEER} | "
        "SUBSCRIBER ONLY / NO COMMANDS",
        flush=True,
    )
    try:
        viewer.run()
    except KeyboardInterrupt:
        return 0
    finally:
        subscriber.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
