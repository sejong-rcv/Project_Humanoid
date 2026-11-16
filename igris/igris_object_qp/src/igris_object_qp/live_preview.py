"""Read-only live TOW3 object-centric QP preview in Viser."""
from __future__ import annotations

import argparse
from pathlib import Path
import threading
import time

import numpy as np

from igris_pyroki import RealtimeBimanualIK
from igris_pyroki.gui._viser_compat import viser_urdf_with_rgba
from igris_pyroki.object_live import LiveObjectController
from igris_pyroki.solver import load_pyroki_urdf
from tow3.transport import MasterArmSample, MasterArmSubscriber

from .controller import ObjectTeleopController
from .core_limits import CoreArmLimits
from .tow3_adapter import Tow3ObjectCommandAdapter
from .imu_preview import LowStatePreview
from .gravity import IgrisGravityAdapter, LEGACY_TORSO_IMU_WXYZ, pelvis_to_torso_rotation
from igris_pyroki.palm_horizontal import PalmHorizontalConfig, virtual_palm_z_axis_in_object
from igris_pyroki.bimanual_virtual_object import rotate_vector_wxyz
from igris_pyroki.bimanual_object_runtime import palm_center_poses_wxyz_xyz


DEFAULT_DDS_XML = (
    Path(__file__).resolve().parents[2]
    / "config/preview_tow3_ig17.xml"
)


class LatestSample:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sample: MasterArmSample | None = None
        self.received = 0
        self.error = ""

    def put(self, sample: MasterArmSample) -> None:
        with self._lock:
            if self._sample is None or sample.sequence > self._sample.sequence:
                self._sample = sample
                self.received += 1

    def fail(self, error: str) -> None:
        with self._lock:
            self.error = error

    def snapshot(self) -> tuple[MasterArmSample | None, int, str]:
        with self._lock:
            return self._sample, self.received, self.error


class PersistentMasterArmSubscriber(MasterArmSubscriber):
    """A DDS idle timeout is not end-of-stream; keep waiting for TOW3 power-on."""
    def _run(self):
        while not self._stop.is_set():
            super()._run()
            if self.last_error.startswith("reader:"):
                return


class ObjectPreview:
    def __init__(self, latest: LatestSample, *, port: int, rate_hz: float,
                 imu=None) -> None:
        import viser
        from viser.extras import ViserUrdf

        self.latest = latest
        self.imu = imu
        self.rate_hz = rate_hz
        self.adapter = Tow3ObjectCommandAdapter(stale_s=0.5)
        self.qp = LiveObjectController(
            joint_limits=CoreArmLimits(), downstream_managed_motion=True,
            horizontal_config=PalmHorizontalConfig() if imu is not None else None,
            elbow_clearance=True,
        )
        self.controller = ObjectTeleopController(self.qp, initially_enabled=False,
            gravity_adapter=IgrisGravityAdapter(LEGACY_TORSO_IMU_WXYZ) if imu is not None else None)
        self.ik = RealtimeBimanualIK()
        self.last_sequence: int | None = None
        self.last_tick: float | None = None

        self.server = viser.ViserServer(host="127.0.0.1", port=port)
        self.url = f"http://127.0.0.1:{self.server.get_port()}"
        self.server.scene.add_grid("/ground", width=3.0, height=3.0)
        self.input_root=self.server.scene.add_frame("/input", position=(0.0, 0.62, 0.89064), show_axes=False)
        self.output_root=self.server.scene.add_frame("/output", position=(0.0, -0.62, 0.89064), show_axes=False)
        urdf = load_pyroki_urdf(load_meshes=True)
        self.input_robot = viser_urdf_with_rgba(
            ViserUrdf, self.server, urdf, root_node_name="/input/robot",
            rgba=(65, 135, 245, 0.86),
        )
        self.output_robot = viser_urdf_with_rgba(
            ViserUrdf, self.server, urdf, root_node_name="/output/robot",
            rgba=(45, 205, 105, 0.90),
        )
        self.box = self.server.scene.add_box(
            "/output/virtual_box", dimensions=(0.20, 0.12, 0.15),
            color=(230, 145, 50), opacity=0.45, visible=False,
        )
        self.server.gui.add_markdown(
            "## TOW3 Object-centric QP preview\n"
            "Blue: raw TOW3 input · Green: QP output · Orange: virtual object.  \n"
            "Right C: app enable/pause/resume · Left A: TOW3 waist-IMU reset · Left B: arm HOLD.  \n"
            "Right A: capture QP · Right B: raw TOW3 (ignored during arm HOLD).  \n"
            "**Subscriber only: no robot, hand, or DDS writer commands.**"
        )
        self.stream = self.server.gui.add_text("TOW3 stream", "WAITING", disabled=True)
        self.state = self.server.gui.add_text("Controller", "PAUSED", disabled=True)
        self.width = self.server.gui.add_text("Object width", "--", disabled=True)
        self.imu_text=self.server.gui.add_text("IGRIS IMU", "WAITING" if imu is not None else "DISABLED",disabled=True)
        with self.server.gui.add_folder('Real robot estimated torque — LowState'):
            self.server.gui.add_markdown('Actual IG17 telemetry, NOT the green preview pose. '
                'Joint / motor estimates are shown separately; not measured gripping force. '
                'STALE values are hidden. No torque commands or torque-based control.')
            self.torque_status=self.server.gui.add_text('Torque telemetry','WAITING',disabled=True)
            from igris_pyroki.constants import SDK_JOINT_NAMES
            self.torque_fields=[self.server.gui.add_text(SDK_JOINT_NAMES[i],'--',disabled=True) for i in range(15,29)]
        self._torque_tick=-float('inf')
        self.level_text=self.server.gui.add_text("Virtual Z leveling", "--",disabled=True)
        self.elbow_bias=self.qp.elbow_clearance
        self.object_input=self.server.gui.add_dropdown('Object input (next QP entry)',
            options=('Right EE / object center','Right contact (original)'),initial_value='Right EE / object center')
        self.elbow_mode=self.server.gui.add_dropdown("Elbow posture (experimental)",
            options=('Both elbow spread','Mirror right arm','Outward clearance','Off'),initial_value='Both elbow spread')
        self.elbow_spread=self.server.gui.add_slider('Upper-arm outward angle (deg)',min=0.,max=60.,step=1.,initial_value=20.)
        self.server.gui.add_markdown('Spread: shoulder-to-elbow inclination away from the torso XZ plane, per arm. '
            '0° = in that plane, 20° = outward. Soft target, not force control.')
        self.elbow_text=self.server.gui.add_text("Elbow / torso clearance", "--",disabled=True)
        self.timing=self.server.gui.add_text("QP update time", "--",disabled=True)
        self.axes=self.server.scene.add_arrows("/output/z_axes",points=np.zeros((4,2,3),np.float32),
            colors=np.array([[245,195,20],[45,80,255],[235,65,175],[30,205,240]],np.uint8),
            shaft_radius=.004,head_radius=.012,head_length=.025,visible=False)
        self.server.gui.add_markdown("Yellow: virtual +Z · Blue: box +Z · Magenta/cyan: actual L/R +Z. "
            "IMU mount: legacy torso Ry(+90°), not a new physical calibration.")

        @self.server.on_client_connect
        def _focus(client) -> None:
            client.camera.position = (3.2, 0.0, 1.45)
            client.camera.look_at = (0.0, 0.0, 0.95)
            client.camera.up_direction = (0.0, 0.0, 1.0)

    def _align_wrist_sim_roots(self, snapshot, targets) -> None:
        """Tilt each display root using the same fresh real IMU, never a command."""
        if snapshot is None:
            return
        from scipy.spatial.transform import Rotation
        roots=[(self.input_root,targets[0]),(self.output_root,targets[1])]
        for root,q in roots:
            try:
                g=self.controller.gravity_adapter.from_snapshot(snapshot,qp_q31=q)
                rotation,_=Rotation.align_vectors([[0,0,-1]],[g])
                root.wxyz=np.roll(rotation.as_quat(),1)
            except (ValueError,KeyError,TypeError):
                pass

    def run(self) -> None:
        period = 1.0 / self.rate_hz
        next_log = time.monotonic()
        while True:
            tick = time.monotonic()
            sample, received, error = self.latest.snapshot()
            snapshot=None if self.imu is None else self.imu.snapshot()
            if tick-self._torque_tick>=.1:
                self._torque_tick=tick
                fresh=snapshot is not None and snapshot['ages_s']['lowstate']<=.5
                self.torque_status.value='LIVE | joint / motor tau_est' if fresh else 'WAITING/STALE'
                def torque_value(values,index):
                    if index>=len(values) or values[index] is None or not np.isfinite(values[index]):
                        return 'N/A'
                    return f'{values[index]:+.3f}'
                for index,field in enumerate(self.torque_fields,15):
                    field.value=(f"joint {torque_value(snapshot.get('joint_tau_est',[]),index)} / motor {torque_value(snapshot.get('motor_tau_est',[]),index)}"
                                 if fresh else '--')
            if self.imu is not None:
                imu_age=float('inf') if snapshot is None else snapshot['ages_s']['lowstate']
                self.imu_text.value=f"{'LIVE' if imu_age<=.5 else 'WAITING/STALE'} | n={self.imu.received} | age={imu_age:.3f}s | {self.imu.error}"
            if sample is not None and sample.sequence != self.last_sequence:
                age = max(0.0, tick - sample.received_ns / 1e9)
                self.input_robot.update_cfg(self.ik.to_pyroki(sample.q31))
                dt = period if self.last_tick is None else min(.05,tick - self.last_tick)
                try:
                        adapted = self.adapter.consume(sample, now=tick)
                        begin=time.perf_counter()
                        self.qp.object_input_mode='ee_center' if self.object_input.value=='Right EE / object center' else 'right_contact'
                        selected=self.elbow_mode.value
                        previous=self.elbow_bias.mode
                        self.elbow_bias.mode={'Both elbow spread':'spread','Mirror right arm':'mirror'}.get(selected,'outward')
                        self.elbow_bias.spread_deg=float(self.elbow_spread.value)
                        self.qp.elbow_clearance=self.elbow_bias if selected!='Off' else None
                        if selected=='Off' or previous!=self.elbow_bias.mode:
                            self.elbow_bias.activation[:]=0.
                            self.elbow_bias.mirror_rate[:]=0.
                            self.elbow_bias.spread_rate[:]=0.
                        output = self.controller.update(adapted, now=tick, dt=dt,igris_snapshot=snapshot)
                        self.elbow_text.value=(str(self.elbow_bias.diagnostics) if selected!='Off' and output.mode=='QP' else 'OFF / not active')
                        self.timing.value=f"{1000*(time.perf_counter()-begin):.2f} ms (controller incl. diagnostics)"
                        self.output_robot.update_cfg(self.qp.adapter.to_pyroki(output.q))
                        qp = output.qp_state
                        pose = qp.get("object_pose")
                        self.box.visible = pose is not None
                        if pose is not None:
                            self.box.wxyz = tuple(np.asarray(pose[:4], dtype=float))
                            self.box.position = tuple(np.asarray(pose[4:], dtype=float))
                            self.box.dimensions = (0.20, float(output.width_m), 0.15)
                            # Re-express the frozen-waist QP object in the displayed
                            # final target's waist frame; both use the same torso origin.
                            from scipy.spatial.transform import Rotation
                            R=pelvis_to_torso_rotation(output.q)@pelvis_to_torso_rotation(self.qp.q).T
                            self.box.position=R@np.asarray(pose[4:])
                            self.box.wxyz=np.roll((Rotation.from_matrix(R)*Rotation.from_quat(np.roll(pose[:4],-1))).as_quat(),1)
                            center=np.asarray(self.box.position)
                            virtual=R@rotate_vector_wxyz(pose[:4],virtual_palm_z_axis_in_object(self.qp.attachments,self.qp.physical_palm_offsets))
                            box_z=R@rotate_vector_wxyz(pose[:4],[0,0,1])
                            palms=palm_center_poses_wxyz_xyz(self.qp.adapter.hand_poses(output.q),self.qp.physical_palm_offsets)
                            segments=[[center,center+.25*virtual],[center,center+.25*box_z]]
                            segments.extend([[p[4:],p[4:]+.22*rotate_vector_wxyz(p[:4],[0,0,1])] for p in palms])
                            self.axes.points=np.asarray(segments,np.float32)
                            self.axes.visible=True
                        h=qp.get('output_horizontal',{})
                        self.level_text.value=(f"virtual={h['finger_error_deg']:.2f} deg | physical={h['palm_z_error_deg_left_right']}" if h.get('available') else str(qp.get('horizontal',{})))
                        if self.imu is not None and snapshot is not None:
                            self._align_wrist_sim_roots(snapshot,(sample.q31,output.q))
                        self.state.value = (
                            f"{output.mode} | input={self.qp.active_object_input_mode} | enabled={output.enabled} | "
                            f"accepted={output.accepted} | {output.reason}"
                        )
                        self.width.value = f"{100.0 * output.width_m:.1f} cm"
                        self.last_tick = tick
                except Exception as exc:
                    self.state.value = f"HOLD: {type(exc).__name__}: {exc}"
                self.last_sequence = sample.sequence
            age = float("inf") if sample is None else max(0.0, tick - sample.received_ns / 1e9)
            self.stream.value = (
                f"{'LIVE' if age <= 0.5 else 'WAITING/STALE'} | received={received} | "
                f"age={age:.3f}s" + (f" | {error}" if error else "")
            )
            if tick >= next_log:
                next_log = tick + 1.0
                print(
                    f"LIVE_STATUS received={received} age_s={age:.4f} "
                    f"last_sequence={self.last_sequence} error={error or '-'} imu={self.imu_text.value} controller={self.state.value} tau_L_shoulder_pitch={self.torque_fields[0].value}",
                    flush=True,
                )
            time.sleep(max(0.0, period - (time.monotonic() - tick)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dds-xml", type=Path, default=DEFAULT_DDS_XML)
    parser.add_argument("--domain", type=int, default=0)
    parser.add_argument("--namespace", default="igris_c_IG18")
    parser.add_argument("--port", type=int, default=8118)
    parser.add_argument("--rate-hz", type=float, default=20.0)
    parser.add_argument("--igris-imu",action="store_true",help="Read-only LowState gravity, legacy torso mount")
    parser.add_argument("--igris-namespace",default="igris_c_IG17")
    args = parser.parse_args()
    if args.rate_hz <= 0.0:
        raise ValueError("rate-hz must be positive")
    latest = LatestSample()
    # CycloneDDS does not decode %20 in file URI paths on this installation.
    import tempfile
    import shutil
    xml_dir=tempfile.TemporaryDirectory(prefix="igris-preview-dds-",dir="/tmp")
    xml_path=Path(xml_dir.name)/"cyclonedds.xml"
    shutil.copyfile(args.dds_xml.expanduser().resolve(),xml_path)
    subscriber = PersistentMasterArmSubscriber(
        latest.put, dds_xml=xml_path,
        domain=args.domain, namespace=args.namespace, on_error=latest.fail,
    )
    subscriber.start()
    imu=LowStatePreview() if args.igris_imu else None
    if imu is not None:
        imu.start(args.domain,args.igris_namespace)
    preview = ObjectPreview(latest, port=args.port, rate_hz=args.rate_hz,imu=imu)
    print(f"OBJECT QP VISER READY {preview.url} | SUBSCRIBER ONLY / NO COMMANDS", flush=True)
    try:
        preview.run()
    except KeyboardInterrupt:
        return 0
    finally:
        subscriber.close()
        if imu is not None:
            imu.close()
        xml_dir.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
