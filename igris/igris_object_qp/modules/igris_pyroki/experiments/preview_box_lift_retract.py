"""Offline saved-grasp lift -> tilt/retract preview. No SDK, DDS, or MuJoCo."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import jax

from igris_pyroki._rigid import rotate_vector, slerp_wxyz, quaternion_angle, quaternion_multiply
from igris_pyroki.box_skills import BoxSkillSession
from igris_pyroki.collision_editor import CollisionEnvelope
from igris_pyroki.collision_mesh_fit import primitive_mesh
from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.geometry import Pose
from igris_pyroki.palm_alignment import _quaternion_from_matrix
from igris_pyroki.palm_facing import palm_center_poses
from igris_pyroki.payload_collision import TorsoPayloadGuard, BodyPayloadGuard
from igris_pyroki.compact_carry import search_compact_carry
from igris_pyroki.fast_carry import FastCarryIK
from igris_pyroki.solver import BimanualIK, load_pyroki_urdf
from igris_pyroki.rearward_ik import RearwardBimanualIK
from igris_pyroki.arm_multistart import ArmMultistartIK


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--right-hand", action="store_true", help="Read-only right-hand object preview instead of offline search")
    parser.add_argument("--right-hand-port",type=int,default=19095,help="Loopback observer input port")
    parser.add_argument("--compact", action="store_true", help="Search a compact carry path instead of a prescribed endpoint")
    parser.add_argument("--compact-solver", choices=("precise","fast","gpu"), default="fast")
    parser.add_argument("--repeat", type=int, default=1, help="Headless matched-start repeats in one process")
    parser.add_argument("--lift-cm", type=float, default=3.)
    parser.add_argument("--inward-cm", type=float, default=3.)
    parser.add_argument("--tilt-deg", type=float, default=15.)
    parser.add_argument("--pose", default="facing")
    parser.add_argument("--rearward", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--arm-multistart", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/box_lift_retract_2026-09-10/latest.json"))
    args = parser.parse_args()
    if args.right_hand and args.headless:
        parser.error('use experiments/benchmark_right_hand_box.py for headless input tests')
    jax.config.update("jax_default_device", jax.devices("cpu")[0])
    gpu = None
    try:
        gpu = jax.devices("gpu")[0]
    except RuntimeError:
        pass
    if args.compact_solver == "gpu" and gpu is None:
        raise RuntimeError("GPU requested but unavailable; use scripts/run_box_lift_retract_gpu_viser.sh")
    directory = Path("artifacts/collision_refit_2026-09-10")
    raw = (directory/"minimal_primitives.json").read_bytes()
    specs = json.loads(raw)["links"]
    source = json.loads((directory/"report.json").read_text())
    start = RobotConfiguration(source["poses"][args.pose])
    ik = BimanualIK()
    ik.replace_collision_spheres(CollisionEnvelope.load_json(directory/"baseline.json").to_pyroki())
    ik.replace_collision_primitives(specs)
    hands = ik.forward(start)
    palms = palm_center_poses(hands)
    torso = ik.forward_upper_body(start).torso
    axis_y = palms.left.position - palms.right.position
    gap = float(np.linalg.norm(axis_y))
    axis_y /= gap
    up = rotate_vector(torso.wxyz, [0, 0, 1])
    axis_z = up - np.dot(up, axis_y)*axis_y
    axis_z /= np.linalg.norm(axis_z)
    axis_x = np.cross(axis_y, axis_z)
    object_wxyz = _quaternion_from_matrix(np.column_stack((axis_x, axis_y, axis_z)))
    # Y faces pass through the captured palm centers. X/Z are assumed dimensions.
    dimensions = [.25, gap, .12]
    initial = BoxSkillSession(ik, return_configuration=start)
    grasp = initial.capture_grasp(start, operator_confirmed=True, object_wxyz=object_wxyz)
    rear_ik = None
    multi_ik = None
    accelerated = {}
    print(f"START {args.pose} self_clearance={ik.minimum_self_collision_distance(start):.6f} m "
          f"box_width={gap:.4f} m; offline assumed grasp", flush=True)

    def calculate(values, compact=False, compact_solver=None):
        nonlocal rear_ik, multi_ik
        lift, inward, tilt, depth, height, rearward, multistart = values
        box_size = [depth, gap, height]
        backend = compact_solver or args.compact_solver
        warmup_s = 0.
        planner_ik = ik
        if compact and backend != "precise":
            if backend not in accelerated:
                warmup_start = time.perf_counter()
                if not args.headless:
                    status.value = f"WARMUP | {backend} | one-time JAX compilation"
                accelerated[backend] = FastCarryIK(ik, batch_device=gpu if backend == "gpu" else None)
                accelerated[backend].warmup(start)
                warmup_s = time.perf_counter()-warmup_start
            planner_ik = accelerated[backend]
        if not args.headless:
            startup.value = f"this request: {warmup_s:.2f}s | cached after first use"
            status.value = "SEARCHING | unchanged collision and grasp gates"
        guard = BodyPayloadGuard(ik, specs, box_size) if compact else TorsoPayloadGuard(ik, specs["torso"], box_size)
        session = BoxSkillSession(planner_ik, return_configuration=start, position_step_m=.005,
            rotation_step_rad=math.radians(2), payload_clearance=guard)
        session.capture_grasp(start, operator_confirmed=True, object_wxyz=object_wxyz)
        begin = time.perf_counter()
        compact_result = None
        if compact:
            torso_parts = specs["torso"] if isinstance(specs["torso"], list) else [specs["torso"]]
            torso_front = max(part["center"][0]+part["size_m"][0]/2 for part in torso_parts)
            compact_result = search_compact_carry(session, box_size, torso_front_m=torso_front)
            plan = compact_result.plan
        else:
            plan = session.plan_lift_retract(lift_m=lift/100, inward_m=inward/100,
                                            tilt_rad=math.radians(tilt))
        attempts = [dict(mode="direct", success=plan.success, reasons=list(plan.reasons),
                         waypoints=len(plan.configurations), elapsed_s=time.perf_counter()-begin)]
        selected = "best checked compact path" if compact else "direct"
        if multistart and not plan.success and not compact:
            if multi_ik is None:
                multi_ik = ArmMultistartIK(ik.config)
                multi_ik.replace_collision_spheres(ik.collision_spheres)
                multi_ik.replace_collision_primitives(ik.collision_primitives)
            trial_started = time.perf_counter()
            trial = BoxSkillSession(multi_ik, return_configuration=start, position_step_m=.005,
                rotation_step_rad=math.radians(2), payload_clearance=guard)
            trial.capture_grasp(start, operator_confirmed=True, object_wxyz=object_wxyz)
            candidate = trial.plan_lift_retract(lift_m=lift/100, inward_m=inward/100,
                                                tilt_rad=math.radians(tilt))
            attempts.append(dict(mode="arm multi-start (16 seeds)", success=candidate.success,
                reasons=list(candidate.reasons), waypoints=len(candidate.configurations),
                elapsed_s=time.perf_counter()-trial_started,
                candidate_attempts=candidate.candidate_attempts))
            print("MULTISTART", {k:v for k,v in attempts[-1].items() if k != "candidate_attempts"}, flush=True)
            if candidate.success or len(candidate.configurations) > len(plan.configurations):
                plan, selected = candidate, attempts[-1]["mode"]
        if rearward and not plan.success and not compact:
            if rear_ik is None:
                rear_ik = RearwardBimanualIK(ik.config)
                rear_ik.replace_collision_spheres(ik.collision_spheres)
                rear_ik.replace_collision_primitives(ik.collision_primitives)
            # Pure posterior preference can be stronger; combined candidates
            # use a softer weight to leave room for hand-orientation tracking.
            for back, outward, weight in ((.02,0.,5.), (.02,.02,2.), (.04,0.,5.), (.04,.02,2.)):
                trial_started = time.perf_counter()
                rear_ik.config = replace(rear_ik.config, elbow_outward_weight=weight)
                rear_ik.set_rearward_reference(start, rearward_m=back, outward_m=outward)
                trial = BoxSkillSession(rear_ik, return_configuration=start, position_step_m=.005,
                    rotation_step_rad=math.radians(2), payload_clearance=guard)
                trial.capture_grasp(start, operator_confirmed=True, object_wxyz=object_wxyz)
                candidate = trial.plan_lift_retract(lift_m=lift/100, inward_m=inward/100,
                                                    tilt_rad=math.radians(tilt))
                mode = f"bias rear {back*100:.0f}cm / out {outward*100:.0f}cm"
                attempts.append(dict(mode=mode, success=candidate.success, reasons=list(candidate.reasons),
                    bias_weight=weight,
                    waypoints=len(candidate.configurations), elapsed_s=time.perf_counter()-trial_started,
                    actual_elbow_projection_delta_m=(rear_ik.elbow_projection(candidate.configuration)
                                                     -rear_ik.elbow_projection(start)).tolist()))
                print("CANDIDATE", attempts[-1], flush=True)
                if candidate.success or len(candidate.configurations) > len(plan.configurations):
                    plan, selected = candidate, mode
                if candidate.success:
                    break
        elapsed = time.perf_counter()-begin
        # Record actual FK versus captured rigid-grasp targets, not only IK flags.
        position_error = orientation_error = 0.
        for q, pose in zip(plan.configurations, plan.object_poses):
            actual, expected = ik.forward(q), grasp.targets(pose)
            for a, b in ((actual.left, expected.left), (actual.right, expected.right)):
                position_error = max(position_error, float(np.linalg.norm(a.position-b.position)))
                orientation_error = max(orientation_error, quaternion_angle(a.wxyz, b.wxyz))
        end = grasp.object_pose
        lifted = end.translated(rotate_vector(torso.wxyz, [0, 0, lift/100]))
        end = Pose(lifted.position+rotate_vector(torso.wxyz, [-inward/100,0,0]),
                   # The final target is independent of whether IK reached it.
                   quaternion_multiply(
                       grasp.object_pose.wxyz, [math.cos(math.radians(tilt)/2),0,math.sin(math.radians(tilt)/2),0]))
        compact_report = None
        if compact:
            end = plan.object_poses[-1]
            compact_report = dict(start_protrusion_m=compact_result.start_protrusion_m,
                end_protrusion_m=compact_result.end_protrusion_m,
                inward_m=compact_result.offsets[0], height_change_m=compact_result.offsets[1],
                tilt_deg=math.degrees(compact_result.offsets[2]),
                start_elbow_span_m=compact_result.start_elbow_span_m,
                end_elbow_span_m=compact_result.end_elbow_span_m,
                stop_reason=compact_result.stop_reason, attempted_edges=len(compact_result.attempts),
                attempts=compact_result.attempts, checked_payload_links=guard.checked_links,
                global_optimum=False, rolltainer_checked=False)
            compact_report.update(solver=backend, warmup_s=warmup_s,
                device=str(gpu) if backend == "gpu" else "cpu",
                solver_stats=dict(planner_ik.stats) if backend != "precise" else {})
            selected = (f"{backend} compact front {compact_result.start_protrusion_m*100:.1f} -> "
                        f"{compact_result.end_protrusion_m*100:.1f}cm | {compact_result.stop_reason}")
            attempts = [dict(mode="compact object-pose search", success=plan.success,
                             reasons=list(plan.reasons), elapsed_s=elapsed)]
        report = dict(hardware_commands=False, physical_grasp_verified=False,
            source_pose=args.pose, source_pose_file=str(directory/"report.json"),
            primitive_sha256=hashlib.sha256(raw).hexdigest(), primitives=specs,
            parameters=dict(lift_cm=lift, inward_cm=inward, tilt_deg=tilt, box_dimensions_m=box_size,
                            manual_endpoint_sliders_ignored=compact),
            compact=compact_report,
            rearward_enabled=rearward and not compact, arm_multistart_enabled=multistart and not compact,
            selected_mode=selected, attempts=attempts,
            success=plan.success, reasons=list(plan.reasons), elapsed_s=elapsed,
            min_self_clearance_m=plan.min_self_clearance_m if math.isfinite(plan.min_self_clearance_m) else None,
            min_payload_torso_clearance_m=plan.min_payload_clearance_m if not compact else None,
            min_payload_body_clearance_m=plan.min_payload_clearance_m if compact else None,
            max_hand_position_error_m=position_error, max_hand_orientation_error_rad=orientation_error,
            fixed_joints_unchanged=all(np.array_equal(q.q_sdk[:15], start.q_sdk[:15])
                                      and np.array_equal(q.q_sdk[29:], start.q_sdk[29:])
                                      for q in plan.configurations),
            checked_waypoints=len(plan.configurations),
            q_sdk=[q.q_sdk.tolist() for q in plan.configurations],
            object_poses=[dict(position=p.position.tolist(), wxyz=p.wxyz.tolist()) for p in plan.object_poses],
            target_object_pose=dict(position=end.position.tolist(), wxyz=end.wxyz.tolist()),
            limits=["kinematic_only", "assumed_grasp_and_box_size",
                    "body_proxies_head_aabb_contact_hands_excluded" if compact else "payload_torso_only",
                    "no_force_slip_environment_or_full_mesh_check", "sampled_path_not_continuous_proof"])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        print("PLAN", {k:report[k] for k in ("success","reasons","elapsed_s","checked_waypoints",
              "min_self_clearance_m","min_payload_torso_clearance_m","min_payload_body_clearance_m")}, flush=True)
        return plan, end, box_size, elapsed, selected

    values = (args.lift_cm, args.inward_cm, args.tilt_deg, .25, .12, args.rearward, args.arm_multistart)
    if args.headless:
        base_output = args.output
        for iteration in range(args.repeat):
            args.output = (base_output.with_stem(base_output.stem+f"_{iteration+1}")
                           if args.repeat > 1 else base_output)
            calculate(values, compact=args.compact)
        return
    import viser
    from viser.extras import ViserUrdf
    server = viser.ViserServer(host="127.0.0.1", port=args.port)
    server.scene.add_frame("/preview", show_axes=False, position=(0,0,.89))
    robot = ViserUrdf(server, load_pyroki_urdf(load_meshes=True), root_node_name="/preview/robot")
    box = server.scene.add_box("/preview/box", dimensions=tuple(dimensions), color=(180,125,60))
    goal = server.scene.add_box("/preview/goal", dimensions=tuple(dimensions), color=(0,190,210),
                                wireframe=True, visible=False)
    object_frame = server.scene.add_frame("/preview/object", axes_length=.055, axes_radius=.002)
    palm_frames = [server.scene.add_frame(f"/preview/palm_{side}", axes_length=.035, axes_radius=.0015)
                   for side in ("left","right")]
    shape_frames = {}
    for name, spec in specs.items():
        frame = server.scene.add_frame(f"/preview/collision/{name}", show_axes=False, visible=False)
        mesh = primitive_mesh(spec)
        server.scene.add_mesh_simple(f"/preview/collision/{name}/mesh", mesh.vertices, mesh.faces,
                                     color=(20,155,170), opacity=.25)
        shape_frames[name] = frame
    @server.on_client_connect
    def camera(client):
        client.camera.position = (.85,.85,1.2)
        client.camera.look_at = (.25,0,1.0)
        client.camera.up_direction = (0,0,1)
    server.gui.add_markdown(("## Right-hand → object preview\n" if args.right_hand else "## Box lift → tilt & retract\n")+
        "**Saved assumed grasp. No robot command publisher.**\n"
        "Brown: rigid carried-box target. Cyan outline: requested endpoint. "
        "Saved facing posture; not a live capture. Waist/legs fixed.\n"
        "**Nominal collision proxies checked; force, slip and environment unchecked.**")
    lift = server.gui.add_slider("Lift (cm)", min=0, max=15, step=.5, initial_value=args.lift_cm)
    inward = server.gui.add_slider("Pull inward (cm)", min=0, max=20, step=.5, initial_value=args.inward_cm)
    tilt = server.gui.add_slider("Stand box angle (deg)", min=-90, max=90, step=1, initial_value=args.tilt_deg)
    depth = server.gui.add_number("Assumed box depth X (m)", initial_value=.25, min=.02, max=.6, step=.01)
    height = server.gui.add_number("Assumed box height Z (m)", initial_value=.12, min=.02, max=.6, step=.01)
    rearward = server.gui.add_checkbox("Try rearward shoulder / elbow detours", initial_value=args.rearward)
    multistart = server.gui.add_checkbox("Try full-arm multi-start (16 seeds)", initial_value=args.arm_multistart)
    manual_guide = server.gui.add_markdown(f"Box width Y = **{gap*100:.1f} cm**, from captured palm-center gap. "
                            "Lift is torso +Z; pull is torso −X; tilt is object +Y.")
    plan_button = server.gui.add_button("Plan from saved grasp")
    compact_button = server.gui.add_button("Find compact carry posture")
    compact_backend = server.gui.add_dropdown("Compact solver", options=("precise","fast","gpu") if gpu else ("precise","fast"),
                                              initial_value=args.compact_solver)
    compact_guide = server.gui.add_markdown("**Compact search:** ignores Lift/Pull/Angle endpoint sliders and arm-detour checkboxes. "
        "Searches box position + tilt; body proxies + head AABB checked, contact hands excluded. "
        "Bounded best checked path, not a global minimum or rolltainer clearance proof.")
    play = server.gui.add_button("Play checked path", disabled=True)
    reset = server.gui.add_button("Back to start")
    progress = server.gui.add_slider("Checked path (%)", min=0, max=100, step=.1, initial_value=0)
    show = server.gui.add_checkbox("Show collision primitives", initial_value=False)
    status = server.gui.add_text("Status", "Preparing first plan (JAX startup)", disabled=True)
    startup = server.gui.add_text("Accelerated warmup", "Not compiled yet", disabled=True)
    metrics = server.gui.add_text("Diagnostics", "", disabled=True)
    controls = (lift, inward, tilt, depth, height, rearward, multistart, plan_button, compact_button, compact_backend)
    state = dict(plan=None, future=None, playing=False, play_started=0., params=values)
    pool = ThreadPoolExecutor(max_workers=1)
    def submit(_=None, *, compact=False):
        if state["future"] is not None:
            return
        state.update(plan=None, playing=False, compact=compact, params=tuple(c.value for c in controls[:7]))
        progress.value = 0
        play.disabled = True
        for c in controls:
            c.disabled = True
        status.value = "PLANNING | first request includes JAX compilation"
        state["future"] = pool.submit(calculate, state["params"], compact, compact_backend.value)
    plan_button.on_click(submit)
    compact_button.on_click(lambda _: submit(compact=True))
    @play.on_click
    def start_play(_):
        state.update(playing=True, play_started=time.monotonic())
    @reset.on_click
    def rewind(_):
        state["playing"] = False
        progress.value = 0
    def changed(_):
        state.update(plan=None, playing=False)
        play.disabled = True
        goal.visible = False
        progress.value = 0
        status.value = "PARAMETERS CHANGED | Plan from saved grasp"
    for c in controls[:7]:
        c.on_update(changed)
    compact_backend.on_update(changed)
    def draw(q, pose):
        cfg = ik.to_pyroki(q)
        robot.update_cfg(cfg)
        box.position, box.wxyz = pose.position, pose.wxyz
        object_frame.position, object_frame.wxyz = pose.position, pose.wxyz
        current_palms = palm_center_poses(ik.forward(q))
        for frame, p in zip(palm_frames, (current_palms.left, current_palms.right)):
            frame.position, frame.wxyz = p.position, p.wxyz
        fk = np.asarray(ik.robot.forward_kinematics(cfg))
        for name, frame in shape_frames.items():
            p = fk[ik.robot.links.names.index(name)]
            frame.wxyz, frame.position, frame.visible = p[:4], p[4:], bool(show.value)
    draw(start, grasp.object_pose)
    right_panel = None
    if args.right_hand:
        from igris_pyroki.gui.right_hand_box import RightHandBoxPanel
        right_panel = RightHandBoxPanel(server,ik,start,specs,dimensions,object_wxyz,
                                       port=args.right_hand_port)
        for c in (*controls,play,reset,progress):
            c.disabled = True
            c.visible = False
        for c in (manual_guide,compact_guide,status,startup,metrics):
            c.visible = False
        status.value = 'RIGHT-HAND PREVIEW | no full-path search; see input panel below'
        startup.value = 'Right-hand worker warms once before Lock'
    else:
        submit(compact=args.compact)
    last_drawn = None
    try:
        while True:
            if right_panel is not None:
                update = right_panel.poll()
                if update is not None:
                    key = (update.configuration.q_sdk.tobytes(),update.object_pose.position.tobytes(),
                           update.object_pose.wxyz.tobytes(),bool(show.value))
                    if key != last_drawn:
                        draw(update.configuration,update.object_pose)
                        last_drawn = key
                    if update.requested_pose is not None:
                        goal.position,goal.wxyz,goal.visible = (update.requested_pose.position,
                                                              update.requested_pose.wxyz,True)
                time.sleep(.02)
                continue
            future = state["future"]
            if future is not None and future.done():
                state["future"] = None
                for c in controls:
                    c.disabled = False
                try:
                    plan, target, size, elapsed, selected = future.result()
                    state["plan"] = plan
                    box.dimensions = goal.dimensions = tuple(size)
                    goal.position, goal.wxyz, goal.visible = target.position, target.wxyz, True
                    status.value = (("BEST_CHECKED" if state["compact"] else "READY") +
                                    f" | {selected} | whole path checked" if plan.success else
                                    "BLOCKED | checked prefix only: "+",".join(plan.reasons))
                    metrics.value = (f"plan={elapsed:.2f}s | self={plan.min_self_clearance_m*1000:.2f}mm | "
                                     f"payload gap={plan.min_payload_clearance_m*1000:.2f}mm")
                    play.disabled = len(plan.configurations) < 2
                except Exception as exc:
                    state["plan"] = None
                    status.value = f"ERROR | {exc}"
                    print("ERROR", repr(exc), flush=True)
            plan = state["plan"]
            if state["playing"]:
                t = (time.monotonic()-state["play_started"])/6.
                progress.value = min(100., t*100)
                if t >= 1:
                    state["playing"] = False
            if plan is None:
                draw(start, grasp.object_pose)
            else:
                index = float(progress.value)/100*(len(plan.configurations)-1)
                a = min(int(index), len(plan.configurations)-1)
                b = min(a+1, len(plan.configurations)-1)
                t = index-a
                q = RobotConfiguration((1-t)*plan.configurations[a].q_sdk+t*plan.configurations[b].q_sdk)
                pa, pb = plan.object_poses[a], plan.object_poses[b]
                pose = Pose((1-t)*pa.position+t*pb.position, slerp_wxyz(pa.wxyz,pb.wxyz,t))
                draw(q, pose)
            time.sleep(.04)
    finally:
        if right_panel is not None:
            right_panel.close()
        pool.shutdown(wait=False, cancel_futures=True)
        server.stop()


if __name__ == "__main__":
    main()
