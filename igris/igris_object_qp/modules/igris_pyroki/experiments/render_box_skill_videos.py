"""Record actual IK skill candidates using URDF/EGL, without MuJoCo or DDS.

Optional renderer packages are isolated outside the package environment. See
the generated manifest for parameters and the distinction from physical tests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from igris_pyroki import (
    BimanualIK, BoxSkillSession, RobotConfiguration,
    WristAxisAlignmentIK, WristOrientationIK,
    solve_ground_aligned_facing_palms, solve_parallel_palm_twist,
)
from igris_pyroki._rigid import rotate_vector, slerp_wxyz
from igris_pyroki.geometry import Pose
from igris_pyroki.palm_approach import (
    solve_collision_aware_palm_approach, solve_minimum_motion_palm_approach,
)
from igris_pyroki.solver import load_pyroki_urdf


def pose_dict(pose):
    return None if pose is None else {"position": pose.position.tolist(), "wxyz": pose.wxyz.tolist()}


def build_clips(source: Path):
    source_data = json.loads(source.read_text())
    q = np.array(source_data["captured_q"])
    q[[18, 25]] = math.radians(-75)
    prepared = RobotConfiguration(q)
    ik = BimanualIK()
    ground, wrist = WristAxisAlignmentIK(), WristOrientationIK()
    facing = solve_ground_aligned_facing_palms(
        ground, wrist, prepared, imu_wxyz=[1, 0, 0, 0], elbow_pitch_rad=None,
    )
    assert facing.success, facing.reasons
    clips = []

    def clip(slug, title, parameter, qs, poses=None, *, group="independent preparation", owned=tuple(range(15, 29))):
        checks = [ik.check_self_collision_path(a, b) for a, b in zip(qs, qs[1:])]
        assert all(c.collision_free for c in checks), (slug, checks)
        fixed = [i for i in range(31) if i not in owned]
        assert all(np.array_equal(v.q_sdk[fixed], qs[0].q_sdk[fixed]) for v in qs)
        clips.append({"slug": slug, "title": title, "parameter": parameter,
                      "q": np.stack([v.q_sdk for v in qs]),
                      "poses": poses or [None] * len(qs), "group": group,
                      "owned": owned, "clearance": min(c.min_collision_distance_m for c in checks)})
        print("PLAN", slug, "waypoints", len(qs), "clearance", clips[-1]["clearance"], flush=True)

    clip("01_palm_facing", "Palm facing · 손바닥 마주보기", "Elbow seed L/R -75° · wrist orientation IK",
         [prepared, facing.ground_solution.configuration, facing.configuration])
    zero = solve_minimum_motion_palm_approach(ik, facing, approach_ratio=0)
    twists = [zero.configuration]
    for angle in range(1, 31):
        result = solve_parallel_palm_twist(ik, zero, twist_angle_rad=math.radians(angle))
        assert result.success, (angle, result.reasons)
        twists.append(result.configuration)
    clip("02_palm_twist", "Palm twist · 손 방향 정렬", "Mirrored hand Y rotation: 0° → +30° · palm centers fixed", twists)
    route = solve_collision_aware_palm_approach(ik, facing, approach_ratio=0.8, minimum_gap_m=0.1)
    assert route.success, route.mode
    approach = [facing.configuration]
    if route.waypoint_configuration is not None:
        approach.append(route.waypoint_configuration)
    approach.append(route.configuration)
    session = BoxSkillSession(ik, return_configuration=prepared,
                              position_step_m=0.005, rotation_step_rad=math.radians(1))
    grasp = session.capture_grasp(route.configuration, operator_confirmed=True)
    clip("03_palm_approach", "Palm approach · 양손 간격 좁히기", "Approach 0% → 80% · collision-aware elbow-out route",
         approach, [grasp.object_pose] * len(approach))

    def add_plan(plan, slug, title, parameter, *, static_box=None):
        assert plan.success, (slug, plan.reasons)
        poses = [static_box] * len(plan.configurations) if static_box is not None else list(plan.object_poses)
        clip(slug, title, parameter, list(plan.configurations), poses,
             group="continuous post-grasp sequence", owned=plan.owned_joint_ids)
        session.complete(plan, plan.configuration)  # Offline endpoint acknowledgement only.

    add_plan(session.plan_retract(inward_m=0.08, tilt_rad=math.radians(45)),
             "04_box_retract", "Box retract · 세우면서 몸쪽 회수", "Torso -X: 8 cm · object local Y tilt: +45°")
    add_plan(session.plan_turn(waist_yaw_rad=math.radians(60)),
             "05_waist_turn", "Waist turn · 허리와 물체 함께 회전", "Waist yaw: +60° absolute · waist roll/pitch fixed")
    torso = ik.forward_upper_body(session.configuration).torso
    slot = session.object_pose.translated(rotate_vector(torso.wxyz, [0.1, 0, -0.02]))
    add_plan(session.plan_place(slot), "06_box_place", "Box place · 지정 위치에 배치",
             "User target: torso +X 10 cm / Z -2 cm · no slot perception")
    released = session.object_pose
    add_plan(session.plan_release(separation_per_hand_m=0.05, support_confirmed=True),
             "07_box_release", "Box release · 지지 확인 후 파지 해제", "Operator assumes support · each hand moves outward 5 cm",
             static_box=released)
    add_plan(session.plan_return(), "08_return_posture", "Return · 준비 자세로 복귀",
             "Restore saved arm pose and waist yaw · legs remain unchanged", static_box=released)
    return ik, clips, slot


def matrix(pose):
    from scipy.spatial.transform import Rotation
    value = np.eye(4)
    value[:3, :3] = Rotation.from_quat(np.roll(pose.wxyz, -1)).as_matrix()
    value[:3, 3] = pose.position
    return value


def camera_pose(eye, target):
    eye, target = np.array(eye, dtype=float), np.array(target, dtype=float)
    z = eye - target
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    result = np.eye(4)
    result[:3, :3] = np.column_stack([x, y, z])
    result[:3, 3] = eye
    return result


class Renderer:
    def __init__(self, ik, slot):
        import pyrender
        import trimesh
        self.pr = pyrender
        self.ik = ik
        self.urdf = load_pyroki_urdf(load_meshes=True)
        self.scene = pyrender.Scene(bg_color=[0.94, 0.96, 0.98, 1], ambient_light=[0.4, 0.4, 0.4])
        self.geometry_nodes = []
        for name in self.urdf.scene.graph.nodes_geometry:
            transform, key = self.urdf.scene.graph.get(name)
            mesh = pyrender.Mesh.from_trimesh(self.urdf.scene.geometry[key], smooth=False)
            for primitive in mesh.primitives:
                primitive.material.alphaMode = "OPAQUE"
            node = self.scene.add(mesh, pose=transform)
            self.geometry_nodes.append((name, node))
        # Visual-only proxy dimensions; width follows the captured clamp gap.
        self.box = self.scene.add(pyrender.Mesh.from_trimesh(
            trimesh.creation.box(extents=[0.25, 0.173, 0.12]),
            material=pyrender.MetallicRoughnessMaterial(baseColorFactor=[0.71, 0.43, 0.2, 1], roughnessFactor=0.9),
        ))
        self.axes = []
        for _ in range(3):
            nodes = []
            for axis, color in zip(np.eye(3), ([0.9, 0.12, 0.12, 1], [0.1, 0.65, 0.25, 1], [0.1, 0.32, 0.95, 1])):
                cylinder = trimesh.creation.cylinder(radius=0.0015, height=0.043, sections=8)
                from trimesh.geometry import align_vectors
                transform = align_vectors([0, 0, 1], axis)
                transform[:3, 3] = axis * 0.0215
                cylinder.apply_transform(transform)
                node = self.scene.add(pyrender.Mesh.from_trimesh(cylinder, material=pyrender.MetallicRoughnessMaterial(baseColorFactor=color)))
                nodes.append(node)
            self.axes.append(nodes)
        from itertools import product, combinations
        corners = np.array(list(product((-1, 1), repeat=3))) * np.array([0.29, 0.215, 0.16]) / 2
        edges = [trimesh.creation.cylinder(radius=0.0015, segment=np.array([a, b]), sections=6)
                 for a, b in combinations(corners, 2) if np.count_nonzero(a != b) == 1]
        slot_mesh = trimesh.util.concatenate(edges)
        self.slot = self.scene.add(pyrender.Mesh.from_trimesh(slot_mesh, material=pyrender.MetallicRoughnessMaterial(
            baseColorFactor=[0.1, 0.55, 0.45, 1])), pose=matrix(slot))
        self.main_camera = self.scene.add(pyrender.OrthographicCamera(xmag=0.78, ymag=0.55),
                                           pose=camera_pose([2.5, 1.45, 1.05], [0.16, 0, 0.12]))
        self.side_camera = self.scene.add(pyrender.OrthographicCamera(xmag=0.36, ymag=0.32),
                                           pose=camera_pose([2.2, -1.9, 0.65], [0.29, 0, 0.07]))
        for eye, intensity in (([3, 2, 3], 2.8), ([2, -3, 2], 2), ([-2, 0, 2], 1.3)):
            self.scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=intensity),
                           pose=camera_pose(eye, [0, 0, 0]))
        self.renderer = pyrender.OffscreenRenderer(880, 620)
        font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
        bold = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
        self.fonts = {size: ImageFont.truetype(font, size) for size in (16, 18, 20, 22)}
        self.title_font = ImageFont.truetype(bold, 32)

    def render(self, q, pose, clip, progress):
        self.urdf.update_cfg(dict(zip(self.ik.mapping.pyroki_joint_names, self.ik.to_pyroki(q))))
        for name, node in self.geometry_nodes:
            self.scene.set_pose(node, self.urdf.scene.graph.get(name)[0])
        centers = []
        for side in ("l", "r"):
            hand = self.urdf.scene.graph.get(f"{side}_hand_root")[0].copy()
            hand[:3, 3] += hand[:3, :3] @ np.array([0, 0, 0.125])
            centers.append(hand)
        hidden = np.eye(4)
        hidden[:3, 3] = [100, 100, 100]
        self.scene.set_pose(self.box, hidden if pose is None else matrix(pose))
        for nodes, transform in zip(self.axes, [*centers, hidden if pose is None else matrix(pose)]):
            for node in nodes:
                self.scene.set_pose(node, transform)
        self.slot.mesh.is_visible = clip["slug"] >= "05"
        self.scene.main_camera_node = self.main_camera
        self.renderer.viewport_width, self.renderer.viewport_height = 880, 620
        main, _ = self.renderer.render(self.scene)
        self.scene.main_camera_node = self.side_camera
        self.renderer.viewport_width, self.renderer.viewport_height = 360, 320
        side, _ = self.renderer.render(self.scene)
        canvas = Image.new("RGB", (1280, 800), (15, 24, 38))
        canvas.paste(Image.fromarray(main), (16, 116))
        canvas.paste(Image.fromarray(side), (904, 116))
        draw = ImageDraw.Draw(canvas)
        draw.text((24, 12), clip["title"], fill=(240, 247, 255), font=self.title_font)
        draw.text((26, 62), clip["parameter"], fill=(158, 208, 233), font=self.fonts[20])
        draw.text((30, 126), "MAIN VIEW", fill=(45, 70, 85), font=self.fonts[16])
        draw.text((916, 126), "PALM DETAIL", fill=(45, 70, 85), font=self.fonts[16])
        gap = np.linalg.norm(centers[0][:3, 3] - centers[1][:3, 3])
        rows = ["IK 경로 재생", "PLAN: SUCCESS", f"Palm gap   {gap * 100:.1f} cm",
                f"Waist yaw  {math.degrees(q.q_sdk[0]):+.1f}°",
                f"Self clearance ≥ {clip['clearance'] * 1000:.1f} mm", "",
                "X: red  Y: green  Z: blue", "Palm center = root +Z 12.5 cm"]
        for i, text in enumerate(rows):
            draw.text((918, 458 + i * 29), text, fill=(210, 228, 239) if i != 1 else (100, 225, 161), font=self.fonts[18])
        draw.rectangle((24, 749, 1256, 753), fill=(47, 63, 79))
        draw.rectangle((24, 749, 24 + int(1232 * progress), 753), fill=(70, 200, 222))
        label = "독립 준비동작 예시" if clip["group"].startswith("independent") else "연속 파지 후 동작 · 파지/지지는 사용자 가정"
        draw.text((24, 763), f"{label}  |  KINEMATIC ONLY · 접촉/물체 충돌/실로봇 검증 아님", fill=(225, 186, 133), font=self.fonts[16])
        return np.asarray(canvas)

    def close(self):
        self.renderer.delete()


def sample(clip, fraction):
    qs = clip["q"]
    steps = np.max(np.abs(np.diff(qs, axis=0)), axis=1)
    cumulative = np.concatenate([[0], np.cumsum(steps)])
    if cumulative[-1] < 1e-12:
        value = fraction * (len(qs) - 1)
        lo, hi = math.floor(value), math.ceil(value)
        alpha = value - lo
    else:
        value = fraction * cumulative[-1]
        hi = min(len(qs)-1, max(1, int(np.searchsorted(cumulative, value))))
        lo = hi - 1
        alpha = (value - cumulative[lo]) / max(cumulative[hi] - cumulative[lo], 1e-12)
    q = RobotConfiguration(qs[lo] + alpha * (qs[hi] - qs[lo]))
    a, b = clip["poses"][lo], clip["poses"][hi]
    pose = None if a is None or b is None else Pose(a.position + alpha * (b.position - a.position), slerp_wxyz(a.wxyz, b.wxyz, float(alpha)))
    return q, pose


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("artifacts/mujoco_palm_campaign_2026-09-08/mujoco-elbow-75-approach80-plan.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/box_skill_videos_2026-09-09"))
    parser.add_argument("--stills-only", action="store_true")
    parser.add_argument("--reuse-plan", action="store_true")
    parser.add_argument("--annotate-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.annotate_only:
        annotate_return_review(args.output)
        return
    if args.reuse_plan:
        saved = json.loads((args.output / "manifest.json").read_text())
        ik = BimanualIK()
        slot = Pose(**saved["slot"])
        clips = []
        for entry in saved["clips"]:
            clips.append({**entry, "q": np.array(entry["q_sdk"]),
                          "poses": [None if p is None else Pose(**p) for p in entry["object_poses"]]})
    else:
        ik, clips, slot = build_clips(args.source)
    manifest = {"kind": "kinematic_skill_preview", "mujoco_executed": False, "hardware_commands": False,
                "source": str(args.source.resolve()), "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
                "fps": 24, "clip_seconds": 8.5, "note": "01-03 are independent preparation examples; 04-08 are a continuous post-grasp sequence.",
                "limits": ["no payload/environment collision checks", "no contact/force/slip physics", "playback timing is illustrative, not a validated controller profile"], "slot": pose_dict(slot), "clips": []}
    for clip in clips:
        metadata = {key: value for key, value in clip.items() if key not in ("q", "poses")}
        metadata["q_sdk"] = clip["q"].tolist()
        metadata["object_poses"] = [pose_dict(p) for p in clip["poses"]]
        manifest["clips"].append(metadata)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    renderer = Renderer(ik, slot)
    try:
        for clip in clips:
            q, pose = sample(clip, 0.5)
            still = renderer.render(q, pose, clip, 0.5)
            Image.fromarray(still).save(args.output / f"{clip['slug']}_mid.png")
            if args.stills_only:
                continue
            filename = args.output / f"{clip['slug']}.mp4"
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x800", "-r", "24", "-i", "-", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(filename)]
            process = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            started = time.monotonic()
            for frame in range(204):
                seconds = frame / 24
                linear = float(np.clip((seconds - 1) / 6, 0, 1))
                fraction = linear * linear * (3 - 2 * linear)
                q, pose = sample(clip, fraction)
                image = renderer.render(q, pose, clip, linear)
                process.stdin.write(image.tobytes())
                if frame in (0, 102, 203):
                    print("RENDER", clip["slug"], frame + 1, "/204", round(time.monotonic() - started, 1), "s", flush=True)
            process.stdin.close()
            assert process.wait() == 0, filename
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        if not args.stills_only:
            playlist = args.output / "post_grasp_concat.txt"
            playlist.write_text("".join(f"file '{c['slug']}.mp4'\n" for c in clips[3:]))
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(playlist), "-c", "copy", "-movflags", "+faststart", str(args.output / "00_post_grasp_sequence.mp4")], check=True)
            annotate_return_review(args.output)
            print("VIDEOS_COMPLETE", args.output.resolve(), flush=True)
    finally:
        renderer.close()


def annotate_return_review(output):
    """Preserve and visibly flag the observed payload overlap, not hide it."""
    from igris_pyroki._rigid import relative_pose
    from igris_pyroki.palm_facing import palm_center_poses
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    clip = manifest["clips"][-1]
    box = Pose(**clip["object_poses"][0])
    ik = BimanualIK()
    hits = []
    for index, q in enumerate(clip["q_sdk"]):
        centers = palm_center_poses(ik.forward(RobotConfiguration(q)))
        for side, pose in (("left", centers.left), ("right", centers.right)):
            local = relative_pose(box, pose).position
            if np.all(np.abs(local) < np.array([0.25, 0.173, 0.12]) / 2):
                hits.append({"waypoint": index, "hand": side})
    if not hits:
        return
    manifest["return_review"] = {"palm_center_inside_visual_box": hits,
                                  "conclusion": "return path requires payload avoidance; not execution-ready"}
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    filters = ("drawbox=x=910:y=489:w=350:h=32:color=0x0f1826:t=fill,"
               f"drawtext=fontfile={font}:text='REVIEW - BOX INTERSECTION':x=918:y=491:fontsize=18:fontcolor=0xffb363,"
               f"drawtext=fontfile={font}:text='복귀 경로와 가상 박스 겹침 확인 · 실제 실행 전 수정 필요':x=26:y=89:fontsize=18:fontcolor=0xffb363")
    reviewed = output / "08_return_posture_review.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(output / "08_return_posture.mp4"),
                    "-vf", filters, "-an", "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(reviewed)], check=True)
    playlist = output / "post_grasp_concat.txt"
    playlist.write_text("".join(f"file '{c['slug']}.mp4'\n" for c in manifest["clips"][3:-1])
                        + "file '08_return_posture_review.mp4'\n")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(playlist),
                    "-c", "copy", "-movflags", "+faststart", str(output / "00_post_grasp_sequence.mp4")], check=True)
    print("RETURN_REVIEW", len(hits), "palm-center/waypoint intersections flagged in video", flush=True)


if __name__ == "__main__":
    main()
