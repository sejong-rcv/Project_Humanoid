"""Fit camera and board mounts from a completed, stationary calibration bank.

The solved equation is F_i Y = X Z_i, where F_i is head<-wrist from
measured state q, X is head<-color_optical, Y is wrist<-ChArUco plane, and
Z_i is color_optical<-ChArUco plane.  This is offline analysis only.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from expand_left_near import Geometry, URDF_NAMES
from optimize_calibration_poses import MeasurementModel, inv, tf


TRANSLATION_SCALE_M = 0.01
ROTATION_SCALE_RAD = np.deg2rad(1.0)
BOARD_PLANE_OFFSET_M = -0.0002


def transform_from_local(nominal: np.ndarray, local: np.ndarray) -> np.ndarray:
    """Right-local chart; local translations are 10 mm and rotations 1 deg."""
    delta = tf(
        Rotation.from_rotvec(local[3:] * ROTATION_SCALE_RAD).as_matrix(),
        local[:3] * TRANSLATION_SCALE_M,
    )
    return nominal @ delta


def transform_summary(value: np.ndarray, nominal: np.ndarray) -> dict:
    delta = inv(nominal) @ value
    rot = Rotation.from_matrix(delta[:3, :3])
    return {
        "matrix": value.tolist(),
        "translation_m": value[:3, 3].tolist(),
        "quaternion_xyzw": Rotation.from_matrix(value[:3, :3]).as_quat().tolist(),
        "nominal_matrix": nominal.tolist(),
        "right_local_correction": {
            "translation_mm": (1000.0 * delta[:3, 3]).tolist(),
            "rotation_vector_deg": np.rad2deg(rot.as_rotvec()).tolist(),
            "rotation_magnitude_deg": float(np.rad2deg(rot.magnitude())),
        },
    }


def load_samples(run_dir: Path) -> list[dict]:
    samples = []
    for metadata_path in sorted(run_dir.glob("*/captures/*/metadata.json")):
        metadata = json.loads(metadata_path.read_text())
        pose_id = metadata_path.parents[2].name
        if pose_id.startswith("fit_primary_"):
            role = "fit_primary"
        elif pose_id.startswith("fit_fallback_"):
            role = "fit_fallback"
        elif pose_id.startswith("heldout_validation_"):
            role = "heldout_validation"
        else:
            continue
        if not metadata.get("board_pose"):
            raise ValueError(f"missing board pose: {metadata_path}")
        detection = metadata["detection"]
        if detection["corner_count"] != len(detection["corner_ids"]):
            raise ValueError(f"corner count mismatch: {metadata_path}")
        samples.append(
            {
                "id": metadata["id"],
                "pose_id": pose_id,
                "role": role,
                "metadata_path": str(metadata_path),
                "q": np.asarray([metadata["joints_rad"][n] for n in URDF_NAMES]),
                "ids": np.asarray(detection["corner_ids"], dtype=np.int32),
                "pixels": np.asarray(detection["corners_px"], dtype=float),
                "K": np.asarray(metadata["camera_intrinsics"]["K"], dtype=float),
                "D": np.asarray(metadata["camera_intrinsics"]["D"], dtype=float),
                "Z_observed": np.asarray(metadata["board_pose"]["T_camera_board"], dtype=float),
                "pnp_rms_px": float(metadata["board_pose"]["reprojection_rms_px"]),
                "measurement_clock_verified": bool(metadata["measurement_clock_verified"]),
            }
        )
    counts = {role: sum(s["role"] == role for s in samples) for role in (
        "fit_primary", "fit_fallback", "heldout_validation"
    )}
    if counts != {"fit_primary": 24, "fit_fallback": 12, "heldout_validation": 9}:
        raise ValueError(f"unexpected sample split: {counts}")
    return samples


def board_points() -> np.ndarray:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    board = cv2.aruco.CharucoBoard((5, 7), 0.025, 0.018, dictionary)
    return np.asarray(board.getChessboardCorners(), dtype=float)


def prepare_fk(model: MeasurementModel, samples: list[dict]) -> None:
    for sample in samples:
        sample["F"] = model.fk(sample["q"])


def decode(parameters: np.ndarray, x0: np.ndarray, y0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return transform_from_local(x0, parameters[:6]), transform_from_local(y0, parameters[6:])


def local_coordinates(nominal: np.ndarray, value: np.ndarray) -> np.ndarray:
    delta = inv(nominal) @ value
    return np.r_[
        delta[:3, 3] / TRANSLATION_SCALE_M,
        Rotation.from_matrix(delta[:3, :3]).as_rotvec() / ROTATION_SCALE_RAD,
    ]


def hand_eye_initial(samples: list[dict], x0: np.ndarray, y0: np.ndarray) -> np.ndarray:
    """Solve relative A Y = Y B first, then average X_i=F_i Y inv(Z_i)."""
    # A single representative per physical pose keeps the three correlated
    # captures from changing the relative-motion weighting.
    representatives = []
    for pose_id in sorted({s["pose_id"] for s in samples}):
        group = [s for s in samples if s["pose_id"] == pose_id]
        representatives.append(group[len(group) // 2])
    pairs = []
    for i in range(len(representatives)):
        for j in range(i + 1, len(representatives)):
            si, sj = representatives[i], representatives[j]
            pairs.append((inv(sj["F"]) @ si["F"], inv(sj["Z_observed"]) @ si["Z_observed"]))

    def residual(v: np.ndarray) -> np.ndarray:
        y = transform_from_local(y0, v)
        rows = []
        for a, b in pairs:
            error = inv(a @ y) @ y @ b
            rows.extend(error[:3, 3] / TRANSLATION_SCALE_M)
            rows.extend(Rotation.from_matrix(error[:3, :3]).as_rotvec() / ROTATION_SCALE_RAD)
        return np.asarray(rows)

    bound = np.r_[np.full(3, 50.0), np.full(3, 90.0)]
    result = least_squares(
        residual,
        np.zeros(6),
        bounds=(-bound, bound),
        loss="soft_l1",
        f_scale=1.0,
        x_scale="jac",
        max_nfev=2000,
    )
    y = transform_from_local(y0, result.x)
    xs = [s["F"] @ y @ inv(s["Z_observed"]) for s in representatives]
    x = tf(
        Rotation.from_matrix(np.asarray([value[:3, :3] for value in xs])).mean().as_matrix(),
        np.mean([value[:3, 3] for value in xs], axis=0),
    )
    return np.r_[local_coordinates(x0, x), local_coordinates(y0, y)]


def predicted_pixels(sample: dict, x: np.ndarray, y: np.ndarray, points: np.ndarray) -> np.ndarray:
    z = inv(x) @ sample["F"] @ y
    object_points = points[sample["ids"]]
    camera_points = object_points @ z[:3, :3].T + z[:3, 3]
    if np.any(camera_points[:, 2] <= 0):
        return np.full_like(sample["pixels"], 1e4)
    normalized = camera_points[:, :2] / camera_points[:, 2:]
    return normalized * [sample["K"][0, 0], sample["K"][1, 1]] + [sample["K"][0, 2], sample["K"][1, 2]]


def pixel_residual(parameters: np.ndarray, samples: list[dict], x0: np.ndarray, y0: np.ndarray,
                   points: np.ndarray) -> np.ndarray:
    x, y = decode(parameters, x0, y0)
    return np.concatenate([(predicted_pixels(s, x, y, points) - s["pixels"]).ravel() for s in samples])


def solve(samples: list[dict], x0: np.ndarray, y0: np.ndarray, points: np.ndarray,
          initial: np.ndarray | None = None, loss: str = "soft_l1") -> dict:
    initial = np.zeros(12) if initial is None else initial
    # The simulation mount is only a seed, not a surveyed real mount.  Keep a
    # finite chart but allow the physical camera origin to be substantially
    # displaced from that seed (50 units = 0.5 m, 90 units = 90 degrees).
    lower = np.r_[np.full(3, -50.0), np.full(3, -90.0), np.full(3, -50.0), np.full(3, -90.0)]
    upper = -lower
    opt = least_squares(
        pixel_residual,
        initial,
        args=(samples, x0, y0, points),
        bounds=(lower, upper),
        loss=loss,
        f_scale=1.0,
        x_scale="jac",
        max_nfev=2000,
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
    )
    if not opt.success:
        raise RuntimeError(opt.message)
    x, y = decode(opt.x, x0, y0)
    return {
        "parameters": opt.x,
        "X": x,
        "Y": y,
        "cost": float(opt.cost),
        "nfev": int(opt.nfev),
        "optimality": float(opt.optimality),
        "active_mask": opt.active_mask.tolist(),
    }


def rotation_error_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.rad2deg(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()))


def evaluate(samples: list[dict], fit: dict, points: np.ndarray) -> dict:
    rows = []
    all_pixel_sq = []
    for sample in samples:
        predicted = predicted_pixels(sample, fit["X"], fit["Y"], points)
        errors = np.linalg.norm(predicted - sample["pixels"], axis=1)
        z_pred = inv(fit["X"]) @ sample["F"] @ fit["Y"]
        closure = inv(sample["Z_observed"]) @ z_pred
        row = {
            "id": sample["id"],
            "pose_id": sample["pose_id"],
            "role": sample["role"],
            "corner_count": int(len(errors)),
            "pixel_rms": float(np.sqrt(np.mean(errors ** 2))),
            "pixel_median": float(np.median(errors)),
            "pnp_input_rms_px": sample["pnp_rms_px"],
            "pnp_closure_translation_mm": float(1000.0 * np.linalg.norm(closure[:3, 3])),
            "pnp_closure_rotation_deg": float(np.rad2deg(Rotation.from_matrix(closure[:3, :3]).magnitude())),
        }
        rows.append(row)
        all_pixel_sq.extend((errors ** 2).tolist())
    by_pose = []
    for pose_id in sorted({row["pose_id"] for row in rows}):
        selected = [row for row in rows if row["pose_id"] == pose_id]
        by_pose.append({
            "pose_id": pose_id,
            "role": selected[0]["role"],
            "frame_count": len(selected),
            "pixel_rms_mean": float(np.mean([row["pixel_rms"] for row in selected])),
            "pixel_rms_max": float(np.max([row["pixel_rms"] for row in selected])),
            "pnp_closure_translation_mm_mean": float(np.mean([row["pnp_closure_translation_mm"] for row in selected])),
            "pnp_closure_rotation_deg_mean": float(np.mean([row["pnp_closure_rotation_deg"] for row in selected])),
        })
    return {
        "frame_count": len(rows),
        "corner_observation_count": len(all_pixel_sq),
        "pixel_rms": float(np.sqrt(np.mean(all_pixel_sq))),
        "frame_pixel_rms_mean": float(np.mean([row["pixel_rms"] for row in rows])),
        "frame_pixel_rms_median": float(np.median([row["pixel_rms"] for row in rows])),
        "frame_pixel_rms_max": float(np.max([row["pixel_rms"] for row in rows])),
        "pnp_closure_translation_mm_mean": float(np.mean([row["pnp_closure_translation_mm"] for row in rows])),
        "pnp_closure_translation_mm_max": float(np.max([row["pnp_closure_translation_mm"] for row in rows])),
        "pnp_closure_rotation_deg_mean": float(np.mean([row["pnp_closure_rotation_deg"] for row in rows])),
        "pnp_closure_rotation_deg_max": float(np.max([row["pnp_closure_rotation_deg"] for row in rows])),
        "by_pose": by_pose,
        "by_frame": rows,
    }


def repeatability(samples: list[dict]) -> dict:
    rows = []
    for pose_id in sorted({s["pose_id"] for s in samples}):
        group = [s for s in samples if s["pose_id"] == pose_id]
        translations = np.asarray([s["Z_observed"][:3, 3] for s in group])
        rotations = [s["Z_observed"][:3, :3] for s in group]
        pair_t = []
        pair_r = []
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                pair_t.append(1000.0 * np.linalg.norm(translations[i] - translations[j]))
                pair_r.append(rotation_error_deg(group[i]["Z_observed"], group[j]["Z_observed"]))
        rows.append({
            "pose_id": pose_id,
            "role": group[0]["role"],
            "max_pair_translation_mm": float(max(pair_t)),
            "max_pair_rotation_deg": float(max(pair_r)),
            "translation_axis_std_mm": (1000.0 * translations.std(axis=0, ddof=1)).tolist(),
        })
    return {
        "by_pose": rows,
        "max_pair_translation_mm": float(max(r["max_pair_translation_mm"] for r in rows)),
        "median_pose_max_pair_translation_mm": float(np.median([r["max_pair_translation_mm"] for r in rows])),
        "max_pair_rotation_deg": float(max(r["max_pair_rotation_deg"] for r in rows)),
        "median_pose_max_pair_rotation_deg": float(np.median([r["max_pair_rotation_deg"] for r in rows])),
    }


def relative_rotation_consistency(samples: list[dict]) -> dict:
    """Rotation angle is invariant under A Y = Y B; mismatch proves model inconsistency."""
    representatives = []
    for pose_id in sorted({s["pose_id"] for s in samples}):
        group = [s for s in samples if s["pose_id"] == pose_id]
        representatives.append(group[len(group) // 2])
    rows = []
    for i in range(len(representatives)):
        for j in range(i + 1, len(representatives)):
            si, sj = representatives[i], representatives[j]
            a = inv(sj["F"]) @ si["F"]
            b = inv(sj["Z_observed"]) @ si["Z_observed"]
            a_deg = float(np.rad2deg(Rotation.from_matrix(a[:3, :3]).magnitude()))
            b_deg = float(np.rad2deg(Rotation.from_matrix(b[:3, :3]).magnitude()))
            rows.append({
                "pose_a": si["pose_id"],
                "pose_b": sj["pose_id"],
                "fk_relative_rotation_deg": a_deg,
                "vision_relative_rotation_deg": b_deg,
                "absolute_angle_mismatch_deg": abs(a_deg - b_deg),
            })
    mismatch = np.asarray([row["absolute_angle_mismatch_deg"] for row in rows])
    worst = sorted(rows, key=lambda row: row["absolute_angle_mismatch_deg"], reverse=True)[:10]
    return {
        "pair_count": len(rows),
        "angle_mismatch_deg_mean": float(mismatch.mean()),
        "angle_mismatch_deg_median": float(np.median(mismatch)),
        "angle_mismatch_deg_p95": float(np.percentile(mismatch, 95)),
        "angle_mismatch_deg_max": float(mismatch.max()),
        "worst_pairs": worst,
        "interpretation": "For an exact rigid hand-eye model these angle magnitudes are equal for every pair.",
    }


def fit_difference(a: dict, b: dict) -> dict:
    dx = inv(a["X"]) @ b["X"]
    dy = inv(a["Y"]) @ b["Y"]
    return {
        "X_translation_mm": float(1000.0 * np.linalg.norm(dx[:3, 3])),
        "X_rotation_deg": float(np.rad2deg(Rotation.from_matrix(dx[:3, :3]).magnitude())),
        "Y_translation_mm": float(1000.0 * np.linalg.norm(dy[:3, 3])),
        "Y_rotation_deg": float(np.rad2deg(Rotation.from_matrix(dy[:3, :3]).magnitude())),
    }


def leave_one_pose_out(samples: list[dict], selected: dict, x0: np.ndarray, y0: np.ndarray,
                       points: np.ndarray) -> dict:
    pose_ids = sorted({s["pose_id"] for s in samples})
    rows = []
    for pose_id in pose_ids:
        subset = [s for s in samples if s["pose_id"] != pose_id]
        fit = solve(subset, x0, y0, points, initial=selected["parameters"])
        rows.append({"omitted_pose_id": pose_id, **fit_difference(selected, fit)})
    keys = ("X_translation_mm", "X_rotation_deg", "Y_translation_mm", "Y_rotation_deg")
    return {
        "by_omitted_pose": rows,
        "maximum": {key: float(max(row[key] for row in rows)) for key in keys},
        "median": {key: float(np.median([row[key] for row in rows])) for key in keys},
    }


def serializable_fit(name: str, fit: dict, train: list[dict], partitions: dict[str, list[dict]],
                     x0: np.ndarray, y0: np.ndarray, points: np.ndarray) -> dict:
    return {
        "name": name,
        "training_pose_ids": sorted({s["pose_id"] for s in train}),
        "training_frame_count": len(train),
        "optimizer": {
            "loss": "soft_l1",
            "f_scale_px": 1.0,
            "nfev": fit["nfev"],
            "cost": fit["cost"],
            "optimality": fit["optimality"],
            "active_mask": fit["active_mask"],
        },
        "T_head_color_optical": transform_summary(fit["X"], x0),
        "T_l_wrist_connector_charuco_plane": transform_summary(fit["Y"], y0),
        "metrics": {
            **{key: evaluate(value, fit, points) for key, value in partitions.items() if key != "training"},
            "training": evaluate(train, fit, points),
        },
    }


def write_comment(path: Path, report: dict) -> None:
    selected = report["fits"][report["selected_fit"]]
    xcorr = selected["T_head_color_optical"]["right_local_correction"]
    ycorr = selected["T_l_wrist_connector_charuco_plane"]["right_local_correction"]
    heldout = selected["metrics"]["heldout_validation"]
    train = selected["metrics"]["training"]
    stability = report["leave_one_training_pose_out"]["maximum"]
    repeat = report["within_pose_pnp_repeatability"]
    rigid = report["relative_rotation_consistency"]["training"]
    worst = sorted(
        selected["metrics"]["all_samples"]["by_pose"],
        key=lambda row: row["pixel_rms_mean"],
        reverse=True,
    )[:3]
    worst_text = ", ".join(f"{row['pose_id']} {row['pixel_rms_mean']:.2f} px" for row in worst)
    lines = [
        "# 실로봇 hand-eye 보정 계산 코멘트",
        "",
        f"계산 기준은 `{report['selected_fit']}`이다. 실제 촬영 시점의 state q를 사용했고, held-out 3개 포즈는 피팅에서 제외했다. 아래 값은 설치 승인값이 아니다.",
        "",
        "## 계산된 right-local 보정량",
        "",
        f"- `head←color_optical`: 이동 {np.round(xcorr['translation_mm'], 3).tolist()} mm, 회전벡터 {np.round(xcorr['rotation_vector_deg'], 3).tolist()} deg",
        f"- `l_wrist_connector←ChArUco plane`: 이동 {np.round(ycorr['translation_mm'], 3).tolist()} mm, 회전벡터 {np.round(ycorr['rotation_vector_deg'], 3).tolist()} deg",
        "",
        "## 잔차",
        "",
        f"- 학습 픽셀 RMS: {train['pixel_rms']:.3f} px ({train['frame_count']} frames)",
        f"- held-out 픽셀 RMS: {heldout['pixel_rms']:.3f} px ({heldout['frame_count']} frames)",
        f"- held-out PnP closure: 평균 {heldout['pnp_closure_translation_mm_mean']:.2f} mm / {heldout['pnp_closure_rotation_deg_mean']:.2f} deg, 최대 {heldout['pnp_closure_translation_mm_max']:.2f} mm / {heldout['pnp_closure_rotation_deg_max']:.2f} deg",
        f"- 한 학습 포즈씩 뺐을 때 camera 값 최대 변화: {stability['X_translation_mm']:.2f} mm / {stability['X_rotation_deg']:.2f} deg",
        f"- 동일 포즈 3회 PnP 최대 pair 차이: {repeat['max_pair_translation_mm']:.2f} mm / {repeat['max_pair_rotation_deg']:.2f} deg",
        f"- rigid hand-eye 불변량(포즈 쌍 상대회전 크기) 불일치: 중앙 {rigid['angle_mismatch_deg_median']:.2f} deg, P95 {rigid['angle_mismatch_deg_p95']:.2f} deg, 최대 {rigid['angle_mismatch_deg_max']:.2f} deg",
        f"- 픽셀 잔차가 큰 포즈: {worst_text}",
        "",
        "## 판단",
        "",
        report["comment"],
        "",
        "목표 q가 아니라 실측 state q를 사용했으므로 command 추종 오차 자체는 피팅 입력에서 제거했다. 남은 불일치는 host receive 기반 q-camera pairing, FK 링크/조인트 zero, 또는 보드 강성 오차가 rigid mount 값에 섞였다는 뜻이다.",
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "run_dir",
        nargs="?",
        type=Path,
        default=ROOT / "artifacts/igris_core_calibration/full_bank_tracking_off_20260913_002859",
    )
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    samples = load_samples(run_dir)
    points = board_points()

    reference = json.loads((ROOT / "artifacts/left_near_expansion_20260910/reference.json").read_text())
    anchor = np.asarray(reference["anchor_command_q"], dtype=float)
    geometry = Geometry()
    model = MeasurementModel(geometry, anchor)
    prepare_fk(model, samples)

    x0 = model.x.copy()
    # The MuJoCo board body is 0.2 mm behind the ChArUco plane used by solvePnP.
    y0 = model.y @ tf(np.eye(3), np.array([0.0, 0.0, BOARD_PLANE_OFFSET_M]))
    primary = [s for s in samples if s["role"] == "fit_primary"]
    fallback = [s for s in samples if s["role"] == "fit_fallback"]
    heldout = [s for s in samples if s["role"] == "heldout_validation"]
    training = primary + fallback
    partitions = {
        "training": training,
        "fit_primary": primary,
        "fit_fallback": fallback,
        "heldout_validation": heldout,
        "all_samples": samples,
    }

    primary_fit = solve(primary, x0, y0, points, initial=hand_eye_initial(primary, x0, y0))
    combined_fit = solve(training, x0, y0, points, initial=hand_eye_initial(training, x0, y0))
    fits = {
        "primary_only": serializable_fit("primary_only", primary_fit, primary, partitions, x0, y0, points),
        "primary_plus_fallback": serializable_fit(
            "primary_plus_fallback", combined_fit, training, partitions, x0, y0, points
        ),
    }
    selected_name = "primary_plus_fallback"
    comparison = fit_difference(primary_fit, combined_fit)
    loo = leave_one_pose_out(training, combined_fit, x0, y0, points)
    heldout_metrics = fits[selected_name]["metrics"]["heldout_validation"]
    if heldout_metrics["pixel_rms"] <= 2.0 and loo["maximum"]["X_translation_mm"] <= 5.0:
        comment = (
            "held-out 재투영과 pose-drop 안정성은 후보 외부파라미터를 다음 정지 재검증에 사용할 수준이다. "
            "다만 독립적인 물리 기준으로 정확도가 확정된 것은 아니므로 기존 설정은 덮어쓰지 않는다."
        )
    else:
        comment = (
            "held-out 재투영 또는 pose-drop 안정성이 충분하지 않아 이 수치를 설치용 보정값으로 확정하면 안 된다. "
            "포즈별 잔차를 보고 이상 포즈와 시간 pairing/FK 오차를 먼저 다시 잡아야 한다."
        )

    report = {
        "kind": "OFFLINE_LIVE_HAND_EYE_FIT",
        "source_run": str(run_dir),
        "equation": "F_i Y = X Z_i",
        "frames": {
            "F_i": "head<-l_wrist_connector from measured state q",
            "X": "head<-color_optical",
            "Y": "l_wrist_connector<-ChArUco plane",
            "Z_i": "color_optical<-ChArUco plane",
        },
        "measurement_counts": {
            "distinct_poses": len({s["pose_id"] for s in samples}),
            "frames": len(samples),
            "detected_corners": int(sum(len(s["ids"]) for s in samples)),
            "fit_primary_frames": len(primary),
            "fit_fallback_frames": len(fallback),
            "heldout_validation_frames": len(heldout),
        },
        "selected_fit": selected_name,
        "accepted_for_installation": False,
        "decision": "REJECT_CURRENT_NUMERIC_CORRECTION_PENDING_MODEL_ERROR_DIAGNOSIS",
        "selection_policy": "primary+fallback is the predeclared final fit; heldout poses are never fitted",
        "fits": fits,
        "primary_to_combined_change": comparison,
        "leave_one_training_pose_out": loo,
        "within_pose_pnp_repeatability": repeatability(samples),
        "relative_rotation_consistency": {
            "training": relative_rotation_consistency(training),
            "all_samples": relative_rotation_consistency(samples),
        },
        "all_measurement_clocks_verified": all(s["measurement_clock_verified"] for s in samples),
        "board_plane_offset_from_model_body_m": BOARD_PLANE_OFFSET_M,
        "commands_sent": 0,
        "existing_configuration_modified": False,
        "comment": comment,
        "limitations": [
            "Camera and state q are paired by host receive time, not exposure synchronization.",
            "Three frames at one pose are correlated repeats; there are 15 independent kinematic poses.",
            "The fit absorbs FK link, joint-zero, board rigidity, and remaining intrinsic errors into X and Y.",
            "Heldout reprojection is model consistency, not an independent metrology accuracy measurement.",
            "The result is a candidate and has not been installed or physically re-verified.",
        ],
    }
    output = run_dir / "hand_eye_fit.json"
    comment_path = run_dir / "HAND_EYE_COMMENT.md"
    output.write_text(json.dumps(report, indent=2) + "\n")
    write_comment(comment_path, report)
    selected = fits[selected_name]
    print(json.dumps({
        "output": str(output),
        "comment": str(comment_path),
        "selected_fit": selected_name,
        "camera_correction": selected["T_head_color_optical"]["right_local_correction"],
        "board_correction": selected["T_l_wrist_connector_charuco_plane"]["right_local_correction"],
        "training_pixel_rms": selected["metrics"]["training"]["pixel_rms"],
        "heldout_pixel_rms": selected["metrics"]["heldout_validation"]["pixel_rms"],
        "heldout_closure_translation_mm_mean": selected["metrics"]["heldout_validation"]["pnp_closure_translation_mm_mean"],
        "heldout_closure_rotation_deg_mean": selected["metrics"]["heldout_validation"]["pnp_closure_rotation_deg_mean"],
        "loo_camera_max": loo["maximum"],
    }, indent=2))


if __name__ == "__main__":
    main()
