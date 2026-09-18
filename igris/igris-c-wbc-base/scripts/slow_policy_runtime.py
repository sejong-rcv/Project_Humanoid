"""Numpy deployment contract and reader for the read-only vendor physics log."""
import os
import numpy as np

POLICY_SDK_INDICES = list(range(3, 15)) + [0, 1, 2]
SDK_NAMES = ["Joint_Waist_Yaw", "Joint_Waist_Roll", "Joint_Waist_Pitch"] + [
    f"Joint_{joint}_{side}" for side in ("Left", "Right")
    for joint in ("Hip_Pitch", "Hip_Roll", "Hip_Yaw", "Knee_Pitch", "Ankle_Pitch", "Ankle_Roll")
] + [f"Joint_{joint}_{side}" for side in ("Left", "Right")
     for joint in ("Shoulder_Pitch", "Shoulder_Roll", "Shoulder_Yaw", "Elbow_Pitch", "Wrist_Yaw", "Wrist_Roll", "Wrist_Pitch")
] + ["Joint_Neck_Yaw", "Joint_Neck_Pitch"]
TERM_SIZES = (3, 3, 7, 15, 15, 15)


def map_vendor_ankle_gains(kp, kd):
    """Validated native motor gains for this policy's serial ankle gains.

    Native JointManager zero-pose gain mapping, vendor 2.1.0post1.
    Waist and wrist gains retain the independently evaluated motor hold values.
    This is a calibrated profile, not a general serial-to-parallel conversion.
    """
    slots = [7, 8, 13, 14]
    if not (np.allclose(np.asarray(kp)[slots], [93.373568, 77.634366]*2, atol=1e-3)
            and np.allclose(np.asarray(kd)[slots], [14.863025, 12.355893]*2, atol=1e-3)):
        raise ValueError("Ankle gains differ from the validated vendor profile")
    kp, kd = np.array(kp, copy=True), np.array(kd, copy=True)
    kp[slots] = [56.0487, 56.0572]*2
    kd[slots] = [8.92108, 8.92244]*2
    return kp, kd


def quat_multiply(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw])


def torso_imu(quat_world_imu, gyro_imu, quat_torso_imu):
    conjugate = np.asarray(quat_torso_imu)*[1,-1,-1,-1]
    quat = quat_multiply(quat_world_imu, conjugate)
    rotated = quat_multiply(quat_multiply(quat_torso_imu, [0,*gyro_imu]), conjugate)[1:]
    return quat, rotated


def gravity_in_body(quat):
    w, x, y, z = np.asarray(quat) / np.linalg.norm(quat)
    return np.array([2*(w*y-x*z), -2*(y*z+w*x), -(1-2*(x*x+y*y))], dtype=np.float32)


class ObservationHistory:
    def __init__(self):
        self.previous = None

    def push(self, frame):
        frame = np.asarray(frame, dtype=np.float32)
        if frame.shape != (58,) or not np.isfinite(frame).all():
            raise ValueError("Expected finite 58-value observation")
        previous = frame if self.previous is None else self.previous
        result, offset = [], 0
        for size in TERM_SIZES:
            result.extend((previous[offset:offset+size], frame[offset:offset+size]))
            offset += size
        self.previous = frame.copy()
        return np.concatenate(result)


class PhysicsLog:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as file:
            self.nq, self.nv, self.nu = np.fromfile(file, np.int32, 3)
        self.width = int(38 + self.nq + self.nv + 2*self.nu)

    def latest(self):
        count = (os.stat(self.path).st_size-12)//(self.width*8)
        if count < 1:
            raise RuntimeError("No complete physics sample")
        with open(self.path, "rb") as file:
            file.seek(12+(count-1)*self.width*8)
            row = np.fromfile(file, np.float64, self.width)
        return self.decode(row)

    def decode(self, row):
        offset = 2+self.nq+self.nv+2*self.nu
        return {"wall": row[0], "sim": row[1], "qpos": row[2:2+self.nq],
                "body_pose": row[offset:offset+28].reshape(4, 7),
                "torso_velocity": row[offset+28:offset+34], "foot_force": row[-2:]}
