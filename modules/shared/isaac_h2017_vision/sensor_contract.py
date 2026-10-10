"""The complete sensor-only wire contract, shared with a future real adapter."""

import numpy as np
from scipy.spatial.transform import Rotation

KEYS = {"cameras", "joint_positions", "joint_velocities", "vacuum_ok", "timestamp_s"}
CAMERA_KEYS = {"rgb", "depth", "intrinsics", "camera_to_base"}


def validate_observation(obs):
    if set(obs) != KEYS:
        raise ValueError(f"Forbidden/missing sensor fields: {set(obs) ^ KEYS}")
    if np.asarray(obs["joint_positions"]).shape != (6,):
        raise ValueError("Expected six encoders")
    for frame in obs["cameras"].values():
        if set(frame) != CAMERA_KEYS:
            raise ValueError("Only RGB-D and camera calibration may cross the boundary")
        if frame["rgb"].shape[:2] != frame["depth"].shape:
            raise ValueError("RGB-D must be registered")
        if frame["intrinsics"].shape != (3, 3) or frame["camera_to_base"].shape != (4, 4):
            raise ValueError("Invalid calibration")
    return obs


def look_at_cv(position, target):
    z = np.asarray(target) - np.asarray(position)
    z = z / np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1])
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    t = np.eye(4)
    t[:3, :3] = np.column_stack([x, y, z])
    t[:3, 3] = position
    return t


def pose_dict(matrix):
    q = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    return {
        "position": dict(zip("xyz", map(float, matrix[:3, 3]), strict=True)),
        "rotation": dict(zip("wxyz", map(float, q[[3, 0, 1, 2]]), strict=True)),
    }


def noisy_rgbd(rgb, depth, rng):
    """Declared RGB-D approximation: quantization, range noise, edge holes, RGB noise."""
    import cv2

    d = np.asarray(depth, dtype=np.float32).copy()
    valid = np.isfinite(d) & (d > 0.20) & (d < 4.0)
    clean = np.where(valid, d, 0)
    # Stereo depth uncertainty increases with range. Reject mixed boundary pixels.
    edge = np.abs(cv2.Laplacian(clean, cv2.CV_32F)) > 0.045
    edge = cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    d += rng.normal(0, 0.0006 + 0.00035 * np.minimum(clean, 4) ** 2, d.shape).astype(np.float32)
    d = np.round(d / 0.001) * 0.001
    d[~valid | edge | (rng.random(d.shape) < 0.012)] = 0
    rgb = np.clip(
        np.asarray(rgb, dtype=float) + rng.normal(0, 1.3, np.asarray(rgb).shape), 0, 255
    ).astype(np.uint8)
    return rgb, d
