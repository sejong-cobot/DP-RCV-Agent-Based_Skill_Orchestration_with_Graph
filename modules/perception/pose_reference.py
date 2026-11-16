"""Backend-neutral metric pose and independent reference-model helpers."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


class PoseAcceptanceError(ValueError):
    """Current observations cannot support an accepted pose; another view may."""


def metric_intrinsics(value):
    intrinsics = np.asarray(value, dtype=float)
    if (intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all()
            or intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0
            or not np.allclose(intrinsics[2], [0, 0, 1])):
        raise ValueError("Valid metric camera intrinsics required")
    return intrinsics


def rigid_pose(value, *, backend="Pose estimator"):
    pose = np.asarray(value, dtype=float)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-4)):
        raise ValueError(f"{backend} must return a finite rigid object-to-camera transform")
    return pose


def load_reference_models(path, *, validation_mode="checked"):
    """Read one independent scan or a hash-pinned catalog of scans."""
    path = Path(path).resolve()
    document = json.loads(path.read_text())
    if document.get("source_kind") == "independent_rgbd_model_catalog":
        entries = document.get("models", [])
        if not entries:
            raise ValueError("Independent reference catalog is empty")
    else:
        entries = [{"model_id": document.get("model_id", path.parent.name),
                    "manifest": str(path),
                    "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}]
    models = []
    for entry in entries:
        manifest_path = (path.parent / entry["manifest"]).resolve()
        digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        if validation_mode != "none" and digest != entry.get("manifest_sha256"):
            raise ValueError("Pose reference manifest hash mismatch")
        manifest = json.loads(manifest_path.read_text())
        if validation_mode != "none" and manifest.get("source_kind") != "independent_rgbd_reconstruction":
            raise ValueError("Expected an independently reconstructed RGB-D object model")
        if validation_mode != "none" and manifest.get("simulator_modules_loaded"):
            raise ValueError("Reference reconstruction must not import simulator modules")
        model = manifest_path.parent / manifest["model"]
        actual_mesh_hash = hashlib.sha256(model.read_bytes()).hexdigest()
        if validation_mode != "none" and actual_mesh_hash != manifest["model_sha256"]:
            raise ValueError("Pose reference mesh hash mismatch")
        dimensions = np.asarray(manifest["dimensions_m"], dtype=float)
        offset = np.asarray(manifest["top_center_in_model"], dtype=float)
        if validation_mode != "none" and (dimensions.shape != (3,) or not np.isfinite(dimensions).all()
                or np.any(dimensions <= 0) or dimensions[0] < dimensions[1]
                or offset.shape != (3,) or not np.isfinite(offset).all()):
            raise ValueError("Independent reference has invalid metric dimensions or top offset")
        model_id = entry["model_id"]
        if validation_mode != "none" and (not isinstance(model_id, str) or not model_id
                or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
                       for character in model_id)
                or model_id in {item["model_id"] for item in models}):
            raise ValueError("Independent reference model IDs must be unique safe names")
        if validation_mode == "none":
            manifest = {**manifest, "model_sha256": actual_mesh_hash}
        models.append({"model_id": model_id, "manifest": manifest,
                       "manifest_path": manifest_path, "manifest_sha256": digest,
                       "model_path": model})
    return models


def select_reference_model(frame, mask, models, tolerance=0.015):
    """Select one reference from calibrated observed top extents."""
    if set(frame) != {"rgb", "depth", "intrinsics", "camera_to_base"}:
        raise ValueError("Pose registration accepts only RGB-D and camera calibration")
    depth = np.asarray(frame["depth"], dtype=float)
    mask = np.asarray(mask) > 0
    if mask.shape != depth.shape:
        raise ValueError("Registered depth and top mask shapes are required")
    k = metric_intrinsics(frame["intrinsics"])
    rigid_pose(frame["camera_to_base"], backend="Camera calibration")
    mask &= np.isfinite(depth) & (depth > 0)
    v, u = np.nonzero(mask)
    if len(v) < 100:
        raise PoseAcceptanceError("Insufficient observed object depth for reference selection")
    x, y, width, height = cv2.boundingRect(mask.astype(np.uint8))
    if x < 8 or y < 8 or x + width > depth.shape[1] - 8 or y + height > depth.shape[0] - 8:
        raise PoseAcceptanceError("Incomplete carton top at camera image boundary")
    z = depth[v, u]
    points = np.c_[(u-k[0, 2])*z/k[0, 0], (v-k[1, 2])*z/k[1, 1], z]
    centered = points - np.median(points, axis=0)
    _, _, axes = np.linalg.svd(centered[::max(1, len(centered)//10000)], full_matrices=False)
    planar = centered @ axes[:2].T
    planar = planar[np.abs(centered @ axes[2]) < .006]
    if len(planar) < 100:
        raise PoseAcceptanceError("Insufficient observed top plane for reference selection")
    observed = np.asarray(sorted(cv2.minAreaRect(planar.astype(np.float32))[1], reverse=True))
    comparisons, accepted = [], []
    for model in models:
        expected = np.asarray(model["manifest"]["dimensions_m"][:2])
        residual = np.abs(observed-expected)
        comparisons.append({"model_id": model["model_id"], "dimension_residual_m": residual.tolist()})
        if np.max(residual) <= tolerance:
            accepted.append(model)
    if not accepted:
        raise PoseAcceptanceError(f"No independent reference matches observed top {observed.tolist()}")
    if len(accepted) != 1:
        raise PoseAcceptanceError("Ambiguous independent references for observed top: "
                                  + ", ".join(model["model_id"] for model in accepted))
    return accepted[0], {"selection_inputs": "RGB-D, camera calibration, observed top mask",
                         "observed_top_dimensions_m": observed.tolist(),
                         "dimension_tolerance_m": tolerance, "candidates": comparisons,
                         "selected_model_id": accepted[0]["model_id"]}


def nearest_reference_model(models, dimensions_xy):
    """Unchecked mode's existing nearest-footprint choice, without acceptance."""
    observed = np.sort(np.asarray(dimensions_xy, dtype=float))[::-1]
    if observed.shape != (2,) or not np.isfinite(observed).all():
        raise ValueError("Finite observed top dimensions are required")
    residuals = [float(np.linalg.norm(observed - np.sort(
        np.asarray(model["manifest"]["dimensions_m"][:2], dtype=float))[::-1]))
        for model in models]
    index = int(np.argmin(residuals))
    return models[index], {"method": "nearest_independent_catalog_footprint",
                           "observed_top_dimensions_m": observed.tolist(),
                           "selected_model_id": models[index]["model_id"],
                           "dimension_residual_l2_m": residuals[index],
                           "validation_performed": False}
