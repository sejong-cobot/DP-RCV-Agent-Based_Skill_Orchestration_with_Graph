"""Calibrated cuboid field-of-view geometry; this does not certify visibility through occlusion."""

from collections.abc import Mapping

import numpy as np


def _finite_array(value, shape, name):
    array = np.asarray(value)
    if array.shape != shape or array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite numeric array with shape {shape}")
    return np.asarray(array, dtype=float)


def _rigid_pose(value, name):
    pose = _finite_array(value, (4, 4), name)
    rotation = pose[:3, :3]
    if (
        not np.allclose(pose[3], [0.0, 0.0, 0.0, 1.0], rtol=0, atol=1e-8)
        or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-5)
        or not np.isclose(np.linalg.det(rotation), 1.0, rtol=0, atol=1e-5)
    ):
        raise ValueError(f"{name} must be a rigid proper camera/base transform")
    return pose


def certify_cuboid_frustum(frame, top_pose, dimensions_m, *, margin_px=8.0, depth_range_m=None):
    """Project all eight corners of a top-centered rigid model into a calibrated frame.

    Local X/Y span +/- half dimension; local Z spans [-height, 0]. ``visible``
    means only that the whole convex cuboid projects inside the requested pixel
    border and any explicitly supplied optical-Z range. It does not establish
    valid observed depth, unoccluded surfaces, semantic detection, pose acceptance,
    or a safe motion path. Missing depth (zero) supplies no free-space evidence.

    ``depth_range_m`` is optional calibrated optical-Z [near, far], never inferred
    from scene depth. Invalid calibration, geometry, or registered frame data is
    a fatal ValueError; callers must not treat it as a rejected yaw candidate.
    Valid geometry behind/straddling the camera returns visible=False with null
    projections for nonpositive optical Z, so evidence remains JSON-safe.
    """
    required = {"rgb", "depth", "intrinsics", "camera_to_base"}
    if not isinstance(frame, Mapping) or not required.issubset(frame):
        raise ValueError("Registered RGB-D and camera calibration fields are required")
    rgb, depth = np.asarray(frame["rgb"]), np.asarray(frame["depth"])
    if (
        depth.ndim != 2
        or min(depth.shape, default=0) <= 0
        or rgb.shape != (*depth.shape, 3)
        or rgb.dtype != np.uint8
        or depth.dtype.kind != "f"
        or not np.isfinite(depth).all()
        or np.any(depth < 0)
    ):
        raise ValueError("Expected matching uint8 RGB and finite nonnegative metric depth images")
    height, width = depth.shape
    k = _finite_array(frame["intrinsics"], (3, 3), "intrinsics")
    if (
        k[0, 0] <= 0
        or k[1, 1] <= 0
        or abs(k[1, 0]) > 1e-10
        or not np.allclose(k[2], [0.0, 0.0, 1.0], rtol=0, atol=1e-10)
    ):
        raise ValueError("Expected calibrated pinhole intrinsics with positive focal lengths")
    camera = _rigid_pose(frame["camera_to_base"], "camera_to_base")
    top = _rigid_pose(top_pose, "top_pose")
    dimensions = _finite_array(dimensions_m, (3,), "dimensions_m")
    if np.any(dimensions <= 0):
        raise ValueError("Cuboid dimensions must be positive")
    margin = float(_finite_array(margin_px, (), "margin_px"))
    if margin < 0 or 2 * margin > min(height, width) - 1:
        raise ValueError("Pixel margin must be nonnegative and leave an image interior")
    limits = None
    if depth_range_m is not None:
        limits = _finite_array(depth_range_m, (2,), "depth_range_m")
        if limits[0] < 0 or limits[1] <= limits[0]:
            raise ValueError("Optical depth range must have 0 <= near < far")

    local = np.array(
        [
            [x, y, z]
            for z in (0.0, -dimensions[2])
            for x in (-dimensions[0] / 2, dimensions[0] / 2)
            for y in (-dimensions[1] / 2, dimensions[1] / 2)
        ]
    )
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            base = local @ top[:3, :3].T + top[:3, 3]
            optical = (base - camera[:3, 3]) @ camera[:3, :3]
            positive = optical[:, 2] > 0
            homogeneous = optical[positive] @ k.T
            uv = homogeneous[:, :2] / homogeneous[:, 2:3]
    except FloatingPointError as exc:
        raise ValueError("Nonfinite numeric result while projecting model corners") from exc
    if not np.isfinite(optical).all() or not np.isfinite(uv).all():
        raise ValueError("Nonfinite projected model corners")
    projected = [None] * 8
    for index, pixel in zip(np.flatnonzero(positive), uv, strict=True):
        projected[int(index)] = pixel.tolist()
    in_front = bool(np.all(positive))
    borders = bounds = minimum = None
    if in_front:
        lower, upper = uv.min(axis=0), uv.max(axis=0)
        borders = [
            float(lower[0]),
            float(lower[1]),
            float(width - 1 - upper[0]),
            float(height - 1 - upper[1]),
        ]
        bounds = [lower.tolist(), upper.tolist()]
        minimum = min(borders)
    in_image = bool(in_front and minimum >= margin)
    within_range = bool(
        limits is None or np.all((optical[:, 2] >= limits[0]) & (optical[:, 2] <= limits[1]))
    )
    reasons = []
    if not in_front:
        reasons.append("model_corner_at_or_behind_camera")
    elif not in_image:
        reasons.append("model_cuboid_crosses_image_margin")
    if not within_range:
        reasons.append("model_cuboid_outside_calibrated_depth_range")
    return {
        "visible": bool(in_front and in_image and within_range),
        "in_front": in_front,
        "in_image": in_image,
        "within_depth_range": within_range,
        "reasons": reasons,
        "margin_px": margin,
        "minimum_image_border_px": minimum,
        "image_border_margins_left_top_right_bottom_px": borders,
        "image_bounds_uv": bounds,
        "projected_corners_uv": projected,
        "corners_camera_m": optical.tolist(),
        "corners_base_m": base.tolist(),
        "corners_local_m": local.tolist(),
        "frame_shape_hw": [height, width],
        "dimensions_m": dimensions.tolist(),
        "top_pose": top.tolist(),
        "intrinsics": k.tolist(),
        "camera_to_base": camera.tolist(),
        "depth_range_m": None if limits is None else limits.tolist(),
        "certifies_occlusion_free": False,
        "certifies_observed_depth": False,
        "scope": "Full calibrated model-cuboid FOV only; no observed-surface or motion-safety certificate",
    }
