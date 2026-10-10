"""Registered, measured-only temporal depth for stationary inspection checks.

This is a geometric free-space input, never a synthetic model observation.
Missing values stay unknown unless the same calibrated pixel was measured in
another stationary capture. The nearest actual return wins, without averaging.
An independent per-capture obstacle guard prevents fusion from hiding returns.
"""

import numpy as np
from inspection_clearance import _array_binding


def fuse_stationary_rgbd(observations, raw_capture_paths, *, max_joint_delta_rad=.0005):
    """Return derived observation and a reproducible proof of every source.

    RGB comes unchanged from the last frame for archival registration only.
    Timestamps remain a capture interval in the evidence. Cameras must be
    exactly calibrated alike; no spatial interpolation/reprojection is allowed.
    """
    if (not 2 <= len(observations) <= 6 or len(raw_capture_paths) != len(observations)
            or not 0 < max_joint_delta_rad <= .0005):
        raise ValueError("Temporal inspection requires 2–6 bounded stationary captures")
    first = observations[0]
    names = set(first["cameras"])
    q0 = np.asarray(first["joint_positions"], float)
    previous = -np.inf
    sources = []
    for observation, paths in zip(observations, raw_capture_paths, strict=True):
        q = np.asarray(observation["joint_positions"], float)
        qd = np.asarray(observation["joint_velocities"], float)
        timestamp = float(observation["timestamp_s"])
        if (q.shape != (6,) or q0.shape != (6,) or qd.shape != (6,)
                or not np.isfinite(np.r_[q, q0, qd, timestamp]).all()
                or timestamp <= previous or np.max(np.abs(qd)) >= .01
                or np.max(np.abs(q-q0)) > max_joint_delta_rad
                or observation.get("vacuum_ok") is not True
                or set(observation["cameras"]) != names or set(paths) != names):
            raise ValueError("Temporal inspection lost stationary/fresh capture registration")
        previous = timestamp
        inputs = {}
        for name in sorted(names):
            frame, reference = observation["cameras"][name], first["cameras"][name]
            depth = np.asarray(frame["depth"])
            if (depth.ndim != 2 or depth.dtype.kind != "f"
                    or np.asarray(frame["rgb"]).shape != (*depth.shape, 3)
                    or depth.shape != np.asarray(reference["depth"]).shape
                    or depth.dtype != np.asarray(reference["depth"]).dtype
                    or ("timestamp_s" in frame and float(frame["timestamp_s"]) != timestamp)
                    or any(not np.array_equal(frame[key], reference[key])
                           for key in ("intrinsics", "camera_to_base"))):
                raise ValueError("Temporal depth requires identical registered camera calibration")
            inputs[name] = {"raw_capture": paths[name], "arrays": {
                field: _array_binding(frame[field])
                for field in ("rgb", "depth", "intrinsics", "camera_to_base")}}
        sources.append({"timestamp_s": timestamp, "raw_captures": dict(paths),
                        "capture_encoders": {"joint_positions": q.tolist(),
                                             "joint_velocities": qd.tolist()},
                        "capture_vacuum_ok": True,
                        "max_joint_delta_rad": float(np.max(np.abs(q-q0))),
                        "input_bindings": inputs})
    fused = {**observations[-1], "cameras": {}}
    outputs = {}
    for name in sorted(names):
        depths = np.stack([observation["cameras"][name]["depth"] for observation in observations])
        valid = np.isfinite(depths) & (depths > 0)
        positive = np.where(valid, depths, np.inf)
        nearest = positive.min(axis=0)
        known = np.isfinite(nearest)
        source_index = np.where(known, positive.argmin(axis=0), -1).astype(np.int16)
        depth = np.where(known, nearest, 0).astype(depths.dtype)
        fused["cameras"][name] = {**observations[-1]["cameras"][name], "depth": depth}
        outputs[name] = {"depth": _array_binding(depth),
                         "source_index": _array_binding(source_index),
                         "valid_depth_pixels": int(known.sum()),
                         "invalid_all_captures_pixels": int((~known).sum()),
                         "valid_pixels_per_capture": valid.sum(axis=(1, 2)).tolist(),
                         "selected_pixels_per_capture": [int((source_index == i).sum())
                                                          for i in range(len(observations))]}
    return fused, {"method": "registered_stationary_min_positive_depth_v1",
                   "use": "inspection_geometry_only_no_model_inference",
                   "depth_rule": "minimum_finite_strictly_positive_measured_optical_z",
                   "tie_rule": "earliest_source_capture",
                   "unknown_rule": "zero_if_invalid_in_every_actual_capture",
                   "rgb_source_capture_index": len(observations)-1,
                   "capture_count": len(observations),
                   "capture_interval_s": [sources[0]["timestamp_s"], sources[-1]["timestamp_s"]],
                   "maximum_joint_delta_rad": max_joint_delta_rad,
                   "maximum_joint_speed_rad_s_exclusive": .01,
                   "calibration_rule": "exact_array_equality_no_warping",
                   "missing_depth_is_free": False,
                   "scene_assumption": "static scene and no commanded motion during capture interval",
                   "sources": sources, "outputs": outputs}


def temporal_obstacle_guard(prepared_captures, envelope, destination_xy, inspection_z, transit_z):
    """Keep the original 20-return obstacle rejection independently per capture.

    Minimum depth can hide a farther observed obstacle behind a nearer return
    above/outside the swept cylinder. Every raw capture is therefore checked,
    with its own capture-time payload attribution. No temporal count averaging.
    """
    radius = float(envelope["radius_m"])
    bottom = float(inspection_z+envelope["min_relative_z_m"])
    ceiling = float(transit_z+envelope["max_relative_z_m"])
    records = []
    for prepared in prepared_captures:
        cameras = {}
        for name, view in prepared["views"].items():
            cloud = view["cloud"]
            inside = (view["valid"] & (np.linalg.norm(cloud[..., :2]-destination_xy, axis=-1) < radius)
                      & (cloud[..., 2] >= bottom) & (cloud[..., 2] <= ceiling))
            cameras[name] = {"obstacle_points": int((inside & ~view["payload_surface"]).sum()),
                             "excluded_payload_surface_points": int((inside & view["payload_surface"]).sum())}
        count = sum(value["obstacle_points"] for value in cameras.values())
        records.append({"timestamp_s": prepared["evidence"]["timestamp_s"],
                        "obstacle_points": count, "per_camera": cameras, "passed": count < 20})
    if not records:
        raise ValueError("Temporal obstacle guard requires actual source captures")
    return {"method": "every_raw_capture_original_cylinder_obstacle_gate_v1",
            "maximum_obstacle_points_exclusive": 20,
            "passed": all(record["passed"] for record in records), "captures": records}
