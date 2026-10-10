"""RGB-D inspection clearance for an upright loaded six-cup tool.

This is a vertical, all-yaw sweep around the measured payload top centre.
It certifies observed cells using the existing inspection gate; it is not a
full-arm collision planner, nor a proof about objects moving after capture.
No simulator geometry/state is imported. Unknown depth never certifies free
space, and attributing the measured payload surface never marks a cell free.
"""

import hashlib
import itertools

import numpy as np
from suction_geometry import tool_geometry

RAY_DEPTH_MARGIN_M = .002


def _rigid(value):
    value = np.asarray(value, dtype=float)
    if (value.shape != (4, 4) or not np.isfinite(value).all()
            or not np.allclose(value[3], [0., 0., 0., 1.], atol=1e-7)
            or not np.allclose(value[:3, :3].T @ value[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(value[:3, :3]), 1., atol=1e-5)):
        raise ValueError("Inspection bound requires finite rigid transforms")
    return value


def _corners(lower, upper):
    return np.asarray(list(itertools.product(*zip(lower, upper, strict=True))), dtype=float)


def _maximum_sinusoid(a, b, angle):
    """max(a*cos(t) + b*sin(t)), 0 <= t <= angle <= pi/2."""
    at = np.clip(np.arctan2(b, a), 0., angle)
    return np.maximum.reduce((a, a*np.cos(angle)+b*np.sin(angle), a*np.cos(at)+b*np.sin(at)))


def upright_yaw_envelope(payload_dimensions, tcp_to_payload, *, max_tilt_deg=5.,
                         center_offset_bound_m=.05, path_margin_m=.002):
    """Bound the payload and calibrated tool for every yaw and bounded tilt.

    TCP-to-payload is the measured rigid attachment, with payload +Z up and
    payload origin at its top centre. Cylinder primitives are conservatively
    enclosed in boxes before rotation. The extra 50 mm guard deliberately
    preserves the former inspection contract; it is NOT an estimate of pose
    uncertainty or an additional unknown attachment displacement.
    """
    size = np.asarray(payload_dimensions, dtype=float)
    relation = _rigid(tcp_to_payload)
    parameters = np.asarray([max_tilt_deg, center_offset_bound_m, path_margin_m], float)
    if (size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0)
            or not np.isfinite(parameters).all() or not 0 <= max_tilt_deg <= 5.
            or center_offset_bound_m < .05 or path_margin_m < .002
            or np.linalg.norm(relation[:3, 3]) >= .05):
        raise ValueError("Invalid payload, attachment, tilt, or inspection guard")
    geometry = tool_geometry()
    components = [("payload", _corners([-size[0]/2, -size[1]/2, -size[2]],
                                       [size[0]/2, size[1]/2, 0.]))]
    for primitive in geometry["primitives"]:
        center = np.asarray(primitive["center_tcp_m"])
        half = (np.asarray(primitive["dimensions_m"])/2 if primitive["kind"] == "box"
                else np.asarray([primitive["radius_m"], primitive["radius_m"],
                                 primitive["height_m"]/2]))
        corners_tcp = _corners(center-half, center+half)
        # Inverse of T_tcp_payload maps calibrated TCP geometry into payload.
        corners_payload = (corners_tcp-relation[:3, 3]) @ relation[:3, :3]
        components.append((primitive["name"], corners_payload))
    angle = np.deg2rad(max_tilt_deg)
    bounds = []
    for name, corners in components:
        radial, z = np.linalg.norm(corners[:, :2], axis=1), corners[:, 2]
        bounds.append({"name": name, "corners_payload_m": corners.tolist(),
                       "radius_m": float(np.max(_maximum_sinusoid(radial, np.abs(z), angle))),
                       "min_relative_z_m": float(-np.max(_maximum_sinusoid(-z, radial, angle))),
                       "max_relative_z_m": float(np.max(_maximum_sinusoid(z, radial, angle)))})
    guard = center_offset_bound_m + path_margin_m
    return {"version": "upright_all_yaw_loaded_inspection_v1", "shape": "vertical_cylinder",
            "radius_m": max(item["radius_m"] for item in bounds)+guard,
            "min_relative_z_m": min(item["min_relative_z_m"] for item in bounds)-guard,
            "max_relative_z_m": max(item["max_relative_z_m"] for item in bounds)+guard,
            "max_tilt_deg": float(max_tilt_deg), "yaw_range_deg": [-180., 180.],
            "geometric_guard_m": float(center_offset_bound_m), "path_margin_m": float(path_margin_m),
            "geometric_guard_meaning": "retained_conservative_guard_not_pose_uncertainty",
            "payload_dimensions_m": size.tolist(), "tcp_to_payload": relation.tolist(),
            "measured_attachment_translation_m": float(np.linalg.norm(relation[:3, 3])),
            "tool_geometry": geometry, "component_bounds": bounds}


def _array_binding(value):
    array = np.ascontiguousarray(value)
    return {"sha256": hashlib.sha256(memoryview(array).cast("B") if array.size else b"").hexdigest(),
            "shape": list(array.shape), "dtype": str(array.dtype)}


def _organized_points(frame):
    # Match Perception.organized_points arithmetic exactly; preserve pixels.
    depth = np.asarray(frame["depth"], dtype=np.float32)
    v, u = np.indices(depth.shape, dtype=np.float32)
    k = frame["intrinsics"]
    camera = np.stack([(u-k[0, 2])*depth/k[0, 0], (v-k[1, 2])*depth/k[1, 1], depth], axis=-1)
    transform = frame["camera_to_base"]
    return camera @ transform[:3, :3].T + transform[:3, 3]


def prepare_inspection_observations(frames, *, capture_timestamp_s, capture_encoders,
                                    capture_vacuum_ok, raw_capture_paths,
                                    point_clouds=None, payload_surface_masks=None,
                                    payload_exclusion=None):
    """Bind one stationary RGB-D snapshot; reuse it for candidate XY sweeps.

    The caller must preserve this capture against scene changes, verify the
    accepted attachment, and check each future path against the tilt/position
    envelope. Returned point arrays are private references: do not mutate them.
    A payload mask is attribution only and cannot supply free-space evidence.
    """
    q = np.asarray(capture_encoders.get("joint_positions"), float)
    qd = np.asarray(capture_encoders.get("joint_velocities"), float)
    if (not frames or not np.isfinite(capture_timestamp_s) or capture_vacuum_ok is not True
            or q.shape != (6,) or qd.shape != (6,) or not np.isfinite(np.r_[q, qd]).all()
            or np.max(np.abs(qd)) >= .01):
        raise ValueError("Inspection capture must have stationary encoders and confirmed vacuum")
    bindings, views = {}, {}
    for name, frame in frames.items():
        depth = np.asarray(frame["depth"])
        rgb = np.asarray(frame["rgb"])
        k = np.asarray(frame["intrinsics"])
        camera = _rigid(frame["camera_to_base"])
        if (depth.ndim != 2 or rgb.shape != (*depth.shape, 3)
                or k.shape != (3, 3) or not np.isfinite(k).all()
                or k[0, 0] <= 0 or k[1, 1] <= 0 or not np.array_equal(k[2], [0., 0., 1.])
                or ("timestamp_s" in frame and float(frame["timestamp_s"]) != capture_timestamp_s)
                or name not in raw_capture_paths):
            raise ValueError("Invalid registered inspection capture/calibration/timestamp")
        cloud = (_organized_points(frame) if point_clouds is None
                 else np.asarray(point_clouds[name]))
        if cloud.shape != (*depth.shape, 3):
            raise ValueError("Inspection cloud does not preserve RGB-D pixel registration")
        mask = (np.zeros(depth.shape, bool) if payload_surface_masks is None
                else np.asarray(payload_surface_masks[name], dtype=bool))
        if mask.shape != depth.shape:
            raise ValueError("Payload surface attribution must preserve RGB-D registration")
        if np.any(mask) and not (payload_exclusion and payload_exclusion.get("enabled")):
            raise ValueError("Payload attribution needs accepted seal/encoder evidence")
        valid = (depth > 0) & np.isfinite(depth) & np.isfinite(cloud).all(axis=-1)
        views[name] = {"cloud": cloud, "valid": valid, "payload_surface": mask,
                       "depth": depth, "intrinsics": k, "camera_to_base": camera}
        bindings[name] = {"raw_capture": raw_capture_paths[name],
                          "arrays": {field: _array_binding(frame[field]) for field in
                                     ("rgb", "depth", "intrinsics", "camera_to_base")},
                          "payload_surface_mask": _array_binding(mask),
                          "camera_to_base": camera.tolist(), "intrinsics": k.tolist(),
                          "valid_depth_pixels": int(valid.sum()),
                          "invalid_depth_pixels": int((~valid).sum())}
    return {"views": views, "evidence": {"timestamp_s": float(capture_timestamp_s),
            "capture_encoders": {"joint_positions": q.tolist(), "joint_velocities": qd.tolist()},
            "capture_vacuum_ok": True, "raw_captures": dict(raw_capture_paths),
            "input_bindings": bindings, "payload_exclusion": payload_exclusion,
            "missing_depth_is_free": False, "robot_self_returns_masked": False,
            "assumption": "stationary scene since recorded capture; fixed accepted seal relation"}}


def _ray_box_interval(origin, directions, lower, upper):
    """Optical-Z ray parameter for an axis-aligned base-frame box."""
    near, far = np.full(len(directions), -np.inf), np.full(len(directions), np.inf)
    for axis in range(3):
        parallel = np.abs(directions[:, axis]) < 1e-12
        divisor = np.where(parallel, 1., directions[:, axis])
        a, b = (lower[axis]-origin[axis])/divisor, (upper[axis]-origin[axis])/divisor
        inside = lower[axis] <= origin[axis] <= upper[axis]
        near = np.maximum(near, np.where(parallel, -np.inf if inside else np.inf, np.minimum(a, b)))
        far = np.minimum(far, np.where(parallel, np.inf if inside else -np.inf, np.maximum(a, b)))
    return near, far


def _certify_cell_prism(view, lower, upper):
    """Require measured free rays over a whole cell prism, with pixel frusta.

    A camera either certifies the entire prism or contributes no certificate.
    Rays are not combined between cameras, and neither payload nor robot masks
    remove occlusion. Half-pixel frustum inflation bounds the distance between
    any continuous ray through the real prism and its sampled centre ray.
    """
    depth, k, transform = view["depth"], view["intrinsics"], view["camera_to_base"]
    camera_corners = (_corners(lower, upper)-transform[:3, 3]) @ transform[:3, :3]
    result = {"passed": False, "outside_camera": False, "frustum_margin_m": None,
              "pixel_bounds_uv": None, "intersected_rays": 0, "valid_depth_rays": 0,
              "clear_rays": 0, "invalid_depth_rays": 0, "occluded_rays": 0,
              "minimum_depth_clearance_m": None, "failing_pixel_samples_uv": []}
    if np.min(camera_corners[:, 2]) <= 0:
        return {**result, "outside_camera": True, "reason": "prism_at_or_behind_camera"}
    inverse_k = np.linalg.inv(k)
    offsets = np.asarray([[x, y, 0.] for x in (-.5, .5) for y in (-.5, .5)]) @ inverse_k.T
    margin = float(camera_corners[:, 2].max()*np.linalg.norm(offsets, axis=1).max())
    result["frustum_margin_m"] = margin
    lower, upper = np.asarray(lower)-margin, np.asarray(upper)+margin
    expanded_camera = (_corners(lower, upper)-transform[:3, 3]) @ transform[:3, :3]
    if np.min(expanded_camera[:, 2]) <= 0:
        return {**result, "outside_camera": True, "reason": "expanded_prism_at_or_behind_camera"}
    projected = expanded_camera @ k.T
    uv = projected[:, :2]/projected[:, 2:3]
    if np.any(uv.min(0) < 0) or np.any(uv.max(0) > np.asarray(depth.shape[::-1])-1):
        return {**result, "outside_camera": True, "reason": "projected_prism_not_fully_in_image"}
    low, high = np.floor(uv.min(0)).astype(int), np.ceil(uv.max(0)).astype(int)
    result["pixel_bounds_uv"] = [low.tolist(), high.tolist()]
    u, v = np.meshgrid(np.arange(low[0], high[0]+1), np.arange(low[1], high[1]+1))
    u, v = u.ravel(), v.ravel()
    rays = np.c_[u, v, np.ones(len(u))] @ inverse_k.T
    directions = rays @ transform[:3, :3].T
    near, far = _ray_box_interval(transform[:3, 3], directions, lower, upper)
    intersects = (far >= np.maximum(near, 0.)) & np.isfinite(far)
    u, v, far = u[intersects], v[intersects], far[intersects]
    observed = depth[v, u].astype(float)
    valid = np.isfinite(observed) & (observed > 0)
    clear = valid & (observed >= far+RAY_DEPTH_MARGIN_M)
    result.update(intersected_rays=int(len(far)), valid_depth_rays=int(valid.sum()),
                  clear_rays=int(clear.sum()), invalid_depth_rays=int((~valid).sum()),
                  occluded_rays=int((valid & ~clear).sum()),
                  minimum_depth_clearance_m=(float((observed[valid]-far[valid]).min())
                                             if np.any(valid) else None),
                  failing_pixel_samples_uv=np.c_[u[~clear], v[~clear]][:16].tolist(),
                  passed=bool(len(far) and np.all(clear)))
    return result


def component_column_ceiling(envelope, xy, lo_xy, hi_xy, transit_z):
    """Enclose every actual component intersecting a complete XY cell.

    The wide carton and the narrower, taller tool have different height bounds.
    Taking their independent global extrema creates empty upper corners that
    needlessly leave an overhead camera's frustum. Each component already has
    an all-yaw, bounded-tilt cylinder; expand EACH by the unchanged guard and
    retain the highest cylinder whose horizontal disk intersects this square.
    The result encloses the complete physical sweep, not just sampled centres.
    """
    xy, lower, upper = (np.asarray(value, float) for value in (xy, lo_xy, hi_xy))
    guard = float(envelope["geometric_guard_m"] + envelope["path_margin_m"])
    if (any(value.shape != (2,) for value in (xy, lower, upper))
            or not np.isfinite(np.r_[xy, lower, upper, transit_z, guard]).all()
            or np.any(upper <= lower) or guard < .052 - 1e-12):
        raise ValueError("Invalid component column or retained inspection guard")
    distance = float(np.linalg.norm(np.maximum(np.maximum(lower-xy, xy-upper), 0.)))
    included = []
    for component in envelope["component_bounds"]:
        radius = float(component["radius_m"])+guard
        top = float(component["max_relative_z_m"])+guard
        if (not np.isfinite([radius, top]).all() or radius <= 0
                or radius > envelope["radius_m"]+1e-10
                or top > envelope["max_relative_z_m"]+1e-10):
            raise ValueError("Component exceeds its enclosing inspection cylinder")
        if distance <= radius+1e-12:
            included.append({"name": component["name"], "guarded_radius_m": radius,
                             "guarded_max_relative_z_m": top})
    if not included:
        raise ValueError("Required inspection cell has no enclosing physical component")
    ceiling = float(transit_z + max(component["guarded_max_relative_z_m"] for component in included))
    return ceiling, {"method": "all_intersecting_guarded_component_cylinders_v1",
                     "cell_minimum_radius_m": distance, "retained_guard_m": guard,
                     "transit_z_base_m": float(transit_z), "ceiling_base_m": ceiling,
                     "components": included}


def _ray_free_cells(prepared, required, endpoint_seen, xy, radius, bottom, ceiling, *,
                    envelope=None, transit_z=None):
    """Resolve endpoint-grid perspective gaps with whole-cell ray evidence."""
    bins = len(required)
    certified = np.zeros_like(required)
    records = []
    for y, x in np.argwhere(required & ~endpoint_seen):
        lo_xy = xy+(np.asarray([x, y])/bins*2-1)*radius
        hi_xy = xy+((np.asarray([x, y])+1)/bins*2-1)*radius
        cell_ceiling, component_bound = ceiling, None
        if envelope is not None:
            cell_ceiling, component_bound = component_column_ceiling(
                envelope, xy, lo_xy, hi_xy, transit_z)
        lower, upper = np.r_[lo_xy, bottom], np.r_[hi_xy, cell_ceiling]
        cameras = {name: _certify_cell_prism(view, lower, upper)
                   for name, view in prepared["views"].items()}
        passed = [name for name, proof in cameras.items() if proof["passed"]]
        certified[y, x] = bool(passed)
        record = {"cell_yx": [int(y), int(x)], "bounds_base_m": [lower.tolist(), upper.tolist()],
                  "cameras": cameras, "certified_by": passed}
        if component_bound is not None:
            record["component_height_bound"] = component_bound
        records.append(record)
    method = ("component_bounded_cell_prism_pixel_frustum_rays_v2" if envelope is not None
              else "full_cell_prism_pixel_frustum_rays_v1")
    return certified, {"method": method,
                       "scope": "endpoint_missing_required_cells_only",
                       "depth_margin_m": RAY_DEPTH_MARGIN_M,
                       "camera_combination": "at_least_one_camera_certifies_entire_cell_prism",
                       "pixel_rule": "every_intersected_center_ray_valid_depth_beyond_inflated_prism_far_face",
                       "payload_or_robot_exclusion_applied": False,
                       "cells": records, "certified_cell_mask": certified.astype(int).tolist(),
                       "certified_cells": int(certified.sum())}


def evaluate_upright_inspection(prepared, envelope, destination_xy, inspection_z, transit_z, *,
                                pose_guards, component_columns=False,
                                missing_depth_policy="strict"):
    """Evaluate a vertical loaded descent while preserving the legacy gate.

    Strict mode requires a real return or calibrated ray proof per grid cell.
    Diagnostic mode records missing cells without rejection, extra ray work,
    or a claim that unobserved space is free. In both modes, twenty or more
    observed non-payload points within the sweep reject the motion.
    Pose guards bind measured/planned upright transforms; the caller must also
    enforce the same bound continuously on the path before dispatch.
    """
    if missing_depth_policy not in {"strict", "diagnostic_only"}:
        raise ValueError("Unknown inspection missing-depth policy")
    xy = np.asarray(destination_xy, float)
    if (xy.shape != (2,) or not np.isfinite(np.r_[xy, inspection_z, transit_z]).all()
            or inspection_z > transit_z or not pose_guards):
        raise ValueError("Invalid vertical inspection sweep or missing pose guards")
    verified = {}
    for name, pose in pose_guards.items():
        pose = _rigid(pose)
        tilt = float(np.rad2deg(np.arccos(np.clip(pose[2, 2], -1., 1.))))
        if tilt > envelope["max_tilt_deg"]+1e-7:
            raise ValueError("Payload tilt exceeds upright inspection envelope")
        verified[name] = {"pose": pose.tolist(), "tilt_deg": tilt}
    radius = float(envelope["radius_m"])
    bottom = float(inspection_z+envelope["min_relative_z_m"])
    ceiling = float(transit_z+envelope["max_relative_z_m"])
    if not np.isfinite([radius, bottom, ceiling]).all() or radius <= 0 or ceiling < bottom:
        raise ValueError("Invalid upright inspection bounds")
    bins = 12
    axis = (np.arange(bins)+.5)/bins*2-1
    gx, gy = np.meshgrid(axis, axis)
    required = gx*gx+gy*gy < 1
    seen = np.zeros((bins, bins), bool)
    per_camera, obstacle_total, excluded_total = {}, 0, 0
    for name, view in prepared["views"].items():
        cloud, valid, payload = view["cloud"], view["valid"], view["payload_surface"]
        relative = cloud[..., :2]-xy
        inside = valid & (np.linalg.norm(relative, axis=-1) < radius)
        occupied = inside & (cloud[..., 2] >= bottom) & (cloud[..., 2] <= ceiling)
        obstacles = occupied & ~payload
        obstacle_count = int(obstacles.sum())
        excluded_count = int((occupied & payload).sum())
        free = inside & (cloud[..., 2] < bottom)
        # Payload attribution never changes this independently measured mask.
        cells = np.clip(((relative[free]/radius+1)*bins/2).astype(int), 0, bins-1)
        camera_seen = np.zeros((bins, bins), bool)
        if len(cells):
            camera_seen[cells[:, 1], cells[:, 0]] = True
        seen |= camera_seen
        points = cloud[obstacles]
        per_camera[name] = {"obstacle_points": obstacle_count,
                            "excluded_payload_surface_points": excluded_count,
                            "free_depth_points": int(free.sum()),
                            "observed_free_cell_mask": camera_seen.astype(int).tolist(),
                            "obstacle_bounds_base_m": (None if not len(points) else
                                                       [points.min(0).tolist(), points.max(0).tolist()])}
        obstacle_total += obstacle_count
        excluded_total += excluded_count
    endpoint_seen = seen.copy()
    if missing_depth_policy == "strict":
        ray_seen, ray_evidence = _ray_free_cells(
            prepared, required, endpoint_seen, xy, radius, bottom, ceiling,
            envelope=envelope if component_columns else None,
            transit_z=transit_z if component_columns else None)
    else:
        # Coverage is a recorded measurement, not a task failure or a reason to
        # spend time proving missing pixels free. Do not manufacture witnesses.
        ray_seen = np.zeros_like(required)
        ray_evidence = {"method": "not_run_diagnostic_only",
                        "reason": "missing_depth_is_not_a_failure_trigger",
                        "cells": [], "certified_cells": 0,
                        "certified_cell_mask": ray_seen.astype(int).tolist()}
    seen |= ray_seen
    missing = np.argwhere(required & ~seen)
    coverage_complete = len(missing) == 0
    observed_obstacle_clear = obstacle_total < 20
    passed = observed_obstacle_clear and (coverage_complete or missing_depth_policy == "diagnostic_only")
    return {**prepared["evidence"], "method": envelope["version"], "envelope": envelope,
            "destination_xy_base_m": xy.tolist(), "inspection_z_base_m": float(inspection_z),
            "transit_z_base_m": float(transit_z), "bounding_cylinder_radius_m": radius,
            "swept_z_base_m": [bottom, ceiling], "pose_guards": verified,
            "ray_component_columns": bool(component_columns),
            "missing_depth_policy": missing_depth_policy,
            "coverage_complete": coverage_complete,
            "coverage_is_motion_gate": missing_depth_policy == "strict",
            "observed_obstacle_clear": observed_obstacle_clear,
            "diagnostics": [] if coverage_complete else ["unobserved_footprint_cells"],
            "decision_scope": ("observed_obstacles_only_coverage_is_diagnostic"
                               if missing_depth_policy == "diagnostic_only" else
                               "observed_obstacles_and_observed_coverage"),
            "obstacle_points": obstacle_total, "obstacle_rejection_threshold": 20,
            "excluded_payload_surface_points": excluded_total, "grid_bins": bins,
            "required_cells": int(required.sum()), "observed_free_cells": int((seen & required).sum()),
            "required_cell_mask": required.astype(int).tolist(),
            "endpoint_observed_free_cell_mask": endpoint_seen.astype(int).tolist(),
            "endpoint_observed_free_cells": int((endpoint_seen & required).sum()),
            "ray_free_space": ray_evidence,
            "observed_free_cell_mask": seen.astype(int).tolist(),
            "missing_cell_indices_yx": missing.tolist(),
            "missing_cell_centers_xy_base_m": (xy+((missing[:, ::-1]+.5)/bins*2-1)*radius).tolist(),
            "per_camera": per_camera, "passed": passed,
            "rejection_reasons": ([] if passed else
                                  (["observed_obstacle"] if obstacle_total >= 20 else [])
                                  + (["unobserved_footprint_cells"]
                                     if len(missing) and missing_depth_policy == "strict" else []))}
