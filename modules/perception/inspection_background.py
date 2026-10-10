"""Bounded measured background memory for the existing inspection heightmap.

This is NOT a historical whole-volume visibility certificate. The original
endpoint-heightmap gate can reuse a real commissioning endpoint only under an
explicit closed/static-cell contract, with conservative vetoes for every known
subsequent placement and current calibrated robot/tool/payload occupancy.
Fresh obstacle returns and fresh placement support always remain mandatory.
"""

import copy
import itertools

import numpy as np
from inspection_clearance import _array_binding, _organized_points, _rigid

STATIC_SCENE_CONTRACT = "only_controlled_robot_and_verified_carton_changes_v1"
PLACEMENT_UNCERTAINTY_M = .025


def observed_placement_bounds(history, uncertainty_m=PLACEMENT_UNCERTAINTY_M):
    """Conservative world AABBs of observed cuboids plus XYZ uncertainty."""
    if not np.isfinite(uncertainty_m) or uncertainty_m < PLACEMENT_UNCERTAINTY_M:
        raise ValueError("Observed placement uncertainty cannot be below 25 mm")
    results = []
    for index, item in enumerate(history):
        pose = _rigid(item["observed_payload_pose"])
        size = np.asarray(item["dimensions_m"], float)
        if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError("Background updates require observed positive carton dimensions")
        corners = np.array(list(itertools.product((-size[0]/2, size[0]/2),
                                                  (-size[1]/2, size[1]/2), (-size[2], 0.))))
        points = corners @ pose[:3, :3].T + pose[:3, 3]
        bounds = np.array([points.min(0)-uncertainty_m, points.max(0)+uncertainty_m])
        results.append({"transfer": index, "observed_payload_pose": pose.tolist(),
                        "dimensions_m": size.tolist(), "observed_corners_base_m": points.tolist(),
                        "uncertainty_xyz_m": float(uncertainty_m),
                        "padded_world_bounds_m": bounds.tolist()})
    return results


def max_observed_obstacle_top_bound(history):
    bounds = observed_placement_bounds(history)
    return max((item["padded_world_bounds_m"][1][2] for item in bounds), default=None)


def prepare_commissioned_background(frame, *, camera_name, raw_capture_path, commissioning_event):
    """Bind exactly one accepted commissioning camera observation, unchanged."""
    event = copy.deepcopy(commissioning_event)
    timestamp = float(event["timestamp_s"])
    accepted = [view for view in event["views"] if view.get("accepted") is True
                and view.get("camera") == camera_name and view.get("raw_capture") == raw_capture_path]
    depth, rgb = np.asarray(frame["depth"]), np.asarray(frame["rgb"])
    k, camera = np.asarray(frame["intrinsics"]), _rigid(frame["camera_to_base"])
    if (not accepted or event.get("selected_camera") != camera_name or not np.isfinite(timestamp)
            or "timestamp_s" not in frame or float(frame["timestamp_s"]) != timestamp
            or depth.ndim != 2 or rgb.shape != (*depth.shape, 3) or np.std(rgb) < 1
            or k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0):
        raise ValueError("Background memory requires its accepted actual commissioning capture")
    cloud = _organized_points(frame)
    valid = np.isfinite(depth) & (depth > 0) & np.isfinite(cloud).all(-1)
    if valid.sum() < 100:
        raise ValueError("Background commissioning depth has insufficient actual valid returns")
    return {"cloud": cloud, "valid": valid, "intrinsics": k, "camera_to_base": camera,
            "evidence": {"camera": camera_name, "raw_capture": raw_capture_path,
                         "timestamp_s": timestamp, "accepted_commissioning_event": event,
                         "arrays": {key: _array_binding(frame[key]) for key in
                                    ("rgb", "depth", "intrinsics", "camera_to_base")},
                         "valid_depth_pixels": int(valid.sum()), "capture_count": 1}}


def apply_background_memory(fresh, memory, *, fresh_views, verified_placements,
                            current_occupancy, occupancy_checker, static_scene_contract):
    """Restore only missing endpoint cells with actual history and update vetoes.

    Each reused cell retains the FULL original cylinder-height column for the
    placed-object/current-actor veto, including the unchanged 52 mm envelope
    guard. Known-empty geometry alone never creates a historical depth return.
    """
    if static_scene_contract != STATIC_SCENE_CONTRACT:
        raise ValueError("Historical inspection requires the explicit closed static scene contract")
    provenance = memory["evidence"]
    camera = provenance["camera"]
    if (not provenance["timestamp_s"] < fresh["timestamp_s"] or camera not in fresh_views
            or any(not np.array_equal(memory[key], fresh_views[camera][key])
                   for key in ("intrinsics", "camera_to_base"))):
        raise ValueError("Historical depth is stale-calibrated, not earlier, or from a different camera")
    histories = []
    for index, item in enumerate(verified_placements):
        history, event, capture = item["history"], item["verification_event"], item["verification_capture"]
        verified_size = np.asarray(event["dimensions_m"], float).copy()
        verified_size[2] = float(event["measured_carton_height_m"])
        if (item["transfer"] != index or event.get("success") is not True
                or event["transfer"] != index or capture["transfer"] != index
                or not provenance["timestamp_s"] < capture["timestamp_s"] <= fresh["timestamp_s"]
                or not capture.get("raw_captures")
                or not np.array_equal(history["observed_payload_pose"], event["observed_payload_pose"])
                or not np.array_equal(history["dimensions_m"], verified_size)):
            raise ValueError("Historical updates require every actual verified placement receipt")
        histories.append(history)
    placed = observed_placement_bounds(histories)
    query_xy = np.asarray(fresh["destination_xy_base_m"])
    radius = float(fresh["bounding_cylinder_radius_m"])
    bottom, ceiling = map(float, fresh["swept_z_base_m"])
    required = np.asarray(fresh["required_cell_mask"], bool)
    current = np.asarray(fresh["observed_free_cell_mask"], bool)
    if required.shape != (12, 12) or current.shape != required.shape:
        raise ValueError("Background memory requires the unchanged 12x12 inspection grid")
    cloud = memory["cloud"]
    relative = cloud[..., :2]-query_xy
    free = memory["valid"] & (np.linalg.norm(relative, axis=-1) < radius) & (cloud[..., 2] < bottom)
    cells = np.clip(((relative[free]/radius+1)*6).astype(int), 0, 11)
    counts = np.zeros((12, 12), np.int64)
    np.add.at(counts, (cells[:, 1], cells[:, 0]), 1)
    memory_seen = counts > 0
    reused = np.zeros_like(required)
    blocked_by_fresh_obstacle = (fresh["obstacle_points"] >= 20 or
                                not fresh.get("temporal_obstacle_guard", {"passed": True})["passed"])
    details = []
    for y, x in np.argwhere(required & ~current):
        lower = np.r_[query_xy+(np.array([x, y])/6-1)*radius, bottom]
        upper = np.r_[query_xy+((np.array([x, y])+1)/6-1)*radius, ceiling]
        updates = [item["transfer"] for item in placed
                   if np.all(upper >= np.asarray(item["padded_world_bounds_m"])[0])
                   and np.all(lower <= np.asarray(item["padded_world_bounds_m"])[1])]
        actor = occupancy_checker(current_occupancy, lower, upper)
        passed = bool(memory_seen[y, x] and not blocked_by_fresh_obstacle
                      and not updates and actor["clear"])
        reused[y, x] = passed
        details.append({"cell_yx": [int(y), int(x)], "bounds_base_m": [lower.tolist(), upper.tolist()],
                        "historical_endpoint_count": int(counts[y, x]),
                        "intersecting_verified_placements": updates, "current_actor_veto": actor,
                        "fresh_obstacle_veto": bool(blocked_by_fresh_obstacle), "reused": passed})
    seen = current | reused
    result = copy.deepcopy(fresh)
    result["background_memory"] = {
        "method": "commissioned_endpoint_heightmap_with_controlled_change_veto_v1",
        "scope": "historical_endpoint_heightmap_only_not_whole_prism_visibility",
        "static_scene_contract": static_scene_contract,
        "assumptions": ["fixed calibrated cameras and stationary room/pallets",
                        "no uncontrolled actors or injected faults",
                        "all released cartons are accounted for by accepted placement verification",
                        "current robot/tool/held geometry comes from calibrated CAD and measured encoders"],
        "source": provenance, "fresh_observed_free_cell_mask": current.astype(int).tolist(),
        "historical_endpoint_count_by_cell": counts.tolist(),
        "historical_endpoint_cell_mask": memory_seen.astype(int).tolist(),
        "reused_cell_mask": reused.astype(int).tolist(), "reused_cells": int(reused.sum()),
        "verified_placements": copy.deepcopy(verified_placements), "placed_bounds": placed,
        "current_occupancy": current_occupancy,
        "retained_inspection_guard_m": fresh["envelope"]["geometric_guard_m"]+fresh["envelope"]["path_margin_m"],
        "cells": details, "missing_depth_is_free": False,
        "fresh_obstacle_veto": bool(blocked_by_fresh_obstacle)}
    missing = np.argwhere(required & ~seen)
    result.update(observed_free_cell_mask=seen.astype(int).tolist(),
                  observed_free_cells=int((seen & required).sum()), missing_cell_indices_yx=missing.tolist(),
                  missing_cell_centers_xy_base_m=(query_xy+((missing[:, ::-1]+.5)/6-1)*radius).tolist(),
                  passed=bool(not blocked_by_fresh_obstacle and not len(missing)))
    result["rejection_reasons"] = [reason for reason in fresh["rejection_reasons"]
                                   if reason != "unobserved_footprint_cells"]
    if len(missing):
        result["rejection_reasons"].append("unobserved_footprint_cells")
    return result
