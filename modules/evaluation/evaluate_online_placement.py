"""Offline mixed-SKU physical checks, never imported by the robot policy."""

import math

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
from source_layout import _area, _contains, _convex_hull, _intersection, _rectangle


def evaluate_online_station(station, state, policy, requested_count, limits, geometry):
    from evaluate import (
        expected_source_height,
        orientation_errors,
        recorded_pallet_center,
        recorded_pallet_size,
        recorded_source_layout,
    )

    imported = recorded_source_layout(station, geometry)
    expected = {x["index"]: x for x in imported["cartons"]}
    objects = [x for x in state if x["station"] == station]
    source_center = recorded_pallet_center(station, "source", geometry)
    target_center = recorded_pallet_center(station, "destination", geometry)
    source_size = recorded_pallet_size(station, "source", geometry)
    target_size = recorded_pallet_size(station, "destination", geometry)
    base = np.asarray(geometry["h2017_bases_m"][station])
    source, placed, other = [], [], []
    for obj in objects:
        xy = np.asarray(obj["position"][:2])
        if np.all(np.abs(xy - source_center[:2]) <= source_size[:2] / 2 + 0.03):
            source.append(obj)
        elif np.all(np.abs(xy - target_center[:2]) <= target_size[:2] / 2 + 0.03):
            placed.append(obj)
        else:
            other.append(obj)
    events = (policy or {}).get("events", [])
    unchecked = (policy or {}).get('runtime_verification') == 'none'
    commands = []
    for index, event in enumerate(events):
        pose = np.asarray(event.get("commanded_payload_pose", []), dtype=float)
        size = np.asarray(event.get("dimensions_m", []), dtype=float)
        if (
            pose.shape != (4, 4)
            or size.shape != (3,)
            or not np.isfinite(pose).all()
            or not np.isfinite(size).all()
            or np.any(size <= 0)
        ):
            continue
        center = pose[:3, 3] + base - pose[:3, 2] * size[2] / 2
        q = Rotation.from_matrix(pose[:3, :3]).as_quat()[[3, 0, 1, 2]]
        commands.append((index, center, size, q))
    assignments = []
    if placed and commands:
        costs = np.array(
            [
                [
                    np.linalg.norm(np.asarray(obj["position"]) - c[1])
                    + (
                        10
                        if np.max(np.abs(np.sort(obj["dimensions_m"][:2]) - np.sort(c[2][:2])))
                        > 0.006
                        else 0
                    )
                    for c in commands
                ]
                for obj in placed
            ]
        )
        rows, columns = linear_sum_assignment(costs)
        for row, col in zip(rows, columns, strict=True):
            obj = placed[row]
            index, center, size, q = commands[col]
            delta = np.asarray(obj["position"]) - center
            tilt, yaw = orientation_errors(obj["quaternion"], q)
            dimensions_match = bool(
                np.allclose(np.sort(obj["dimensions_m"][:2]), np.sort(size[:2]), atol=0.006, rtol=0)
                and abs(obj["dimensions_m"][2] - size[2]) <= 0.006
            )
            assignments.append(
                {
                    "object_index": obj["index"],
                    "slot_index": index,
                    "expected_xyz": center.tolist(),
                    "actual_xyz": obj["position"],
                    "error_xyz_m": float(np.linalg.norm(delta)),
                    "error_xy_m": float(np.linalg.norm(delta[:2])),
                    "error_z_m": float(abs(delta[2])),
                    "tilt_deg": tilt,
                    "yaw_error_deg_mod180": yaw,
                    "dimensions_match": dimensions_match,
                    "pose_valid": dimensions_match
                    and np.linalg.norm(delta) <= limits["placement_xyz_m"]
                    and tilt <= limits["tilt_deg"]
                    and yaw <= limits["yaw_error_deg"],
                }
            )
    geometry_checks = []
    target_polygon = _rectangle(target_center, target_size)
    footprints = {}
    for obj in placed:
        q = np.asarray(obj["quaternion"])
        yaw = Rotation.from_quat(q[[1, 2, 3, 0]]).as_euler("xyz")[2]
        footprints[obj["index"]] = _rectangle(obj["position"], obj["dimensions_m"], yaw)
    for obj in placed:
        size = np.asarray(obj["dimensions_m"])
        pos = np.asarray(obj["position"])
        footprint = footprints[obj["index"]]
        bottom = pos[2] - size[2] / 2
        on_deck = abs(bottom - (target_center[2] + target_size[2])) <= 0.01
        patches = [_intersection(footprint, target_polygon)] if on_deck else []
        overlap = False
        for other_obj in placed:
            if obj["index"] == other_obj["index"]:
                continue
            other_pos = np.asarray(other_obj["position"])
            other_size = np.asarray(other_obj["dimensions_m"])
            patch = _intersection(footprint, footprints[other_obj["index"]])
            area = _area(patch)
            if abs(other_pos[2] + other_size[2] / 2 - bottom) <= 0.01:
                patches.append(patch)
            vertical = (size[2] + other_size[2]) / 2 - abs(pos[2] - other_pos[2])
            if vertical > 0.003 and area > 4e-6:
                overlap = True
        fraction = min(1.0, sum(_area(p) for p in patches) / float(np.prod(size[:2])))
        center_supported = _contains(_convex_hull([p for patch in patches for p in patch]), pos[:2])
        contained = all(
            _contains(_rectangle(target_center, target_size + np.array([0.012, 0.012, 0.0])), p)
            for p in footprint
        )
        passed = (
            contained
            and not overlap
            and center_supported
            and fraction >= (0.65 if on_deck else 0.9)
        )
        geometry_checks.append(
            {
                "object_index": obj["index"],
                "support_fraction": fraction,
                "center_supported": center_supported,
                "within_pallet": contained,
                "overlap": overlap,
                "pass": bool(passed),
            }
        )
    valid_geometry = {x["object_index"] for x in geometry_checks if x["pass"]}
    valid = sum(a["pose_valid"] and a["object_index"] in valid_geometry for a in assignments)
    drift = [
        {
            "object_index": x["index"],
            "drift_m": float(
                np.linalg.norm(np.asarray(x["position"]) - expected[x["index"]]["initial_xyz"])
            ),
        }
        for x in source
        if x["index"] in expected
    ]
    orientations = [
        orientation_errors(x["quaternion"], expected[x["index"]]["initial_quaternion_wxyz"])
        for x in source
        if x["index"] in expected
    ]
    checks = {
        "all_source_objects_accounted_for": len(objects) == len(expected)
        and len({x["index"] for x in objects}) == len(objects)
        and {x["index"] for x in objects} == set(expected),
        "no_cartons_outside_assigned_pallets": not other,
        "one_object_per_destination_slot": len(assignments) == len(placed) == len(events),
        "destination_pattern_within_tolerance": all(a["pose_valid"] for a in assignments),
        "destination_layers_have_support": all(x["pass"] for x in geometry_checks),
        "remaining_source_cartons_not_displaced": max((x["drift_m"] for x in drift), default=0)
        <= limits["unmoved_source_drift_m"],
        "cartons_upright": all(x[0] <= limits["tilt_deg"] for x in orientations)
        and all(x["tilt_deg"] <= limits["tilt_deg"] for x in assignments),
        "carton_yaw_aligned_mod180": all(x[1] <= limits["yaw_error_deg"] for x in orientations)
        and all(x["yaw_error_deg_mod180"] <= limits["yaw_error_deg"] for x in assignments),
        "cartons_settled": max((x["speed_m_s"] for x in objects), default=math.inf)
        <= limits["settled_speed_m_s"],
    }
    if requested_count:
        checks.update(
            policy_reported_success=bool(policy and policy.get("success")),
            physical_transfer_count_matches_request=valid == requested_count,
            policy_verified_event_count_matches_request=len(events) == requested_count
            and all(x.get("success") for x in events),
            policy_only_allowed_observation_fields=bool(
                policy
                and set(policy.get("observation_fields", []))
                == {"cameras", "joint_positions", "joint_velocities", "vacuum_ok", "timestamp_s"}
                and set(policy.get("camera_fields", []))
                == {"rgb", "depth", "intrinsics", "camera_to_base"}
            ),
            policy_imported_no_simulator_modules=bool(
                policy and not policy.get("simulator_modules_loaded", ["missing"])
            ),
            full_complete_claim_consistent=bool(
                policy
                and bool(policy.get("full_pallet_complete")) == (requested_count == len(expected))
            ),
        )
    else:
        checks["inactive_station_unchanged"] = not placed and len(source) == len(expected)
    if unchecked and requested_count:
        # An offline physical result is independent of an online verification
        # skill. None-mode records command completion without claiming success.
        checks.pop('policy_verified_event_count_matches_request')
        checks['policy_command_event_count_matches_request'] = (
            len(events) == requested_count
            and all(x.get('command_sequence_complete') is True
                    and x.get('placement_verified') is False for x in events))
        checks['full_complete_claim_consistent'] = (
            policy.get('full_pallet_complete') is False
            and policy.get('task_success_evaluated') is False)
    return {
        "station": station + 1,
        "pass": all(checks.values()),
        "checks": checks,
        "requested_transfers": requested_count,
        "expected_source_carton_count": len(expected),
        "expected_source_load_height_m": expected_source_height(station, geometry),
        "physically_on_destination": len(placed),
        "physical_valid_placements": int(valid),
        "remaining_on_source": len(source),
        "outside_assigned_pallets": len(other),
        "policy_verified_transfers": (0 if unchecked else len(events)),
        "policy_command_sequences_completed": sum(x.get('command_sequence_complete') is True for x in events),
        "runtime_verification": 'none' if unchecked else 'full',
        "policy_error": (policy or {}).get("error"),
        "max_destination_error_m": max((x["error_xyz_m"] for x in assignments), default=None),
        "max_source_drift_m": max((x["drift_m"] for x in drift), default=None),
        "max_tilt_deg": max(
            [x[0] for x in orientations] + [x["tilt_deg"] for x in assignments], default=None
        ),
        "max_yaw_error_deg_mod180": max(
            [x[1] for x in orientations] + [x["yaw_error_deg_mod180"] for x in assignments],
            default=None,
        ),
        "max_speed_m_s": max((x["speed_m_s"] for x in objects), default=None),
        "destination_assignments": assignments,
        "physical_geometry": geometry_checks,
        "remaining_source_drift": drift,
        "physical_full_pallet_complete": valid == len(expected)
        and not source
        and not other
        and all(checks.values()),
        "scope": "Offline simulator poses matched to commanded online placement poses; no source object identity supplied to policy",
    }
