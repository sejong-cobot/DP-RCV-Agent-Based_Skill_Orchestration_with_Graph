"""Reject-only continuous complement when native spheres omit the fixed mount.

Official base CAD is checked against every nonadjacent moving CAD hull, all
calibrated tool primitives and the supplied held box. Adjacent link_1 is the
single mounting-contact exemption. No simulator truth, replanning or path
repair enters this check. Live physical tracking/contact guards remain needed.
"""

import hashlib
import itertools
import json
import time
import warnings
from pathlib import Path

import numpy as np
from known_target_stack import MANIFEST, _link_transforms, load_collision_model
from robot_occupancy import _rigid
from scipy.optimize import OptimizeWarning, linprog
from suction_geometry import tool_geometry

GEOMETRY_GUARD_M = .005
NUMERIC_GUARD_M = 1e-7


class FixedBaseCollisionError(ValueError):
    """A collision or unresolved continuous envelope prevents dispatch."""

    def __init__(self, evidence):
        self.evidence = evidence
        super().__init__("Fixed-base continuous guard rejected: " +
                         evidence["first_unresolved"]["component"])


def _box_component(name, origin, bounds, joint_origins):
    bounds = np.asarray(bounds, float)
    origin = _rigid(origin)
    if (bounds.shape != (2, 3) or not np.isfinite(bounds).all()
            or np.any(bounds[1] <= bounds[0])):
        raise ValueError("Fixed-base guard box needs finite positive extents")
    corners = np.array(list(itertools.product(*zip(bounds[0], bounds[1], strict=True))))
    radius = np.max(np.linalg.norm(corners @ origin[:3, :3].T + origin[:3, 3], axis=1))
    radii = [radius + sum(np.linalg.norm(value[:3, 3]) for value in joint_origins[j+1:])
             for j in range(6)]
    return {"name": name, "collision_origin": origin, "local_bounds_m": bounds,
            "planes": np.c_[np.r_[np.eye(3), -np.eye(3)], np.r_[-bounds[1], bounds[0]]],
            "joint_motion_radii_m": np.asarray(radii), "link_index": 6}


def _world_planes(component, pose):
    planes = component["planes"]
    normals = planes[:, :3] @ pose[:3, :3].T
    return normals, -planes[:, 3] + normals @ pose[:3, 3]


def _bounds(component, poses):
    bounds = np.asarray(component["local_bounds_m"])
    return (poses[..., :3, :3] @ bounds.mean(0) + poses[..., :3, 3],
            np.abs(poses[..., :3, :3]) @ ((bounds[1]-bounds[0])/2))


def _check_component(component, poses, q, base, interpolation_error, evidence):
    """Every interval is enclosed; unresolved finest intervals reject."""
    base_pose = np.asarray(base["collision_origin"])
    base_normals, base_rhs = _world_planes(base, base_pose)
    norms = np.linalg.norm(base_normals, axis=1)
    base_center, base_extent = _bounds(base, base_pose)
    centers, extents = _bounds(component, poses)
    radii = np.asarray(component["joint_motion_radii_m"])
    variation = np.vstack([np.zeros(6), np.cumsum(np.abs(np.diff(q, axis=0)), axis=0)])
    curve_displacement = float(radii @ interpolation_error)
    pending = [(0, len(q)-1)]
    while pending:
        left, right = pending.pop()
        middle = (left+right)//2
        displacement = float(max((variation[middle]-variation[left]) @ radii,
                                 (variation[right]-variation[middle]) @ radii))
        guard = GEOMETRY_GUARD_M + NUMERIC_GUARD_M + displacement + curve_displacement
        evidence["interval_checks"] += 1
        # A true Euclidean displacement is contained in these axis envelopes.
        if np.any(np.abs(centers[middle]-base_center) > extents[middle]+base_extent+guard):
            continue
        rhs = base_rhs + guard*norms
        # A single separating base plane can cheaply certify many intervals.
        if np.any(base_normals @ centers[middle] - np.abs(base_normals) @ extents[middle]
                  > rhs):
            continue
        if displacement > .01 and right-left > 1:
            pending.extend([(middle, right), (left, middle)])
            continue
        normals, moving_rhs = _world_planes(component, poses[middle])
        evidence["convex_checks"] += 1
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=OptimizeWarning,
                                    message="Unrecognized options detected")
            result = linprog(np.zeros(3), A_ub=np.vstack([base_normals, normals]),
                             b_ub=np.r_[rhs, moving_rhs], bounds=[(None, None)]*3,
                             method="highs", options={"parallel": False})
        if result.status == 2:
            continue
        if not result.success:
            raise ValueError("Fixed-base convex feasibility failed: " + result.message)
        if right-left > 1:
            pending.extend([(middle, right), (left, middle)])
            continue
        evidence["first_unresolved"] = {
            "component": component["name"], "base_component": base["name"],
            "interval_sample_indices": [left, right], "reference_sample_index": middle,
            "interval_displacement_bound_m": displacement,
            "spline_interpolation_displacement_bound_m": curve_displacement,
            "inflation_m": guard,
            "reason": "inflated_convex_envelopes_intersect; collision or unresolved proximity",
        }
        return False
    return True


def validate_fixed_base_path(positions, *, dt=1/240,
                             max_joint_acceleration_bound_rad_s2, payload=None,
                             sample_position_error_bound_rad=(0.,)*6):
    """Check uniformly sampled native curve INCLUDING its measured start sample.

    Caller must supply an independently certified continuous acceleration bound
    per joint. The A*dt²/8 chord remainder and supplied sample-position numerical
    error, multiplied by joint reach bounds, enclose the curve between samples.
    Positions alone do not establish either certificate.
    ``payload.tcp_to_center`` is the measured attachment transform to BOX CENTER.
    On rejection the typed ValueError carries a JSON-ready ``evidence`` receipt.
    """
    started = time.perf_counter()
    q = np.asarray(positions, float)
    acceleration = np.asarray(max_joint_acceleration_bound_rad_s2, float)
    position_error = np.asarray(sample_position_error_bound_rad, float)
    if (q.ndim != 2 or q.shape[1] != 6 or len(q) < 2 or not np.isfinite(q).all()
            or not np.isscalar(dt) or not np.isfinite(dt) or dt <= 0
            or acceleration.shape != (6,) or not np.isfinite(acceleration).all()
            or np.any(acceleration < 0) or position_error.shape != (6,)
            or not np.isfinite(position_error).all() or np.any(position_error < 0)):
        raise ValueError("Fixed-base guard requires N>=2 finite six-joint samples and acceleration certificate")
    model = load_collision_model()
    limits = np.array([[joint["lower"], joint["upper"]] for joint in model["joints"]])
    if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
        raise ValueError("Fixed-base guard joint positions exceed commissioned limits")
    bases = [c for c in model["components"] if c["link_index"] == 0]
    moving = [c for c in model["components"] if c["link_index"] >= 2]
    links = sorted({c["link"] for c in moving})
    expected = [("base_link" if i == 0 else f"link_{i}", i, part)
                for i, count in enumerate([1, 1, 3, 1, 2, 1, 1]) for part in range(count)]
    actual = [(c["link"], c["link_index"], c["name"]) for c in model["components"]]
    if actual != [(link, i, f"{link}/collision_{part}") for link, i, part in expected]:
        raise ValueError("Fixed-base guard commissioned collision coverage is incomplete")
    geometry = tool_geometry()
    origins = [joint["origin"] for joint in model["joints"]]
    flange_to_tcp = np.eye(4)
    flange_to_tcp[2, 3] = geometry["flange_to_tcp_m"]
    for primitive in geometry["primitives"]:
        center = np.asarray(primitive["center_tcp_m"])
        if primitive["kind"] == "box":
            half = np.asarray(primitive["dimensions_m"])/2
        elif primitive["kind"] == "cylinder":
            half = np.array([primitive["radius_m"]]*2 + [primitive["height_m"]/2])
        else:
            raise ValueError("Unknown calibrated tool primitive")
        moving.append(_box_component("tool/"+primitive["name"], flange_to_tcp,
                                     [center-half, center+half], origins))
    payload_geometry = None
    if payload is not None:
        if not isinstance(payload, dict) or not {"dims", "tcp_to_center"} <= payload.keys():
            raise ValueError("Held payload requires dimensions and its measured center relation")
        size = np.asarray(payload["dims"], float)
        relation = _rigid(payload["tcp_to_center"])
        if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError("Held payload dimensions must be finite and positive")
        moving.append(_box_component("held_payload", flange_to_tcp @ relation,
                                     [-size/2, size/2], origins))
        payload_geometry = {"dims": size.tolist(), "tcp_to_center": relation.tolist()}
    interpolation_error = acceleration * float(dt)**2 / 8 + position_error
    evidence = {
        "method": "fixed_base_continuous_convex_complement_v1", "passed": True,
        "positions_sha256": hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest(),
        "sample_count": len(q), "sample_dt_s": float(dt),
        "joint_order": [f"joint_{i}" for i in range(1, 7)],
        "max_joint_acceleration_bound_rad_s2": acceleration.tolist(),
        "sample_position_error_bound_rad": position_error.tolist(),
        "maximum_joint_interpolation_error_rad": interpolation_error.tolist(),
        "moving_robot_links": links, "moving_robot_component_count": len(moving)-len(geometry["primitives"])-(payload is not None),
        "tool_primitive_count": len(geometry["primitives"]), "payload_checked": payload is not None,
        "payload_geometry": payload_geometry,
        "payload_geometry_sha256": hashlib.sha256(json.dumps(payload_geometry, sort_keys=True).encode()).hexdigest(),
        "exempt_adjacent_links": ["link_1"], "geometry_guard_m": GEOMETRY_GUARD_M,
        "numerical_guard_m": NUMERIC_GUARD_M,
        "manifest_sha256": model["manifest_sha256"], "manifest_path": str(MANIFEST),
        "plane_file_sha256": model["planes_sha256"], "model_source_sha256": model["source_sha256"],
        "tool_geometry_source_sha256": hashlib.sha256(
            (Path(__file__).parents[1]/"suction_geometry.py").read_bytes()).hexdigest(),
        "interval_checks": 0, "convex_checks": 0, "first_unresolved": None,
        "continuous_scope": "Joint total variation and URDF reach bound displacement from each interval reference; add the certified acceleration chord remainder, then expand fixed-base halfspaces by this distance. Nonintersection certifies the entire interval; unresolved command intervals reject.",
        "scope": "Fixed official base CAD versus nonadjacent link_2..6 CAD, all tool primitives (cylinders conservatively boxed), and supplied held box. Adjacent link_1 mounting contact only is exempt. Reject-only complement; no path/seed changes or native solver feedback. No other self/world collision, unknown geometry or servo tracking guarantee.",
    }
    transforms = _link_transforms(q, model)
    for component in moving:
        poses = transforms[component["link_index"]] @ np.asarray(component["collision_origin"])
        if not _check_component(component, poses, q, bases[0], interpolation_error, evidence):
            evidence.update(passed=False, wall_seconds=time.perf_counter()-started)
            raise FixedBaseCollisionError(evidence)
    evidence["wall_seconds"] = time.perf_counter()-started
    return evidence
