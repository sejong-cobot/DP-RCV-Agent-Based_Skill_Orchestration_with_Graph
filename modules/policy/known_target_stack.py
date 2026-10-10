"""Commissioned robot collision hulls against previously RGB-D verified cartons.

This is a veto on a commanded source path, not an entire-world collision proof.
The guard encloses each interval of piecewise-linear commanded joint positions
using URDF reach radii and joint total variation. The 5 mm geometry allowance is
not a proof of arbitrary servo tracking; live physical contacts remain guarded.
No simulator state, source inventory, extra IK, or replayed inference is used.
"""

import hashlib
import json
import time
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
from robot_occupancy import _rigid, load_robot_component_model
from scipy.optimize import OptimizeWarning, linprog

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
MANIFEST = HERE / "fixtures/h2017_collision_convex_hulls.json"
OBSERVATION_UNCERTAINTY_M = 0.025
ROBOT_GEOMETRY_GUARD_M = 0.005
ROLES = {"source_clearance", "source_contact", "source_lift", "source_staging"}


@lru_cache(maxsize=1)
def load_collision_model():
    raw = MANIFEST.read_bytes()
    model = json.loads(raw)
    if model.get("version") != "h2017_vendor_collision_convex_hulls_v1":
        raise ValueError("Unknown commissioned collision hull model")
    for path, expected in model["source_sha256"].items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError("Commissioned collision source hash changed: " + path)
    plane_file = ROOT / model["planes_file"]
    if hashlib.sha256(plane_file.read_bytes()).hexdigest() != model["planes_sha256"]:
        raise ValueError("Commissioned collision plane hash changed")
    model["joints"] = load_robot_component_model()["joints"]
    with np.load(plane_file, allow_pickle=False) as arrays:
        for component in model["components"]:
            planes = arrays[component["plane_key"]].copy()
            if planes.ndim != 2 or planes.shape[1] != 4 or not np.isfinite(planes).all():
                raise ValueError("Invalid calibrated convex hull planes")
            component["planes"] = planes
            index = component["link_index"]
            radii = np.zeros(6)
            # Joint j is centered before its rotation; all downstream origin
            # translations plus the mesh radius bound every vertex lever arm.
            for j in range(index):
                radii[j] = component["maximum_link_vertex_radius_m"] + sum(
                    np.linalg.norm(model["joints"][k]["origin"][:3, 3]) for k in range(j + 1, index)
                )
            component["joint_motion_radii_m"] = radii
    model["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    return model


def observed_stack_bounds(history):
    lower, upper = [], []
    for item in history:
        if "observed_payload_pose" not in item or "dimensions_m" not in item:
            raise ValueError("Known stack requires an actually observed pose and dimensions")
        pose = _rigid(item["observed_payload_pose"])
        size = np.asarray(item["dimensions_m"], float)
        if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError("Known stack dimensions must be finite and positive")
        center = pose[:3, 3] - pose[:3, 2] * size[2] / 2
        half = np.abs(pose[:3, :3]) @ (size / 2) + OBSERVATION_UNCERTAINTY_M
        lower.append(center - half)
        upper.append(center + half)
    return np.asarray(lower).reshape(-1, 3), np.asarray(upper).reshape(-1, 3)


def _link_transforms(q, model):
    poses = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
    output = [poses]
    for index, joint in enumerate(model["joints"]):
        rotations = np.broadcast_to(np.eye(4), poses.shape).copy()
        c, s = np.cos(q[:, index]), np.sin(q[:, index])
        rotations[:, 0, 0], rotations[:, 1, 1] = c, c
        rotations[:, 0, 1], rotations[:, 1, 0] = -s, s
        poses = poses @ joint["origin"] @ rotations
        output.append(poses)
    return output


def _convex_box_intersects(planes, transform, lower, upper):
    """Exact convex feasibility after inexpensive hull-plane separation."""
    normals = planes[:, :3] @ transform[:3, :3].T
    rhs = -planes[:, 3] + normals @ transform[:3, 3]
    center, half = (upper + lower) / 2, (upper - lower) / 2
    if np.any(normals @ center - np.abs(normals) @ half > rhs + 1e-10):
        return False
    # A mesh face alone need not separate an edge/edge pair. A full 3D convex
    # feasibility LP avoids treating an OBB corner overlap as a CAD collision.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=OptimizeWarning, message="Unrecognized options detected"
        )
        result = linprog(
            np.zeros(3),
            A_ub=np.vstack([normals, np.eye(3), -np.eye(3)]),
            b_ub=np.r_[rhs, upper, -lower],
            bounds=[(None, None)] * 3,
            method="highs",
            options={"parallel": False},
        )
    if result.status == 2:
        return False
    if not result.success:
        raise RuntimeError("Collision convex feasibility solver failed: " + result.message)
    return True


def check_known_target_stack_path(
    start_q,
    positions,
    placement_history,
    *,
    role,
    sample_dt=1 / 240,
    joint_acceleration_bound_rad_s2=None,
):
    started = time.perf_counter()
    if role not in ROLES or not np.isfinite(sample_dt) or sample_dt <= 0:
        raise ValueError("Invalid known-stack source path role or sample period")
    start, positions = np.asarray(start_q, float), np.asarray(positions, float)
    if (
        start.shape != (6,)
        or positions.ndim != 2
        or positions.shape[1] != 6
        or len(positions) == 0
        or not np.isfinite(start).all()
        or not np.isfinite(positions).all()
    ):
        raise ValueError("Known-stack path requires finite measured start and N by 6 commands")
    acceleration = joint_acceleration_bound_rad_s2
    if acceleration is not None and (
        not np.isscalar(acceleration) or not np.isfinite(acceleration) or acceleration < 0
    ):
        raise ValueError("Continuous spline acceleration bound must be finite and nonnegative")
    interpolation_error = 0.0 if acceleration is None else float(acceleration) * sample_dt**2 / 8
    q = np.vstack([start, positions])
    model = load_collision_model()
    limits = np.array([[j["lower"], j["upper"]] for j in model["joints"]])
    if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
        raise ValueError("Known-stack command lies outside commissioned joint limits")
    lower, upper = observed_stack_bounds(placement_history)
    history = [
        {
            "observed_payload_pose": item["observed_payload_pose"],
            "dimensions_m": item["dimensions_m"],
        }
        for item in placement_history
    ]
    proof = {
        "method": "calibrated_robot_cad_observed_stack_path_v1",
        "passed": True,
        "role": role,
        "first_collision": None,
        "observed_placement_count": len(history),
        "observed_placement_history": history,
        "history_sha256": hashlib.sha256(json.dumps(history, sort_keys=True).encode()).hexdigest(),
        "commanded_joint_positions_sha256": hashlib.sha256(
            np.ascontiguousarray(q, dtype="<f8").tobytes()
        ).hexdigest(),
        "command_count": len(positions),
        "sample_dt_s": sample_dt,
        "joint_acceleration_bound_rad_s2": acceleration,
        "maximum_joint_interpolation_error_rad": interpolation_error,
        "observation_uncertainty_m": OBSERVATION_UNCERTAINTY_M,
        "robot_geometry_guard_m": ROBOT_GEOMETRY_GUARD_M,
        "manifest_path": str(MANIFEST.relative_to(ROOT)),
        "manifest_sha256": model["manifest_sha256"],
        "plane_file_sha256": model["planes_sha256"],
        "model_source_sha256": model["source_sha256"],
        "robot_component_count": len(model["components"]),
        "interval_checks": 0,
        "convex_checks": 0,
        "continuous_sampling_guard": "For each component, sum_j reach_radius_j times total joint variation bounds displacement from the interval midpoint; inflate observed boxes by that bound before convex feasibility.",
        "scope": "All 10 vendor robot collision hulls versus RGB-D verified destination cartons, on source commands (continuous spline when an acceleration certificate is supplied). Excludes unknown obstacles, tool and held-payload occupancy, and arbitrary physical tracking error.",
    }
    if len(history):
        transforms = _link_transforms(q, model)
        variation = np.vstack([np.zeros(6), np.cumsum(np.abs(np.diff(q, axis=0)), axis=0)])
        for component in model["components"]:
            poses = transforms[component["link_index"]] @ np.asarray(component["collision_origin"])
            bounds = np.asarray(component["local_bounds_m"])
            centers = poses[:, :3, :3] @ bounds.mean(0) + poses[:, :3, 3]
            extents = np.abs(poses[:, :3, :3]) @ ((bounds[1] - bounds[0]) / 2)
            radii = component["joint_motion_radii_m"]
            pending = [(0, len(q) - 1)]
            while pending:
                left, right = pending.pop()
                middle = (left + right) // 2
                displacement = float(
                    max(
                        (variation[middle] - variation[left]) @ radii,
                        (variation[right] - variation[middle]) @ radii,
                    )
                )
                curve_displacement = float(np.sum(radii) * interpolation_error)
                guard = ROBOT_GEOMETRY_GUARD_M + displacement + curve_displacement
                mask = np.all(upper + guard >= centers[middle] - extents[middle], axis=1)
                mask &= np.all(lower - guard <= centers[middle] + extents[middle], axis=1)
                possible = np.flatnonzero(mask)
                proof["interval_checks"] += 1
                if len(possible) == 0:
                    continue
                # Large interval envelopes can cover unrelated stacks. Split
                # before expensive convex queries; no interval is dropped.
                if displacement > 0.01 and right - left > 1:
                    pending.extend([(middle, right), (left, middle)])
                    continue
                intersecting = []
                for index in possible:
                    proof["convex_checks"] += 1
                    if _convex_box_intersects(
                        component["planes"],
                        poses[middle],
                        lower[index] - guard,
                        upper[index] + guard,
                    ):
                        intersecting.append(int(index))
                if not intersecting:
                    continue
                if right - left > 1:
                    pending.extend([(middle, right), (left, middle)])
                    continue
                # At command resolution retain the entire interval allowance.
                # Unresolved sub-command proximity is a conservative rejection,
                # not an assertion that physical contact actually occurred.
                proof["passed"] = False
                proof["first_collision"] = {
                    "component": component["name"],
                    "placement_index": intersecting[0],
                    "command_index": middle - 1,
                    "interval_command_indices": [left - 1, right - 1],
                    "command_time_s": middle * sample_dt,
                    "joint_positions": q[middle].tolist(),
                    "component_pose_base": poses[middle].tolist(),
                    "placement_bounds_base_m": [
                        lower[intersecting[0]].tolist(),
                        upper[intersecting[0]].tolist(),
                    ],
                    "interval_displacement_bound_m": displacement,
                    "spline_interpolation_displacement_bound_m": curve_displacement,
                    "reason": "inflated_collision_hull_intersects_observed_stack_interval",
                }
                break
            if not proof["passed"]:
                break
    proof["wall_seconds"] = time.perf_counter() - started
    return proof
