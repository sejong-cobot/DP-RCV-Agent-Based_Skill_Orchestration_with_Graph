"""Exact held-box acceptance after native interior-sphere search.

Every original world cuboid remains present. Native interior spheres are only
a search aid: this reject-only complement checks the full held box against the
whole world and nonadjacent robot CAD. No contact exceptions are inferred.
"""

import hashlib
import json
import time
import warnings

import numpy as np
from known_target_stack import _link_transforms, load_collision_model
from robot_occupancy import _rigid
from scipy.optimize import OptimizeWarning, linprog
from scipy.spatial.transform import Rotation
from suction_geometry import tool_geometry

from .fixed_base_guard import _bounds, _box_component, _world_planes

NUMERIC_GUARD_M = 1e-7


class PayloadCollisionError(ValueError):
    def __init__(self, evidence):
        self.evidence = evidence
        super().__init__("Exact payload guard rejected: " +
                         evidence["first_unresolved"]["obstacle"])


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _check_fixed(moving, poses, q, obstacle, interpolation_error, proof, kind):
    """The fixed shape may be a cuboid or an official convex CAD component."""
    obstacle_pose = np.asarray(obstacle["collision_origin"])
    normals, rhs = _world_planes(obstacle, obstacle_pose)
    norms = np.linalg.norm(normals, axis=1)
    center, extent = _bounds(obstacle, obstacle_pose)
    centers, extents = _bounds(moving, poses)
    radii = np.asarray(moving["joint_motion_radii_m"])
    variation = np.vstack([np.zeros(6), np.cumsum(np.abs(np.diff(q, axis=0)), axis=0)])
    curve_displacement = float(radii @ interpolation_error)
    pending = [(0, len(q)-1)]
    while pending:
        left, right = pending.pop()
        middle = (left+right)//2
        displacement = float(max((variation[middle]-variation[left]) @ radii,
                                 (variation[right]-variation[middle]) @ radii))
        guard = NUMERIC_GUARD_M + displacement + curve_displacement
        proof["interval_checks"] += 1
        if np.any(np.abs(centers[middle]-center) > extents[middle]+extent+guard):
            continue
        inflated_rhs = rhs + norms*guard
        if np.any(normals @ centers[middle] - np.abs(normals) @ extents[middle] > inflated_rhs):
            continue
        if displacement > .005 and right-left > 1:
            pending.extend([(middle, right), (left, middle)])
            continue
        moving_normals, moving_rhs = _world_planes(moving, poses[middle])
        proof["convex_checks"] += 1
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=OptimizeWarning,
                                    message="Unrecognized options detected")
            result = linprog(np.zeros(3), A_ub=np.vstack([normals, moving_normals]),
                             b_ub=np.r_[inflated_rhs, moving_rhs], bounds=[(None, None)]*3,
                             method="highs", options={"parallel": False})
        if result.status == 2:
            continue
        if not result.success:
            raise ValueError("Payload convex feasibility failed: " + result.message)
        if right-left > 1:
            pending.extend([(middle, right), (left, middle)])
            continue
        proof["first_unresolved"] = {
            "kind": kind, "obstacle": obstacle["name"],
            "interval_sample_indices": [left, right], "reference_sample_index": middle,
            "interval_displacement_bound_m": displacement,
            "spline_interpolation_displacement_bound_m": curve_displacement,
            "inflation_m": guard,
            "reason": "continuous convex envelopes intersect; collision or unresolved proximity",
        }
        return False
    return True


def _world_components(world, origins):
    if not isinstance(world, list) or len(world) > 1024:
        raise ValueError("Bounded original world list required")
    names, components, serialized = set(), [], []
    for item in world:
        if (not isinstance(item, dict) or set(item) != {"name", "pose", "dims"}
                or not isinstance(item["name"], str) or not item["name"] or item["name"] in names):
            raise ValueError("Unique original world cuboid fields required")
        names.add(item["name"])
        pose, dims = np.asarray(item["pose"], float), np.asarray(item["dims"], float)
        if (pose.shape != (7,) or dims.shape != (3,) or not np.isfinite(pose).all()
                or not np.isfinite(dims).all() or np.any(dims <= 0)
                or abs(np.linalg.norm(pose[3:])-1) > 1e-6):
            raise ValueError("Invalid original world cuboid geometry")
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
        transform[:3, 3] = pose[:3]
        components.append(_box_component(item["name"], transform, [-dims/2, dims/2], origins))
        serialized.append({"name": item["name"], "pose": pose.tolist(), "dims": dims.tolist()})
    return components, serialized


def validate_payload_world_path(positions, *, dt=1/240,
                                max_joint_acceleration_bound_rad_s2, payload, world,
                                sample_position_error_bound_rad=(0.,)*6):
    """Validate the entire native curve, including measured start and all samples.

    The independently certified six-axis acceleration bound encloses unsampled
    motion with A*dt²/8 plus the supplied sample-position numerical error.
    Touching any world object is rejected: named support-face
    contact semantics are intentionally not part of this initial API.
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
        raise ValueError("Payload guard needs finite six-axis samples and acceleration certificate")
    model = load_collision_model()
    origins = [joint["origin"] for joint in model["joints"]]
    limits = np.array([[joint["lower"], joint["upper"]] for joint in model["joints"]])
    if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
        raise ValueError("Payload guard command exceeds commissioned joint limits")
    expected = [("base_link" if i == 0 else f"link_{i}", i, part)
                for i, count in enumerate([1, 1, 3, 1, 2, 1, 1]) for part in range(count)]
    actual = [(c["link"], c["link_index"], c["name"]) for c in model["components"]]
    if actual != [(link, i, f"{link}/collision_{part}") for link, i, part in expected]:
        raise ValueError("Payload guard calibrated self-collision coverage is incomplete")
    obstacles, world_values = _world_components(world, origins)
    proof = {
        "method": "exact_payload_original_world_and_self_continuous_v1", "passed": True,
        "sample_count": len(q), "sample_dt_s": float(dt),
        "positions_sha256": hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest(),
        "max_joint_acceleration_bound_rad_s2": acceleration.tolist(),
        "sample_position_error_bound_rad": position_error.tolist(),
        "world_obstacle_names": [item["name"] for item in world_values],
        "world_sha256": _hash(world_values), "world_obstacle_count": len(world_values),
        "payload_checked": payload is not None, "contact_exemptions": [],
        "payload_self_links": ["base_link", *[f"link_{i}" for i in range(1, 6)]],
        "exempt_adjacent_links": ["link_6", "six_cup_tcp"],
        "manifest_sha256": model["manifest_sha256"], "plane_file_sha256": model["planes_sha256"],
        "model_source_sha256": model["source_sha256"], "numerical_guard_m": NUMERIC_GUARD_M,
        "interval_checks": 0, "convex_checks": 0, "first_unresolved": None,
        "continuous_scope": "Exact payload box versus all unchanged original world cuboids. Joint total variation and reach radii plus certified acceleration chord remainder bound all intermediate points. Self checks use each ancestor link's frame, cancelling common upstream motion exactly.",
        "scope": "Reject-only geometric acceptance complement to native interior payload spheres. No world trimming, implicit support exemption, path repair, arbitrary servo tracking guarantee or unknown-obstacle certification. Adjacent link_6 and six-cup tool exclusions match the native attachment topology.",
    }
    if payload is None:
        proof.update(status="no_payload_not_applicable", wall_seconds=time.perf_counter()-started)
        return proof
    if not isinstance(payload, dict) or not {"dims", "tcp_to_center"} <= payload.keys():
        raise ValueError("Payload geometry needs measured center transform and dimensions")
    size = np.asarray(payload["dims"], float)
    relation = _rigid(payload["tcp_to_center"])
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("Payload dimensions must be finite and positive")
    flange_to_tcp = np.eye(4)
    flange_to_tcp[2, 3] = tool_geometry()["flange_to_tcp_m"]
    moving = _box_component("payload", flange_to_tcp @ relation, [-size/2, size/2], origins)
    interpolation_error = acceleration * float(dt)**2 / 8 + position_error
    proof["maximum_joint_interpolation_error_rad"] = interpolation_error.tolist()
    proof["payload_geometry_sha256"] = _hash({"dims": size.tolist(), "tcp_to_center": relation.tolist()})
    transforms = _link_transforms(q, model)
    poses = transforms[-1] @ moving["collision_origin"]

    def admit(component, frame_poses, moving_geometry, kind):
        if not _check_fixed(moving_geometry, frame_poses, q, component,
                            interpolation_error, proof, kind):
            proof.update(passed=False, wall_seconds=time.perf_counter()-started)
            raise PayloadCollisionError(proof)

    for obstacle in obstacles:
        admit(obstacle, poses, moving, "payload_world")
    for component in model["components"]:
        index = component["link_index"]
        if index >= 6:
            continue
        # All earlier joints rotate both bodies together. Checking in this
        # ancestor frame is exact; only downstream joints can change separation.
        inverse_rotation = transforms[index][:, :3, :3].transpose(0, 2, 1)
        relative = np.broadcast_to(np.eye(4), poses.shape).copy()
        relative[:, :3, :3] = inverse_rotation @ poses[:, :3, :3]
        relative[:, :3, 3] = np.einsum("nij,nj->ni", inverse_rotation,
                                      poses[:, :3, 3]-transforms[index][:, :3, 3])
        radii = moving["joint_motion_radii_m"].copy()
        radii[:index] = 0.
        admit(component, relative, {**moving, "joint_motion_radii_m": radii}, "payload_robot_self")
    proof["wall_seconds"] = time.perf_counter()-started
    return proof
