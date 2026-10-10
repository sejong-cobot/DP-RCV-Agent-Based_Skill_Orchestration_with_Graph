"""Optional, explicitly authorized finite support-top contact certificate.

This module is deliberately not connected to the planner or payload guard.
A successful receipt concerns ONE named payload/support pair only. Every other
world collision and every existing robot/self guard remains mandatory. Nothing
here selects a support by proximity, changes its cuboid, or certifies stability
of an unknown center of mass or real servo tracking.
"""

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from known_target_stack import _link_transforms, load_collision_model
from robot_occupancy import _rigid
from scipy.spatial.transform import Rotation
from suction_geometry import tool_geometry

from .fixed_base_guard import _box_component

NUMERIC_GUARD_M = 1e-7
_DIGITS = frozenset("0123456789abcdef")
_FIELDS = {
    "schema", "role", "intent", "support_name", "frame", "face",
    "original_cuboid_sha256", "derived_plane_sha256", "payload_geometry_sha256",
    "policy_observation_receipt_sha256", "max_normal_penetration_m",
    "minimum_endpoint_clearance_m", "minimum_overlap_fraction",
}


class SupportContactError(ValueError):
    """A named support contact is geometrically invalid or unproved."""

    def __init__(self, reason, **details):
        self.evidence = {"passed": False, "eligible": False, "reason": reason, **details}
        super().__init__("Named support contact rejected: " + reason)


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _digest(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= _DIGITS


def _validate_contact(contact, expected_receipt):
    if not isinstance(contact, dict) or set(contact) != _FIELDS:
        raise ValueError("Exact named support contact fields required")
    if (contact["schema"] != "named_payload_support_top_contact_v1"
            or contact["frame"] != "h1_robot_base" or contact["face"] != "+Z"
            or (contact["role"], contact["intent"]) not in {
                ("source_lift", "separate"), ("destination_release", "approach")}
            or not isinstance(contact["support_name"], str) or not contact["support_name"]):
        raise ValueError("Explicit supported role, intent, frame and positive-Z face required")
    for key in _FIELDS:
        if key.endswith("sha256") and not _digest(contact[key]):
            raise ValueError("Valid explicit hash binding required: " + key)
    if not _digest(expected_receipt) or contact["policy_observation_receipt_sha256"] != expected_receipt:
        raise ValueError("Policy observation receipt must match independently supplied binding")
    ranges = {"max_normal_penetration_m": (0., .002),
              "minimum_endpoint_clearance_m": (.005, 1.),
              "minimum_overlap_fraction": (.95, 1.)}
    for key, (low, high) in ranges.items():
        value = contact[key]
        if (isinstance(value, (bool, str)) or not np.isscalar(value)
                or not np.isfinite(value) or not low <= value <= high):
            raise ValueError("Contact limit cannot weaken the commissioned profile: " + key)


def _cuboid(item):
    if (not isinstance(item, dict) or set(item) != {"name", "pose", "dims"}
            or not isinstance(item["name"], str) or not item["name"]):
        raise ValueError("Original named cuboid fields required")
    pose, size = np.asarray(item["pose"], float), np.asarray(item["dims"], float)
    if (pose.shape != (7,) or size.shape != (3,) or not np.isfinite(pose).all()
            or not np.isfinite(size).all() or np.any(size <= 0)
            or abs(np.linalg.norm(pose[3:])-1) > 1e-6):
        raise ValueError("Original cuboid must have finite positive dimensions and unit quaternion")
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
    transform[:3, 3] = pose[:3]
    return {"name": item["name"], "pose": pose.tolist(), "dims": size.tolist()}, transform


def _payload(payload):
    if not isinstance(payload, dict) or not {"dims", "tcp_to_center"} <= payload.keys():
        raise ValueError("Full payload dimensions and measured center relation required")
    size = np.asarray(payload["dims"], float)
    relation = _rigid(payload["tcp_to_center"])
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("Full payload dimensions must be finite and positive")
    return {"dims": size.tolist(), "tcp_to_center": relation.tolist()}


def support_contact_bindings(payload, support):
    """Derive pins only; this does not discover or authorize any contact."""
    original, transform = _cuboid(support)
    normal = transform[:3, 2]
    # Match the existing FoundationPose task eligibility; the continuous proof
    # below stays in this exact tilted support frame and does not flatten it.
    if normal[2] < .965:
        raise ValueError("Support positive-Z face exceeds the existing task tilt limit")
    top_center = transform[:3, 3] + normal * original["dims"][2]/2
    plane = {"support_name": original["name"], "frame": "h1_robot_base", "face": "+Z",
             "normal": normal.tolist(), "offset_m": float(normal @ top_center)}
    return {"original_cuboid_sha256": _hash(original),
            "derived_plane_sha256": _hash(plane),
            "payload_geometry_sha256": _hash(_payload(payload))}


def _corner_error(q, dt, acceleration, position_error, radii):
    if (radii.shape != (6,) or not np.isfinite(radii).all() or np.any(radii <= 0)
            or np.any(np.diff(radii) > 1e-12)):
        raise ValueError("Conservative corner reach radii must be positive and nonincreasing")
    # The speed bound follows from endpoint displacement plus A*dt/2;
    # both endpoint numerical errors can affect that displacement.
    speed = np.abs(np.diff(q, axis=0))/dt + 2*position_error/dt + acceleration*dt/2
    # Serial revolute-chain mixed derivatives have norm <= r[max(i,j)].
    # Nonincreasing radii make sum(V)*(r dot V) a conservative Hessian bound.
    cart_acc = float(radii @ acceleration) + speed.sum(axis=1)*(speed @ radii)
    endpoint = float(radii @ position_error) + NUMERIC_GUARD_M
    eta = endpoint + cart_acc*dt**2/8
    if not np.isfinite(eta).all():
        raise ValueError("Finite continuous Cartesian corner error required")
    return eta, endpoint, speed, cart_acc


def _clip(polygon, normal, offset):
    if not len(polygon):
        return polygon
    result = []
    previous = polygon[-1]
    prior = float(previous @ normal-offset)
    for current in polygon:
        value = float(current @ normal-offset)
        if (value <= 0) != (prior <= 0):
            denominator = prior-value
            if abs(denominator) <= 1e-18:
                return np.empty((0, 2))  # unresolved numeric geometry fails closed
            result.append(previous + prior/denominator*(current-previous))
        if value <= 0:
            result.append(current)
        previous, prior = current, value
    return np.asarray(result).reshape(-1, 2)


def _area(polygon):
    if len(polygon) < 3:
        return 0.
    return .5*abs(float(polygon[:, 0] @ np.roll(polygon[:, 1], -1)
                         - polygon[:, 1] @ np.roll(polygon[:, 0], -1)))


def _overlap_lower(polygon, delta, half_xy):
    edges = np.roll(polygon, -1, axis=0)-polygon
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths <= NUMERIC_GUARD_M) or _area(polygon) <= 1e-12:
        return 0.
    # For convex K and any convex moving footprint L within Hausdorff delta,
    # K eroded by a delta disk is contained in L. Clip that inner set to the
    # ORIGINAL finite support rectangle; never pad the support laterally.
    inner = polygon.copy()
    for point, edge, length in zip(polygon, edges, lengths, strict=True):
        outward = np.array([edge[1], -edge[0]])/length
        inner = _clip(inner, outward, float(outward @ point)-delta)
    for axis in range(2):
        for sign in (-1., 1.):
            normal = np.zeros(2)
            normal[axis] = sign
            inner = _clip(inner, normal, half_xy[axis]-NUMERIC_GUARD_M)
    # Steiner's parallel-body area bounds the unknown moving footprint above.
    upper = _area(polygon) + float(lengths.sum())*delta + np.pi*delta**2 + 1e-12
    return max(0., _area(inner)-1e-12)/upper


def _certify_corners(corners, eta, endpoint_error, *, support_half_xy, contact):
    """Geometric proof in the original support frame with its top at z=0.

    Corner order is itertools.product((-x,+x),(-y,+y),(-z,+z)).
    Only the public wrapper establishes trusted FK and error-bound provenance.
    """
    corners, eta = np.asarray(corners, float), np.asarray(eta, float)
    if (corners.ndim != 3 or corners.shape[1:] != (8, 3) or len(corners) < 2
            or eta.shape != (len(corners)-1,) or not np.isfinite(corners).all()
            or not np.isfinite(eta).all() or np.any(eta < 0)
            or not np.isfinite(endpoint_error) or endpoint_error < 0):
        raise ValueError("Finite corner path and continuous chord error required")
    bottom = corners[:, [0, 4, 6, 2]]
    top = corners[:, [1, 5, 7, 3]]
    oriented_height = (top-bottom)[:, :, 2]
    if np.any(np.minimum(oriented_height[:-1], oriented_height[1:])-2*eta[:, None] <= 0):
        raise SupportContactError("designated bottom face is not continuously below top face")
    gaps = corners[:, :, 2].min(axis=1)
    lower = np.minimum(gaps[:-1], gaps[1:])-eta
    penetration = contact["max_normal_penetration_m"]
    if np.any(lower < -penetration):
        raise SupportContactError("normal penetration exceeds explicit band",
                                  minimum_continuous_normal_gap_m=float(lower.min()))
    possible = lower <= penetration
    contact_indices = np.flatnonzero(possible)
    source = contact["role"] == "source_lift"
    touch, clear = (0, -1) if source else (-1, 0)
    if gaps[touch]+endpoint_error > penetration:
        raise SupportContactError("designated endpoint has no bounded contact")
    if gaps[clear]-endpoint_error < contact["minimum_endpoint_clearance_m"]:
        raise SupportContactError("opposite endpoint does not have required clear gap")
    expected = (np.arange(len(contact_indices)) if source else
                np.arange(len(possible)-len(contact_indices), len(possible)))
    if not len(contact_indices) or not np.array_equal(contact_indices, expected):
        raise SupportContactError("possible contact must be a source prefix or destination suffix")
    overlaps = []
    for index in contact_indices:
        pair = bottom[index:index+2]
        centers = pair[:, :, :2].mean(axis=1)
        if np.any(np.max(np.abs(centers), axis=0)+eta[index] > support_half_xy):
            raise SupportContactError("bottom center leaves the original finite support face",
                                      interval_index=int(index))
        # XY endpoint motion plus the 3D corner-chord remainder bounds projected
        # polygon Hausdorff motion at EVERY intermediate instant.
        delta = float(np.linalg.norm(pair[1, :, :2]-pair[0, :, :2], axis=1).max()+eta[index])
        overlap = _overlap_lower(pair[0, :, :2], delta, support_half_xy)
        if overlap < contact["minimum_overlap_fraction"]:
            raise SupportContactError("finite support overlap is insufficient or unproved",
                                      interval_index=int(index), overlap_fraction_lower_bound=overlap)
        overlaps.append(overlap)
    return {
        "eligible": True, "passed": True,
        "minimum_continuous_normal_gap_m": float(lower.min()),
        "minimum_overlap_fraction_lower_bound": float(min(overlaps)),
        "possible_contact_interval_indices": contact_indices.tolist(),
        "clear_endpoint_normal_gap_lower_bound_m": float(gaps[clear]-endpoint_error),
        "maximum_corner_chord_error_m": float(eta.max()),
        "full_world_collision_acceptance": False,
        "requires_other_world_and_self_checks": True,
    }


def validate_named_support_contact(positions, *, dt=1/240,
                                   max_joint_acceleration_bound_rad_s2,
                                   payload, world, contact=None,
                                   sample_position_error_bound_rad=(0.,)*6,
                                   expected_policy_observation_receipt_sha256=None):
    """Certify only the explicitly named pair, never a whole path's collisions.

    No record returns disabled/noneligible. The caller must independently bind
    the current accepted observation receipt; this pure geometry module cannot
    establish its policy authority. It must also supply a continuous (not merely
    sampled) acceleration certificate and numerical sample-position bounds.
    """
    if contact is None:
        return {"status": "disabled", "enabled": False, "eligible": False,
                "full_world_collision_acceptance": False}
    _validate_contact(contact, expected_policy_observation_receipt_sha256)
    if not isinstance(world, list) or not 1 <= len(world) <= 1024:
        raise ValueError("Bounded unchanged original world list required")
    original = [_cuboid(item)[0] for item in world]
    names = [item["name"] for item in original]
    if len(set(names)) != len(names) or names.count(contact["support_name"]) != 1:
        raise ValueError("Explicit support must occur once in the unchanged original world")
    support = original[names.index(contact["support_name"])]
    bindings = support_contact_bindings(payload, support)
    if any(contact[key] != value for key, value in bindings.items()):
        raise ValueError("Original support, derived plane or payload geometry binding mismatch")
    q = np.asarray(positions, float)
    acceleration = np.asarray(max_joint_acceleration_bound_rad_s2, float)
    error = np.asarray(sample_position_error_bound_rad, float)
    if (q.ndim != 2 or q.shape[1] != 6 or not 2 <= len(q) <= 50000
            or not np.isfinite(q).all() or not np.isscalar(dt) or not np.isfinite(dt) or dt <= 0
            or acceleration.shape != (6,) or not np.isfinite(acceleration).all()
            or np.any(acceleration < 0) or error.shape != (6,)
            or not np.isfinite(error).all() or np.any(error < 0)):
        raise ValueError("Finite six-axis path, sample error and continuous acceleration bounds required")
    model = load_collision_model()
    limits = np.array([[joint["lower"], joint["upper"]] for joint in model["joints"]])
    if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
        raise ValueError("Support contact path exceeds commissioned joint limits")
    geometry = _payload(payload)
    size = np.asarray(geometry["dims"])
    flange_to_tcp = np.eye(4)
    flange_to_tcp[2, 3] = tool_geometry()["flange_to_tcp_m"]
    moving = _box_component("payload", flange_to_tcp @ np.asarray(geometry["tcp_to_center"]),
                            [-size/2, size/2], [joint["origin"] for joint in model["joints"]])
    radii = moving["joint_motion_radii_m"]
    eta, endpoint, speed, cart_acc = _corner_error(q, float(dt), acceleration, error, radii)
    poses = _link_transforms(q, model)[-1] @ moving["collision_origin"]
    local = np.array(list(itertools.product(*zip(-size/2, size/2, strict=True))))
    corners_base = np.einsum("nij,kj->nki", poses[:, :3, :3], local)+poses[:, None, :3, 3]
    _, support_pose = _cuboid(support)
    corners_support = (corners_base-support_pose[:3, 3]) @ support_pose[:3, :3]
    corners_support[:, :, 2] -= support["dims"][2]/2
    proof = _certify_corners(corners_support, eta, endpoint,
                             support_half_xy=np.asarray(support["dims"][:2])/2, contact=contact)
    return {
        **proof, "enabled": True, "status": "eligible_named_pair_only",
        "method": "named_finite_support_top_continuous_v1", "contact": dict(contact),
        "sample_count": len(q), "sample_dt_s": float(dt),
        "positions_sha256": hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest(),
        "world_sha256": _hash(original), "original_support": support,
        "max_joint_acceleration_bound_rad_s2": acceleration.tolist(),
        "sample_position_error_bound_rad": error.tolist(), "corner_reach_radii_m": radii.tolist(),
        "maximum_joint_speed_bound_rad_s": speed.max(axis=0).tolist(),
        "maximum_corner_acceleration_bound_m_s2": float(cart_acc.max()),
        "manifest_sha256": model["manifest_sha256"], "plane_file_sha256": model["planes_sha256"],
        "model_source_sha256": model["source_sha256"],
        "guard_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "numerical_guard_m": NUMERIC_GUARD_M,
        "scope": "Named original finite cuboid only; all eight corners stay above its top minus the explicit normal band. Bottom-center containment and clipped overlap certify geometric support eligibility, not COM stability. Other world and self checks, physical settling and measured placement checks remain mandatory.",
    }
