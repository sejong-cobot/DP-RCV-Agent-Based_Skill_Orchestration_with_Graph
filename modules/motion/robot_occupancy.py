"""Reject historical inspection-column reuse occupied by calibrated current geometry.

Only commissioned URDF/CAD, measured encoders, the accepted seal transform and
observed carton dimensions enter this module. It proves no free space itself.
Local component boxes enclose the robot CAD and tool primitives; SAT checks
their current rigid transforms against entire proposed historical cell columns.
"""
import hashlib
import itertools
import json
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from suction_geometry import tool_geometry

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
MANIFEST = HERE / "fixtures/h2017_visual_component_bounds.json"
GEOMETRY_GUARD_M = .005
SAT_TOLERANCE_M = 1e-10
TCP_OFFSET_M = np.array([0., 0., .18])


def _rigid(value):
    value = np.asarray(value, float)
    if (value.shape != (4, 4) or not np.isfinite(value).all()
            or not np.allclose(value[3], [0., 0., 0., 1.], atol=1e-8)
            or not np.allclose(value[:3, :3].T @ value[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(value[:3, :3]), 1., atol=1e-6)):
        raise ValueError("Current occupancy requires a finite rigid transform")
    return value


def _origin(xyz, rpy):
    value = np.eye(4)
    value[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    value[:3, 3] = xyz
    return value


@lru_cache(maxsize=1)
def load_robot_component_model():
    """Bind CAD and URDF once per process, before admitting any history reuse."""
    raw = MANIFEST.read_bytes()
    model = json.loads(raw)
    if model.get("version") != "h2017_vendor_visual_component_boxes_v1":
        raise ValueError("Unknown robot component calibration manifest")
    for name, expected in model["source_sha256"].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Calibrated robot geometry source hash differs: {name}")
    tree = ET.parse(ROOT/model["urdf_path"]).getroot()
    joints = []
    for index in range(1, 7):
        joint = tree.find(f"joint[@name='joint_{index}']")
        origin = joint.find("origin")
        axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
        if not np.array_equal(axis, [0., 0., 1.]):
            raise ValueError("Unexpected commissioned H2017 joint axis")
        joints.append({"parent": joint.find("parent").get("link"),
                       "child": joint.find("child").get("link"),
                       "origin": _origin(np.fromstring(origin.get("xyz"), sep=" "),
                                         np.fromstring(origin.get("rpy"), sep=" ")),
                       "lower": float(joint.find("limit").get("lower")),
                       "upper": float(joint.find("limit").get("upper"))})
    expected_components = [(link.get("name"), i) for link in tree.findall("link")
                           for i, _ in enumerate(link.findall("visual"))]
    if [component["name"] for component in model["components"]] != [
            f"{link}/visual_{i}" for link, i in expected_components]:
        raise ValueError("Robot manifest omits or reorders a visual component")
    return {**model, "joints": joints, "manifest_sha256": hashlib.sha256(raw).hexdigest()}


def _component(name, transform, bounds, source, *, kind):
    transform = _rigid(transform)
    bounds = np.asarray(bounds, float)
    if (bounds.shape != (2, 3) or not np.isfinite(bounds).all()
            or np.any(bounds[1] <= bounds[0])):
        raise ValueError("Occupancy component bounds must have positive finite extents")
    center = transform[:3, :3] @ bounds.mean(0) + transform[:3, 3]
    half = (bounds[1]-bounds[0])/2 + GEOMETRY_GUARD_M
    axes = transform[:3, :3]
    radius = np.abs(axes) @ half
    return {"name": name, "kind": kind, "center_base_m": center.tolist(),
            "axes_base": axes.tolist(), "half_extents_m": half.tolist(),
            "base_bounds_m": [(center-radius).tolist(), (center+radius).tolist()],
            "local_bounds_m": bounds.tolist(), "frame_to_base": transform.tolist(),
            "geometry_guard_m": GEOMETRY_GUARD_M, "source": source}


def prepare_current_occupancy(joint_positions, payload_dimensions, tcp_to_payload):
    """Create conservative current OBBs; caller binds these inputs to its capture."""
    model = load_robot_component_model()
    q, size, relation = (np.asarray(joint_positions, float), np.asarray(payload_dimensions, float),
                         _rigid(tcp_to_payload))
    if (q.shape != (6,) or not np.isfinite(q).all()
            or size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0)
            or np.linalg.norm(relation[:3, 3]) >= .05):
        raise ValueError("Current occupancy requires measured encoders, carton dimensions and accepted attachment")
    transforms = {"base_link": np.eye(4)}
    for angle, joint in zip(q, model["joints"], strict=True):
        if not joint["lower"] <= angle <= joint["upper"]:
            raise ValueError("Measured joint lies outside commissioned URDF limits")
        rotation = np.eye(4)
        rotation[:3, :3] = Rotation.from_rotvec([0., 0., angle]).as_matrix()
        transforms[joint["child"]] = transforms[joint["parent"]] @ joint["origin"] @ rotation
    components = []
    for item in model["components"]:
        transform = transforms[item["link"]] @ _origin(item["visual_origin_xyz"], item["visual_origin_rpy"])
        components.append(_component(item["name"], transform, item["local_bounds_m"],
                                     {"mesh_path": item["mesh_path"], "sha256": item["mesh_sha256"]},
                                     kind="robot_visual_cad_box"))
    tcp = transforms[model["joints"][-1]["child"]].copy()
    tcp[:3, 3] += tcp[:3, :3] @ TCP_OFFSET_M
    geometry = tool_geometry()
    for primitive in geometry["primitives"]:
        center = np.asarray(primitive["center_tcp_m"])
        half = (np.asarray(primitive["dimensions_m"])/2 if primitive["kind"] == "box"
                else np.array([primitive["radius_m"], primitive["radius_m"], primitive["height_m"]/2]))
        components.append(_component("tool/"+primitive["name"], tcp, [center-half, center+half],
                                     {"primitive": primitive}, kind="calibrated_tool_primitive_box"))
    payload_pose = tcp @ relation
    components.append(_component("held_payload", payload_pose,
                                 [[-size[0]/2, -size[1]/2, -size[2]], [size[0]/2, size[1]/2, 0.]],
                                 {"dimensions_m": size.tolist()}, kind="accepted_sealed_payload_box"))
    return {"components": components, "evidence": {
        "method": "calibrated_current_robot_tool_payload_obb_v1",
        "joint_positions": q.tolist(), "payload_dimensions_m": size.tolist(),
        "tcp_to_payload": relation.tolist(), "tcp_pose": tcp.tolist(),
        "payload_pose": payload_pose.tolist(), "geometry_guard_m": GEOMETRY_GUARD_M,
        "sat_tolerance_m": SAT_TOLERANCE_M,
        "manifest_path": str(MANIFEST.relative_to(ROOT)), "manifest_sha256": model["manifest_sha256"],
        "model_source_sha256": model["source_sha256"],
        "tool_geometry_source_sha256": hashlib.sha256((HERE/"suction_geometry.py").read_bytes()).hexdigest(),
        "component_count": len(components),
        "assumption": "commissioned CAD/tool geometry and measured encoder/seal calibration remain valid",
        "scope": "current occupancy veto only; no free-space inference and no full-arm motion certificate"}}


def box_intersects_component(lower, upper, component):
    """15-axis separating-axis test; contact within 1e-10 m counts occupied."""
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    if (lower.shape != (3,) or upper.shape != (3,) or not np.isfinite(np.r_[lower, upper]).all()
            or np.any(upper <= lower)):
        raise ValueError("Historical cell column must have positive finite extents")
    bounds = np.asarray(component["base_bounds_m"])
    if np.any(upper < bounds[0]-SAT_TOLERANCE_M) or np.any(lower > bounds[1]+SAT_TOLERANCE_M):
        return False
    center, half = (lower+upper)/2, (upper-lower)/2
    axes, extent = np.asarray(component["axes_base"]), np.asarray(component["half_extents_m"])
    delta = np.asarray(component["center_base_m"])-center
    candidates = [*np.eye(3), *axes.T]
    candidates.extend(np.cross(a, b) for a, b in itertools.product(np.eye(3), axes.T))
    for axis in candidates:
        norm = np.linalg.norm(axis)
        if norm < 1e-12:
            continue
        axis = axis/norm
        bound = np.abs(axis) @ half + np.abs(axes.T @ axis) @ extent
        if abs(delta @ axis) > bound+SAT_TOLERANCE_M:
            return False
    return True


def check_cell_occupancy(prepared, lower_xyz, upper_xyz):
    """Forbid reuse if any current robot/tool/payload box intersects the full cell."""
    intersecting = [component["name"] for component in prepared["components"]
                    if box_intersects_component(lower_xyz, upper_xyz, component)]
    return {"clear": not intersecting, "intersecting_components": intersecting,
            "bounds_base_m": [np.asarray(lower_xyz, float).tolist(), np.asarray(upper_xyz, float).tolist()],
            "geometry_guard_m": GEOMETRY_GUARD_M, "sat_tolerance_m": SAT_TOLERANCE_M}
