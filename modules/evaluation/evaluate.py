"""Offline evaluator: simulator truth is read only after the isolated GaP run.

The policy never imports this module or sees evaluator states. Physical carton
placement is matched to the commissioned dense grid without assuming pick order.
Environment-only captures, smoke transfers and full transfers remain distinct.
"""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
from layout import (
    A0912_BASES,
    BOX_MASS_KG,
    BOX_SIZE,
    BOXES_PER_STATION,
    H2017_BASES,
    PALLET_SIZE,
    ROOM_SIZE,
    STACK_HEIGHT,
    carton_centers,
    pallet_center,
)
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

DEFAULT_LIMITS = {
    "placement_xyz_m": 0.030,
    "unmoved_source_drift_m": 0.020,
    "tilt_deg": 4.0,
    "yaw_error_deg": 5.0,
    "settled_speed_m_s": 0.050,
    "joint_velocity_ratio": 1.01,
    "initial_position_error_m": 0.002,
    "initial_orientation_error_deg": 0.5,
    "asset_dimension_error_m": 0.00002,
}


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else default


def scene_contract(result):
    """Resolve an explicit scene scope without inferring missing stations away.

    Historical runs without a scene declaration retain all three working
    stations. A debug declaration is accepted only with its exact H1 inventory,
    preserved room collision geometry and the matching recorded layout.
    Actual USD prims and carton states are checked separately below.
    """
    if not isinstance(result, dict):
        raise ValueError('Scene result must be an object')
    layout = result.get('layout', {})
    if not isinstance(layout, dict):
        raise ValueError('Scene layout must be an object')
    if 'scene_profile' not in result:
        indices = layout.get('instantiated_station_indices', [0, 1, 2])
        if (not isinstance(indices, list) or any(type(i) is not int for i in indices)
                or indices != [0, 1, 2]):
            raise ValueError('Reduced scene inventory requires an explicit scene profile')
        return {'profile': 'warehouse', 'instantiated_station_indices': [0, 1, 2],
                'idle_robot_indices': [0, 1, 2, 3], 'explicit': False}
    profile = result['scene_profile']
    if (not isinstance(profile, dict)
            or profile.get('schema') != 'warehouse_scene_profile_v1'
            or profile.get('profile') not in ('warehouse', 'h1-debug')):
        raise ValueError('Unknown or malformed scene profile')
    debug = profile['profile'] == 'h1-debug'
    stations, idle = ([0], []) if debug else ([0, 1, 2], [0, 1, 2, 3])
    for key, expected in (('instantiated_station_indices', stations), ('idle_robot_indices', idle)):
        values = profile.get(key)
        if (not isinstance(values, list) or any(type(i) is not int for i in values)
                or values != expected):
            raise ValueError(f'Scene profile {key} differs from the declared inventory')
    layout_indices = layout.get('instantiated_station_indices')
    if (not isinstance(layout_indices, list) or any(type(i) is not int for i in layout_indices)
            or layout_indices != stations):
        raise ValueError('Scene profile and layout station inventories differ')
    if (profile.get('retained_room_collision') is not True
            or profile.get('room_collision_geometry') != 'unchanged'
            or profile.get('source_cartons') != 'unchanged_for_instantiated_stations'):
        raise ValueError('Scene profile must preserve room collisions and active source cartons')
    if debug and (result.get('requested_stations') != [1]
                  or any(type(i) is not int for i in result.get('requested_stations', []))
                  or result.get('camera_topology') != 'active-pair'):
        raise ValueError('H1 debug evaluation requires station 1 and the active camera pair')
    return {'profile': profile['profile'], 'instantiated_station_indices': stations,
            'idle_robot_indices': idle, 'explicit': True}


def policy_observation_fields_allowed(policy):
    """Check declared field names, including the optional capture receipt clock.

    The host capture-completion time is recording metadata, not simulator
    object truth. Keep the original required observations and exact camera
    fields; any other field, duplicate or malformed declaration fails closed.
    This does not certify observation values or clock authenticity.
    """
    if not isinstance(policy, dict):
        return False
    fields = []
    for name in ('observation_fields', 'camera_fields'):
        values = policy.get(name)
        if (not isinstance(values, list)
                or any(not isinstance(value, str) for value in values)
                or len(values) != len(set(values))):
            return False
        fields.append(set(values))
    required = {'cameras', 'joint_positions', 'joint_velocities', 'vacuum_ok', 'timestamp_s'}
    return (fields[0] in (required, required | {'capture_wall_time_s'})
            and fields[1] == {'rgb', 'depth', 'intrinsics', 'camera_to_base'})


def recorded_pallet_center(station, name, geometry=None):
    imported = recorded_source_layout(station, geometry)
    if name == "source" and imported:
        return np.asarray(imported["source_pallet_center_world_m"],dtype=float)
    if not geometry:
        return np.asarray(pallet_center(station, name))
    base = np.asarray(geometry["h2017_bases_m"][station])
    per_station = geometry.get("pallet_centers_local_floor_m_by_station")
    local = np.asarray((per_station[station] if per_station is not None
                        else geometry["pallet_centers_local_floor_m"])[name])
    return np.r_[base[:2] + local[:2], local[2]]


def recorded_pallet_size(station, name, geometry=None):
    imported = recorded_source_layout(station, geometry)
    if name == "source" and imported:
        return np.asarray(imported["pallet_size_m"], dtype=float)
    return np.asarray((geometry or {}).get("pallet_size_m", PALLET_SIZE), dtype=float)


def recorded_carton_centers(station, name, geometry=None):
    imported = recorded_source_layout(station, geometry)
    if name == "source" and imported:
        return np.asarray([item["initial_xyz"] for item in imported["cartons"]])
    if not geometry:
        return np.asarray(carton_centers(station, name))
    center = recorded_pallet_center(station, name, geometry)
    size = geometry["carton_size_m"]
    pitch = geometry.get("carton_pitch_m", [.4, .6, size[2]])
    pallet = recorded_pallet_size(station, name, geometry)
    return np.array([[center[0] + dx, center[1] + dy, pallet[2] + size[2] * (layer + .5)]
                     for layer in range(geometry.get("carton_layers", 4))
                     for dy in (-pitch[1] / 2, pitch[1] / 2)
                     for dx in (-pitch[0] / 2, pitch[0] / 2)])


def recorded_source_layout(station, geometry=None):
    imported = (geometry or {}).get("source_layout")
    return imported if imported and imported.get("station_index") == station else None


def expected_source_count(station, geometry=None):
    imported = recorded_source_layout(station, geometry)
    return len(imported["cartons"]) if imported else BOXES_PER_STATION


def expected_source_height(station, geometry=None):
    imported = recorded_source_layout(station, geometry)
    if not imported:
        return (geometry or {}).get("stack_height_above_pallet_m", STACK_HEIGHT)
    top = max(item["initial_xyz"][2] + item["dimensions_m"][2] / 2
              for item in imported["cartons"])
    deck = (recorded_pallet_center(station, "source", geometry)[2]
            + recorded_pallet_size(station, "source", geometry)[2])
    return top - deck


def quaternion_error_deg(actual, expected):
    actual, expected = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    return float(np.degrees((Rotation.from_quat(actual[[1, 2, 3, 0]]).inv()
                             * Rotation.from_quat(expected[[1, 2, 3, 0]])).magnitude()))


def authored_carton_states(stage, station):
    """Read actual USD world transforms and local geometric extents, without Isaac."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    parent = stage.GetPrimAtPath(f"/World/Stations/H{station + 1}/Cartons")
    xforms = UsdGeom.XformCache()
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    states = []
    for prim in parent.GetChildren() if parent else []:
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        matrix = xforms.GetLocalToWorldTransform(prim)
        transform = Gf.Transform(matrix)
        quat = transform.GetRotation().GetQuat()
        # Untransformed bounds include Cube.size / mesh extents; xformOp:scale
        # alone would falsely accept a doubled Cube.size or edited mesh.
        extent = bounds.ComputeUntransformedBound(prim).ComputeAlignedBox().GetSize()
        dimensions = np.asarray(extent) * np.abs(np.asarray(transform.GetScale()))
        states.append({
            "station": station, "index": int(prim.GetName().removeprefix("Box")),
            "prim": str(prim.GetPath()), "position": list(transform.GetTranslation()),
            "quaternion": [quat.GetReal(), *quat.GetImaginary()],
            "dimensions_m": dimensions.tolist(),
            "mass_kg": UsdPhysics.MassAPI(prim).GetMassAttr().Get(),
        })
    return states


def source_pallet_parts_audit(stage, geometry):
    """Check exported translation-only pallet colliders against actual USD geometry."""
    from pxr import Usd, UsdGeom, UsdPhysics

    imported = geometry["source_layout"]
    expected = imported.get("pallet_parts_world", [])
    root_path = f"/World/Stations/H{imported['station_index'] + 1}/SourcePallet"
    root = stage.GetPrimAtPath(root_path)
    prims = list(Usd.PrimRange(root)) if root else []
    names = [item["name"] for item in expected]
    expected_paths = {f"{root_path}/{name}" for name in names}
    geometry_paths = {str(p.GetPath()) for p in prims if p.IsA(UsdGeom.Boundable)}
    collision_paths = {str(p.GetPath()) for p in prims if p.HasAPI(UsdPhysics.CollisionAPI)}
    dynamic = imported.get("pallet_physics", {}).get("body_type") == "dynamic"
    checks = {
        "export_pallet_parts_present_and_unique": bool(expected) and len(names) == len(set(names)),
        "usd_pallet_geometry_names_match_manifest": bool(root) and geometry_paths == expected_paths,
        "usd_pallet_collision_names_match_manifest": bool(root) and collision_paths == expected_paths,
        "usd_pallet_body_type_matches_export": bool(root) and bool(any(
            p.HasAPI(UsdPhysics.RigidBodyAPI)
            and UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get()
            for p in prims)) == dynamic,
    }
    xforms = UsdGeom.XformCache()
    tolerance = DEFAULT_LIMITS["asset_dimension_error_m"]
    corner_signs = np.array(list(itertools.product((-1., 1.), repeat=3)))
    box_faces = {frozenset(np.flatnonzero(corner_signs[:, axis] == side))
                 for axis in range(3) for side in (-1, 1)}
    parts = []
    for item in expected:
        path = f"{root_path}/{item['name']}"
        prim = stage.GetPrimAtPath(path)
        is_cube = bool(prim and prim.IsA(UsdGeom.Cube))
        is_mesh = bool(prim and prim.IsA(UsdGeom.Mesh))
        part_checks = {"box_geometry_exists": is_cube or is_mesh}
        actual = {"name": item["name"], "prim": path}
        if is_cube or is_mesh:
            matrix = np.asarray(xforms.GetLocalToWorldTransform(prim))
            part_checks["collision_enabled"] = bool(
                prim.HasAPI(UsdPhysics.CollisionAPI)
                and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get())
            if is_cube:
                size = UsdGeom.Cube(prim).GetSizeAttr().Get()
                axes = matrix[:3, :3] * size
                center = matrix[3, :3]
                actual.update(size_m=np.linalg.norm(axes, axis=1).tolist(),
                              center_world_m=center.tolist())
                part_checks.update(
                    dimensions_and_axes_match=bool(size > 0 and np.allclose(
                        axes, np.diag(item["size_m"]), atol=tolerance, rtol=0)),
                    center_matches=bool(np.allclose(
                        center, item["center_world_m"], atol=tolerance, rtol=0)),
                )
            else:
                # uv_cube converts scene colliders into six UV quads with 24
                # duplicated vertices. Check their actual world corners and
                # closed faces; a bounding-box-only check misses deformations.
                mesh = UsdGeom.Mesh(prim)
                points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
                valid_points = bool(points.ndim == 2 and points.shape[1] == 3
                                    and len(points) >= 8 and np.isfinite(points).all())
                part_checks.update(world_corners_match=False, six_box_faces_match=False)
                if valid_points:
                    world = points @ matrix[:3, :3] + matrix[3, :3]
                    expected_corners = (corner_signs * np.asarray(item["size_m"]) / 2
                                        + item["center_world_m"])
                    distances = np.linalg.norm(
                        world[:, None, :] - expected_corners[None, :, :], axis=2)
                    part_checks["world_corners_match"] = bool(
                        np.all(distances.min(axis=1) <= tolerance)
                        and np.all(distances.min(axis=0) <= tolerance))
                    actual.update(size_m=np.ptp(world, axis=0).tolist(),
                                  center_world_m=((world.min(axis=0) + world.max(axis=0)) / 2).tolist())
                    counts = list(mesh.GetFaceVertexCountsAttr().Get() or [])
                    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=int)
                    if (counts == [4] * 6 and indices.shape == (24,)
                            and np.all(indices >= 0) and np.all(indices < len(points))):
                        corner_ids = distances.argmin(axis=1)
                        faces = {frozenset(corner_ids[face]) for face in indices.reshape(6, 4)}
                        part_checks["six_box_faces_match"] = faces == box_faces
                part_checks["unsubdivided_without_holes"] = bool(
                    mesh.GetSubdivisionSchemeAttr().Get() == "none"
                    and not mesh.GetHoleIndicesAttr().Get())
                part_checks["convex_hull_collision"] = bool(
                    prim.HasAPI(UsdPhysics.MeshCollisionAPI)
                    and UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == "convexHull")
        actual["checks"] = part_checks
        actual["pass"] = all(part_checks.values())
        parts.append(actual)
    checks["usd_pallet_parts_match_export"] = bool(parts) and all(p["pass"] for p in parts)
    return {"pass": all(checks.values()), "checks": checks, "parts": parts,
            "expected_parts": len(expected), "geometry_tolerance_m": tolerance}


def source_layout_audit(geometry, settled, authored, pallet_parts_audit=None):
    """Compare the imported manifest independently with USD and settled physics."""
    imported = geometry["source_layout"]
    expected = imported["cartons"]
    station = imported["station_index"]
    expected_pallet = (recorded_pallet_size(station, "source", geometry)
                       if imported.get("transform_mode") == "translation_only"
                       else geometry["pallet_size_m"])
    expected_by_id = {item["index"]: item for item in expected}
    catalog_mode = imported.get("source_contract") == "web_catalog"
    checks = {
        "imported_source_station_is_h1": station == 0,
        "source_count_and_unique_indices": (1 if catalog_mode else 3) <= len(expected) <= (200 if catalog_mode else 16)
        and len(expected_by_id) == len(expected) == imported["carton_count"]
        and set(expected_by_id) == set(range(len(expected))),
        "known_carton_dimensions_and_mass": catalog_mode or all(
            np.allclose(item["dimensions_m"], BOX_SIZE, atol=2e-5, rtol=0)
            and math.isclose(item["mass_kg"], BOX_MASS_KG, abs_tol=1e-6)
            for item in expected),
        "source_pallet_matches_recorded_geometry": bool(
            np.allclose(imported["pallet_size_m"], expected_pallet, atol=2e-5, rtol=0)
            and np.allclose(imported["source_pallet_center_world_m"],
                            recorded_pallet_center(station, "source", geometry), atol=2e-5, rtol=0)),
        "source_top_matches_carton_poses": math.isclose(
            imported["max_top_world_z_m"],
            max((item["initial_xyz"][2] + item["dimensions_m"][2] / 2
                 for item in expected), default=math.inf), abs_tol=2e-5),
    }
    if catalog_mode:
        try:
            raw = Path(imported["source_file"]).read_bytes()
            source = json.loads(raw)
            translation = np.asarray(imported["rigid_mapping"]["translation_world_m"])
            checks["source_manifest_matches_original_export"] = bool(
                hashlib.sha256(raw).hexdigest() == imported["source_sha256"]
                and len(source["boxes"]) == len(expected)
                and all(a["id"] == b["source_id"] and a["sku"] == b["sku"]
                        and np.allclose(a["size_m"], b["dimensions_m"], atol=1e-9, rtol=0)
                        and a["mass_kg"] == b["mass_kg"]
                        and a["physics"] == b["physics"]
                        and np.allclose(np.asarray(a["position_m"]) + translation,
                                        b["initial_xyz"], atol=1e-9, rtol=0)
                        and np.allclose([a["orientation_xyzw"][i] for i in (3,0,1,2)],
                                        b["initial_quaternion_wxyz"], atol=1e-9, rtol=0)
                        for a,b in zip(source["boxes"], expected, strict=True)))
        except (OSError, ValueError, KeyError, TypeError):
            checks["source_manifest_matches_original_export"] = False
    if imported.get("transform_mode") == "translation_only":
        checks["source_pallet_parts_match_export"] = bool(
            pallet_parts_audit and pallet_parts_audit.get("pass") is True)
    errors = {}
    for name, records in (("usd", authored), ("settled", settled)):
        records = [item for item in records if item["station"] == station]
        by_id = {item["index"]: item for item in records}
        checks[f"{name}_source_ids_match_manifest"] = bool(
            len(records) == len(by_id) == len(expected)
            and set(by_id) == set(expected_by_id))
        position_errors, rotation_errors = [], []
        for index, item in by_id.items():
            if index not in expected_by_id:
                continue
            reference = expected_by_id[index]
            position_errors.append(float(np.linalg.norm(
                np.asarray(item["position"]) - reference["initial_xyz"])))
            rotation_errors.append(quaternion_error_deg(
                item["quaternion"], reference["initial_quaternion_wxyz"]))
        checks[f"{name}_source_positions_match_manifest"] = bool(position_errors) and all(
            math.isfinite(error) and error < DEFAULT_LIMITS["initial_position_error_m"]
            for error in position_errors)
        checks[f"{name}_source_orientations_match_manifest"] = bool(rotation_errors) and all(
            math.isfinite(error) and error < DEFAULT_LIMITS["initial_orientation_error_deg"]
            for error in rotation_errors)
        checks[f"{name}_source_dimensions_match_manifest"] = bool(records) and all(
            item["index"] in expected_by_id and np.allclose(
                item["dimensions_m"], expected_by_id[item["index"]]["dimensions_m"],
                atol=DEFAULT_LIMITS["asset_dimension_error_m"], rtol=0)
            for item in records)
        if name == "usd":
            checks["usd_source_mass_matches_manifest"] = bool(records) and all(
                item["index"] in expected_by_id and item.get("mass_kg") is not None
                and math.isclose(item["mass_kg"], expected_by_id[item["index"]]["mass_kg"],
                                 abs_tol=1e-6) for item in records)
        errors[name] = {
            "max_position_error_m": max(position_errors) if position_errors and all(
                math.isfinite(error) for error in position_errors) else None,
            "max_orientation_error_deg": max(rotation_errors) if rotation_errors and all(
                math.isfinite(error) for error in rotation_errors) else None,
        }
    return {"pass": all(checks.values()), "checks": checks, "errors": errors,
            "pallet_parts": pallet_parts_audit,
            "expected_cartons": len(expected),
            "expected_load_height_m": expected_source_height(station, geometry)}


def camera_installation_audit(stage, xforms, result, metadata):
    """Inspect allocated native cameras; physical placement criteria are separate."""
    from pxr import UsdGeom

    native = [prim for prim in stage.Traverse() if prim.IsA(UsdGeom.Camera)]
    paths = [str(prim.GetPath()) for prim in native]
    cameras = [{"prim": str(prim.GetPath()),
                "optical_position_world_m": list(xforms.GetLocalToWorldTransform(prim).ExtractTranslation())}
               for prim in native if str(prim.GetPath()).startswith("/World/Sensors/")
               and "/camera/camera_sensor" in str(prim.GetPath())]
    projectors = [path for path in paths if path.startswith("/World/Sensors/")
                  and "/projector/camera_sensor" in path]
    observers = [path for path in paths if not path.startswith("/World/Sensors/")]
    topology = result.get("camera_topology", "all")
    active_pair = topology == "active-pair"
    expected = 2 if active_pair else 6
    height = float(result.get("camera_height_m", 3.0))
    coverage = [view["installation_coverage"] for rig in metadata
                for view in rig.get("cameras", {}).values()]
    checks = {
        ("two_zivid_optical_centres_at_requested_height" if active_pair else
         "six_zivid_optical_centres_at_requested_height"): bool(
            len(cameras) == expected and math.isfinite(height)
            and all(abs(camera["optical_position_world_m"][2] - height) < 2e-5 for camera in cameras)),
        "camera_and_projector_cover_required_observation_envelopes": bool(
            len(coverage) == expected and all(item.get(key) for item in coverage for key in (
                "all_corners_in_camera", "all_corners_in_projector", "all_corners_in_recommended_range"))),
    }
    if topology not in ("all", "active-pair"):
        checks["declared_camera_topology_valid"] = False
    if active_pair:
        selected = result.get("requested_stations", [])
        valid_station = len(selected) == 1 and type(selected[0]) is int and selected[0] in (1, 2, 3)
        expected_paths = {f"/World/Sensors/h{selected[0]}/{view}/{kind}/camera_sensor"
                          for view in ("source", "target") for kind in ("camera", "projector")} if valid_station else set()
        checks["only_active_station_two_zivid_devices_and_four_native_products"] = bool(
            valid_station and len(paths) == 4 and set(paths) == expected_paths)
        checks["no_observer_camera_prims"] = not observers
    return {"checks": checks, "cameras": cameras, "native_camera_paths": paths,
            "counts": {"zivid_optical_cameras": len(cameras), "zivid_projector_cameras": len(projectors),
                       "native_camera_prims": len(native), "observer_camera_prims": len(observers)}}


def environment_audit(output):
    """Inspect the delivered USD, not just the requested layout configuration."""
    from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils

    output = Path(output)
    path = output / "ready.usdc"
    result = read_json(output / "result.json", {})
    contract = scene_contract(result)
    station_indices = contract['instantiated_station_indices']
    recorded_layout = result.get("layout", {})
    initial = read_json(output / "ready_evaluator.json", [])
    recorded_carton_size = recorded_layout.get(
        "carton_size_m", initial[0].get("dimensions_m") if initial else None
    )
    checks = {}
    if not path.is_file():
        return {"pass": False, "checks": {"ready_asset_exists": False}, "error": str(path)}
    stage = Usd.Stage.Open(str(path))
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render], False, True,
    )
    xforms = UsdGeom.XformCache()

    def bbox(prim_path):
        prim = stage.GetPrimAtPath(prim_path)
        if not prim:
            raise ValueError(f"Missing scene prim {prim_path}")
        bounds = cache.ComputeWorldBound(prim).ComputeAlignedBox()
        return np.array(bounds.GetMin()), np.array(bounds.GetMax())

    h_roots = [stage.GetPrimAtPath(f"/World/Stations/H{i}/Robot") for i in range(1, 4)]
    a_roots = [stage.GetPrimAtPath(f"/World/IdleRobots/A{i}") for i in range(1, 5)]
    counts = {"h2017": sum(bool(p) for p in h_roots), "a0912": sum(bool(p) for p in a_roots)}
    inventory_key = ('one_h2017_no_idle_robots' if contract['profile'] == 'h1-debug'
                     else 'three_h2017_four_a0912')
    checks[inventory_key] = counts == {
        'h2017': len(station_indices), 'a0912': len(contract['idle_robot_indices'])}
    if contract['explicit']:
        stations_root = stage.GetPrimAtPath('/World/Stations')
        actual_stations = {p.GetName() for p in stations_root.GetChildren()} if stations_root else set()
        checks['station_prim_inventory_matches_scene_profile'] = (
            actual_stations == {f'H{i + 1}' for i in station_indices})
    if contract['profile'] == 'h1-debug':
        idle_root = stage.GetPrimAtPath('/World/IdleRobots')
        checks['no_idle_robot_scene_children'] = not idle_root or not list(idle_root.GetChildren())
        marks = [p for p in stage.Traverse()
                 if p.GetName().startswith('Mark') and '/Envelope' in str(p.GetPath())]
        checks['no_debug_workspace_marks'] = not marks
        counts['workspace_marks'] = len(marks)
    checks["metre_stage"] = math.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1.0)
    robot_details = []
    for model, roots, expected in (
        ("H2017", h_roots, recorded_layout.get("h2017_bases_m", H2017_BASES)),
        ("A0912", a_roots, recorded_layout.get("a0912_bases_m", A0912_BASES)),
    ):
        for i, (prim, base) in enumerate(zip(roots, expected, strict=True)):
            if not prim:
                continue
            descendants = list(Usd.PrimRange(prim))
            revolute = sum(p.IsA(UsdPhysics.RevoluteJoint) for p in descendants)
            rigid = sum(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in descendants)
            body = [p for p in descendants if p.GetName() == "base_link"]
            actual_base = list(xforms.GetLocalToWorldTransform(prim).ExtractTranslation())
            expected_state = (
                revolute == 6 and rigid >= 7 if model == "H2017" else revolute == rigid == 0
            )
            checks[f"{model}_{i + 1}_state_and_base"] = bool(
                expected_state and body and np.allclose(actual_base, base, atol=2e-5)
            )
            robot_details.append(
                {
                    "model": model,
                    "index": i + 1,
                    "base_xyz_m": actual_base,
                    "revolute_joints": revolute,
                    "rigid_bodies": rigid,
                }
            )
    west, east = bbox("/World/Room/West"), bbox("/World/Room/East")
    north, south = bbox("/World/Room/North"), bbox("/World/Room/SouthLeft")
    floor, ceiling = bbox("/World/Room/Floor"), bbox("/World/Room/Ceiling")
    inner = [east[0][0] - west[1][0], north[0][1] - south[1][1], ceiling[0][2] - floor[1][2]]
    checks["clear_room_6x12x3_5_m"] = bool(np.allclose(inner, ROOM_SIZE, atol=2e-5))
    if contract['profile'] == 'h1-debug':
        # Invisible walls remain physical boundaries. Check their saved USD
        # geometry and collision state, not the metadata's assertion alone.
        room_parts = [
            ('Floor', [6.30, 12.30, .15], [3., 6., -.075]),
            ('West', [.15, 12.30, 3.5], [-.075, 6., 1.75]),
            ('East', [.15, 12.30, 3.5], [6.075, 6., 1.75]),
            ('North', [6., .15, 3.5], [3., 12.075, 1.75]),
            ('SouthLeft', [3.85, .15, 3.5], [1.925, -.075, 1.75]),
            ('SouthRight', [.75, .15, 3.5], [5.625, -.075, 1.75]),
            ('DoorHeader', [1.4, .15, 1.15], [4.55, -.075, 2.925]),
            ('Ceiling', [6.30, 12.30, .10], [3., 6., 3.55]),
            ('Door', [1.36, .045, 2.32], [4.55, -.025, 1.16]),
            *[(f'Controller{i}', [.34, .50, .70], [.19, y, .55])
              for i, y in enumerate((3.55, 7.15, 10.75))],
        ]
        for name, dimensions, center in room_parts:
            path_name = f'/World/Room/{name}'
            prim = stage.GetPrimAtPath(path_name)
            lo, hi = bbox(path_name)
            checks[f'debug_retains_{name.lower()}_collision_geometry'] = bool(
                prim.HasAPI(UsdPhysics.CollisionAPI)
                and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False
                and np.allclose(hi - lo, dimensions, atol=2e-5, rtol=0)
                and np.allclose((lo + hi) / 2, center, atol=2e-5, rtol=0))
    pallets = []
    cartons = []
    source_audit = None
    for station in [i + 1 for i in station_indices]:
        for role in ("Source", "Target"):
            name = "source" if role == "Source" else "destination"
            expected_pallet = recorded_pallet_size(station - 1, name, recorded_layout)
            prim = f"/World/Stations/H{station}/{role}Pallet"
            lo, hi = bbox(prim)
            dims = hi - lo
            checks[f"h{station}_{role.lower()}_pallet_dimensions"] = bool(
                np.allclose(dims, expected_pallet, atol=2e-5)
            )
            expected_center = recorded_pallet_center(
                station - 1, name, recorded_layout
            )
            checks[f"h{station}_{role.lower()}_pallet_position"] = bool(
                np.allclose((lo[:2] + hi[:2]) / 2, expected_center[:2], atol=2e-5)
                and abs(lo[2] - expected_center[2]) < 2e-5
            )
            pallets.append({"prim": prim, "size_m": dims.tolist(), "deck_z_m": float(hi[2])})
        parent = stage.GetPrimAtPath(f"/World/Stations/H{station}/Cartons")
        local = (
            [p for p in parent.GetChildren() if p.HasAPI(UsdPhysics.RigidBodyAPI)] if parent else []
        )
        cartons.extend(local)
        imported = recorded_source_layout(station - 1, recorded_layout)
        expected_dimensions = ({f"Box{x['index']:02d}": x["dimensions_m"]
                                for x in imported["cartons"]} if imported else {})
        checks[f"h{station}_carton_dimensions_match_recorded_layout"] = bool(
            recorded_carton_size
            and all(
                np.allclose(
                    p.GetAttribute("xformOp:scale").Get(), expected_dimensions.get(p.GetName(), recorded_carton_size),
                    atol=DEFAULT_LIMITS["asset_dimension_error_m"],
                )
                for p in local
            )
        )
        expected_count = expected_source_count(station - 1, recorded_layout)
        count_key = "source_carton_count_matches_layout" if imported else "16_source_cartons"
        checks[f"h{station}_{count_key}"] = len(local) == expected_count
        initial_tops = [bbox(str(p.GetPath()))[1][2] for p in local]
        height_key = "source_load_height_matches_layout" if imported else "1_2m_load_above_pallet"
        deck = (recorded_pallet_center(station - 1, "source", recorded_layout)[2]
                + recorded_pallet_size(station - 1, "source", recorded_layout)[2])
        checks[f"h{station}_{height_key}"] = bool(
            initial_tops and abs(max(initial_tops) - deck
                                - expected_source_height(station - 1, recorded_layout)) < 0.002
        )
        if imported:
            pallet_parts_audit = None
            if imported.get("transform_mode") == "translation_only":
                pallet_parts_audit = source_pallet_parts_audit(stage, recorded_layout)
                checks[f"h{station}_source_pallet_parts_match_export"] = pallet_parts_audit["pass"]
            source_audit = source_layout_audit(
                recorded_layout, initial, authored_carton_states(stage, station - 1),
                pallet_parts_audit=pallet_parts_audit)
            checks["imported_source_layout_fidelity"] = source_audit["pass"]
    counts["pallets"], counts["cartons"] = len(pallets), len(cartons)
    expected_total = sum(expected_source_count(station, recorded_layout) for station in station_indices)
    total_key = ("total_cartons_match_source_layout" if source_audit else
                 "total_cartons_match_scene_profile" if contract['profile'] == 'h1-debug' else "48_cartons")
    checks[total_key] = len(cartons) == expected_total
    camera_audit = camera_installation_audit(stage, xforms, read_json(output / "result.json", {}),
                                           read_json(output / "zivid_metadata.json", []))
    cameras = camera_audit["cameras"]
    counts.update(camera_audit["counts"])
    checks.update(camera_audit["checks"])
    casing_colliders = [
        str(prim.GetPath())
        for prim in stage.Traverse()
        if str(prim.GetPath()).startswith("/World/Sensors/")
        and prim.GetName() == "Casing"
        and prim.HasAPI(UsdPhysics.CollisionAPI)
    ]
    counts["zivid_casing_collision_shapes"] = len(casing_colliders)
    layers, assets, missing = UsdUtils.ComputeAllDependencies(str(path))
    unresolved = []
    for prim in stage.Traverse():
        for relationship in prim.GetRelationships():
            for target in relationship.GetTargets():
                if not stage.GetObjectAtPath(target):
                    unresolved.append(str(target))
    checks["flattened_and_resolvable_dependencies"] = (
        len(layers) == 1 and not missing and not unresolved
    )
    checks["portable_relative_assets"] = all(Path(str(asset)).is_file() for asset in assets)
    absolute_attrs = []
    from pxr import Sdf

    for prim in stage.Traverse():
        for attr in prim.GetAttributes():
            value = attr.Get()
            if isinstance(value, Sdf.AssetPath) and Path(value.path).is_absolute():
                absolute_attrs.append(str(attr.GetPath()))
    checks["no_absolute_asset_references"] = not absolute_attrs
    initial_errors = [
        float(np.linalg.norm(np.asarray(item["position"]) - item["initial_xyz"]))
        for item in initial
    ]
    initial_key = ("initial_cartons_settled_at_recorded_source_layout" if source_audit
                   else "initial_cartons_settled_at_dense_source_grid")
    checks[initial_key] = (
        len(initial) == expected_total and max(initial_errors, default=math.inf) < 0.002
    )
    if contract['explicit']:
        checks['initial_carton_states_match_scene_station_inventory'] = all(
            type(item.get('station')) is int and item['station'] in station_indices for item in initial)
    checks["evaluator_dimensions_match_recorded_layout"] = bool(
        recorded_carton_size
        and initial
        and all(np.allclose(item["dimensions_m"],
                            next((x["dimensions_m"] for x in
                                  (recorded_source_layout(item["station"], recorded_layout) or {}).get("cartons", [])
                                  if x["index"] == item["index"]), recorded_carton_size),
                            atol=2e-5) for item in initial)
    )
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "counts": counts,
        "expected_total_cartons": expected_total,
        "scene_contract": contract,
        "source_layout": source_audit,
        "room_clear_dimensions_m": inner,
        "robots": robot_details,
        "pallets": pallets,
        "recorded_carton_size_m": recorded_carton_size,
        "recorded_plan_area_coverage_ratio": (
            4 * recorded_carton_size[0] * recorded_carton_size[1] / (PALLET_SIZE[0] * PALLET_SIZE[1])
            if recorded_carton_size else None
        ),
        "zivid_cameras": cameras,
        "native_camera_paths": camera_audit["native_camera_paths"],
        "zivid_casing_colliders": casing_colliders,
        "camera_coverage_excludes_occlusion": True,
        "initial_max_position_error_m": max(initial_errors, default=None),
        "usd_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "external_texture_count": len(assets),
        "missing_dependencies": missing,
        "unresolved_relationship_targets": unresolved,
        "absolute_asset_attributes": absolute_attrs,
    }


def orientation_errors(quaternion, reference_quaternion=None):
    q = np.asarray(quaternion, dtype=float)
    matrix = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
    tilt = float(np.degrees(np.arccos(np.clip(matrix[2, 2], -1, 1))))
    yaw = float(np.arctan2(matrix[1, 0], matrix[0, 0]))
    if reference_quaternion is not None:
        reference = np.asarray(reference_quaternion, dtype=float)
        ref_matrix = Rotation.from_quat(reference[[1, 2, 3, 0]]).as_matrix()
        yaw -= float(np.arctan2(ref_matrix[1, 0], ref_matrix[0, 0]))
    symmetric_yaw = abs((yaw + np.pi / 2) % np.pi - np.pi / 2)
    return tilt, float(np.degrees(symmetric_yaw))


def evaluate_station(station, state, policy, requested_count, limits, geometry=None):
    if (recorded_source_layout(station, geometry) or {}).get("source_contract") == "web_catalog":
        from evaluate_online_placement import evaluate_online_station
        return evaluate_online_station(station, state, policy, requested_count, limits, geometry)
    objects = [item for item in state if item["station"] == station]
    imported = recorded_source_layout(station, geometry)
    expected_count = expected_source_count(station, geometry)
    expected_by_id = {item["index"]: item for item in imported["cartons"]} if imported else {}
    source, placed, other = [], [], []
    for item in objects:
        xy = np.asarray(item["position"][:2])
        if np.all(
            np.abs(xy - recorded_pallet_center(station, "source", geometry)[:2])
            <= recorded_pallet_size(station, "source", geometry)[:2] / 2 + 0.03
        ):
            source.append(item)
        elif np.all(
            np.abs(xy - recorded_pallet_center(station, "destination", geometry)[:2])
            <= recorded_pallet_size(station, "destination", geometry)[:2] / 2 + 0.03
        ):
            placed.append(item)
        else:
            other.append(item)
    target_slots = recorded_carton_centers(station, "destination", geometry)
    assignments = []
    if placed:
        positions = np.asarray([item["position"] for item in placed])
        costs = np.linalg.norm(positions[:, None, :] - target_slots[None, :, :], axis=2)
        rows, columns = linear_sum_assignment(costs)
        for row, column in zip(rows, columns, strict=True):
            delta = positions[row] - target_slots[column]
            tilt, yaw = orientation_errors(placed[row]["quaternion"])
            assignments.append(
                {
                    "object_index": placed[row]["index"],
                    "slot_index": int(column),
                    "expected_xyz": target_slots[column].tolist(),
                    "actual_xyz": positions[row].tolist(),
                    "error_xyz_m": float(np.linalg.norm(delta)),
                    "error_xy_m": float(np.linalg.norm(delta[:2])),
                    "error_z_m": float(abs(delta[2])),
                    "tilt_deg": tilt,
                    "yaw_error_deg_mod180": yaw,
                }
            )
    occupied = {item["slot_index"] for item in assignments}
    support_complete = all(index < 4 or index - 4 in occupied for index in occupied)
    source_errors = [
        {
            "object_index": item["index"],
            "drift_m": float(np.linalg.norm(np.asarray(item["position"])
                                            - expected_by_id.get(item["index"], item)["initial_xyz"])),
        }
        for item in source
    ]
    source_ids = {id(item) for item in source}
    orientation = [orientation_errors(
        item["quaternion"],
        expected_by_id.get(item["index"], item).get("initial_quaternion_wxyz", [1, 0, 0, 0])
        if id(item) in source_ids else None) for item in objects]
    events = policy.get("events", []) if policy else []
    checks = {
        "all_source_objects_accounted_for" if imported else "all_16_objects_accounted_for":
        len(objects) == expected_count and len({item["index"] for item in objects}) == expected_count
        and (not imported or {item["index"] for item in objects} == set(expected_by_id)),
        "no_cartons_outside_assigned_pallets": not other,
        "one_object_per_destination_slot": len(assignments) == len(placed),
        "destination_pattern_within_tolerance": max(
            (v["error_xyz_m"] for v in assignments), default=0.0
        )
        <= limits["placement_xyz_m"],
        "destination_layers_have_support": support_complete,
        "remaining_source_cartons_not_displaced": max(
            (v["drift_m"] for v in source_errors), default=0.0
        )
        <= limits["unmoved_source_drift_m"],
        "cartons_upright": max((v[0] for v in orientation), default=math.inf) <= limits["tilt_deg"],
        "carton_yaw_aligned_mod180": max((v[1] for v in orientation), default=math.inf)
        <= limits["yaw_error_deg"],
        "cartons_settled": max((item["speed_m_s"] for item in objects), default=math.inf)
        <= limits["settled_speed_m_s"],
    }
    if requested_count:
        checks.update(
            {
                "policy_reported_success": bool(policy and policy.get("success")),
                "physical_transfer_count_matches_request": len(placed) == requested_count,
                "policy_verified_event_count_matches_request": len(events) == requested_count
                and all(v.get("success") for v in events),
                "policy_only_allowed_observation_fields": policy_observation_fields_allowed(policy),
                "policy_imported_no_simulator_modules": bool(
                    policy and not policy.get("simulator_modules_loaded", ["missing report"])
                ),
                "full_complete_claim_consistent": bool(
                    policy and bool(policy.get("full_pallet_complete")) == (requested_count == expected_count)
                ),
            }
        )
    else:
        checks["inactive_station_unchanged"] = not placed and len(source) == expected_count
    return {
        "station": station + 1,
        "pass": all(checks.values()),
        "checks": checks,
        "requested_transfers": requested_count,
        "expected_source_carton_count": expected_count,
        "expected_source_load_height_m": expected_source_height(station, geometry),
        "physically_on_destination": len(placed),
        "remaining_on_source": len(source),
        "outside_assigned_pallets": len(other),
        "policy_verified_transfers": len(events),
        "policy_error": policy.get("error") if policy else None,
        "max_destination_error_m": max((v["error_xyz_m"] for v in assignments), default=None),
        "max_source_drift_m": max((v["drift_m"] for v in source_errors), default=None),
        "max_tilt_deg": max((v[0] for v in orientation), default=None),
        "max_yaw_error_deg_mod180": max((v[1] for v in orientation), default=None),
        "max_speed_m_s": max((v["speed_m_s"] for v in objects), default=None),
        "destination_assignments": assignments,
        "remaining_source_drift": source_errors,
        "physical_full_pallet_complete": len(placed) == expected_count
        and not source
        and not other
        and all(checks.values()),
    }


def evaluate(output, limits=None):
    output = Path(output)
    limits = DEFAULT_LIMITS if limits is None else {**DEFAULT_LIMITS, **limits}
    result = read_json(output / "result.json", {})
    contract = scene_contract(result)
    station_indices = contract['instantiated_station_indices']
    try:
        environment = environment_audit(output)
    except Exception as exc:
        environment = {
            "pass": False,
            "checks": {"ready_asset_inspectable": False},
            "error": f"{type(exc).__name__}: {exc}",
        }
    policies = {
        station: read_json(output / f"h{station + 1}/policy_result.json") for station in range(3)
    }
    environment_only = bool(
        result.get("success") and not result.get("station_results") and not any(policies.values())
    )
    requested = set(result.get("requested_stations", [])) if not environment_only else set()
    state = result.get("final_evaluator_state", [])
    stations = [
        evaluate_station(
            station,
            state,
            policies[station],
            int(result.get("transfers_per_station", 0)) if station + 1 in requested else 0,
            limits,
            result.get("layout"),
        )
        for station in station_indices
    ]
    contacts = result.get("unexpected_contacts", [])
    velocity = result.get("max_joint_velocity_ratio")
    source_counts = {station + 1: expected_source_count(station, result.get("layout"))
                     for station in station_indices}
    global_checks = {
        "run_reported_success": bool(result.get("success")),
        "requested_station_selection_valid": environment_only
        or bool(requested)
        and requested <= {i + 1 for i in station_indices}
        and len(requested) == len(result.get("requested_stations", [])),
        "requested_transfer_count_valid": environment_only
        or bool(requested) and all(
            1 <= result.get("transfers_per_station", 0) <= source_counts.get(station, 0)
            for station in requested),
        "environment_passed": environment["pass"],
        "all_station_physical_checks_passed": all(station["pass"] for station in stations),
        "no_unexpected_robot_contacts": "unexpected_contacts" in result and not contacts,
        "joint_speeds_within_limits": bool(
            velocity is not None
            and np.isfinite(velocity)
            and velocity <= limits["joint_velocity_ratio"]
        ),
    }
    if contract['explicit']:
        global_checks['final_carton_states_match_scene_station_inventory'] = all(
            isinstance(item, dict) and type(item.get('station')) is int
            and item['station'] in station_indices for item in state)
        global_checks['no_policy_result_from_absent_station'] = all(
            policy is None for station, policy in policies.items() if station not in station_indices)
    if result.get('runtime_verification') == 'none':
        global_checks['no_unexpected_robot_contacts'] = None
    settling_required = bool(result.get("settling_audit_required"))
    settling_audits = result.get("settling_audits", [])
    lifecycle_required = bool(result.get("process_lifecycle_required"))
    process_status = read_json(output / "process_status.json")
    sensor_barrier_required = bool(result.get("sensor_capture_barrier"))
    sensor_barrier_audit = read_json(output / "sensor_capture_barrier_audit.json")
    if sensor_barrier_required:
        audit = sensor_barrier_audit if isinstance(sensor_barrier_audit, dict) else {}
        expected_inputs = ("result.json", "sensor_captures.jsonl")
        source_matches = all(
            (output / name).is_file()
            and audit.get("input_sha256", {}).get(name)
            == hashlib.sha256((output / name).read_bytes()).hexdigest()
            for name in expected_inputs
        )
        global_checks["required_native_capture_barriers_passed"] = bool(
            audit.get("passed") is True
            and audit.get("checks")
            and all(v is True for v in audit["checks"].values())
            and audit.get("accepted_captures", 0) > 0
            and audit.get("native_products_checked") == 4 * audit["accepted_captures"]
            and audit.get("capture_timeout_count") == 0
            and source_matches
        )
    if lifecycle_required:
        global_checks["required_clean_process_exit"] = bool(
            isinstance(process_status, dict)
            and process_status.get("clean_exit") is True
            and type(process_status.get("returncode")) is int
            and process_status["returncode"] == 0
        )
    if settling_required:
        audit_stations = [a.get("station") for a in settling_audits if isinstance(a, dict)]
        global_checks["required_post_policy_settling_windows_passed"] = bool(
            len(audit_stations) == len(settling_audits) == len(requested)
            and set(audit_stations) == requested
            and all(
                a.get("passed") is True
                and a.get("checks")
                and all(v is True for v in a["checks"].values())
                for a in settling_audits
            )
        )
    passed = all(global_checks.values())
    full_requested = requested == {1, 2, 3} and all(
        result.get("transfers_per_station") == source_counts[station] for station in requested)
    full_complete = bool(
        not environment_only
        and full_requested
        and passed
        and all(s["physical_full_pallet_complete"] for s in stations)
    )
    station_full_requested = len(requested) == 1 and all(
        result.get("transfers_per_station") == source_counts[station] for station in requested)
    station_full_complete = bool(
        station_full_requested
        and passed
        and all(s["physical_full_pallet_complete"] for s in stations if s["station"] in requested)
    )
    status = (
        "environment_only"
        if environment_only and passed
        else "passed_full_shared_world"
        if full_complete
        else "passed_station_full"
        if station_full_complete
        else "passed_smoke"
        if passed and not environment_only
        else "failed"
    )
    imported = result.get("layout", {}).get("source_layout")
    source_audit = environment.get("source_layout") or {}
    source_checks = {
        "imported_source_layout_fidelity",
        "h1_source_carton_count_matches_layout",
        "h1_source_load_height_matches_layout",
        "h1_carton_dimensions_match_recorded_layout",
        "h1_source_pallet_dimensions",
        "h1_source_pallet_position",
        "h1_source_pallet_parts_match_export",
    }
    source_geometry_failed = any(
        environment.get("checks", {}).get(name) is False for name in source_checks)
    source_layout_invalid = bool(imported) and (
        source_audit.get("pass") is False or source_geometry_failed)
    source_fidelity = (source_audit.get("pass") is True and not source_geometry_failed
                       if imported else None)
    unchecked = result.get('runtime_verification') == 'none'
    scope_complete = (not contract['explicit'] or (
        global_checks['final_carton_states_match_scene_station_inventory']
        and global_checks['no_policy_result_from_absent_station']))
    offline_placement_pass = bool(not environment_only and requested and scope_complete
                                  and all(station['pass'] for station in stations))
    return {
        "status": ('commands_completed_unverified' if result.get('success') else 'command_execution_error')
        if unchecked else status,
        "failure_category": None if unchecked or passed else "layout_invalid"
        if source_layout_invalid
        else "environment_invalid" if not environment["pass"] else "gap_failure",
        "source_layout_fidelity_pass": source_fidelity,
        "acceptance_pass": None if unchecked else passed,
        "task_acceptance_pass": None if unchecked else passed and not environment_only,
        "runtime_verification": result.get('runtime_verification', 'full'),
        "scene_contract": contract,
        "offline_placement_outcome_pass": offline_placement_pass,
        "offline_placement_outcome_status": 'complete' if offline_placement_pass else 'incomplete',
        "contact_classification_performed": result.get('contact_classification_performed', True),
        "full_warehouse_transfer_complete": full_complete,
        "full_station_transfer_complete": station_full_complete,
        "requested_stations": sorted(requested),
        "transfers_per_station": result.get("transfers_per_station", 0),
        "expected_total_cartons": sum(source_counts.values()),
        "simultaneous_multi_robot_control_validated": False,
        "scope": "environment only; no GaP robot motion tested"
        if environment_only
        else "all three full pallets in one shared simulated room; sequential robot operation"
        if full_requested
        else "one full pallet in the H1 debug scene; other cells are absent"
        if station_full_requested and contract['profile'] == 'h1-debug'
        else "one full pallet in a complete seven-robot room; other station loads audited unchanged"
        if station_full_requested
        else "bounded H1 debug motion test; other cells are absent; not full warehouse completion"
        if contract['profile'] == 'h1-debug'
        else "bounded motion test; not full warehouse completion",
        "output": str(output.resolve()),
        "criteria": limits,
        "global_checks": global_checks,
        "run_error": result.get("error"),
        "environment": environment,
        "stations": stations,
        "physical_transfers": sum(s["physically_on_destination"] for s in stations),
        "policy_verified_transfers": sum(s["policy_verified_transfers"] for s in stations),
        "maximum_placement_error_m": max(
            (
                s["max_destination_error_m"]
                for s in stations
                if s["max_destination_error_m"] is not None
            ),
            default=None,
        ),
        "unexpected_robot_contact_events": len(contacts) if contacts is not None else None,
        "unclassified_robot_contact_events": len(result.get('unclassified_robot_contacts', [])),
        "contact_filter": (
            "Runtime classification disabled; native contact telemetry only"
            if result.get('runtime_verification') == 'none'
            else "cup-rim contact geometry checked against encoder/FK; other robot contacts audited"
            if "allowed_cup_rim_contacts" in result and result.get('runtime_verification') != 'none'
            else "legacy link_6/carton contact exclusion; cup-rim geometry not audited"
        ),
        "allowed_cup_rim_contacts": result.get("allowed_cup_rim_contacts"),
        "max_joint_velocity_ratio": velocity,
        "settling_audit_required": settling_required,
        "settling_audits": settling_audits,
        "process_lifecycle_required": lifecycle_required,
        "process_status": process_status,
        "sensor_capture_barrier_audit_required": sensor_barrier_required,
        "sensor_capture_barrier_audit": sensor_barrier_audit,
        "evaluation_uses_privileged_information": True,
        "evaluation_boundary": "Offline evaluation only. These USD/object states are never supplied to the GaP policy.",
        "sensor_limitations": [
            "Nominal datasheet-based Zivid profile, not factory-calibrated hardware emulation",
            "Camera/projector coverage check excludes dynamic occlusion",
        ],
        "runtime_sha256": result.get("runtime_sha256"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = evaluate(args.output)
    (args.output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "status",
                    "acceptance_pass",
                    "task_acceptance_pass",
                    "full_warehouse_transfer_complete",
                    "physical_transfers",
                    "maximum_placement_error_m",
                    "global_checks",
                )
            },
            indent=2,
        )
    )
    raise SystemExit(0 if report["acceptance_pass"] else 1)
