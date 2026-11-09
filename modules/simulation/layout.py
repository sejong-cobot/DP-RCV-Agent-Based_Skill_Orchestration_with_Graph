"""Deterministic room geometry and commissioning recipe, in metres.

Pallet coordinates use each station's floor frame: its XY origin is the H2017
base centre, but Z=0 remains the room floor. Robot kinematics use the elevated
mount frame, hence subtract H2017_BASE_Z from all world/floor-frame TCP heights.
This module describes scene construction and coarse commissioning geometry;
object dimensions and locations must not be passed to sensor-only perception.
"""

import itertools
import json
import math
from pathlib import Path

ROOM_SIZE = (6.0, 12.0, 3.5)
WALL_THICKNESS = 0.15
PALLET_SIZE = (0.8, 1.2, 0.144)
PALLET_STANDARD = "ISO 6780:2003 footprint; EPAL 1 nominal geometry"
BOX_SIZE = (0.390, 0.590, 0.300)
BOX_PITCH = (0.400, 0.600, 0.300)
STACK_LAYERS = 4
BOXES_PER_LAYER = 4
BOXES_PER_STATION = STACK_LAYERS * BOXES_PER_LAYER
STACK_HEIGHT = BOX_SIZE[2] * STACK_LAYERS
STACK_TOP_Z = PALLET_SIZE[2] + STACK_HEIGHT
BOX_MASS_KG = 4.0
H2017_BASE_Z = 0.85
H2017_REACH = 1.70
A0912_REACH = 1.20
PEDESTAL_SIZE = (0.35, 0.35, H2017_BASE_Z)
TCP_CLEARANCE_Z = 1.744
HOME_TCP_LOCAL = (0.50, 0.0, TCP_CLEARANCE_Z - H2017_BASE_Z)
PALLETS_LOCAL = {"source": (0.625, -0.625, 0.0), "destination": (0.625, 0.625, 0.0)}
H1_PALLET_OFFSET_XY_M = (0., 0.)
H2017_BASES = ((1.75, 1.80, H2017_BASE_Z), (1.75, 5.40, H2017_BASE_Z), (1.75, 9.00, H2017_BASE_Z))
A0912_BASES = ((4.75, 1.30, 0.0), (4.75, 4.45, 0.0), (4.75, 7.60, 0.0), (4.75, 10.75, 0.0))


def scene_profile_configuration(profile, *, camera_topology="all", camera_station_indices=None,
                                home_station_indices=None, source_layout=None, lift100=False):
    """Select authored actors without changing the H1 commissioning geometry.

    The small scene deliberately keeps the original collision room and light
    sources. Only H1 is supported: robot/contact IDs remain the existing zero-
    based indices rather than silently remapping a different station to H1.
    """
    if profile not in ("warehouse", "h1-debug"):
        raise ValueError("Unknown scene profile")
    minimal = profile == "h1-debug"
    if minimal:
        def h1_only(indices):
            return (indices is not None and len(indices) == 1
                    and type(indices[0]) is int and indices[0] == 0)

        if camera_topology != "active-pair" or not h1_only(camera_station_indices):
            raise ValueError("h1-debug requires the H1 active-pair cameras")
        if home_station_indices is not None and not h1_only(home_station_indices):
            raise ValueError("h1-debug supports only H1 initial HOME")
        if source_layout is not None and (type(source_layout.get("station_index")) is not int
                                          or source_layout["station_index"] != 0):
            raise ValueError("h1-debug requires an H1 source layout")
    return {
        "schema": "warehouse_scene_profile_v1",
        "profile": profile,
        "instantiated_station_indices": [0] if minimal else list(range(len(H2017_BASES))),
        "idle_robot_indices": [] if minimal else list(range(len(A0912_BASES))),
        "workspace_mark_count": 0 if minimal else 96 * (len(H2017_BASES) + len(A0912_BASES)),
        "retained_room_collision": True,
        "room_collision_geometry": "unchanged",
        "room_visuals": "floor_only" if minimal else "warehouse",
        "lighting": "unchanged_warehouse",
        "lift100_visual": (("dimensioned_simulation_proxy" if minimal else "manufacturer_cad")
                           if lift100 else "not_enabled"),
        "source_cartons": "unchanged_for_instantiated_stations",
        "appearance_matches_warehouse": not minimal,
        "scope": "Simulation scene selection; no H1 carton, pallet, robot or contact-physics simplification",
    }


def configure_h1_pallet_offset(offset_xy_m=(0., 0.)):
    """Set the common H1 pallet translation before importing source geometry."""
    if len(offset_xy_m) != 2 or not all(math.isfinite(v) for v in offset_xy_m):
        raise ValueError("H1 pallet offset must contain two finite coordinates")
    global H1_PALLET_OFFSET_XY_M
    H1_PALLET_OFFSET_XY_M = tuple(float(v) for v in offset_xy_m)


def station_pallets_local(station_index):
    """Return station-floor coordinates, excluding the separate source offset."""
    offset = H1_PALLET_OFFSET_XY_M if station_index == 0 else (0., 0.)
    return {name: (position[0] + offset[0], position[1] + offset[1], position[2])
            for name, position in PALLETS_LOCAL.items()}


def source_workspace_recipe(pallet_size_m, source_offset_xy_m=(0.,0.), *, station_index=0):
    """Export only the commissioned source workspace, never carton metadata."""
    if len(pallet_size_m) != 3 or any(
        not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0
        for value in pallet_size_m
    ):
        raise ValueError("Pallet dimensions must be three finite positive lengths")
    if len(source_offset_xy_m) != 2 or not all(math.isfinite(v) for v in source_offset_xy_m):
        raise ValueError("Source offset must have two finite coordinates")
    local = station_pallets_local(station_index)["source"]
    center = [local[i] + source_offset_xy_m[i] for i in (0,1)]
    return {"source_zone_xy": [
        [center[i] - pallet_size_m[i] / 2 - 0.02 for i in (0, 1)],
        [center[i] + pallet_size_m[i] / 2 + 0.02 for i in (0, 1)],
    ]}


def pallet_center(station_index, name):
    """World XYZ of the named pallet's bottom centre."""
    base, local = H2017_BASES[station_index], station_pallets_local(station_index)[name]
    return (base[0] + local[0], base[1] + local[1], local[2])


def carton_centers(station_index, name="source"):
    """Scene/evaluator construction only: bottom-to-top packed carton centres."""
    center = pallet_center(station_index, name)
    return [
        (center[0] + dx, center[1] + dy, PALLET_SIZE[2] + BOX_SIZE[2] * (layer + 0.5))
        for layer in range(STACK_LAYERS)
        for dy in (-BOX_PITCH[1] / 2, BOX_PITCH[1] / 2)
        for dx in (-BOX_PITCH[0] / 2, BOX_PITCH[0] / 2)
    ]


def pallet_parts():
    """EPAL-style 11 boards and 9 blocks, with a 144 mm top deck.

    Return (name, size_xyz, local_center_xyz). Nominal outer dimensions match
    the published EPAL drawing; this is a simulation asset, not certification.
    The original detailed shape's edge chamfers and 78 nails are not colliders.
    """
    parts = []
    # Bottom runners are parallel to the 1.2 m side.
    for i, x in enumerate((-0.3275, 0.0, 0.3275)):
        parts.append((f"bottom_{i}", (0.145, 1.2, 0.022), (x, 0.0, 0.011)))
    for ix, x in enumerate((-0.3275, 0.0, 0.3275)):
        for iy, y in enumerate((-0.5275, 0.0, 0.5275)):
            parts.append((f"block_{ix}_{iy}", (0.145, 0.145, 0.078), (x, y, 0.061)))
    for i, y in enumerate((-0.5275, 0.0, 0.5275)):
        parts.append((f"cross_{i}", (0.8, 0.145, 0.022), (0.0, y, 0.111)))
    widths = (0.145, 0.100, 0.145, 0.100, 0.145)
    gap = (PALLET_SIZE[0] - sum(widths)) / 4
    edge = -PALLET_SIZE[0] / 2
    for i, width in enumerate(widths):
        parts.append((f"top_{i}", (width, 1.2, 0.022), (edge + width / 2, 0.0, 0.133)))
        edge += width + gap
    return parts


def geometric_audit():
    """Analytic room/nominal-workspace checks, separate from collision tests."""
    workspaces = [
        {"id": f"H2017_{i + 1}", "center": p, "radius_m": H2017_REACH}
        for i, p in enumerate(H2017_BASES)
    ] + [
        {"id": f"A0912_{i + 1}", "center": p, "radius_m": A0912_REACH}
        for i, p in enumerate(A0912_BASES)
    ]
    wall_margins = []
    for robot in workspaces:
        x, y, _ = robot["center"]
        r = robot["radius_m"]
        margin = min(x - r, ROOM_SIZE[0] - x - r, y - r, ROOM_SIZE[1] - y - r)
        wall_margins.append({"id": robot["id"], "margin_m": margin})
    pairs = []
    for a, b in itertools.combinations(workspaces, 2):
        distance = math.dist(a["center"][:2], b["center"][:2])
        gap = distance - a["radius_m"] - b["radius_m"]
        pairs.append({"a": a["id"], "b": b["id"], "gap_m": gap})
    boxes = [p for i in range(3) for p in carton_centers(i)]
    assert len(boxes) == 48
    assert math.isclose(STACK_HEIGHT, 1.2)
    assert all(item["margin_m"] >= 0 for item in wall_margins)
    assert all(item["gap_m"] > 0 for item in pairs)
    for i in range(3):
        for name in PALLETS_LOCAL:
            center = pallet_center(i, name)
            for axis in range(2):
                assert 0 <= center[axis] - PALLET_SIZE[axis] / 2
                assert center[axis] + PALLET_SIZE[axis] / 2 <= ROOM_SIZE[axis]
    return {
        "pass": True,
        "room_inside_dimensions_m": ROOM_SIZE,
        "nominal_flange_workspace_wall_margins": wall_margins,
        "nominal_flange_workspace_pair_gaps": pairs,
        "minimum_nominal_workspace_wall_margin_m": min(p["margin_m"] for p in wall_margins),
        "minimum_nominal_workspace_pair_gap_m": min(p["gap_m"] for p in pairs),
        "pallet_to_pallet_gap_m": PALLETS_LOCAL["destination"][1]
        - PALLETS_LOCAL["source"][1] - PALLET_SIZE[1],
        "pedestal_to_pallet_x_gap_m": PALLETS_LOCAL["source"][0]
        - PALLET_SIZE[0] / 2 - PEDESTAL_SIZE[0] / 2,
        "pallet_metrics_scope": "Legacy nominal unshifted 0.8 x 1.2 m pallet, 0.35 m pedestal and 16-box stack; scalar pallet/pedestal gaps and stack clearances exclude the H1 offset, imported source geometry and Lift100.",
        "source_cartons": len(boxes),
        "stack_height_above_pallet_m": STACK_HEIGHT,
        "stack_top_above_floor_m": STACK_TOP_Z,
        "plan_area_coverage_ratio": 4
        * BOX_SIZE[0]
        * BOX_SIZE[1]
        / (PALLET_SIZE[0] * PALLET_SIZE[1]),
        "carried_box_stack_clearance_m": TCP_CLEARANCE_Z - BOX_SIZE[2] - STACK_TOP_Z,
        "scope": "Nominal flange reach circles only. Tool/box sweep and robot self/world collisions require trajectory validation; these gaps are not safety-rated separation distances.",
    }


def layout():
    geometry = {
        "room_size_m": ROOM_SIZE,
        "h2017_bases_m": H2017_BASES,
        "a0912_bases_m": A0912_BASES,
        "robot_yaw_rad": 0.0,
        "pedestal_size_m": PEDESTAL_SIZE,
        "pallet_size_m": PALLET_SIZE,
        "pallet_centers_local_floor_m": PALLETS_LOCAL,
        "carton_size_m": BOX_SIZE,
        "carton_pitch_m": BOX_PITCH,
        "carton_seam_xy_m": tuple(BOX_PITCH[i] - BOX_SIZE[i] for i in range(2)),
        "carton_mass_kg": BOX_MASS_KG,
        "cartons_per_station": BOXES_PER_STATION,
        "carton_layers": STACK_LAYERS,
        "stack_height_above_pallet_m": STACK_HEIGHT,
        "tcp_clearance_world_z_m": TCP_CLEARANCE_Z,
        "home_tcp_mount_frame_m": HOME_TCP_LOCAL,
        "audit": geometric_audit(),
    }
    if any(H1_PALLET_OFFSET_XY_M):
        geometry["h1_pallet_offset_xy_m"] = H1_PALLET_OFFSET_XY_M
        geometry["pallet_centers_local_floor_m_by_station"] = [
            station_pallets_local(i) for i in range(len(H2017_BASES))]
    return geometry


def kinematics_audit():
    """CPU-only legacy nominal 16-box grid and transfer samples.

    These samples exclude the H1 offset and imported source geometry. This
    checks reach and joint limits, not self/world collision or payload dynamics.
    """
    import importlib.util

    import numpy as np
    from scipy.spatial.transform import Rotation

    path = Path(__file__).resolve().parent.parent / "isaac_h2017_palletizing/kinematics.py"
    spec = importlib.util.spec_from_file_location("warehouse_kinematics_audit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    kin = module.Kinematics()
    seed = np.array([0.0, 0.3, 1.6, 0.0, 1.2, 0.0])
    failures, residuals, limit_margins = [], [], []
    heights = sorted(
        set(np.linspace(0.444, TCP_CLEARANCE_Z, 12).tolist() + [0.444, 0.744, 1.044, 1.344])
    )
    xs = sorted({local[0] + sign * BOX_PITCH[0] / 2
                 for local in PALLETS_LOCAL.values() for sign in (-1, 1)})
    ys = sorted({local[1] + sign * BOX_PITCH[1] / 2
                 for local in PALLETS_LOCAL.values() for sign in (-1, 1)})
    targets = [
        (x, y, z - H2017_BASE_Z)
        for x, y, z in itertools.product(xs, ys, heights)
    ]
    # The between-pallet transfer travels above the complete 1.2 m load.
    targets += [
        (x, float(y), TCP_CLEARANCE_Z - H2017_BASE_Z)
        for x, y in itertools.product(xs, np.linspace(min(ys), max(ys), 13))
    ]
    targets.append(HOME_TCP_LOCAL)
    for yaw in (0.0, math.pi / 2):
        rotation = Rotation.from_euler("z", yaw).as_matrix() @ module.DOWN
        q = seed.copy()
        for position in targets:
            try:
                q = kin.solve(position, q, rotation=rotation)
                residuals.append(float(np.linalg.norm(kin.fk(q)[:3, 3] - position)))
                limit_margins.append(float(np.min(np.r_[q - kin.lower, kin.upper - q])))
            except RuntimeError as exc:
                failures.append(
                    {"position_mount_frame_m": position, "yaw_rad": yaw, "error": str(exc)}
                )
    return {
        "pass": not failures,
        "ik_samples": len(targets) * 2,
        "pallets": 2,
        "orientations_rad": [0.0, math.pi / 2],
        "maximum_tcp_error_m": max(residuals),
        "minimum_joint_limit_margin_rad": min(limit_margins),
        "failures": failures,
        "scope": "Legacy nominal unshifted 16-box station only; excludes H1 offsets and imported source geometry. URDF position/orientation reach and joint limits only; no collision or dynamics certificate.",
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-ik", action="store_true")
    args = parser.parse_args()
    result = layout()
    if args.check_ik:
        result["kinematics_audit"] = kinematics_audit()
    value = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(value)
    else:
        print(value, end="")
