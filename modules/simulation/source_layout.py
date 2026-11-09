"""Validate and rigidly map PalletStudio cartons for the simulator only.

This module is never a policy input. The original export is read without edits;
its hash, object order and object identities remain in the evaluator manifest.
The default contract accepts the commissioned 390 x 590 x 300 mm, 4 kg carton.
The opt-in web_catalog contract preserves heterogeneous exported cartons and
the original static or dynamic compound pallet, using translation only.
An explicit commissioned XY shift moves the source pallet and its camera;
it never changes relative box geometry, the target pallet, or the robot.
"""

import hashlib
import json
import math
import re
from pathlib import Path

from layout import BOX_MASS_KG, BOX_SIZE, H2017_BASES, PALLET_SIZE, pallet_center, pallet_parts

GEOMETRY_TOLERANCE_M = 1e-6
MINIMUM_BOX_SUPPORT = .90
MINIMUM_PALLET_SUPPORT = .65


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _vector(value, length, label):
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{label} must contain {length} numbers")
    return [_number(item, label) for item in value]


def _cross(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _rectangle(center, size, yaw=0.0):
    c, s = math.cos(yaw), math.sin(yaw)
    return [(center[0] + c * x - s * y, center[1] + s * x + c * y)
            for x, y in ((-size[0] / 2, -size[1] / 2), (size[0] / 2, -size[1] / 2),
                         (size[0] / 2, size[1] / 2), (-size[0] / 2, size[1] / 2))]


def _intersection(subject, clip):
    """Intersect two counterclockwise convex polygons without external geometry."""
    result = list(subject)
    for a, b in zip(clip, clip[1:] + clip[:1], strict=True):
        incoming, result = result, []
        if not incoming:
            break
        previous = incoming[-1]
        d_previous = _cross(a, b, previous)
        for current in incoming:
            d_current = _cross(a, b, current)
            if (d_current >= 0) != (d_previous >= 0):
                fraction = d_previous / (d_previous - d_current)
                result.append(tuple(previous[i] + fraction * (current[i] - previous[i])
                                    for i in (0, 1)))
            if d_current >= 0:
                result.append(current)
            previous, d_previous = current, d_current
    return result


def _area(polygon):
    return abs(sum(a[0] * b[1] - a[1] * b[0]
                   for a, b in zip(polygon, polygon[1:] + polygon[:1], strict=True))) / 2


def _convex_hull(points):
    ordered = sorted(set(points))
    if len(ordered) < 3:
        return ordered
    lower, upper = [], []
    for chain, source in ((lower, ordered), (upper, reversed(ordered))):
        for point in source:
            while len(chain) >= 2 and _cross(chain[-2], chain[-1], point) <= 0:
                chain.pop()
            chain.append(point)
    return lower[:-1] + upper[:-1]


def _contains(polygon, point):
    return len(polygon) >= 3 and all(
        _cross(a, b, point) >= -1e-10
        for a, b in zip(polygon, polygon[1:] + polygon[:1], strict=True)
    )


def _reject_constant(value):
    raise ValueError(f"Nonfinite JSON number {value}")


def _require_identity_pose(item, label):
    position = _vector(item.get("position_m", [0, 0, 0]), 3, f"{label}.position_m")
    orientation = _vector(item.get("orientation_xyzw", [0, 0, 0, 1]), 4,
                          f"{label}.orientation_xyzw")
    if any(abs(value) > 1e-10 for value in position + orientation[:3]) or abs(abs(orientation[3]) - 1) > 1e-10:
        raise ValueError(f"Only an initial identity {label} pose is supported")


def _contact_material(material, label):
    if not isinstance(material, dict):
        raise ValueError(f"Missing {label} contact material")
    for key in ("static_friction", "dynamic_friction", "restitution"):
        value = _number(material.get(key), f"{label}.{key}")
        if value < 0 or (key == "restitution" and value > 1):
            raise ValueError(f"Invalid {label}.{key}")
    if material["dynamic_friction"] > material["static_friction"]:
        raise ValueError(f"{label} material dynamic friction exceeds static friction")


def _import_pallet_parts(pallet, translation, *, catalog_mode=False):
    """Validate the original static compound, without repairing or rescaling it."""
    _require_identity_pose(pallet, "pallet")
    mass = _number(pallet.get("mass_kg"), "pallet.mass_kg")
    if mass <= 0:
        raise ValueError("pallet.mass_kg must be positive")
    physics = pallet.get("physics")
    body_types = ("static", "dynamic") if catalog_mode else ("static",)
    if not isinstance(physics, dict) or physics.get("body_type") not in body_types or physics.get("collision") != "compound_boxes":
        raise ValueError("Export pallet physics must describe static compound_boxes")
    material = physics.get("material")
    _contact_material(material, "pallet")
    for key, expected in (() if catalog_mode else (("static_friction", .65), ("dynamic_friction", .5), ("restitution", 0.0))):
        if abs(material[key] - expected) > 1e-9:
            raise ValueError(f"Export pallet material.{key} differs from supported contact physics")
    parts = pallet.get("parts")
    if not isinstance(parts, list) or not parts or (not catalog_mode and len(parts) != 19):
        raise ValueError("Export pallet must contain its 19 static box parts")
    result, names, bounds = [], set(), []
    outer_min = [-pallet["width_m"] / 2, -pallet["depth_m"] / 2, -pallet["height_m"]]
    outer_max = [pallet["width_m"] / 2, pallet["depth_m"] / 2, 0]
    for part in parts:
        if not isinstance(part, dict):
            raise ValueError("Each pallet part must be an object")
        name = part.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError("Each pallet part needs a safe USD identifier name")
        if name in names:
            raise ValueError("Pallet part names must be unique")
        names.add(name)
        size = _vector(part.get("size_m"), 3, f"pallet.{name}.size_m")
        if any(value <= 0 for value in size):
            raise ValueError("Pallet part dimensions must be positive")
        position = _vector(part.get("position_m"), 3, f"pallet.{name}.position_m")
        _require_identity_pose({"orientation_xyzw": part.get("orientation_xyzw", [0, 0, 0, 1])},
                               f"pallet part {name}")
        if "physics" in part and part["physics"] != physics:
            raise ValueError("Pallet part physics cannot override the static compound")
        lower = [position[i] - size[i] / 2 for i in range(3)]
        upper = [position[i] + size[i] / 2 for i in range(3)]
        if any(lower[i] < outer_min[i] - GEOMETRY_TOLERANCE_M or
               upper[i] > outer_max[i] + GEOMETRY_TOLERANCE_M for i in range(3)):
            raise ValueError(f"Pallet part {name} exceeds the declared pallet bounds")
        for other_lower, other_upper in bounds:
            if all(min(upper[i], other_upper[i]) - max(lower[i], other_lower[i]) >
                   GEOMETRY_TOLERANCE_M for i in range(3)):
                raise ValueError("Pallet parts overlap in volume")
        bounds.append((lower, upper))
        result.append({"name": name, "size_m": size, "original_position_m": position,
                       "center_world_m": [translation[i] + position[i] for i in range(3)]})
    if any(abs(min(item[0][i] for item in bounds) - outer_min[i]) > GEOMETRY_TOLERANCE_M or
           abs(max(item[1][i] for item in bounds) - outer_max[i]) > GEOMETRY_TOLERANCE_M
           for i in range(3)):
        raise ValueError("Pallet component bounds must match the declared pallet dimensions")
    return result


def _load_source_layout_unchecked(path, station_index, transform_mode, contract, source_offset_xy_m):
    """Parse the exported scene and apply its selected rigid mapping only.

    Cartons and axis-aligned compound pallet parts are authored exactly as in
    the existing export adapter. No catalog, contact-material, inertia,
    arrangement or support approval is performed. This is scene construction,
    never worker perception or an inferred inventory.
    """
    if transform_mode not in ('align_warehouse', 'translation_only'):
        raise ValueError('Unsupported source transform format')
    path = Path(path).resolve()
    raw = path.read_bytes()
    data = json.loads(raw, parse_constant=_reject_constant)
    pallet = data['pallet']
    translation_only = transform_mode == 'translation_only'
    bottom_center = list(pallet_center(station_index, 'source'))
    offset = _vector(list(source_offset_xy_m), 2, 'source_offset_xy_m')
    bottom_center[:2] = [bottom_center[i] + offset[i] for i in (0, 1)]
    translation = [bottom_center[0], bottom_center[1], bottom_center[2] + float(pallet['height_m'])]
    size = ([float(pallet[k]) for k in ('width_m', 'depth_m', 'height_m')]
            if translation_only else list(PALLET_SIZE))
    cartons = []
    half_sqrt = math.sqrt(.5)
    for index, item in enumerate(data['boxes']):
        position = _vector(item['position_m'], 3, 'box.position_m')
        qx, qy, qz, qw = _vector(item['orientation_xyzw'], 4, 'box.orientation_xyzw')
        mapped = ([translation[i] + position[i] for i in range(3)] if translation_only else
                  [translation[0] - position[1], translation[1] + position[0],
                   translation[2] + position[2]])
        cartons.append({
            'index': index, 'source_id': item['id'], 'sku': item['sku'], 'source_layer': item.get('layer'),
            'initial_xyz': mapped,
            'initial_quaternion_wxyz': ([qw, qx, qy, qz] if translation_only else
                [half_sqrt * (qw - qz), half_sqrt * (qx - qy),
                 half_sqrt * (qx + qy), half_sqrt * (qw + qz)]),
            'dimensions_m': _vector(item['size_m'], 3, 'box.size_m'),
            'mass_kg': _number(item['mass_kg'], 'box.mass_kg'),
            'center_of_mass_m': _vector(item.get('center_of_mass_m', [0, 0, 0]), 3, 'box.center_of_mass_m'),
            'inertia_kg_m2': _vector(item['inertia_kg_m2'], 3, 'box.inertia_kg_m2'),
            'mass_distribution': item['mass_distribution'], 'physics': item['physics'],
        })
    bounds = [bottom_center[0] - size[0] / 2, bottom_center[0] + size[0] / 2,
              bottom_center[1] - size[1] / 2, bottom_center[1] + size[1] / 2]
    base = H2017_BASES[station_index]
    result = {
        # Bind the manifest to the same bytes parsed above. This is evidence
        # recording only; unchecked loading still performs no approval gate.
        'schema_version': '1', 'source_file': str(path),
        'source_sha256': hashlib.sha256(raw).hexdigest(),
        'source_export_schema_version': data['schema_version'],
        'source_declared_physics': data['physics'], 'source_title': data.get('title'),
        'station_index': station_index, 'source_contract': contract, 'transform_mode': transform_mode,
        'pallet_size_m': size, 'source_pallet_center_world_m': bottom_center,
        'source_offset_xy_m': offset, 'source_bounds_world_xy_m': bounds,
        'source_bounds_base_xy_m': [value - base[index // 2] for index, value in enumerate(bounds)],
        'rigid_mapping': {
            'source_frame': data['coordinate_frame'], 'target_frame': 'warehouse_world_z_up',
            'rotation_matrix': ([[1, 0, 0], [0, 1, 0], [0, 0, 1]] if translation_only else
                                [[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
            'translation_world_m': translation, 'yaw_rad': 0.0 if translation_only else math.pi / 2,
            'scale': 1.0, 'box_dimensions_remain_in_local_frame': True},
        'cartons': cartons, 'carton_count': len(cartons),
        'max_top_world_z_m': max((item['initial_xyz'][2] + item['dimensions_m'][2] / 2
                                for item in cartons), default=translation[2]),
        'runtime_verification': 'none',
        'validation': {'performed': False, 'pass': None, 'supports': [],
                       'scope': 'Scene parsing and rigid mapping only; no initial scene approval'},
        'scope': 'Exported scene geometry/physics mapped directly; no SKU/hash/packing/support acceptance and no simulator inventory passed to policy',
    }
    if translation_only:
        parts = []
        for part in pallet['parts']:
            position = _vector(part['position_m'], 3, 'pallet.part.position_m')
            parts.append({'name': part['name'], 'size_m': _vector(part['size_m'], 3, 'pallet.part.size_m'),
                          'original_position_m': position,
                          'center_world_m': [translation[i] + position[i] for i in range(3)]})
        result.update(pallet_parts_world=parts, pallet_mass_kg=pallet['mass_kg'],
                      pallet_physics=pallet['physics'], pallet_model=pallet.get('model', 'wood_block'))
    return result


def load_source_layout(path, station_index=0, *, transform_mode="align_warehouse", contract="commissioned_single",
                       source_offset_xy_m=(0., 0.), runtime_verification='full'):
    """Return a JSON-safe simulator/evaluator manifest; never mutate the export.

    The source frame is pallet-top-centred, X=1.2 m, Y=0.8 m. Rz(+90 degrees)
    maps cartons to the warehouse's X=0.8 m, Y=1.2 m pallet in align_warehouse.
    translation_only retains source axes and imports the original pallet parts.
    Box dimensions stay in their original local frame in both modes.
    Geometric support is a commissioning rejection gate, not a dynamics proof.
    """
    if runtime_verification == 'none':
        return _load_source_layout_unchecked(path, station_index, transform_mode, contract, source_offset_xy_m)
    if runtime_verification != 'full':
        raise ValueError('Unknown runtime verification mode')
    if contract not in ("commissioned_single", "web_catalog"):
        raise ValueError("Unknown source contract")
    catalog_mode = contract == "web_catalog"
    if catalog_mode and transform_mode != "translation_only":
        raise ValueError("Web catalog imports require translation_only")
    if isinstance(station_index, bool) or not isinstance(station_index, int) or not 0 <= station_index < len(H2017_BASES):
        raise ValueError("Invalid warehouse station index")
    if transform_mode not in ("align_warehouse", "translation_only"):
        raise ValueError("Unsupported transform_mode; use align_warehouse or translation_only")
    translation_only = transform_mode == "translation_only"
    path = Path(path).resolve()
    raw = path.read_bytes()
    data = json.loads(raw, parse_constant=_reject_constant)
    if not isinstance(data, dict):
        raise ValueError("PalletStudio export must be a JSON object")
    for key, expected in (("schema_version", "0.2"), ("units", "m"),
                          ("coordinate_frame", "pallet_top_center_z_up")):
        if data.get(key) != expected:
            raise ValueError(f"Unsupported PalletStudio {key}: expected {expected}")
    pallet = data.get("pallet")
    if not isinstance(pallet, dict):
        raise ValueError("Missing pallet specification")
    for key, expected in (("width_m", PALLET_SIZE[1]), ("depth_m", PALLET_SIZE[0]),
                          ("height_m", PALLET_SIZE[2])):
        value = _number(pallet.get(key), f"pallet.{key}")
        if value <= 0 or (not catalog_mode and abs(value - expected) > 1e-9):
            raise ValueError("Export pallet must be 1.2 x 0.8 x 0.144 m; rescaling is forbidden")
    declared_physics = data.get("physics")
    if not isinstance(declared_physics, dict) or abs(
        _number(declared_physics.get("gravity_m_s2"), "gravity_m_s2") - 9.81
    ) > 1e-9:
        raise ValueError("Export gravity must match the commissioned 9.81 m/s2")
    boxes = data.get("boxes")
    if not isinstance(boxes, list) or not 1 <= len(boxes) <= (200 if catalog_mode else 16):
        raise ValueError("Source export must contain between 1 and 16 boxes")
    bottom_center = list(pallet_center(station_index, "source"))
    offset = _vector(list(source_offset_xy_m), 2, "source_offset_xy_m")
    bottom_center[:2] = [bottom_center[i] + offset[i] for i in (0,1)]
    translation = [bottom_center[0], bottom_center[1], bottom_center[2] + pallet["height_m"]]
    deck_z = translation[2]
    size = [pallet[k] for k in ("width_m", "depth_m", "height_m")] if translation_only else list(PALLET_SIZE)
    imported_parts = _import_pallet_parts(pallet, translation, catalog_mode=catalog_mode) if translation_only else None
    catalog = {}
    if catalog_mode:
        for entry in data.get("catalog", []):
            if not isinstance(entry, dict) or not isinstance(entry.get("sku"), str) or entry["sku"] in catalog:
                raise ValueError("Invalid or duplicate catalog SKU")
            dims = _vector(entry.get("size"), 3, "catalog size")
            mass = _number(entry.get("mass_kg"), "catalog mass")
            if any(d <= 0 for d in dims) or mass <= 0:
                raise ValueError("Invalid catalog dimensions or mass")
            catalog[entry["sku"]] = entry
        if not catalog:
            raise ValueError("Missing source catalog")
    pallet_polygon = _rectangle(bottom_center, size)
    cartons, footprints, ids, skus = [], [], set(), set()
    for index, item in enumerate(boxes):
        if not isinstance(item, dict):
            raise ValueError("Each box must be an object")
        identifier = item.get("id")
        if isinstance(identifier, bool) or not isinstance(identifier, (str, int)) or identifier == "":
            raise ValueError("Every box needs a nonempty string or integer ID")
        if identifier in ids:
            raise ValueError("Box IDs must be unique")
        ids.add(identifier)
        sku = item.get("sku")
        if not isinstance(sku, str) or not sku:
            raise ValueError("Every box needs a SKU")
        skus.add(sku)
        if not catalog_mode and len(skus) > 1:
            raise ValueError("Only one independently commissioned SKU is supported")
        dimensions = _vector(item.get("size_m"), 3, f"{identifier}.size_m")
        expected_dimensions = catalog.get(sku, {}).get("size") if catalog_mode else BOX_SIZE
        if expected_dimensions is None or any(abs(a - b) > 1e-9 for a, b in zip(dimensions, expected_dimensions, strict=True)):
            if catalog_mode:
                raise ValueError("Box dimensions/SKU disagree with source catalog")
            raise ValueError("Box local dimensions must match the independently commissioned SKU")
        mass = _number(item.get("mass_kg"), f"{identifier}.mass_kg")
        expected_mass = catalog[sku]["mass_kg"] if catalog_mode else BOX_MASS_KG
        if abs(mass - expected_mass) > 1e-9:
            if catalog_mode:
                raise ValueError("Box mass disagrees with source catalog")
            raise ValueError("Box mass must match the commissioned 4 kg carton")
        com = _vector(item.get("center_of_mass_m", [0, 0, 0]), 3, f"{identifier}.center_of_mass_m")
        if any(abs(value) > 1e-9 for value in com):
            raise ValueError("Noncentral mass distribution is not supported by this carton asset")
        inertia = _vector(item.get("inertia_kg_m2"), 3, f"{identifier}.inertia_kg_m2")
        expected_inertia = [mass * sum(dimensions[j] ** 2 for j in range(3) if j != i) / 12
                            for i in range(3)]
        if any(abs(a - b) > 1e-9 for a, b in zip(inertia, expected_inertia, strict=True)):
            raise ValueError("Export inertia must match the uniform cuboid asset")
        if item.get("mass_distribution") != "uniform_inner_cuboid":
            raise ValueError("Export mass distribution must be uniform_inner_cuboid")
        physics = item.get("physics")
        if not isinstance(physics, dict) or physics.get("body_type") != "dynamic" or physics.get("collision") != "box":
            raise ValueError("Export carton physics must describe a dynamic box")
        material = physics.get("material")
        _contact_material(material, "carton")
        for key, expected in (() if catalog_mode else (("static_friction", .65), ("dynamic_friction", .5), ("restitution", 0.0))):
            if abs(_number(material.get(key), f"material.{key}") - expected) > 1e-9:
                raise ValueError(f"Export material.{key} differs from the commissioned carton")
        position = _vector(item.get("position_m"), 3, f"{identifier}.position_m")
        qx, qy, qz, qw = _vector(item.get("orientation_xyzw"), 4, f"{identifier}.orientation_xyzw")
        if abs(qx * qx + qy * qy + qz * qz + qw * qw - 1) > 1e-8:
            raise ValueError("Box orientation must be a unit quaternion")
        if abs(qx) > 1e-10 or abs(qy) > 1e-10:
            raise ValueError("Only upright yaw rotations are supported")
        yaw = 2 * math.atan2(qz, qw) + (0 if translation_only else math.pi / 2)
        mapped = ([translation[i] + position[i] for i in range(3)] if translation_only else
                  [translation[0] - position[1], translation[1] + position[0],
                   translation[2] + position[2]])
        footprint = _rectangle(mapped, dimensions, yaw)
        if not all(_contains(pallet_polygon, point) for point in footprint):
            raise ValueError(f"Box {identifier} footprint exceeds the source pallet")
        if position[2] - dimensions[2] / 2 < -GEOMETRY_TOLERANCE_M:
            raise ValueError(f"Box {identifier} penetrates the source pallet")
        if position[2] + dimensions[2] / 2 > 1.2 + GEOMETRY_TOLERANCE_M:
            raise ValueError("Source stack exceeds the commissioned 1.2 m load height")
        half_sqrt = math.sqrt(.5)
        cartons.append({
            "index": index, "source_id": identifier, "sku": sku,
            "source_layer": item.get("layer"),
            "initial_xyz": mapped,
            "initial_quaternion_wxyz": ([qw, qx, qy, qz] if translation_only else
                                         [half_sqrt * (qw - qz), half_sqrt * (qx - qy),
                                          half_sqrt * (qx + qy), half_sqrt * (qw + qz)]),
            "dimensions_m": dimensions, "mass_kg": mass,
            "center_of_mass_m": com, "inertia_kg_m2": inertia,
            "mass_distribution": item["mass_distribution"], "physics": physics,
        })
        footprints.append(footprint)
    for first in range(len(cartons)):
        for second in range(first + 1, len(cartons)):
            a, b = cartons[first], cartons[second]
            vertical_overlap = (a["dimensions_m"][2] + b["dimensions_m"][2]) / 2 - abs(
                a["initial_xyz"][2] - b["initial_xyz"][2])
            if vertical_overlap > GEOMETRY_TOLERANCE_M and _area(
                _intersection(footprints[first], footprints[second])
            ) > 1e-8:
                raise ValueError(f"Boxes {a['source_id']} and {b['source_id']} overlap")
    if translation_only:
        deck_parts = [_rectangle(part["center_world_m"], part["size_m"])
                      for part in imported_parts if abs(part["original_position_m"][2] +
                                                        part["size_m"][2] / 2) <= GEOMETRY_TOLERANCE_M]
    else:
        deck_parts = [_rectangle([bottom_center[0] + center[0], bottom_center[1] + center[1]], part_size)
                      for name, part_size, center in pallet_parts() if name.startswith("top_")]
    supports = []
    for index, carton in enumerate(cartons):
        bottom = carton["initial_xyz"][2] - carton["dimensions_m"][2] / 2
        on_pallet = abs(bottom - deck_z) <= GEOMETRY_TOLERANCE_M
        supporting_ids = []
        surfaces = deck_parts if on_pallet else []
        if not on_pallet:
            for other, candidate in enumerate(cartons):
                top = candidate["initial_xyz"][2] + candidate["dimensions_m"][2] / 2
                if other != index and abs(top - bottom) <= GEOMETRY_TOLERANCE_M:
                    surfaces.append(footprints[other])
                    supporting_ids.append(candidate["source_id"])
        patches = [_intersection(footprints[index], surface) for surface in surfaces]
        fraction = sum(_area(patch) for patch in patches) / math.prod(carton["dimensions_m"][:2])
        center_supported = _contains(_convex_hull([point for patch in patches for point in patch]),
                                     carton["initial_xyz"][:2])
        minimum = MINIMUM_PALLET_SUPPORT if on_pallet else MINIMUM_BOX_SUPPORT
        if fraction + 1e-9 < minimum or not center_supported:
            raise ValueError(f"Box {carton['source_id']} lacks geometric support "
                             f"({fraction:.3f} area fraction; COM supported={center_supported})")
        supports.append({"source_id": carton["source_id"], "kind": "pallet" if on_pallet else "cartons",
                         "area_fraction": min(1.0, fraction), "center_of_mass_supported": center_supported,
                         "supporting_source_ids": supporting_ids})
    world_bounds = [bottom_center[0] - size[0] / 2, bottom_center[0] + size[0] / 2,
                    bottom_center[1] - size[1] / 2, bottom_center[1] + size[1] / 2]
    base = H2017_BASES[station_index]
    result = {
        "schema_version": "1", "source_file": str(path),
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "source_export_schema_version": data["schema_version"],
        "source_declared_physics": declared_physics,
        "source_title": data.get("title"), "station_index": station_index, "source_contract": contract,
        "transform_mode": transform_mode,
        "pallet_size_m": size, "source_pallet_center_world_m": bottom_center,
        "source_offset_xy_m": offset,
        "source_bounds_world_xy_m": world_bounds,
        "source_bounds_base_xy_m": [value - base[index // 2] for index, value in enumerate(world_bounds)],
        "rigid_mapping": {
            "source_frame": data["coordinate_frame"], "target_frame": "warehouse_world_z_up",
            "rotation_matrix": ([[1, 0, 0], [0, 1, 0], [0, 0, 1]] if translation_only else
                                [[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
            "translation_world_m": translation, "yaw_rad": 0.0 if translation_only else math.pi / 2,
            "scale": 1.0, "box_dimensions_remain_in_local_frame": True,
        },
        "cartons": cartons, "carton_count": len(cartons),
        "max_top_world_z_m": max(item["initial_xyz"][2] + item["dimensions_m"][2] / 2 for item in cartons),
        "validation": {
            "pass": True, "geometry_tolerance_m": GEOMETRY_TOLERANCE_M,
            "minimum_required_box_support_fraction": MINIMUM_BOX_SUPPORT,
            "minimum_required_pallet_support_fraction": MINIMUM_PALLET_SUPPORT,
            "minimum_box_support_fraction": min((item["area_fraction"] for item in supports
                                                  if item["kind"] == "cartons"), default=None),
            "supports": supports,
            "scope": "Initial geometric support only; no dynamics, perception, suction or robot reachability guarantee",
        },
        "scope": ("Translation-only replay of exported carton positions/orientations/sizes/masses and "
                  "static pallet component geometry/contact material; source axes are unchanged; "
                  "robots, cameras and destination pallets remain commissioned assets" if translation_only else
                  "Exact rigid mapping of exported carton positions/orientations/sizes/masses; "
                  "existing warehouse EPAL deck, materials, physics, robots and cameras remain commissioned assets"),
    }
    if translation_only:
        result.update({"pallet_parts_world": imported_parts, "pallet_mass_kg": pallet["mass_kg"],
                       "pallet_physics": pallet["physics"], "pallet_model": pallet.get("model", "wood_block")})
    if catalog_mode:
        result["scope"] = "Exact web catalog source boxes and declared pallet geometry/physics, translated without rotation; no simulator source metadata is passed to policy"
    return result
