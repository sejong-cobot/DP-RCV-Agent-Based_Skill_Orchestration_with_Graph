"""Independent offline export fidelity; never replaces a frozen evaluator verdict.

The caller binds archive bytes, external source digest, setup evidence and the
frozen evaluator's USD checks. This module performs no I/O and imports no runtime.
"""
import copy
import hashlib
import json
import math


_MANIFEST_CHECK = 'source_manifest_matches_original_export'
_GEOMETRY_CHECKS = {
    'imported_source_station_is_h1', 'source_count_and_unique_indices',
    'known_carton_dimensions_and_mass', 'source_pallet_matches_recorded_geometry',
    'source_top_matches_carton_poses', 'source_pallet_parts_match_export',
    'usd_source_ids_match_manifest', 'usd_source_positions_match_manifest',
    'usd_source_orientations_match_manifest', 'usd_source_dimensions_match_manifest',
    'usd_source_mass_matches_manifest', 'settled_source_ids_match_manifest',
    'settled_source_positions_match_manifest', 'settled_source_orientations_match_manifest',
    'settled_source_dimensions_match_manifest',
}


def _same(a, b):
    """Compare finite JSON values, allowing only numerical roundoff (1 nm)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= 1e-9
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


def _vector(value, length):
    if (not isinstance(value, (list, tuple)) or len(value) != length
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in value)):
        raise ValueError(f'Expected a finite {length}-component vector')
    return value


def _digest(value):
    return (isinstance(value, str) and len(value) == 64
            and all(c in '0123456789abcdef' for c in value))


def audit_source_fidelity(*, original_bytes, imported, frozen_source_audit, evidence):
    """Audit archived translation-only source data without mutating any input.

    ``evidence`` supplies ``source_bytes_sha256`` and optionally a matching
    ``setup_source_resource`` row from setup_check.json. Set ``require_setup_hash``
    for portable runs. Legacy runs without that row retain an explicit weaker
    provenance basis. The caller must independently bind the supplied evidence.
    """
    frozen = copy.deepcopy(frozen_source_audit)
    frozen_checks = frozen.get('checks', {}) if isinstance(frozen, dict) else {}
    declared = imported.get('source_sha256') if isinstance(imported, dict) else None
    report = {
        'schema': 'independent_source_fidelity_v1', 'pass': False,
        'original_hash_declared': declared is not None, 'original_hash_value': declared,
        'original_sha256': None, 'source_bytes_sha256': evidence.get('source_bytes_sha256'),
        'frozen_source_audit': frozen,
        'frozen_manifest_check': frozen_checks.get(_MANIFEST_CHECK),
        'provenance_basis': 'incomplete', 'checks': {}, 'per_item': [], 'pallet_parts': [],
        'scope': 'Independent offline source-export and recorded USD fidelity only. '
                 'Frozen source-audit failure is retained; no runtime acceptance, '
                 'policy feedback, or physical transfer success is inferred.',
    }
    checks = report['checks']
    try:
        if not isinstance(original_bytes, bytes):
            raise ValueError('original_bytes must contain the exact archived bytes')
        digest = hashlib.sha256(original_bytes).hexdigest()
        report['original_sha256'] = digest
        source = json.loads(original_bytes)
        boxes, cartons = source['boxes'], imported['cartons']
        pallet, mapping = source['pallet'], imported['rigid_mapping']
        translation = _vector(mapping['translation_world_m'], 3)
        center = _vector(imported['source_pallet_center_world_m'], 3)
        checks['archive_matches_external_source_hash'] = (
            _digest(evidence.get('source_bytes_sha256'))
            and digest == evidence['source_bytes_sha256'])
        checks['declared_hash_consistent_if_present'] = declared is None or declared == digest
        setup = evidence.get('setup_source_resource')
        setup_required = evidence.get('require_setup_hash', False)
        report['setup_hash_required'] = setup_required
        report['setup_source_resource'] = copy.deepcopy(setup)
        setup_matches = bool(isinstance(setup, dict) and setup.get('check') == 'resource'
                             and setup.get('passed') is True
                             and setup.get('path') == imported.get('source_file')
                             and setup.get('expected_sha256') == setup.get('actual_sha256') == digest)
        checks['setup_hash_evidence_consistent'] = (
            setup_matches if setup is not None or setup_required else True)
        if checks['archive_matches_external_source_hash'] and checks['setup_hash_evidence_consistent']:
            report['provenance_basis'] = ('archive_external_and_setup_hashes' if setup_matches
                                          else 'archive_and_external_hashes_only')
        checks['translation_only_mapping'] = bool(
            source['units'] == 'm' and imported['transform_mode'] == 'translation_only'
            and imported['source_contract'] == 'web_catalog'
            and mapping['source_frame'] == source['coordinate_frame'] == 'pallet_top_center_z_up'
            and mapping['target_frame'] == 'warehouse_world_z_up'
            and _same(mapping['rotation_matrix'], [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
            and _same(mapping['scale'], 1) and _same(mapping['yaw_rad'], 0)
            and mapping['box_dimensions_remain_in_local_frame'] is True
            and _same(translation, [center[0], center[1], center[2] + pallet['height_m']]))
        source_ids = [x['id'] for x in boxes]
        actual_ids = [x['source_id'] for x in cartons]
        indices = [x['index'] for x in cartons]
        checks['complete_unique_inventory'] = bool(
            boxes and len(boxes) == len(cartons) == imported['carton_count']
            and len(set(source_ids)) == len(source_ids)
            and len(set(actual_ids)) == len(actual_ids)
            and all(type(x) is int for x in indices)
            and indices == list(range(len(boxes))) and actual_ids == source_ids)
        report['source_item_count'] = len(boxes)
        report['manifest_item_count'] = len(cartons)
        checks['source_declared_physics_matches'] = _same(
            source['physics'], imported['source_declared_physics'])
        for index, (original, item) in enumerate(zip(boxes, cartons)):
            position = _vector(original['position_m'], 3)
            actual = _vector(item['initial_xyz'], 3)
            quaternion = _vector(original['orientation_xyzw'], 4)
            mapped = [position[i] + translation[i] for i in range(3)]
            relative = [actual[i] - translation[i] for i in range(3)]
            fields = {
                'id': original['id'] == item['source_id'],
                'index': type(item['index']) is int and item['index'] == index,
                'sku': original['sku'] == item['sku'],
                'layer': original.get('layer') == item.get('source_layer'),
                'dimensions': _same(_vector(original['size_m'], 3), _vector(item['dimensions_m'], 3)),
                'mass': _same(original['mass_kg'], item['mass_kg']),
                'physics': _same(original['physics'], item['physics']),
                'mapped_position': _same(mapped, actual),
                'source_relative_position': _same(position, relative),
                'quaternion': _same([quaternion[i] for i in (3, 0, 1, 2)],
                                    _vector(item['initial_quaternion_wxyz'], 4)),
                'center_of_mass': _same(original.get('center_of_mass_m', [0, 0, 0]),
                                        item['center_of_mass_m']),
                'inertia': _same(original['inertia_kg_m2'], item['inertia_kg_m2']),
                'mass_distribution': original['mass_distribution'] == item['mass_distribution'],
            }
            report['per_item'].append(dict(index=index, source_id=original['id'],
                checks=fields, passed=all(fields.values()), expected_world_xyz=mapped,
                manifest_world_xyz=actual, source_relative_xyz=relative,
                max_position_error_m=max(abs(a-b) for a, b in zip(mapped, actual))))
        checks['all_original_carton_fields_match'] = bool(
            report['per_item'] and len(report['per_item']) == len(boxes) == len(cartons)
            and all(x['passed'] for x in report['per_item']))
        checks['pallet_properties_match'] = bool(
            _same([pallet[k] for k in ('width_m', 'depth_m', 'height_m')], imported['pallet_size_m'])
            and _same(pallet['mass_kg'], imported['pallet_mass_kg'])
            and _same(pallet['physics'], imported['pallet_physics'])
            and pallet.get('model', 'wood_block') == imported['pallet_model'])
        original_parts, parts = pallet['parts'], imported['pallet_parts_world']
        names = [x['name'] for x in original_parts]
        actual_names = [x['name'] for x in parts]
        checks['complete_unique_pallet_parts'] = bool(
            names and len(set(names)) == len(names) and actual_names == names)
        for original, item in zip(original_parts, parts):
            position = _vector(original['position_m'], 3)
            fields = {'name': original['name'] == item['name'],
                      'size': _same(original['size_m'], item['size_m']),
                      'original_position': _same(position, item['original_position_m']),
                      'world_position': _same([position[i]+translation[i] for i in range(3)],
                                              item['center_world_m'])}
            report['pallet_parts'].append(dict(name=original['name'], checks=fields,
                                                passed=all(fields.values())))
        checks['all_pallet_part_fields_match'] = bool(
            report['pallet_parts'] and len(original_parts) == len(parts)
            and all(x['passed'] for x in report['pallet_parts']))
        geometry = {k: v for k, v in frozen_checks.items() if k != _MANIFEST_CHECK}
        report['frozen_geometry_checks'] = copy.deepcopy(geometry)
        report['missing_required_geometry_checks'] = sorted(_GEOMETRY_CHECKS - geometry.keys())
        checks['all_frozen_non_hash_geometry_checks_pass'] = bool(
            not report['missing_required_geometry_checks'] and geometry
            and all(v is True for v in geometry.values()))
        report['pass'] = all(checks.values())
        if report['pass'] and declared is None and report['frozen_manifest_check'] is False:
            report['frozen_failure_explanation'] = 'missing_runtime_source_hash_metadata'
        else:
            report['frozen_failure_explanation'] = None
    except (KeyError, TypeError, ValueError, IndexError, OverflowError) as exc:
        checks['evidence_well_formed'] = False
        report['error'] = f'{type(exc).__name__}: {exc}'
        report['pass'] = False
    return report
