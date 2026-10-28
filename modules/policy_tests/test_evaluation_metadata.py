"""Offline metadata compatibility without relaxing motion or placement checks."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

import evaluate
import source_layout


CORE_FIELDS = ['cameras', 'joint_positions', 'joint_velocities', 'vacuum_ok', 'timestamp_s']
CAMERA_FIELDS = ['rgb', 'depth', 'intrinsics', 'camera_to_base']


def policy_report():
    return dict(success=True, events=[], observation_fields=CORE_FIELDS.copy(),
                camera_fields=CAMERA_FIELDS.copy(), simulator_modules_loaded=[],
                full_pallet_complete=False)


def online_geometry():
    return dict(
        h2017_bases_m=[[0., 0., .85]],
        pallet_size_m=[1.1, 1.1, .15],
        pallet_centers_local_floor_m={'destination': [2., 2., 0.]},
        source_layout=dict(station_index=0, source_contract='web_catalog',
                           source_pallet_center_world_m=[0., 0., 0.],
                           pallet_size_m=[1.1, 1.1, .15],
                           cartons=[dict(index=0, initial_xyz=[0., 0., .27],
                                         dimensions_m=[.4, .3, .24],
                                         initial_quaternion_wxyz=[1., 0., 0., 0.])]))


@pytest.mark.parametrize('geometry', [None, online_geometry()], ids=['legacy', 'web-catalog'])
def test_both_evaluators_accept_optional_clock_without_changing_physical_checks(geometry, monkeypatch):
    original = evaluate.policy_observation_fields_allowed
    calls = []

    def observed(policy):
        calls.append(policy)
        return original(policy)

    monkeypatch.setattr(evaluate, 'policy_observation_fields_allowed', observed)
    old = policy_report()
    recorded = deepcopy(old)
    recorded['observation_fields'].append('capture_wall_time_s')
    before = evaluate.evaluate_station(0, [], old, 1, evaluate.DEFAULT_LIMITS, geometry)
    after = evaluate.evaluate_station(0, [], recorded, 1, evaluate.DEFAULT_LIMITS, geometry)
    assert calls == [old, recorded]
    assert before['checks']['policy_only_allowed_observation_fields'] is True
    assert after == before  # Optional metadata cannot change physical results.
    assert after['checks']['physical_transfer_count_matches_request'] is False
    assert after['pass'] is False

    recorded['observation_fields'].append('object_poses')
    denied = evaluate.evaluate_station(0, [], recorded, 1, evaluate.DEFAULT_LIMITS, geometry)
    assert denied['checks']['policy_only_allowed_observation_fields'] is False


@pytest.mark.parametrize('field,bad', [
    ('observation_fields', CORE_FIELDS[:-1]),
    ('observation_fields', CORE_FIELDS + ['object_poses']),
    ('observation_fields', CORE_FIELDS + ['capture_wall_time_s', 'segmentation']),
    ('observation_fields', CORE_FIELDS + ['timestamp_s']),
    ('observation_fields', ','.join(CORE_FIELDS)),
    ('observation_fields', CORE_FIELDS + [{}]),
    ('observation_fields', CORE_FIELDS + [None]),
    ('observation_fields', CORE_FIELDS + [1]),
    ('observation_fields', None),
    ('camera_fields', CAMERA_FIELDS[:-1]),
    ('camera_fields', CAMERA_FIELDS + ['object_poses']),
    ('camera_fields', CAMERA_FIELDS + ['capture_wall_time_s']),
    ('camera_fields', CAMERA_FIELDS + ['rgb']),
    ('camera_fields', CAMERA_FIELDS + [[]]),
    ('camera_fields', ','.join(CAMERA_FIELDS)),
    ('camera_fields', None),
])
def test_field_contract_rejects_missing_extra_duplicate_and_malformed_names(field, bad):
    policy = policy_report()
    policy[field] = bad
    assert evaluate.policy_observation_fields_allowed(policy) is False


@pytest.mark.parametrize('bad', [None, [], 'policy', {}, {'observation_fields': CORE_FIELDS}])
def test_missing_or_malformed_report_fails_closed(bad):
    assert evaluate.policy_observation_fields_allowed(bad) is False


def test_field_declaration_order_is_not_significant():
    policy = policy_report()
    policy['observation_fields'].reverse()
    policy['camera_fields'].reverse()
    assert evaluate.policy_observation_fields_allowed(policy) is True


def source_export():
    # Deliberately lacks a commissioned catalog/contact material. None mode
    # authors this supplied scene but must not approve it as a valid packing.
    return dict(schema_version='0.2', units='m', title='기록용 박스',
                coordinate_frame='pallet_top_center_z_up', physics={'gravity_m_s2': 9.81},
                pallet=dict(width_m=1.1, depth_m=1.1, height_m=.15, mass_kg=20., physics={},
                            parts=[dict(name='deck', position_m=[0., 0., -.075],
                                        size_m=[1.1, 1.1, .15])]),
                boxes=[dict(id='box-1', sku='uncommissioned', layer=1,
                            position_m=[0., 0., .12], orientation_xyzw=[0., 0., 0., 1.],
                            size_m=[.4, .3, .24], mass_kg=3., inertia_kg_m2=[.03, .05, .06],
                            mass_distribution='uniform_inner_cuboid', physics={})])


def load_unchecked(path):
    return source_layout.load_source_layout(path, transform_mode='translation_only',
                                           contract='web_catalog', runtime_verification='none')


def test_unchecked_manifest_hash_binds_exact_parsed_bytes_with_one_read(tmp_path, monkeypatch):
    path = tmp_path / 'source.json'
    raw = ('\n' + json.dumps(source_export(), ensure_ascii=False, indent=3) + '\n').encode()
    path.write_bytes(raw)
    reads = []
    original_read = Path.read_bytes

    def read_once(candidate):
        if candidate == path:
            reads.append(candidate)
            assert len(reads) == 1, 'Hashing must reuse parsed bytes, not reread a changing file'
        return original_read(candidate)

    monkeypatch.setattr(Path, 'read_bytes', read_once)
    manifest = load_unchecked(path)
    assert reads == [path]
    assert manifest['source_sha256'] == hashlib.sha256(raw).hexdigest()
    assert manifest['source_title'] == '기록용 박스'
    assert manifest['cartons'][0]['source_id'] == 'box-1'
    assert manifest['runtime_verification'] == 'none'
    assert manifest['validation']['performed'] is False
    assert manifest['validation']['pass'] is None


def test_unchecked_byte_hash_is_not_canonical_json_and_adds_no_acceptance_gate(tmp_path):
    raw = source_export()
    first, second = tmp_path / 'first.json', tmp_path / 'second.json'
    first.write_text(json.dumps(raw, ensure_ascii=False))
    second.write_text(json.dumps(raw, ensure_ascii=False, indent=2))
    a, b = load_unchecked(first), load_unchecked(second)
    assert a['source_sha256'] != b['source_sha256']
    assert a['cartons'] == b['cartons']
    assert a['rigid_mapping'] == b['rigid_mapping']
    assert a['validation']['pass'] is None and b['validation']['pass'] is None
    # Default/full mode retains its commissioned-export validation.
    with pytest.raises(ValueError):
        source_layout.load_source_layout(first, transform_mode='translation_only',
                                         contract='web_catalog')
