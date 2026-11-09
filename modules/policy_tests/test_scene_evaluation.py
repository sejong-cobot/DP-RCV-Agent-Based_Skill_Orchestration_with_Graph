"""Scene scope is explicit; omitted cells cannot erase failed placements."""
from copy import deepcopy
import json

import pytest

import evaluate
import layout


def debug_result():
    geometry = layout.layout()
    geometry['instantiated_station_indices'] = [0]
    return dict(
        scene_profile=dict(schema='warehouse_scene_profile_v1', profile='h1-debug',
                           instantiated_station_indices=[0], idle_robot_indices=[],
                           retained_room_collision=True, room_collision_geometry='unchanged',
                           source_cartons='unchanged_for_instantiated_stations'),
        layout=geometry, requested_stations=[1], camera_topology='active-pair')


def test_legacy_scene_still_requires_all_three_stations():
    assert evaluate.scene_contract({}) == dict(
        profile='warehouse', instantiated_station_indices=[0, 1, 2],
        idle_robot_indices=[0, 1, 2, 3], explicit=False)


def test_debug_contract_preserves_index_and_explicit_scope():
    result = debug_result()
    original = deepcopy(result)
    assert evaluate.scene_contract(result) == dict(
        profile='h1-debug', instantiated_station_indices=[0],
        idle_robot_indices=[], explicit=True)
    assert result == original


@pytest.mark.parametrize('key,value', [
    ('schema', 'future-schema'), ('profile', 'anything'),
    ('instantiated_station_indices', []), ('instantiated_station_indices', [False]),
    ('instantiated_station_indices', [0, 1]), ('instantiated_station_indices', [0, 0]),
    ('idle_robot_indices', [0]), ('idle_robot_indices', None),
    ('retained_room_collision', False), ('retained_room_collision', 1),
    ('room_collision_geometry', 'removed'), ('source_cartons', 'only_one_box'),
])
def test_debug_contract_rejects_incomplete_or_changed_physics(key, value):
    result = debug_result()
    result['scene_profile'][key] = value
    with pytest.raises(ValueError):
        evaluate.scene_contract(result)


@pytest.mark.parametrize('value', [None, 'h1-debug', [], {}])
def test_explicit_malformed_metadata_is_not_a_legacy_run(value):
    result = debug_result()
    result['scene_profile'] = value
    with pytest.raises(ValueError):
        evaluate.scene_contract(result)


@pytest.mark.parametrize('requested,cameras', [([2], 'active-pair'), ([True], 'active-pair'),
                                            ([1, 2], 'active-pair'), ([1], 'all')])
def test_debug_contract_rejects_other_requested_stations_or_camera_topology(requested, cameras):
    result = debug_result()
    result.update(requested_stations=requested, camera_topology=cameras)
    with pytest.raises(ValueError):
        evaluate.scene_contract(result)


def test_layout_cannot_shrink_the_scene_without_matching_explicit_metadata():
    result = debug_result()
    del result['scene_profile']
    with pytest.raises(ValueError, match='explicit'):
        evaluate.scene_contract(result)
    result = debug_result()
    result['layout']['instantiated_station_indices'] = [0, 1, 2]
    with pytest.raises(ValueError, match='inventories differ'):
        evaluate.scene_contract(result)


def write_trial(path, result, *, placed=True, missing=False):
    indices = result.get('scene_profile', {}).get('instantiated_station_indices', [0, 1, 2])
    states = []
    for station in indices:
        for index, position in enumerate(layout.carton_centers(station)):
            states.append(dict(station=station, index=index, position=list(position),
                               initial_xyz=list(position), quaternion=[1., 0., 0., 0.], speed_m_s=0.))
    if placed:
        states[0]['position'] = list(layout.carton_centers(0, 'destination')[0])
    if missing:
        states.pop()
    result.update(success=True, station_results=[{'station': 1}], transfers_per_station=1,
                  final_evaluator_state=states, unexpected_contacts=[], max_joint_velocity_ratio=.5)
    (path / 'result.json').write_text(json.dumps(result))
    (path / 'h1').mkdir(exist_ok=True)
    (path / 'h1/policy_result.json').write_text(json.dumps(dict(
        success=True, events=[{'success': True}], full_pallet_complete=False,
        observation_fields=['cameras', 'joint_positions', 'joint_velocities', 'vacuum_ok', 'timestamp_s'],
        camera_fields=['rgb', 'depth', 'intrinsics', 'camera_to_base'], simulator_modules_loaded=[])))


@pytest.mark.parametrize('placed,missing,expected', [(True, False, True), (False, False, False),
                                                  (True, True, False)])
def test_h1_and_legacy_apply_identical_physical_criteria(tmp_path, monkeypatch, placed, missing, expected):
    monkeypatch.setattr(evaluate, 'environment_audit', lambda _: {'pass': True, 'checks': {}})
    debug = debug_result()
    write_trial(tmp_path, debug, placed=placed, missing=missing)
    reduced = evaluate.evaluate(tmp_path)
    assert [row['station'] for row in reduced['stations']] == [1]
    assert reduced['expected_total_cartons'] == 16
    assert reduced['offline_placement_outcome_pass'] is expected
    assert reduced['full_warehouse_transfer_complete'] is False
    assert 'H1 debug' in reduced['scope']
    legacy = dict(layout=layout.layout(), requested_stations=[1], camera_topology='active-pair')
    write_trial(tmp_path, legacy, placed=placed)
    baseline = evaluate.evaluate(tmp_path)
    assert [row['station'] for row in baseline['stations']] == [1, 2, 3]
    if not missing:
        assert reduced['stations'][0]['checks'] == baseline['stations'][0]['checks']
    else:
        assert reduced['stations'][0]['checks']['all_16_objects_accounted_for'] is False
    assert reduced['criteria'] == baseline['criteria'] == evaluate.DEFAULT_LIMITS


@pytest.mark.parametrize('extra', ['state', 'policy'])
def test_extra_station_evidence_cannot_disappear_from_debug_evaluation(tmp_path, monkeypatch, extra):
    monkeypatch.setattr(evaluate, 'environment_audit', lambda _: {'pass': True, 'checks': {}})
    result = debug_result()
    write_trial(tmp_path, result)
    if extra == 'state':
        result['final_evaluator_state'].append({'station': 1})
        (tmp_path / 'result.json').write_text(json.dumps(result))
    else:
        (tmp_path / 'h2').mkdir()
        (tmp_path / 'h2/policy_result.json').write_text('{}')
    report = evaluate.evaluate(tmp_path)
    assert report['acceptance_pass'] is False
    assert report['offline_placement_outcome_pass'] is False


def test_invisible_collision_bounds_remain_auditable():
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.CreateInMemory()
    wall = UsdGeom.Cube.Define(stage, '/Wall')
    wall.CreateSizeAttr(1.)
    wall.AddScaleOp().Set(Gf.Vec3f(.15, 12.30, 3.5))
    wall.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    UsdPhysics.CollisionAPI.Apply(wall.GetPrim()).CreateCollisionEnabledAttr(True)
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_],
                              False, True).ComputeWorldBound(wall.GetPrim()).ComputeAlignedBox()
    assert list(bounds.GetSize()) == pytest.approx([.15, 12.30, 3.5])
    assert UsdPhysics.CollisionAPI(wall.GetPrim()).GetCollisionEnabledAttr().Get() is True
