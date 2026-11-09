"""Exercise producer recording boundaries with CPU model/controller doubles."""
from contextlib import nullcontext
from datetime import datetime
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pytest

from unchecked_worker import UncheckedWarehousePolicy, install_skills


def source_frame():
    return dict(rgb=np.zeros((8, 8, 3), np.uint8), depth=np.ones((8, 8), np.float32),
                intrinsics=np.eye(3), camera_to_base=np.eye(4))


def recording_config():
    return dict(run_id='bridge/h1', action_frame='h1/base',
                gripper_tool_id='six-cup-tool', sensor_frame_id='h1/source')


def ready_recorder(path):
    from action_recording import ActionRecorder
    recorder = ActionRecorder(path, recording_config(), {})
    now = time.time()
    recorder.begin_observation(0, dict(timestamp_s=2., capture_wall_time_s=now - 1.,
                                      cameras={'source': source_frame()}), now - .5)
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    poses[1, :3, 3] = [.4, -.2, .1]
    return recorder, poses


def test_candidate_capture_is_opt_in_and_preserves_actual_argmax_and_pose(tmp_path):
    from suction_grasp import FLIP_TO_APPROACH, SuctionGraspEstimator
    raw = np.repeat(np.eye(4)[None], 3, axis=0)
    raw[1, :3, 3] = [.3, -.4, .2]
    scores = np.array([.2, .9, .9])
    obj = dict(pose=np.eye(4), object_pose=np.eye(4), mask=np.ones((8, 8), np.uint8))
    obj['object_pose'][:3, 3] = [1., 2., 3.]
    calls = []
    outputs = []
    for enabled in (False, True):
        folder = tmp_path / str(enabled)
        folder.mkdir()
        estimator = SuctionGraspEstimator.__new__(SuctionGraspEstimator)
        estimator.output, estimator.events, estimator.seed = folder, [], 7
        estimator.profile = dict(gripper_name='six', score_semantics='rank', profile_sha256='profile')
        estimator.model_profile = 'finetuned_six_cup_v1'
        def infer(input_path, output_path, seed, **kwargs):
            calls.append((seed, kwargs))
            return raw, scores, dict(active_cup_mask=[True] * 6)
        estimator.infer = infer
        kwargs = {'record_candidates': True} if enabled else {}
        result = estimator.estimate_unchecked(source_frame(), obj, label='box', timestamp_s=2., **kwargs)
        outputs.append(result)
        assert 'recording_candidates' not in json.loads((folder / 'inference.jsonl').read_text())
    assert calls == [(7, {'validation_mode': 'none'})] * 2
    assert 'recording_candidates' not in outputs[0]
    assert outputs[0]['candidate_id'] == outputs[1]['candidate_id'] == 1
    np.testing.assert_array_equal(outputs[0]['contact_tcp_pose'], outputs[1]['contact_tcp_pose'])
    captured = outputs[1]['recording_candidates']
    assert captured['selected_index'] == 1
    np.testing.assert_array_equal(captured['scores'], scores)
    expected = np.asarray([obj['object_pose'] @ pose @ FLIP_TO_APPROACH for pose in raw])
    np.testing.assert_array_equal(captured['candidate_poses'], expected)
    scores[0] = 99.
    assert captured['scores'][0] == .2


@pytest.mark.parametrize('enabled', [False, True])
def test_perception_forwards_candidates_without_duplicating_them_in_evidence(tmp_path, enabled):
    from unchecked_perception import UncheckedPerception
    recipe = {'action_recording': recording_config()} if enabled else {}
    pipeline = UncheckedPerception(tmp_path, recipe)
    captured_kwargs, evidence_values = [], []
    payload = dict(candidate_poses=np.eye(4)[None], scores=np.array([.8]), selected_index=0)
    def grasp(**kwargs):
        captured_kwargs.append(kwargs)
        result = dict(contact_tcp_pose=np.eye(4), candidate_id=0, score=.8,
                      cup_mask=[True] * 6, event_index=0)
        if kwargs.get('record_candidates'):
            result['recording_candidates'] = payload
        return result
    pipeline.grasp_estimator = SimpleNamespace(estimate_unchecked=grasp, close=lambda: None)
    def call(name, function, **kwargs):
        value = function(**kwargs)
        evidence_values.append(value.copy())
        return value
    pipeline.evidence.close()
    pipeline.evidence = SimpleNamespace(capture=lambda *a: nullcontext(), call=call,
        last_duration_s=0., result=lambda name, value: evidence_values.append(value.copy()), close=lambda: None)
    pipeline._selection_context = dict(phase='posed', frame=source_frame(), label='source', timestamp=2.,
        selected={'model_id': 'box', 'sam3_instance_index': 0}, proposals=[],
        semantic={'receipt': {'inference_index': 0}}, pose={'foundationpose_event': 0},
        selected_proposal_index=0)
    result = pipeline.estimate_grasp()
    assert ('record_candidates' in captured_kwargs[0]) is enabled
    assert ('recording_candidates' in result) is enabled
    if enabled:
        assert result['recording_candidates'] is payload
    assert 'recording_candidates' not in result['grasp']
    assert all('recording_candidates' not in value for value in evidence_values)
    assert all('recording_candidates' not in value.get('grasp', {}) for value in evidence_values)
    pipeline.close()


@pytest.mark.parametrize('method', ['segment', 'select'])
def test_worker_receipt_is_recorded_before_perception_for_both_entrypoints(tmp_path, monkeypatch, method):
    import unchecked_worker
    p = UncheckedWarehousePolicy.__new__(UncheckedWarehousePolicy)
    p.output, p.completed, p.limit, p.observation_requests = tmp_path, [], 1, 0
    observation = dict(timestamp_s=2., capture_wall_time_s=10., cameras={'source': source_frame()})
    calls = []
    p.request = lambda op: calls.append(('request', op)) or observation
    p.action_recorder = SimpleNamespace(begin_observation=lambda transfer, value, available:
        calls.append(('begin', transfer, value, available)))
    p.perception = SimpleNamespace(segment=lambda value: calls.append(('perception', value)) or {},
                                   select=lambda value: calls.append(('perception', value)) or {})
    p._prepare_selected_target = lambda selected: selected
    monkeypatch.setattr(unchecked_worker.time, 'time', lambda: 12.)
    getattr(p, method)()
    assert [row[0] for row in calls] == ['request', 'begin', 'perception']
    assert calls[1][1:] == (0, observation, 12.)
    assert p.observation_requests == 1
    assert observation['timestamp_s'] == 2.


def test_sensor_capture_adds_wall_completion_without_replacing_simulation_clock(tmp_path, monkeypatch):
    import scene_output
    import unchecked_plant
    calls = []
    frame = source_frame()
    frame['camera_to_world'] = frame.pop('camera_to_base')
    def capture():
        calls.append('capture')
        return {'source': frame}
    def wall_clock():
        calls.append('wall_clock')
        return 1700000000.
    plant = SimpleNamespace(active=0, output=tmp_path, bases=[np.zeros(3)], capture_requested=False,
        rigs=[SimpleNamespace(capture=capture)], set_render_products=lambda **kw: None,
        world=SimpleNamespace(current_time=2.),
        robots=[SimpleNamespace(get_joint_positions=lambda: np.zeros(6),
                                get_joint_velocities=lambda: np.zeros(6))], vacuum_ok=lambda: False)
    monkeypatch.setattr(scene_output, 'publish_scene_output', lambda plant: calls.append('publish'))
    monkeypatch.setattr(unchecked_plant, 'render_sensor_pair_once', lambda: calls.append('render'))
    monkeypatch.setattr(unchecked_plant.time, 'time', wall_clock)
    result = unchecked_plant.sensors_once(plant)
    assert calls == ['publish', 'render', 'capture', 'wall_clock']
    assert result['timestamp_s'] == 2.
    assert result['capture_wall_time_s'] == 1700000000.
    assert result['cameras']['source']['rgb'] is frame['rgb']
    record = json.loads((tmp_path / 'sensor_captures.jsonl').read_text())
    assert record['capture_wall_time_s'] == result['capture_wall_time_s']
    assert record['freshness_checked'] is False


@pytest.mark.parametrize('config', [{}, None, False])
def test_invalid_recording_config_is_rejected_before_kinematics_or_model_load(tmp_path, monkeypatch, config):
    import unchecked_worker
    monkeypatch.setattr(unchecked_worker, 'Kinematics', lambda: pytest.fail('must reject before setup'))
    with pytest.raises((ValueError, TypeError)):
        UncheckedWarehousePolicy(None, tmp_path, {'action_recording': config}, 1)


def test_recording_with_intervention_is_rejected_before_model_load(tmp_path, monkeypatch):
    import unchecked_worker
    monkeypatch.setattr(unchecked_worker, 'Kinematics', lambda: pytest.fail('must reject before setup'))
    with pytest.raises(ValueError, match='intervention'):
        UncheckedWarehousePolicy(None, tmp_path,
            {'action_recording': recording_config(), 'human_intervention': {'backend': 'keyboard'}}, 1)


def selected_target(poses):
    return dict(selected={'pose': poses[1].copy(), 'top': poses[1, :3, 3].copy(), 'size': np.array([.4, .3, .2])},
                proposals=[], selected_proposal_index=0, grasp_tcp_pose=poses[1].copy(),
                grasp={'candidate_id': 1, 'score': .8},
                recording_candidates=dict(candidate_poses=poses, scores=np.array([.2, .8]), selected_index=1))


def test_real_skill_boundary_persists_decision_before_approach_start(tmp_path):
    p = UncheckedWarehousePolicy.__new__(UncheckedWarehousePolicy)
    p.output, p.completed = tmp_path, []
    p.selection_events, p.placement_plans = [], []
    p.slots, p.slot_yaws = np.array([[.6, .6, .1]]), np.array([0.])
    p.placement_pattern = {'clearance_m': .02}
    p.action_recorder, poses = ready_recorder(tmp_path)
    p.perception = SimpleNamespace(estimate_grasp=lambda: selected_target(poses))
    callbacks = {}
    p.tool_registry = SimpleNamespace(register_callable=lambda name, fn, **kw: callbacks.update({name: fn}))
    def approach():
        assert (tmp_path / 'action_decisions.jsonl').is_file()
        return {'approach_commanded': True}
    p.approach = approach
    install_skills(p)
    callbacks['warehouse.unchecked.estimate_grasp']()
    callbacks['warehouse.unchecked.approach']()
    decision = json.loads((tmp_path / 'action_decisions.jsonl').read_text())
    events = [json.loads(line) for line in (tmp_path / 'atomic_events.jsonl').read_text().splitlines()]
    approach_started = next(row['wall_time_s'] for row in events
                            if row['skill'] == 'approach' and row['event'] == 'start')
    assert datetime.fromisoformat(decision['decided_at'].replace('Z', '+00:00')).timestamp() < approach_started
    assert decision['selection']['candidate_id'] == decision['candidates'][1]['candidate_id']


def motion_policy(tmp_path):
    p = UncheckedWarehousePolicy.__new__(UncheckedWarehousePolicy)
    p.output, p.completed, p.trajectory_dispatch_count = tmp_path, [], 0
    p.q, p.qd = np.zeros(6), np.zeros(6)
    p.observed_source_tops, p.placement_history, p.motion_records = [], [], []
    p.recipe = {'commissioned_collision_cuboids': []}
    p.current = None
    calls = []
    def plan(*args, **kwargs):
        calls.append('plan')
        return dict(packet={'test': 'packet'}, curobo_evidence={'runtime_verification': 'none'},
                    positions=np.zeros((2, 6)), velocities=np.zeros((2, 6)),
                    accelerations=np.zeros((2, 6)), jerks=np.zeros((2, 6)))
    p.curobo_planner = SimpleNamespace(plan=plan)
    p.request = lambda op, **kwargs: calls.append(op) or {'vacuum_ok': False}
    return p, calls


def test_only_actual_contact_dispatch_binds_selected_pose_and_rejects_mismatch(tmp_path):
    p, calls = motion_policy(tmp_path)
    p.action_recorder, poses = ready_recorder(tmp_path)
    p.action_recorder.record_decision(0, candidate_poses=poses, scores=np.array([.2, .8]),
                                      selected_index=1, selected_pose=poses[1])
    contact = poses[1, :3, 3]
    pregrasp = contact + [0., 0., .08]
    p.move(pregrasp, np.eye(3), operation='approach.pregrasp')
    p.move(contact, np.eye(3), operation='approach.contact')
    p.move(pregrasp, np.eye(3), operation='lift.clearance')
    rows = [json.loads(line) for line in (tmp_path / 'trajectory_commands/commands.jsonl').read_text().splitlines()]
    assert ['action_binding' in row for row in rows] == [False, True, False]
    assert rows[1]['action_binding']['position_m'] == contact.tolist()
    assert calls.count('trajectory') == 3
    with pytest.raises(ValueError):
        p.move(pregrasp, np.eye(3), operation='approach.contact')
    assert calls.count('trajectory') == 3
    assert len((tmp_path / 'trajectory_commands/commands.jsonl').read_text().splitlines()) == 3


def test_recording_cannot_resume_the_same_attempt_after_intervention(tmp_path):
    p = UncheckedWarehousePolicy.__new__(UncheckedWarehousePolicy)
    p.action_recorder, _ = ready_recorder(tmp_path)
    with pytest.raises(ValueError, match='intervention'):
        p.reset_after_intervention()


@pytest.mark.parametrize('boundary', ['graph', 'legacy'])
@pytest.mark.parametrize('failure', ['missing_decision', 'backward_clock'])
def test_recording_failure_prevents_pregrasp_and_approach_start(tmp_path, monkeypatch, boundary, failure):
    import unchecked_worker
    p = UncheckedWarehousePolicy.__new__(UncheckedWarehousePolicy)
    p.output, p.completed = tmp_path, []
    p.action_recorder, poses = ready_recorder(tmp_path)
    p.pick_tcp = poses[1].copy()
    if failure == 'backward_clock':
        p.action_recorder.record_decision(0, candidate_poses=poses, scores=np.array([.2, .8]),
                                          selected_index=1, selected_pose=poses[1])
        monkeypatch.setattr(unchecked_worker.time, 'time', lambda: 0.)
    motions = []
    p.move = lambda *args, **kwargs: motions.append((args, kwargs))
    if boundary == 'graph':
        callbacks = {}
        p.tool_registry = SimpleNamespace(register_callable=lambda name, fn, **kw: callbacks.update({name: fn}))
        install_skills(p)
        action = callbacks['warehouse.unchecked.approach']
    else:
        action = p.approach
    with pytest.raises(ValueError):
        action()
    assert motions == []
    assert not (tmp_path / 'atomic_events.jsonl').exists()
