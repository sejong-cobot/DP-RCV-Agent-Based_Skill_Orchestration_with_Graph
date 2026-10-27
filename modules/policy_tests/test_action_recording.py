"""Producer-side recording without a simulator, GPU, network, or motion."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from action_recording import ActionRecorder, canonical_json, stable_id, validate_config


def config(**changes):
    return dict(run_id='synthetic-run/h1', action_frame='robot-base',
                gripper_tool_id='six-cup-tcp', sensor_frame_id='source-camera',
                data_origin='synthetic', **changes)


def observation():
    return {'capture_wall_time_s': 100., 'timestamp_s': 3.,
            'objects': [{'forbidden_ground_truth': True}],
            'cameras': {'source': {
                'rgb': np.arange(18, dtype=np.uint8).reshape(2, 3, 3),
                'depth': np.array([[1., 0., np.nan], [.5, .6, .7]], dtype=np.float32),
                'intrinsics': np.array([[10., 0., 1.], [0., 10., 1.], [0., 0., 1.]]),
                'camera_to_base': np.eye(4),
                'object_truth': 'must not be recorded',
            }}}


def choices():
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, 0, 3] = [.3, .4, .5]
    return poses, np.array([.4, .8, .8])


def ready(tmp_path):
    clock = SimpleNamespace(value=110.)
    recorder = ActionRecorder(tmp_path, config(), {'recipe': 1}, clock=lambda: clock.value)
    recorder.begin_observation(0, observation(), 105.)
    clock.value = 120.
    poses, scores = choices()
    decision = recorder.record_decision(0, candidate_poses=poses, scores=scores,
                                        selected_index=1, selected_pose=poses[1])
    return recorder, clock, poses, decision


def command(**changes):
    return dict(sequence=0, transfer=0, dispatch_attempted=True,
                runtime_verification='none', before_dispatch_wall_time_s=130., **changes)


def test_config_requires_explicit_identity_and_rejects_unknown_fields():
    raw = config()
    normalized = validate_config(raw)
    assert normalized['model_version'] is None
    normalized['run_id'] = 'changed'
    assert raw['run_id'] == 'synthetic-run/h1'
    assert validate_config({key: value for key, value in raw.items() if key != 'data_origin'})['data_origin'] == 'recorded'
    for key in ('run_id', 'action_frame', 'gripper_tool_id', 'sensor_frame_id'):
        missing = raw.copy()
        del missing[key]
        with pytest.raises(ValueError):
            validate_config(missing)
    for bad in ({**raw, 'enabled': True}, {**raw, 'typo': 1}, {**raw, 'run_id': ''},
                {**raw, 'model_version': []}, {**raw, 'data_origin': 'real'},
                {**raw, 'sensor_frame_id': 'bad\nframe'}):
        with pytest.raises(ValueError):
            validate_config(bad)


def test_observation_is_an_immutable_copy_of_only_policy_camera_inputs(tmp_path):
    raw = observation()
    saved = deepcopy(raw)
    recorder = ActionRecorder(tmp_path, config(), {}, clock=lambda: 110.)
    rows = recorder.begin_observation(0, raw, 105.)
    raw['cameras']['source']['rgb'][:] = 0
    raw['cameras']['source']['depth'][:] = 42
    folder = tmp_path / 'action_observations/transfer_0000'
    np.testing.assert_array_equal(np.load(folder / 'rgb.npy', allow_pickle=False), saved['cameras']['source']['rgb'])
    np.testing.assert_array_equal(np.load(folder / 'depth.npy', allow_pickle=False), saved['cameras']['source']['depth'])
    assert {row['kind'] for row in rows} == {'rgb', 'depth'}
    for row in rows:
        path = folder / (row['kind'] + '.npy')
        assert row['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert row['uri'] == path.as_uri()
        assert path.stat().st_mode & 0o222 == 0
    metadata = json.loads((folder / 'metadata.json').read_text())
    assert metadata['capture_time_scope'].startswith('simulator_host_observation_completion')
    assert metadata['simulator_timestamp_s'] == 3.
    assert 'objects' not in metadata and 'object_truth' not in metadata
    assert 'forbidden_ground_truth' not in (folder / 'metadata.json').read_text()
    assert rows[0]['captured_at'] == '1970-01-01T00:01:40Z'
    assert rows[0]['available_at'] == '1970-01-01T00:01:45Z'


@pytest.mark.parametrize('capture,available,clock', [(106., 105., 110.), (100., 111., 110.),
                                                    (float('nan'), 105., 110.)])
def test_disagreeing_clocks_reject_without_artifact_or_decision(tmp_path, capture, available, clock):
    recorder = ActionRecorder(tmp_path, config(), {}, clock=lambda: clock)
    raw = observation()
    raw['capture_wall_time_s'] = capture
    with pytest.raises(ValueError):
        recorder.begin_observation(0, raw, available)
    assert not list((tmp_path / 'action_observations').iterdir())
    assert (tmp_path / 'action_decisions.jsonl').read_bytes() == b''


def test_missing_capture_time_cannot_be_invented_from_file_or_receipt(tmp_path):
    recorder = ActionRecorder(tmp_path, config(), {}, clock=lambda: 110.)
    raw = observation()
    del raw['capture_wall_time_s']
    with pytest.raises(ValueError, match='capture_wall_time_s'):
        recorder.begin_observation(0, raw, 105.)


def test_complete_argmax_candidate_set_saved_with_first_tie_semantics(tmp_path):
    recorder, clock, poses, decision = ready(tmp_path)
    actual = json.loads((tmp_path / 'action_decisions.jsonl').read_text())
    assert actual == decision
    assert decision['attempt_id'] == stable_id('attempt', 'synthetic-run/h1', 0, 0)
    assert len(decision['candidates']) == 3
    assert decision['selection']['candidate_id'] == 'graspgen-1'
    assert [p['probability'] for p in decision['selection']['probabilities']] == [0., 1., 0.]
    assert [p['score'] for p in decision['candidates']] == [.4, .8, .8]
    assert all(row['allowed'] and not row['rejection_reasons'] for row in decision['candidates'])
    assert decision['policy']['recipe_version'] == 'sha256:' + hashlib.sha256(canonical_json({'recipe': 1}).encode()).hexdigest()
    assert decision['policy']['model_version'] is None


@pytest.mark.parametrize('case', ['nonrigid', 'nonfinite', 'wrong_shape', 'wrong_selected', 'second_tie', 'bad_score'])
def test_invalid_candidates_reject_before_decision(tmp_path, case):
    clock = SimpleNamespace(value=110.)
    recorder = ActionRecorder(tmp_path, config(), {}, clock=lambda: clock.value)
    recorder.begin_observation(0, observation(), 105.)
    clock.value = 120.
    poses, scores = choices()
    selected, selected_pose = 1, poses[1].copy()
    if case == 'nonrigid':
        poses[0, 0, 0] = 2
    elif case == 'nonfinite':
        poses[0, 0, 3] = np.nan
    elif case == 'wrong_shape':
        poses = poses[:, :3]
    elif case == 'wrong_selected':
        selected_pose[0, 3] += .01
    elif case == 'second_tie':
        selected, selected_pose = 2, poses[2].copy()
    elif case == 'bad_score':
        scores[0] = np.nan
    with pytest.raises(ValueError):
        recorder.record_decision(0, candidate_poses=poses, scores=scores,
                                 selected_index=selected, selected_pose=selected_pose)
    assert (tmp_path / 'action_decisions.jsonl').read_bytes() == b''


def test_binding_uses_frozen_decision_and_does_not_mutate_command(tmp_path):
    recorder, clock, poses, decision = ready(tmp_path)
    original = deepcopy(decision)
    decision['candidates'][1]['position_m'][0] = 999.
    raw = command()
    bound = recorder.bind_contact(raw, position=poses[1, :3, 3], rotation=poses[1, :3, :3])
    assert 'action_binding' not in raw
    assert bound['action_binding']['position_m'] == [.4, 0., 0.]
    assert bound['action_binding']['decision_sha256'] == hashlib.sha256(canonical_json(original).encode()).hexdigest()
    assert set(bound) == set(raw) | {'action_binding'}
    assert 'physical_outcome' not in bound and 'outcome' not in bound


@pytest.mark.parametrize('field,value', [('transfer', 1), ('transfer', True), ('sequence', -1),
                                       ('dispatch_attempted', False), ('runtime_verification', 'full'),
                                       ('before_dispatch_wall_time_s', 120.),
                                       ('before_dispatch_wall_time_s', 119.9),
                                       ('action_binding', {})])
def test_stale_identity_time_or_non_dispatch_cannot_bind(tmp_path, field, value):
    recorder, clock, poses, decision = ready(tmp_path)
    raw = command()
    raw[field] = value
    with pytest.raises(ValueError):
        recorder.bind_contact(raw, position=poses[1, :3, 3], rotation=poses[1, :3, :3])


def test_fractional_dispatch_after_integral_decision_is_valid(tmp_path):
    recorder, clock, poses, decision = ready(tmp_path)
    raw = command()
    raw['before_dispatch_wall_time_s'] = 120.000001
    assert 'action_binding' in recorder.bind_contact(raw, position=poses[1, :3, 3], rotation=poses[1, :3, :3])


def test_pre_action_boundary_rejects_clock_regression_before_pregrasp_motion(tmp_path):
    recorder, clock, poses, decision = ready(tmp_path)
    for boundary in (119.999999, 120.):
        with pytest.raises(ValueError, match='first physical boundary'):
            recorder.assert_pre_action(0, boundary)
    assert recorder.assert_pre_action(0, 120.000001) is None
    with pytest.raises(ValueError, match='current transfer decision'):
        recorder.assert_pre_action(1, 130.)
    (tmp_path / 'action_decisions.jsonl').write_text('{}\n')
    with pytest.raises(ValueError, match='changed before the physical boundary'):
        recorder.assert_pre_action(0, 130.)


def test_different_contact_goal_is_not_a_binding(tmp_path):
    recorder, clock, poses, decision = ready(tmp_path)
    with pytest.raises(ValueError, match='contact request'):
        recorder.bind_contact(command(), position=poses[0, :3, 3], rotation=poses[0, :3, :3])


def test_new_observation_clears_old_choice_and_restarts_are_rejected(tmp_path):
    recorder, clock, poses, decision = ready(tmp_path)
    with pytest.raises(ValueError, match='already recorded'):
        recorder.begin_observation(0, observation(), 105.)
    with pytest.raises(ValueError, match='already recorded'):
        recorder.record_decision(0, candidate_poses=poses, scores=[.4, .8, .8],
                                 selected_index=1, selected_pose=poses[1])
    clock.value = 150.
    next_observation = observation()
    next_observation['capture_wall_time_s'] = 140.
    recorder.begin_observation(1, next_observation, 145.)
    raw = command()
    raw['transfer'] = 1
    raw['before_dispatch_wall_time_s'] = 160.
    with pytest.raises(ValueError, match='current transfer decision'):
        recorder.bind_contact(raw, position=poses[1, :3, 3], rotation=poses[1, :3, :3])
    with pytest.raises(ValueError, match='already exists'):
        ActionRecorder(tmp_path, config(), {})


def test_modified_observation_or_log_cannot_create_valid_binding(tmp_path):
    first = tmp_path / 'before-decision'
    recorder = ActionRecorder(first, config(), {}, clock=lambda: 110.)
    recorder.begin_observation(0, observation(), 105.)
    artifact = first / 'action_observations/transfer_0000/rgb.npy'
    artifact.chmod(0o644)
    artifact.write_bytes(b'changed')
    poses, scores = choices()
    with pytest.raises(ValueError, match='artifact changed'):
        recorder.record_decision(0, candidate_poses=poses, scores=scores,
                                 selected_index=1, selected_pose=poses[1])
    with pytest.raises(ValueError, match='previously failed'):
        recorder.record_decision(0, candidate_poses=poses, scores=scores,
                                 selected_index=1, selected_pose=poses[1])
    second = tmp_path / 'before-dispatch'
    recorder, clock, poses, decision = ready(second)
    (second / 'action_decisions.jsonl').write_text('{}\n')
    with pytest.raises(ValueError, match='changed before dispatch'):
        recorder.bind_contact(command(), position=poses[1, :3, 3], rotation=poses[1, :3, :3])


def test_unexpected_append_during_log_write_cannot_become_the_accepted_hash(tmp_path, monkeypatch):
    import action_recording
    recorder = ActionRecorder(tmp_path, config(), {}, clock=lambda: 110.)
    recorder.begin_observation(0, observation(), 105.)
    log_path = tmp_path / 'action_decisions.jsonl'
    original_fsync = action_recording.os.fsync
    def concurrent_append(descriptor):
        if action_recording.os.fstat(descriptor).st_ino == log_path.stat().st_ino:
            with log_path.open('ab') as extra:
                extra.write(b'{}\n')
        original_fsync(descriptor)
    monkeypatch.setattr(action_recording.os, 'fsync', concurrent_append)
    poses, scores = choices()
    with pytest.raises(ValueError, match='changed while the decision'):
        recorder.record_decision(0, candidate_poses=poses, scores=scores,
                                 selected_index=1, selected_pose=poses[1])
    with pytest.raises(ValueError, match='previously failed'):
        recorder.assert_pre_action(0, 130.)


def test_human_intervention_and_symlink_outputs_fail_before_recording(tmp_path):
    with pytest.raises(ValueError, match='human_intervention'):
        ActionRecorder(tmp_path / 'intervention', config(), {'human_intervention': {'enabled': True}})
    assert not (tmp_path / 'intervention').exists()
    (tmp_path / 'real').mkdir()
    (tmp_path / 'link').symlink_to(tmp_path / 'real', target_is_directory=True)
    with pytest.raises(ValueError, match='symlinks'):
        ActionRecorder(tmp_path / 'link' / 'output', config(), {})


def test_config_validation_import_requires_no_numeric_dependencies(tmp_path):
    import subprocess
    import action_recording
    source = Path(action_recording.__file__).resolve()
    code = """import importlib.util,sys
spec=importlib.util.spec_from_file_location('recording',sys.argv[1])
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
module.validate_config(dict(run_id='r/h1', action_frame='base', gripper_tool_id='tcp', sensor_frame_id='camera'))
assert 'numpy' not in sys.modules and 'scipy' not in sys.modules
"""
    subprocess.run([sys.executable, '-I', '-c', code, str(source)], check=True)
