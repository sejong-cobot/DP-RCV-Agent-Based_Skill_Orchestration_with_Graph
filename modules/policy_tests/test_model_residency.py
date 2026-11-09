"""GPU service lifetimes at real graph boundaries, using CPU boundary doubles."""
import argparse
import json
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from test_unchecked_perception import frame


@pytest.mark.parametrize('mode', ['resident', 'phased'])
def test_two_observations_preserve_outputs_and_phase_lifetimes(tmp_path, monkeypatch, mode):
    import unchecked_perception as module

    live, created, calls = set(), [], []

    def constructor(name):
        def create(output, *args, **kwargs):
            if mode == 'phased':
                assert not live, f'Overlapping GPU services: {live}'
            live.add(name)
            created.append((name, output))

            def close():
                live.discard(name)

            def semantic(**kwargs):
                calls.append(name)
                masks = np.zeros((1, 96, 96), np.uint8)
                masks[0, 10:40, 10:40] = 255
                return dict(boxes=np.array([[10, 10, 40, 40]]), masks=masks,
                    scores=np.array([.8]), receipt=dict(inference_index=len(calls)))

            def pose(**kwargs):
                calls.append(name)
                return dict(pose=np.eye(4), object_pose=np.eye(4), pose_backend='foundationpose',
                    model_dimensions_m=np.array([.4, .3, .2]), model_id='reference', foundationpose_event=0)

            def grasp(**kwargs):
                calls.append(name)
                return dict(contact_tcp_pose=np.eye(4), candidate_id=2, score=.8,
                    cup_mask=[True]*6, event_index=0, validation_performed=False)

            return SimpleNamespace(close=close, segment_text=semantic,
                register_unchecked=pose, estimate_unchecked=grasp)
        return create

    for name, service in [('sam3', 'Sam3Service'), ('foundationpose', 'FoundationPoseEstimator'),
                          ('graspgen', 'SuctionGraspEstimator')]:
        monkeypatch.setattr(module, service, constructor(name))
    pipeline = module.UncheckedPerception(tmp_path, dict(model_residency=mode,
        sam3_python='python', sam3_repo='repo', sam3_checkpoint='weights'))
    if mode == 'phased':
        assert pipeline.prewarm_models()['deferred_until_skill'] is True
        assert not created
    results = [pipeline.select(dict(timestamp_s=index, cameras={'source': frame()})) for index in range(2)]
    assert calls == ['sam3', 'foundationpose', 'graspgen']*2
    for result in results:
        np.testing.assert_array_equal(result['grasp_tcp_pose'], np.eye(4))
        assert result['grasp']['candidate_id'] == 2
        assert result['selected']['model_id'] == 'reference'
        assert result['validation_performed'] is False
    assert len(created) == (6 if mode == 'phased' else 3)
    assert len({path for _, path in created}) == len(created)
    if mode == 'phased':
        assert not live
        assert pipeline.sam3_service is pipeline.pose_estimator is pipeline.grasp_estimator is None
        rows = [json.loads(line) for line in (tmp_path/'model_residency.jsonl').read_text().splitlines()]
        assert [row['session'] for row in rows] == [0, 0, 0, 1, 1, 1]
    pipeline.close()
    assert not live


def test_inference_error_releases_worker_and_does_not_keep_an_old_target(tmp_path):
    from unchecked_perception import UncheckedPerception

    pipeline = UncheckedPerception(tmp_path, dict(model_residency='phased'))
    closed = []
    def fail(**kwargs):
        raise RuntimeError('native model failure')
    pipeline.sam3_service = SimpleNamespace(segment_text=fail, close=lambda: closed.append(True))
    pipeline._selection_context = {'phase': 'grasped', 'old_target': True}
    with pytest.raises(RuntimeError, match='native model failure'):
        pipeline.segment(dict(timestamp_s=1, cameras={'source': frame()}))
    assert closed == [True] and pipeline.sam3_service is None
    assert pipeline._selection_context is None
    pipeline.close()


def test_foundationpose_close_drops_owned_models_before_emptying_cache(monkeypatch):
    import threading
    import torch
    from foundation_pose import FoundationPoseEstimator

    estimator = FoundationPoseEstimator.__new__(FoundationPoseEstimator)
    estimator.inference_lock = threading.RLock()
    model = torch.nn.Linear(2, 2)
    reference = weakref.ref(model)
    estimator.predictors = (model,)
    estimator.estimators = {'box': model}
    estimator.estimator = model
    del model
    emptied = []
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: True)
    def empty():
        assert reference() is None
        emptied.append(True)
    monkeypatch.setattr(torch.cuda, 'empty_cache', empty)
    estimator.close()
    estimator.close()
    assert emptied == [True, True] and estimator.predictors is None


def test_phased_policy_defers_planner_and_releases_it_before_next_observation(tmp_path, monkeypatch):
    import unchecked_perception
    from curobo_v2 import client
    from unchecked_worker import UncheckedWarehousePolicy

    events, folders = [], []
    perception = SimpleNamespace(prewarm_models=lambda: {'deferred_until_skill': True},
        segment=lambda observation: events.append('segment') or {}, close=lambda: None)
    monkeypatch.setattr(unchecked_perception, 'UncheckedPerception', lambda *args: perception)
    def planner(**kwargs):
        events.append('planner_start')
        folders.append(kwargs['output'])
        return SimpleNamespace(ready={'status': 'ready'}, close=lambda: events.append('planner_close'))
    monkeypatch.setattr(client, 'CuroboV2Client', planner)
    policy = UncheckedWarehousePolicy(None, tmp_path, dict(safe_clearance_z=.65, model_residency='phased'), 2)
    assert not events and policy.curobo_planner is None
    assert policy.model_startup['curobo_v2']['deferred_until_skill'] is True
    first = policy._ensure_planner()
    assert policy._ensure_planner() is first
    def request(op):
        events.append('observe')
        assert policy.curobo_planner is None
        return {}
    policy.request = request
    policy.segment()
    assert events == ['planner_start', 'planner_close', 'observe', 'segment']
    assert policy._ensure_planner() is not first
    assert len(folders) == 2 and folders[0] != folders[1]
    policy.close()


def test_residency_option_is_forwarded_and_rejects_unsupported_graphs():
    from migration_options import add_options, recipe_options, worker_arguments

    parser = argparse.ArgumentParser()
    add_options(parser)
    args = parser.parse_args(['--model-residency', 'phased', '--graph-profile', 'unchecked',
                              '--runtime-verification', 'none'])
    assert recipe_options(args)['model_residency'] == 'phased'
    command = worker_arguments(args)
    assert command[command.index('--model-residency')+1] == 'phased'
    args.runtime_verification = 'full'
    with pytest.raises(ValueError, match='Phased model residency requires'):
        recipe_options(args)


def test_planner_device_option_reaches_child_without_changing_perception(monkeypatch, tmp_path):
    import os
    from curobo_v2 import client
    from migration_options import add_options, recipe_options, worker_arguments

    parser = argparse.ArgumentParser()
    add_options(parser)
    args = parser.parse_args(['--curobo-cuda-visible-devices', 'GPU-planner'])
    recipe = recipe_options(args)
    assert recipe['curobo_cuda_visible_devices'] == 'GPU-planner'
    command = worker_arguments(args)
    assert command[command.index('--curobo-cuda-visible-devices') + 1] == 'GPU-planner'

    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-perception')
    launches = []
    process = SimpleNamespace(poll=lambda: 0)
    def start(command, **kwargs):
        launches.append(kwargs['env'])
        return process
    monkeypatch.setattr(client.subprocess, 'Popen', start)
    monkeypatch.setattr(client.CuroboV2Client, '_read', lambda *a, **kw: {'status': 'ready'})
    for selected in (recipe['curobo_cuda_visible_devices'], None, ''):
        planner = client.CuroboV2Client(output=tmp_path, cuda_visible_devices=selected)
        planner.close()
    assert [env['CUDA_VISIBLE_DEVICES'] for env in launches] == [
        'GPU-planner', 'GPU-perception', '']
    assert os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-perception'
