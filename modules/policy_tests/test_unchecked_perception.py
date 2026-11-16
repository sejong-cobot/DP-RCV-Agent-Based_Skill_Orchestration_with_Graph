"""CPU behavior at learned-model boundaries; no claim of neural inference."""
import json
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest


def test_none_reference_catalog_reads_selected_files_without_provenance_acceptance(tmp_path):
    from foundation_pose import load_reference_models
    mesh = tmp_path/'object.obj'
    mesh.write_text('v 0 0 0\n')
    manifest = tmp_path/'model.json'
    manifest.write_text(json.dumps(dict(source_kind='independent_rgbd_reconstruction',
        model='object.obj', model_sha256='outdated-receipt', dimensions_m=[.4, .3, .24],
        top_center_in_model=[0, 0, .12])))
    catalog = tmp_path/'catalog.json'
    catalog.write_text(json.dumps(dict(source_kind='independent_rgbd_model_catalog', models=[
        dict(model_id='box', manifest='model.json', manifest_sha256='outdated-receipt')])))
    with pytest.raises(ValueError, match='hash mismatch'):
        load_reference_models(catalog)
    models = load_reference_models(catalog, validation_mode='none')
    assert models[0]['model_path'] == mesh
    assert models[0]['manifest']['dimensions_m'][2] == .24


def test_none_residency_reports_actual_cpu_tensors_without_acceptance():
    import torch
    from graspgen_infer import resident_parameter_devices
    model = torch.nn.Linear(2, 2)
    with pytest.raises(ValueError, match='wrong device'):
        resident_parameter_devices({'actual': model}, 'cuda')
    assert resident_parameter_devices({'actual': model}, 'cuda', validation_mode='none') == {'actual': ['cpu']}


def test_none_sam3_prewarm_propagates_startup_mode_without_hash_gate(tmp_path, monkeypatch):
    import sam3_service as module
    calls = []
    monkeypatch.setattr(module, 'validate_residency', lambda *a: pytest.fail('startup attestation gate'))
    process = SimpleNamespace(pid=42, poll=lambda: None)
    def popen(command, **kwargs):
        calls.append(command)
        return process
    monkeypatch.setattr(module.subprocess, 'Popen', popen)
    service = module.Sam3Service(tmp_path, python='/unused', repo=tmp_path, checkpoint=tmp_path/'weight',
                                 validation_mode='none')
    service._reply = lambda: dict(ready=dict(checkpoint_sha256='actual-unpinned', worker_pid=42))
    ready = service.prewarm()
    assert calls[0][-2:] == ['--validation-mode', 'none']
    assert ready['checkpoint_sha256'] == 'actual-unpinned'
    service.process = None
    service.close()


def test_none_training_binding_reads_actual_paths_without_pin_validation(tmp_path, monkeypatch):
    from adaptive_suction import providers
    config = tmp_path/'config.yml'
    config.write_text('actual configuration')
    rows = []
    for mode in ('generator', 'discriminator'):
        checkpoint = tmp_path/f'{mode}.pth'
        checkpoint.write_text(mode)
        rows.append(dict(mode=mode, checkpoint=str(checkpoint), checkpoint_sha256='old-hash'))
    (tmp_path/'protocol.json').write_text(json.dumps(dict(arguments=dict(config=str(config), vendor='/vendor'))))
    (tmp_path/'training_complete.json').write_text(json.dumps(dict(models=rows)))
    monkeypatch.setattr(providers, 'validate_profile_binding', lambda *a: pytest.fail('binding acceptance'))
    binding = providers.verify_training_profile(providers.approved_profile('finetuned_six_cup_v1'),
                                                tmp_path, validation_mode='none')
    assert binding['weights']['generator']['path'] == str(tmp_path/'generator.pth')
    assert binding['weights']['generator']['sha256'] == providers.sha(tmp_path/'generator.pth')


def test_none_provider_loads_once_and_passes_mode_to_nested_runtime(tmp_path, monkeypatch):
    import torch

    from examples.isaac_warehouse.adaptive_suction import inference_server as module
    monkeypatch.setattr(module, 'verify_training_profile', lambda *a, **kw: {'read_only': kw})
    monkeypatch.setattr(module, 'validate_profile_binding', lambda *a: pytest.fail('binding gate'))
    monkeypatch.setattr(module, 'validate_result', lambda *a: pytest.fail('metadata gate'))
    constructed = []
    def factory(*args, **kwargs):
        constructed.append(kwargs)
        return SimpleNamespace(binding={'actual': 'unpinned'}, generator=torch.nn.Linear(1, 1),
            discriminator=torch.nn.Linear(1, 1), load_seconds=.1, requests=0, device='cpu', provenance={})
    runtime = module.TrainedProviderRuntime(tmp_path, runtime_factory=factory, validation_mode='none')
    assert runtime.runtime is None
    first, second = runtime.prewarm(), runtime.prewarm()
    assert constructed == [dict(device='cuda', variant='finetuned', validation_mode='none')]
    assert first['model_load_count'] == second['model_load_count'] == 1
    assert first['resident_parameter_devices'] == {'generator': ['cpu'], 'discriminator': ['cpu']}
    assert first['validation_performed'] is False


def test_none_nested_training_runtime_forwards_mode_without_provenance_rejection(tmp_path, monkeypatch):
    import torch

    from examples.isaac_warehouse.graspgen_training import infer as module
    binding = dict(vendor='vendor', config='config', weights={mode: dict(path=mode, sha256='old')
                   for mode in ('generator', 'discriminator')})
    bindings, loaded = [], []
    def read(*args, **kwargs):
        bindings.append(kwargs)
        return binding
    def build(mode, **kwargs):
        loaded.append((mode, kwargs))
        return torch.nn.Linear(1, 1), object(), dict(loaded_sha256='new', official_config_sha256='new')
    monkeypatch.setattr(module, 'selected_training_run', read)
    monkeypatch.setattr(module, 'build_model', build)
    monkeypatch.setattr(module, 'validate_loaded_provenance', lambda *a: pytest.fail('loaded provenance gate'))
    runtime = module.FineTunedGraspGenRuntime(tmp_path, device='cpu', validation_mode='none')
    assert bindings == [{'validation_mode': 'none'}]
    assert [row[0] for row in loaded] == ['generator', 'discriminator']
    assert all(row[1]['validation_mode'] == 'none' for row in loaded)
    runtime.close()


def test_unchecked_session_constructors_receive_none_mode(tmp_path, monkeypatch):
    import unchecked_perception as module
    calls = []
    def constructor(*args, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(prewarm=lambda: {'validation_performed': False}, close=lambda: None)
    for name in ('Sam3Service', 'SuctionGraspEstimator'):
        monkeypatch.setattr(module, name, constructor)
    monkeypatch.setitem(sys.modules, 'foundation_pose', SimpleNamespace(
        DEFAULT_MODEL='default-model', FoundationPoseEstimator=constructor))
    session = module.UncheckedPerception(tmp_path, dict(sam3_python='python', sam3_repo='repo', sam3_checkpoint='weight'))
    result = session.prewarm_models()
    assert len(calls) == 3 and all(c['validation_mode'] == 'none' for c in calls)
    assert result['validation_mode'] == 'none'
    session.close()


def test_none_point_adapter_has_no_minimum_quality_count_or_metric_extent_gate(tmp_path):
    from adaptive_suction.providers import point_only_input

    from examples.isaac_warehouse.graspgen_training.model import prepare_points
    points = np.arange(36, dtype=np.float32).reshape(12, 3)
    source, target = tmp_path/'input.npz', tmp_path/'points.npz'
    np.savez(source, points=points)
    with pytest.raises(ValueError, match='at least64'):
        point_only_input(source, target)
    point_only_input(source, target, validation_mode='none')
    result = prepare_points(points, seed=0, num_points=64, kappa=3.764, grid=.01,
                            validation_mode='none')
    assert len(result['points']) == 12
    np.testing.assert_allclose(result['points'] + result['center'], points[result['point_indices']])


def frame(n=96):
    rgb = np.zeros((n, n, 3), np.uint8)
    rgb[10:40, 10:40] = [170, 120, 70]
    rgb[50:80, 50:80] = [170, 120, 70]
    camera = np.diag([1., -1., -1., 1.])
    camera[2, 3] = 2.
    return dict(rgb=rgb, depth=np.ones((n, n), np.float32),
                intrinsics=np.array([[100., 0., 0.], [0., 100., 0.], [0., 0., 1.]]),
                camera_to_base=camera)


def test_unchecked_entrypoint_exists():
    import importlib.util
    assert importlib.util.find_spec('unchecked_perception') is not None


def test_fp_register_fits_depth_once_without_reference_or_pose_acceptance(tmp_path, monkeypatch):
    from foundation_pose import FoundationPoseEstimator
    assert hasattr(FoundationPoseEstimator, 'register_unchecked')
    import foundation_pose
    monkeypatch.setattr(foundation_pose, 'select_reference_model', lambda *a, **k: pytest.fail('identity gate'))
    estimator = FoundationPoseEstimator.__new__(FoundationPoseEstimator)
    estimator.output, estimator.events = tmp_path, []
    estimator.inference_lock = threading.RLock()
    estimator.models = [dict(model_id='wide', manifest=dict(dimensions_m=[.8, .5, .3]), manifest_sha256='m1'),
                        dict(model_id='near', manifest=dict(dimensions_m=[.4, .3, .2]), manifest_sha256='m2')]
    def activate(model):
        estimator.manifest = dict(model_sha256='mesh')
        estimator.dimensions = np.array(model['manifest']['dimensions_m'])
        estimator.top_offset = np.array([0., 0., .1])
        estimator.estimator = object()
    estimator._activate_model = activate
    estimator.predictor_cache_ids = lambda: dict(score=1, refiner=2)
    calls = []
    raw = np.eye(4)
    raw[:3, 3] = [3., 4., 5.]
    def network(*args, **kwargs):
        calls.append(kwargs)
        return raw.copy()
    estimator._run_network = network
    import importlib
    assert importlib.util.find_spec('pose_depth_fitting') is not None
    import pose_depth_fitting
    fit_calls = []
    def fit(frame, mask, initial, dimensions):
        fit_calls.append(initial.copy())
        result = initial.copy()
        result[2, 3] += .004
        return result, dict(fit_applied=True, optimizer_calls=1, validation_performed=False)
    monkeypatch.setattr(pose_depth_fitting, 'fit_depth', fit)
    f = frame()
    result = estimator.register_unchecked(f, np.ones((96, 96), np.uint8), dimensions_xy=[.2, .1], label='box')
    assert len(calls) == 1 and calls[0]['validate_output'] is False
    assert result['model_id'] == 'near'  # even a large nearest-model residual never rejects
    expected = f['camera_to_base'] @ raw
    expected[2, 3] += .004
    np.testing.assert_allclose(result['object_pose'], expected)
    assert len(fit_calls) == 1
    assert result['pose_backend'] == 'foundationpose+rgbd_fitting'
    record = json.loads((tmp_path/'inference.jsonl').read_text())
    assert record['validation_performed'] is False and record['accepted'] is None
    assert record['depth_refinement']['optimizer_calls'] == 1
    assert record['raw_top_pose'] != record['top_pose']


def test_grasp_uses_single_raw_score_argmax_without_geometric_correction(tmp_path, monkeypatch):
    from suction_grasp import FLIP_TO_APPROACH, SuctionGraspEstimator
    assert hasattr(SuctionGraspEstimator, 'estimate_unchecked')
    import grasp_candidate_selection
    monkeypatch.setattr(grasp_candidate_selection, 'filter_candidates', lambda *a, **k: pytest.fail('cup/IK gate'))
    estimator = SuctionGraspEstimator.__new__(SuctionGraspEstimator)
    estimator.output, estimator.events, estimator.seed = tmp_path, [], 7
    estimator.profile = dict(gripper_name='six', score_semantics='rank', profile_sha256='profile')
    estimator.model_profile = 'finetuned_six_cup_v1'
    calls = []
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[1, :3, 3] = [.30, -.40, .20]  # violates old contact/center/offset limits
    scores = np.array([.2, .9, .9])
    def infer(input_path, output_path, seed, **kwargs):
        calls.append((seed, kwargs))
        np.savez(output_path, contact_poses=poses, scores=scores)
        return poses, scores, dict(contact_frame_convention='seal_origin_z_outward', active_cup_mask=[True]*6)
    estimator.infer = infer
    f = frame(8)  # fewer than legacy512 points; no observed-support acceptance threshold
    obj = dict(pose=np.eye(4), object_pose=np.eye(4), mask=np.ones((8, 8), np.uint8), pose_backend='foundationpose')
    obj['object_pose'][:3, 3] = [1., 2., 3.]
    result = estimator.estimate_unchecked(f, obj, label='box', timestamp_s=4.)
    assert calls == [(7, {'validation_mode': 'none'})]
    assert result['candidate_id'] == 1 and result['score'] == .9
    np.testing.assert_array_equal(result['contact_tcp_pose'], obj['object_pose'] @ poses[1] @ FLIP_TO_APPROACH)
    assert result['validation_performed'] is False
    record = json.loads((tmp_path/'inference.jsonl').read_text())
    assert len(record['attempts']) == 1 and record['accepted'] is None
    assert record['selection_mode'] == 'highest_model_score'


@pytest.mark.parametrize('backend', ['foundationpose', 'wapr'])
def test_select_uses_one_source_semantic_call_and_rule_then_one_fp_gg(tmp_path, monkeypatch, backend):
    import unchecked_perception as module
    pipeline = module.UncheckedPerception(tmp_path, {'pose_backend': backend})
    calls = []
    masks = np.zeros((2, 96, 96), np.uint8)
    masks[0, 10:40, 10:40] = 255
    masks[1, 50:80, 50:80] = 255
    def semantic(**kwargs):
        calls.append('sam3')
        assert kwargs['validation_mode'] == 'none'
        return dict(boxes=np.array([[10, 10, 40, 40], [50, 50, 80, 80]]), masks=masks,
                    scores=np.array([.2, .99]), receipt=dict(inference_index=0, worker_pid=1))
    def pose(frame, mask, **kwargs):
        calls.append(backend)
        return dict(pose=np.eye(4), object_pose=np.eye(4), pose_backend=backend,
                    model_dimensions_m=np.array([.4, .3, .2]), model_id='reference',
                    **{backend+'_event': 0})
    def grasp(frame, obj, **kwargs):
        calls.append('gg')
        return dict(contact_tcp_pose=np.eye(4), top_to_tcp=np.eye(4), tcp_to_top=np.eye(4),
                    candidate_id=2, score=.8, cup_mask=[True]*6, event_index=0, validation_performed=False)
    pipeline.sam3_service = SimpleNamespace(segment_text=semantic, close=lambda: None)
    pipeline.pose_estimator = SimpleNamespace(register_unchecked=pose)
    pipeline.grasp_estimator = SimpleNamespace(estimate_unchecked=grasp, close=lambda: None)
    source = frame()
    result = pipeline.select(dict(timestamp_s=2., cameras={'source': source, 'target': {'unused': True}}))
    assert calls == ['sam3', backend, 'gg']
    assert result['evidence'][backend+'_event'] == 0
    assert result['evidence']['pose_event'] == 0
    assert result['selected']['sam3_instance_index'] == 0  # closest, not highest semantic score
    assert result['selected']['camera'] == 'source'
    assert result['selected_proposal_index'] == 0
    assert len(result['proposals']) == 2
    assert result['validation_performed'] is False
    np.testing.assert_array_equal(result['grasp_tcp_pose'], np.eye(4))
    pipeline.close()


def test_no_proposal_does_not_invent_pose_or_retry(tmp_path):
    from unchecked_perception import UncheckedPerception
    pipeline = UncheckedPerception(tmp_path, {})
    calls = []
    def semantic(**kwargs):
        calls.append(1)
        return dict(boxes=np.empty((0, 4)), masks=np.empty((0, 96, 96), np.uint8), scores=np.empty(0),
                    receipt=dict(inference_index=0))
    pipeline.sam3_service = SimpleNamespace(segment_text=semantic, close=lambda: None)
    with pytest.raises(RuntimeError, match='no measured source proposal'):
        pipeline.select(dict(timestamp_s=2., cameras={'source': frame()}))
    assert calls == [1]
    pipeline.close()


def test_sam3_none_output_conversion_does_not_apply_post_model_acceptance():
    from sam3_service import normalize_output
    data = dict(boxes=np.array([[4., 4., 1., 1.]]), scores=np.array([1.2]),
                masks=np.ones((1, 1, 8, 8), bool))
    with pytest.raises(ValueError):
        normalize_output(data, (8, 8))
    value = normalize_output(data, (8, 8), validation_mode='none')
    assert value['scores'][0] == pytest.approx(1.2)
    np.testing.assert_array_equal(value['boxes'], data['boxes'])


def test_native_fp_none_path_preserves_raw_return_and_restores_torch_defaults():
    import torch
    from foundation_pose import FoundationPoseEstimator
    instance = FoundationPoseEstimator.__new__(FoundationPoseEstimator)
    instance.register_device = 'cpu'
    raw = np.eye(4)
    raw[0, 0] = 2.  # It is not our adapter's role to reject raw NN output in none mode.
    calls = []
    def register(**kwargs):
        calls.append(kwargs)
        return raw
    instance.estimator = SimpleNamespace(register=register)
    before = (torch.get_default_dtype(), torch.tensor(0.).device)
    out = instance._run_network(frame(8), np.ones((8, 8), bool), 5, None, validate_output=False)
    np.testing.assert_array_equal(out, raw)
    assert len(calls) == 1
    assert (torch.get_default_dtype(), torch.tensor(0.).device) == before
    with pytest.raises(ValueError, match='rigid'):
        instance._run_network(frame(8), np.ones((8, 8), bool), 5, None)


def test_grasp_model_exception_is_one_call_and_recorded_without_retry(tmp_path):
    from suction_grasp import SuctionGraspEstimator
    estimator = SuctionGraspEstimator.__new__(SuctionGraspEstimator)
    estimator.output, estimator.events, estimator.seed = tmp_path, [], 0
    estimator.profile = dict(gripper_name='six', score_semantics='rank', profile_sha256='p')
    estimator.model_profile = 'finetuned_six_cup_v1'
    calls = []
    def infer(*args, **kwargs):
        calls.append(1)
        raise RuntimeError('model unavailable')
    estimator.infer = infer
    obj = dict(mask=np.ones((8, 8)), pose=np.eye(4), object_pose=np.eye(4))
    with pytest.raises(RuntimeError, match='model unavailable'):
        estimator.estimate_unchecked(frame(8), obj, label='failed', timestamp_s=1.)
    assert calls == [1]
    record = json.loads((tmp_path/'inference.jsonl').read_text())
    assert record['accepted'] is None and record['validation_performed'] is False
    assert record['error'] == 'model unavailable'


def test_inference_worker_forwards_none_mode_without_changing_checked_default(tmp_path, monkeypatch):
    import io
    import os

    import graspgen_infer
    requests = [dict(operation='infer', request_id='r1', input='input.npz', output=str(tmp_path/'a.npz'),
                     seed=0, num_grasps=3, num_points=64, validation_mode='none'),
                dict(operation='infer', request_id='r2', input='input.npz', output=str(tmp_path/'b.npz'),
                     seed=0, num_grasps=3, num_points=64)]
    calls = []
    def infer(*args, **kwargs):
        calls.append(kwargs)
        return {}
    monkeypatch.setattr(graspgen_infer.sys, 'stdin', io.StringIO('\n'.join(map(json.dumps, requests))))
    monkeypatch.setattr(graspgen_infer, 'write_metadata', lambda *a, **k: None)
    read_fd, write_fd = os.pipe()
    graspgen_infer.serve(SimpleNamespace(infer=infer), write_fd)
    with os.fdopen(read_fd) as responses:
        records = [json.loads(line) for line in responses]
    assert all(row.get('ok', True) for row in records)
    assert calls[0]['validation_mode'] == 'none'
    assert 'validation_mode' not in calls[1]


def test_measured_top_has_no_size_tilt_or_image_border_acceptance():
    from unchecked_perception import measure_top
    x, y = np.meshgrid(np.linspace(0, .03, 12), np.linspace(0, .02, 12))
    points = np.c_[x.ravel(), y.ravel(), (.6*x + .2*y).ravel()]
    result = measure_top(points)
    assert result['size'][0] < .1  # would fail old carton/cup footprint limits
    assert result['normal'][2] < .965  # would fail old tilt acceptance
    assert result['validation_performed'] is False
