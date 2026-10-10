"""CPU contracts for bounding native crop preparation, not model inference."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


def adapter():
    path = Path(__file__).with_name('foundationpose_crop_batches.py')
    assert path.exists(), 'The bounded native crop adapter has not been implemented'
    spec = importlib.util.spec_from_file_location('crop_batches_under_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def native_fixture(shared_intrinsics):
    """Use every instance field of pinned FoundationPose BatchPoseData."""
    calls = []

    def crop(render_size, ob_in_cams, mesh, rgb, depth, K, *, marker=None):
        calls.append(dict(poses=ob_in_cams, rgb=rgb, depth=depth, K=K,
                          mesh=mesh, marker=marker, render_size=render_size))
        pose = torch.as_tensor(ob_in_cams).clone()
        count = len(pose)
        value = pose[:, 0, 3, None, None, None]
        return SimpleNamespace(
            rgbAs=value.expand(count, 3, 2, 2).clone(),
            rgbBs=(value + 1).expand(count, 3, 2, 2).clone(),
            depthAs=None if shared_intrinsics else value.expand(count, 1, 2, 2).clone(),
            depthBs=None if shared_intrinsics else (value + 2).expand(count, 1, 2, 2).clone(),
            normalAs=None, normalBs=None, poseA=pose, poseB=None,
            maskAs=None, maskBs=None,
            xyz_mapAs=(value + 3).expand(count, 3, 2, 2).clone(),
            xyz_mapBs=(value + 4).expand(count, 3, 2, 2).clone(),
            tf_to_crops=torch.eye(3, dtype=pose.dtype).expand(count, 3, 3).clone(),
            crop_masks=None,
            Ks=torch.as_tensor(K)[None] if shared_intrinsics else torch.as_tensor(K)[None].expand(count, 3, 3),
            model_pts=None, mesh_diameters=pose[:, 0, 3] + .5, labels=None)

    return crop, calls


def inputs(count):
    poses = np.tile(np.eye(4), (count, 1, 1))
    poses[:, 0, 3] = np.arange(count)
    return dict(render_size=(160, 160), ob_in_cams=poses, mesh=object(),
                rgb=np.zeros((9, 7, 3), np.uint8), depth=np.ones((9, 7)), K=np.eye(3),
                marker=object())


@pytest.mark.parametrize('shared_intrinsics', [False, True])
@pytest.mark.parametrize('count', [33, 65, 252])
def test_all_crop_fields_match_unchunked_and_keep_every_pose_in_order(shared_intrinsics, count):
    original, calls = native_fixture(shared_intrinsics)
    module = SimpleNamespace(make_crop_data_batch=original)
    kwargs = inputs(count)
    expected = original(**kwargs)
    calls.clear()
    receipt = adapter().install_crop_batching(batch_size=32, modules={'test': module})
    actual = module.make_crop_data_batch(**kwargs)
    assert vars(actual).keys() == vars(expected).keys()
    for name, value in vars(expected).items():
        if value is None:
            assert getattr(actual, name) is None
        else:
            torch.testing.assert_close(getattr(actual, name), value, rtol=0, atol=0)
    assert [len(c['poses']) for c in calls] == [32]*(count//32) + ([count % 32] if count % 32 else [])
    for call in calls:
        for key in ('rgb', 'depth', 'K', 'mesh', 'marker'):
            assert call[key] is kwargs[key]
        assert np.shares_memory(call['poses'], kwargs['ob_in_cams'])
    stats = receipt['helpers']['test']
    assert stats['helper_calls'] == 1
    assert stats['native_crop_calls'] == len(calls)
    assert stats['pose_count'] == count
    assert stats['maximum_native_batch'] == 32
    assert actual.Ks.shape[0] == (1 if shared_intrinsics else count)


def test_small_batch_preserves_native_output_identity_and_positional_contract():
    output = object()
    calls = []

    def crop(render_size, ob_in_cams, mesh, **kwargs):
        calls.append((render_size, ob_in_cams, mesh, kwargs))
        return output

    module = SimpleNamespace(make_crop_data_batch=crop)
    adapter().install_crop_batching(batch_size=32, modules={'test': module})
    poses, mesh = np.zeros((1, 4, 4)), object()
    assert module.make_crop_data_batch((160, 160), poses, mesh, flag=True) is output
    assert len(calls) == 1 and calls[0][1] is poses and calls[0][2] is mesh
    assert calls[0][3] == {'flag': True}


def test_tensor_pose_slices_keep_positional_arguments_and_input_storage():
    original, calls = native_fixture(False)
    module = SimpleNamespace(make_crop_data_batch=original)
    adapter().install_crop_batching(batch_size=32, modules={'score': module})
    kwargs = inputs(65)
    poses = torch.as_tensor(kwargs.pop('ob_in_cams'))
    before = poses.clone()
    render_size = kwargs.pop('render_size')
    result = module.make_crop_data_batch(render_size, poses, **kwargs)
    torch.testing.assert_close(result.poseA, before, rtol=0, atol=0)
    torch.testing.assert_close(poses, before, rtol=0, atol=0)
    assert [len(c['poses']) for c in calls] == [32, 32, 1]
    assert all(c['poses'].untyped_storage().data_ptr() == poses.untyped_storage().data_ptr()
               for c in calls)


def test_single_pose_microbatches_keep_refiner_shared_intrinsics():
    original, _ = native_fixture(True)

    def refine_crop(render_size, ob_in_cams, mesh, rgb, depth, K, xyz_map, *, marker=None):
        return original(render_size, ob_in_cams, mesh, rgb, depth, K, marker=marker)

    module = SimpleNamespace(make_crop_data_batch=refine_crop)
    adapter().install_crop_batching(batch_size=1, modules={'refiner': module})
    result = module.make_crop_data_batch(**inputs(3), xyz_map=torch.ones((9, 7, 3)))
    assert result.poseA.shape == (3, 4, 4)
    assert result.Ks.shape == (1, 3, 3)


def test_install_is_idempotent_and_does_not_touch_predict_or_network():
    original, calls = native_fixture(False)
    predict, model = object(), object()
    module = SimpleNamespace(make_crop_data_batch=original, predict=predict, model=model)
    install = adapter().install_crop_batching
    first = install(batch_size=32, modules={'score': module})
    wrapper = module.make_crop_data_batch
    second = install(batch_size=32, modules={'score': module})
    assert module.make_crop_data_batch is wrapper
    assert module.predict is predict and module.model is model
    module.make_crop_data_batch(**inputs(65))
    assert len(calls) == 3
    assert first['helpers']['score'] is second['helpers']['score']
    assert first['helpers']['score']['native_crop_calls'] == 3


def test_native_exception_stops_remaining_chunks_without_retry():
    calls = []
    failure = RuntimeError('native crop allocation failed')
    original, _ = native_fixture(False)

    def crop(render_size, ob_in_cams, mesh, rgb, depth, K, *, marker=None):
        calls.append(len(ob_in_cams))
        if len(calls) == 2:
            raise failure
        return original(render_size, ob_in_cams, mesh, rgb, depth, K, marker=marker)

    module = SimpleNamespace(make_crop_data_batch=crop)
    receipt = adapter().install_crop_batching(batch_size=32, modules={'test': module})
    with pytest.raises(RuntimeError) as caught:
        module.make_crop_data_batch(**inputs(252))
    assert caught.value is failure
    assert calls == [32, 32]
    assert receipt['helpers']['test']['native_crop_calls'] == 2


def test_joint_candidate_score_operation_still_receives_all_252_crops():
    original, _ = native_fixture(False)
    module = SimpleNamespace(make_crop_data_batch=original)
    kwargs = inputs(252)
    expected = original(**kwargs).poseA[:, 0, 3]
    install = adapter().install_crop_batching
    install(batch_size=32, modules={'score': module})
    # A cross-candidate operation would change if scoring were microbatched.
    values = module.make_crop_data_batch(**kwargs).poseA[:, 0, 3]
    assert len(values) == 252
    torch.testing.assert_close(values-values.mean(), expected-expected.mean(), rtol=0, atol=0)


@pytest.mark.parametrize('batch_size', [0, -1, 1.5, True])
def test_batch_size_is_fixed_positive_integer_configuration(batch_size):
    with pytest.raises(ValueError):
        adapter().install_crop_batching(batch_size=batch_size, modules={})
