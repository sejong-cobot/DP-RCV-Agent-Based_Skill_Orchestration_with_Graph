"""CPU contracts for backend-neutral GraspGen input preprocessing."""

import os
import subprocess
import sys

import numpy as np
import pytest


def learned_pose_fixture(backend):
    height, width = 32, 32
    frame = {
        'rgb': np.full((height, width, 3), 120, np.uint8),
        'depth': np.linspace(.8, 1.1, height*width, dtype=np.float64).reshape(height, width),
        'intrinsics': np.array([[180., 0., 15.5], [0., 175., 15.5], [0., 0., 1.]]),
        'camera_to_base': np.array([[1., 0., 0., .4], [0., -1., 0., -.2],
                                    [0., 0., -1., 1.8], [0., 0., 0., 1.]]),
    }
    mask = np.zeros((height, width), np.uint8)
    mask[4:28, 4:28] = 255  # 576 measured points; retain the existing 512 gate.
    object_pose = np.eye(4)
    object_pose[:3, :3] = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    object_pose[:3, 3] = [.35, -.15, .72]
    top_pose = object_pose.copy()
    top_pose[:3, 3] += object_pose[:3, 2]*.1
    return frame, {'pose_backend': backend, 'mask': mask,
                   'object_pose': object_pose, 'pose': top_pose}


@pytest.mark.parametrize('backend', ['foundationpose+rgbd_refinement', 'wapr+rgbd_refinement'])
def test_prepare_model_points_accepts_explicit_learned_metric_backends(backend):
    from suction_grasp import prepare_model_points

    frame, obj = learned_pose_fixture(backend)
    points, evidence = prepare_model_points(frame, obj)
    valid = obj['mask'] > 0
    v, u = np.nonzero(valid)
    z = frame['depth'][v, u]
    camera = np.c_[(u-frame['intrinsics'][0, 2])*z/frame['intrinsics'][0, 0],
                   (v-frame['intrinsics'][1, 2])*z/frame['intrinsics'][1, 1], z]
    base = camera@frame['camera_to_base'][:3, :3].T+frame['camera_to_base'][:3, 3]
    expected = base@np.linalg.inv(obj['object_pose'])[:3, :3].T + np.linalg.inv(
        obj['object_pose'])[:3, 3]
    np.testing.assert_allclose(points, expected.astype(np.float32), atol=1e-7, rtol=0)
    assert evidence['observed_points'] == evidence['model_input_points'] == 576
    assert evidence['point_roundtrip_error_m'] < 1e-8


def test_prepare_model_points_still_rejects_geometry_backend():
    from suction_grasp import prepare_model_points

    frame, obj = learned_pose_fixture('geometry')
    with pytest.raises(ValueError, match='FoundationPose or WAPR'):
        prepare_model_points(frame, obj)


def test_grasp_and_unchecked_imports_do_not_reach_forbidden_pose_packages():
    code = r'''
import builtins
import sys

blocked = {'foundation_pose', 'estimater', 'Utils', 'nvdiffrast'}
original = builtins.__import__
def guarded(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0 and name.split('.', 1)[0] in blocked:
        raise AssertionError('forbidden import: ' + name)
    return original(name, globals, locals, fromlist, level)
builtins.__import__ = guarded
import suction_grasp
import unchecked_perception
assert not blocked.intersection(sys.modules)
print('backend-neutral grasp import ok')
'''
    result = subprocess.run([sys.executable, '-c', code], env=dict(os.environ),
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'backend-neutral grasp import ok'
