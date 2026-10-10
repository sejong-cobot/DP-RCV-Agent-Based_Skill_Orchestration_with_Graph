"""CPU evidence for source-only RGB-D fitting without pose acceptance."""
import importlib
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


def fitting():
    assert importlib.util.find_spec('pose_depth_fitting') is not None
    return importlib.import_module('pose_depth_fitting')


def rectangle():
    rng = np.random.default_rng(52)
    half = np.array([.2, .15])
    points = np.c_[rng.uniform(-half, half, (1500, 2)), np.zeros(1500)]
    boundary = []
    for axis in (0, 1):
        for sign in (-1, 1):
            side = np.zeros((180, 3))
            side[:, axis] = sign*half[axis]
            side[:, 1-axis] = np.linspace(-half[1-axis], half[1-axis], 180)
            boundary.append(side)
    boundary = np.concatenate(boundary)
    points += rng.normal(0, .0001, points.shape)
    boundary += rng.normal(0, .0001, boundary.shape)
    initial = np.eye(4)
    initial[:3, :3] = Rotation.from_rotvec([.01, -.018, .012]).as_matrix()
    initial[:3, 3] = [.002, -.003, .004]
    return points, boundary, initial, [.4, .3, .24]


def test_full_observation_matches_existing_checked_source_fit_exactly():
    from pose_depth_refinement import refine_top_points
    args = rectangle()
    expected, checked = refine_top_points(*args)
    actual, evidence = fitting().fit_top_points(*args)
    np.testing.assert_array_equal(actual, expected)
    for name in ('translation_correction_m', 'rotation_correction_deg', 'plane_rms_m', 'edge_rms_m'):
        np.testing.assert_array_equal(evidence[name], checked[name])
    assert evidence['optimizer_calls'] == 1
    assert evidence['validation_performed'] is False
    assert evidence['held_observation'] is False


def test_missing_edge_is_omitted_without_rejection_or_synthetic_points():
    from pose_depth_refinement import refine_top_points
    points, boundary, initial, dims = rectangle()
    with pytest.raises(ValueError, match='all four visible edges'):
        refine_top_points(points, boundary[180:], initial, dims)
    actual, evidence = fitting().fit_top_points(points, boundary[180:], initial, dims)
    assert np.isfinite(actual).all()
    assert evidence['optimizer_calls'] == 1
    assert evidence['edge_observed_counts'][0] == 0
    assert evidence['edge_rms_m'][0] is None
    assert evidence['synthesized_points'] == 0


def test_sparse_observations_and_plane_only_do_not_use_visibility_minimums():
    points, boundary, initial, dims = rectangle()
    for subset in (boundary[::80], np.empty((0, 3))):
        actual, evidence = fitting().fit_top_points(points[::75], subset, initial, dims)
        assert np.isfinite(actual).all()
        assert evidence['fit_applied'] is True
        assert evidence['optimizer_calls'] == 1
        assert evidence['input_points'] < 300


def test_finite_optimizer_result_is_returned_despite_quality_or_convergence_flags(monkeypatch):
    module = fitting()
    calls = []
    delta = np.array([0., 0., 0., .025, .025, .025])
    def solve(*args, **kwargs):
        calls.append(1)
        return SimpleNamespace(x=delta, success=False, nfev=60, status=0)
    monkeypatch.setattr(module, 'least_squares', solve)
    args = rectangle()
    actual, evidence = module.fit_top_points(*args)
    np.testing.assert_allclose(actual[:3, 3], args[2][:3, 3]+args[2][:3, :3]@delta[3:])
    assert calls == [1] and evidence['optimizer_success'] is False
    assert evidence['translation_correction_m'] > .025
    assert evidence['plane_rms_m'] > .004
    assert evidence['fit_applied'] is True


def test_empty_observation_preserves_raw_without_an_optimizer_call(monkeypatch):
    module = fitting()
    monkeypatch.setattr(module, 'least_squares', lambda *a, **k: pytest.fail('no residuals to fit'))
    initial = np.eye(4)
    actual, evidence = module.fit_top_points(np.empty((0, 3)), np.empty((0, 3)), initial, [.4, .3, .24])
    np.testing.assert_array_equal(actual, initial)
    assert evidence['fit_applied'] is False and evidence['optimizer_calls'] == 0
    assert evidence['numerical_status'] == 'no_finite_surface_correspondences'


@pytest.mark.parametrize('outcome', ['exception', 'nonfinite'])
def test_undefined_numerical_result_preserves_raw_without_retry(monkeypatch, outcome):
    module = fitting()
    calls = []
    def solve(*args, **kwargs):
        calls.append(1)
        if outcome == 'exception':
            raise ValueError('non-finite numerical residual')
        return SimpleNamespace(x=np.full(6, np.nan), success=False, nfev=1, status=0)
    monkeypatch.setattr(module, 'least_squares', solve)
    args = rectangle()
    actual, evidence = module.fit_top_points(*args)
    np.testing.assert_array_equal(actual, args[2])
    assert calls == [1] and evidence['optimizer_calls'] == 1
    assert evidence['fit_applied'] is False


def test_mask_hole_does_not_become_a_synthetic_box_edge():
    module = fitting()
    mask = np.zeros((120, 140), np.uint8)
    mask[30:91, 30:111] = 1
    mask[50:71, 60:81] = 0
    depth = np.ones(mask.shape)
    frame = dict(depth=depth, intrinsics=np.array([[200., 0, 70.], [0, 200., 60.], [0, 0, 1.]]),
                 camera_to_base=np.eye(4))
    initial = np.eye(4); initial[2, 3] = 1.004
    actual, evidence = module.fit_depth(frame, mask, initial, [.4, .3, .24])
    assert np.isfinite(actual).all() and evidence['optimizer_calls'] == 1
    assert evidence['synthesized_points'] == 0
    assert evidence['boundary_points'] == 280  # only the measured exterior contour
