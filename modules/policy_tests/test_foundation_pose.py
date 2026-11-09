"""Pose convention, learned-estimator routing and fail-closed sensor boundary."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from foundation_pose import FoundationPoseEstimator, rigid_pose  # noqa: E402
from perception import Perception  # noqa: E402
from pose_depth_refinement import refine_top_points  # noqa: E402


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('sample', [None, 17, 1000])
def test_bounded_mesh_diameter_preserves_native_values_and_random_stream(dtype, sample):
    from foundationpose_mesh import sampled_mesh_diameter

    points = np.random.default_rng(12).normal(size=(53, 3)).astype(dtype)
    points[5] = points[3]  # Duplicate mesh vertices still participate.
    original = points.copy()
    np.random.seed(231)
    chosen = points if sample is None else points[np.random.choice(
        len(points), size=min(sample, len(points)), replace=False)]
    expected = np.linalg.norm(chosen[None] - chosen[:, None], axis=-1).max()
    following = np.random.random(8)
    for block_rows in (1, 7, 128):
        np.random.seed(231)
        actual = sampled_mesh_diameter(points, sample, block_rows=block_rows)
        assert actual.dtype == expected.dtype
        assert actual.tobytes() == expected.tobytes()
        np.testing.assert_array_equal(np.random.random(8), following)
    np.testing.assert_array_equal(points, original)


def test_bounded_mesh_diameter_preserves_empty_and_nonfinite_behavior():
    from foundationpose_mesh import sampled_mesh_diameter

    with pytest.raises(ValueError, match='zero-size'):
        sampled_mesh_diameter(np.empty((0, 3)), None)
    points = np.array([[0., 0., 0.], [np.nan, 1., 0.]])
    assert np.isnan(sampled_mesh_diameter(points, None, block_rows=1))


def test_mesh_initialization_changes_one_native_instance_without_global_patches():
    from foundationpose_mesh import instantiate_native

    called = []
    def diameter(model_pts=None, mesh=None, n_sample=1000):
        called.append((mesh, n_sample))
        return np.linalg.norm(model_pts[None] - model_pts[:, None], axis=-1).max()
    scope = {'compute_mesh_diameter': diameter}
    exec('''class Native:
    def __init__(self, points, predictor):
        self.predictor = predictor
        self.reset_object(points)
    def reset_object(self, points):
        self.diameter = compute_mesh_diameter(model_pts=points, n_sample=None)
''', scope)
    native = scope['Native']
    original_reset = native.reset_object
    points = np.array([[0., 0., 0.], [3., 4., 0.]])
    predictor = object()
    first = instantiate_native(native, points, predictor)
    assert type(first) is native and first.predictor is predictor
    assert first.diameter == 5. and not called
    second = native(points, predictor)
    assert second.diameter == first.diameter and called == [(None, None)]
    assert native.reset_object is original_reset
    assert original_reset.__globals__['compute_mesh_diameter'] is diameter


def frame():
    calibration = np.eye(4)
    calibration[:3, :3] = Rotation.from_euler("xyz", [0.3, -0.2, 0.5]).as_matrix()
    calibration[:3, 3] = [1, 2, 3]
    return dict(rgb=np.full((20, 20, 3), 128, np.uint8), depth=np.ones((20, 20), np.float32),
                intrinsics=np.array([[100, 0, 10], [0, 100, 10], [0, 0, 1.0]]),
                camera_to_base=calibration)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('strided', [False, True])
@pytest.mark.parametrize('overhead', [False, True])
def test_coordinate_planes_preserve_rgbd_pixel_geometry(dtype, strided, overhead):
    observation = frame()
    depth = np.random.default_rng(81).uniform(.1, 3., (20, 20)).astype(dtype)
    observation['depth'] = depth[:, ::-2] if strided else depth
    for field in ('intrinsics', 'camera_to_base'):
        observation[field] = observation[field].astype(dtype)
    if overhead:
        observation['camera_to_base'] = np.diag([1., -1., -1., 1.]).astype(dtype)
        observation['camera_to_base'][:3, 3] = [.785, -.585, 2.35]
    copies = {key: value.copy() for key, value in observation.items()}
    for value in observation.values():
        value.flags.writeable = False
    depth = np.asarray(observation['depth'], dtype=np.float32)
    v, u = np.indices(depth.shape, dtype=np.float32)
    k, transform = observation['intrinsics'], observation['camera_to_base']
    camera = np.stack([(u-k[0,2])*depth/k[0,0],
                       (v-k[1,2])*depth/k[1,1], depth], axis=-1)
    expected = camera @ transform[:3,:3].T + transform[:3,3]
    actual = Perception.organized_points(observation)
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.flags.c_contiguous and actual.flags.writeable
    np.testing.assert_allclose(actual, expected, rtol=0, atol=16*np.finfo(expected.dtype).eps)
    if overhead:
        np.testing.assert_array_equal(actual, expected)
    # Downstream masks and coordinate selection still refer to the same pixels.
    mask = np.indices(depth.shape).sum(axis=0) % 3 == 0
    np.testing.assert_allclose(actual[mask, :2], expected[mask, :2], rtol=0,
                               atol=16*np.finfo(expected.dtype).eps)
    for key, original in copies.items():
        np.testing.assert_array_equal(observation[key], original)


def test_coordinate_planes_preserve_invalid_depth_and_empty_frames():
    observation = frame()
    observation['depth'][0, :4] = [0., np.nan, np.inf, -np.inf]
    depth = observation['depth']; k = observation['intrinsics']
    v, u = np.indices(depth.shape, dtype=np.float32)
    with np.errstate(invalid='ignore'):
        camera = np.stack([(u-k[0,2])*depth/k[0,0],
                           (v-k[1,2])*depth/k[1,1], depth], axis=-1)
        transform = observation['camera_to_base']
        expected = camera @ transform[:3,:3].T + transform[:3,3]
        actual = Perception.organized_points(observation)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=4e-15, equal_nan=True)
    assert np.array_equal(np.isfinite(actual), np.isfinite(expected))
    observation['depth'] = depth[:0]
    empty = Perception.organized_points(observation)
    assert empty.shape == (0, 20, 3) and empty.flags.c_contiguous and empty.flags.writeable


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_depth_preview_channel_cast_preserves_pixels_and_raw_evidence(tmp_path, dtype):
    from PIL import Image
    from perception_evidence import PerceptionEvidence

    observation = frame()
    depth = np.random.default_rng(61).uniform(-.5, 5., (20,20)).astype(dtype)
    depth[0, :8] = [0., -1., np.nan, np.inf, -np.inf, 4., 1e-9, 2.]
    observation['depth'] = depth
    valid = np.isfinite(depth) & (depth > 0)
    level = np.clip(np.where(valid, depth, 0) / 4., 0, 1)
    expected = np.stack([255*level, 255*(1-abs(2*level-1)),
                         255*(1-level)], axis=-1).astype(np.uint8)
    expected[~valid] = 0
    evidence = PerceptionEvidence(tmp_path)
    artifacts = dict(input_npz='inputs/frame.npz', rgb_png='inputs/rgb.png',
                     depth_png='inputs/depth.png')
    evidence._write_frame(observation, artifacts)
    evidence.close()
    np.testing.assert_array_equal(np.asarray(Image.open(tmp_path/artifacts['depth_png'])), expected)
    np.testing.assert_array_equal(np.asarray(Image.open(tmp_path/artifacts['rgb_png'])), observation['rgb'])
    with np.load(tmp_path/artifacts['input_npz']) as archive:
        assert set(archive.files) == set(observation)
        for name, value in observation.items():
            np.testing.assert_array_equal(archive[name], value)


def adapter(tmp_path, register):
    estimator = FoundationPoseEstimator.__new__(FoundationPoseEstimator)
    estimator.output = tmp_path
    estimator.manifest = {"model_sha256": "test-reference"}
    estimator.top_offset = np.array([0, 0, 0.15])
    estimator.events = []
    estimator.register_device = "cpu"
    estimator.refine_with_depth = False
    estimator.estimator = SimpleNamespace(register=register)
    return estimator


def test_object_to_camera_composes_calibration_and_rotated_top_offset(tmp_path):
    import torch

    calls = []
    object_to_camera = np.eye(4)
    object_to_camera[:3, :3] = Rotation.from_euler("xyz", [0.2, 0.1, -0.3]).as_matrix()
    object_to_camera[:3, 3] = [0.2, -0.3, 1.5]

    def register(**inputs):
        calls.append(inputs)
        torch.set_default_dtype(torch.float64)
        return object_to_camera

    estimator = adapter(tmp_path, register)
    observation = frame()
    original_dtype = torch.get_default_dtype()
    result = estimator.estimate(observation, np.ones((20, 20)))
    expected = observation["camera_to_base"] @ object_to_camera
    assert np.allclose(result["object_pose"], expected)
    expected[:3, 3] += expected[:3, :3] @ estimator.top_offset
    assert np.allclose(result["pose"], expected)
    assert result["pose_backend"] == "foundationpose"
    assert set(calls[0]) == {"K", "rgb", "depth", "ob_mask", "iteration"}
    assert torch.get_default_dtype() == original_dtype
    event = json.loads((tmp_path / "inference.jsonl").read_text())
    assert event["backend"] == "foundationpose.register"
    assert set(np.load(tmp_path / event["input_file"]).files) == {*observation, "mask"}


def test_failed_inference_restores_torch_defaults_and_has_no_fallback(tmp_path):
    import torch

    def broken(**_kwargs):
        torch.set_default_dtype(torch.float64)
        raise RuntimeError("learned registration failed")

    original_dtype = torch.get_default_dtype()
    estimator = adapter(tmp_path, broken)
    with pytest.raises(RuntimeError, match="registration failed"):
        estimator.estimate(frame(), np.ones((20, 20)))
    assert torch.get_default_dtype() == original_dtype
    assert estimator.events == []


@pytest.mark.parametrize("field", ["object_pose", "instance_ids", "object_size", "mask"])
def test_privileged_or_uncontracted_frame_fields_never_reach_model(tmp_path, field):
    estimator = adapter(tmp_path, lambda **_: pytest.fail("Unexpected model call"))
    with pytest.raises(ValueError, match="only RGB-D"):
        estimator.estimate({**frame(), field: np.eye(4)}, np.ones((20, 20)))


@pytest.mark.parametrize("invalid", [np.zeros((4, 4)), np.diag([1, 1, -1, 1]),
                                     np.diag([2, 1, 1, 1]), np.full((4, 4), np.nan)])
def test_nonrigid_or_reflected_prediction_is_rejected(invalid):
    with pytest.raises(ValueError, match="rigid"):
        rigid_pose(invalid)


def test_policy_receives_learned_pose_instead_of_geometric_proposal():
    p = Perception.__new__(Perception)
    p.pose_backend = "foundationpose"
    p.call = lambda _name, function, **kwargs: function(**kwargs)
    learned = np.eye(4)
    learned[:3, 3] = [0.005, 0.002, 0.001]
    p.pose_estimator = SimpleNamespace(estimate=lambda **_: {"pose": learned,
        "object_pose": np.eye(4), "pose_backend": "foundationpose"})
    obj = p.estimate_carton_pose(frame(), np.ones((20, 20)),
                                {"pose": np.eye(4), "top": np.zeros(3)}, "test")
    assert np.array_equal(obj["pose"], learned)
    assert np.array_equal(obj["top"], learned[:3, 3])
    learned[2, 3] = 0.1
    with pytest.raises(ValueError, match="25mm"):
        p.estimate_carton_pose(frame(), np.ones((20, 20)),
                              {"pose": np.eye(4), "top": np.zeros(3)}, "test")


def depth_registration_fixture():
    rng = np.random.default_rng(24)
    half = np.array([0.295, 0.195])
    xy = rng.uniform(-half, half, (4000, 2))
    # Central tool occlusion, leaving the four perimeter edges observable.
    xy = xy[(np.abs(xy) > [0.10, 0.07]).any(axis=1)]
    points = np.c_[xy, np.zeros(len(xy))]
    edges = []
    for axis in (0, 1):
        for sign in (-1, 1):
            side = np.zeros((300, 3))
            side[:, axis] = sign * half[axis]
            side[:, 1 - axis] = np.linspace(-half[1 - axis], half[1 - axis], 300)
            edges.append(side)
    boundary = np.concatenate(edges)
    truth = np.eye(4)
    truth[:3, :3] = Rotation.from_euler("xyz", [0.04, -0.03, 0.6]).as_matrix()
    truth[:3, 3] = [0.6, -0.4, 0.8]
    points += rng.normal(0, 0.00015, points.shape)
    boundary += rng.normal(0, 0.00015, boundary.shape)
    initial = truth.copy()
    initial[:3, :3] = truth[:3, :3] @ Rotation.from_rotvec([0.008, -0.013, 0.02]).as_matrix()
    initial[:3, 3] += [0.003, -0.006, 0.005]
    return (points @ truth[:3, :3].T + truth[:3, 3],
            boundary @ truth[:3, :3].T + truth[:3, 3], initial, truth)


def test_depth_refinement_recovers_six_dof_with_an_occluded_middle():
    points, boundary, initial, truth = depth_registration_fixture()
    refined, evidence = refine_top_points(points, boundary, initial, [0.59, 0.39, 0.3])
    assert np.linalg.norm(refined[:3, 3] - truth[:3, 3]) < 0.0002
    assert Rotation.from_matrix(refined[:3, :3].T @ truth[:3, :3]).magnitude() < np.deg2rad(0.1)
    assert evidence["translation_correction_m"] > 0.004
    assert min(evidence["edge_span_fractions"]) > 0.7


def test_depth_refinement_rejects_missing_edge_instead_of_inventing_pose():
    points, boundary, initial, _truth = depth_registration_fixture()
    with pytest.raises(ValueError, match="all four visible edges"):
        refine_top_points(points, boundary[300:], initial, [0.59, 0.39, 0.3])


def test_depth_refinement_requires_a_nearby_foundationpose_initialization():
    points, boundary, initial, _truth = depth_registration_fixture()
    initial[2, 3] += 0.1
    with pytest.raises(ValueError, match="Insufficient observed surface"):
        refine_top_points(points, boundary, initial, [0.59, 0.39, 0.3])


def test_unchecked_crop_batching_installs_once_and_keeps_models_resident(tmp_path, monkeypatch):
    import trimesh
    import foundationpose_crop_batches
    import foundationpose_mesh
    installed, built = [], []
    receipt = {'policy': 'fixed_native_crop_microbatches', 'batch_size': 32}
    monkeypatch.setattr(foundationpose_crop_batches, 'install_crop_batching',
                        lambda **kwargs: installed.append(kwargs) or receipt)
    monkeypatch.setattr(trimesh, 'load', lambda *a, **k: SimpleNamespace(
        vertices=np.zeros((3, 3)), vertex_normals=np.ones((3, 3))))
    def engine(*args, **kwargs):
        built.append(kwargs)
        return SimpleNamespace(diameter=np.float64(.4))
    monkeypatch.setattr(foundationpose_mesh, 'instantiate_native',
                        lambda factory, *args, **kwargs: factory(*args, **kwargs))
    monkeypatch.setitem(sys.modules, 'estimater', SimpleNamespace(FoundationPose=engine,
        ScorePredictor=lambda: SimpleNamespace(model=object()),
        PoseRefinePredictor=lambda: SimpleNamespace(model=object())))
    estimator = FoundationPoseEstimator.__new__(FoundationPoseEstimator)
    estimator.output, estimator.validation_mode = tmp_path, 'none'
    estimator.estimators, estimator.predictors = {}, None
    model = dict(model_id='A', model_path='unused.obj', manifest={
        'top_center_in_model':[0.,0.,.12], 'dimensions_m':[.4,.3,.24]})
    estimator._activate_model(model)
    ids = estimator.predictor_cache_ids()
    estimator._activate_model(dict(model,model_id='B'))
    estimator._activate_model(model)
    assert installed == [{'batch_size':32}]
    assert estimator.crop_batching is receipt
    assert estimator.predictor_cache_ids() == ids
    assert len(built) == 2
    assert built[0]['scorer'] is built[1]['scorer']
    assert built[0]['refiner'] is built[1]['refiner']
