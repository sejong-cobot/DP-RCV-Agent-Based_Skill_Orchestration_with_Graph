"""Pose convention, learned-estimator routing and fail-closed sensor boundary."""

import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from foundation_pose import FoundationPoseEstimator, rigid_pose  # noqa: E402
from perception import Perception  # noqa: E402
from pose_depth_refinement import refine_top_points  # noqa: E402


def frame():
    calibration = np.eye(4)
    calibration[:3, :3] = Rotation.from_euler("xyz", [0.3, -0.2, 0.5]).as_matrix()
    calibration[:3, 3] = [1, 2, 3]
    return dict(rgb=np.full((20, 20, 3), 128, np.uint8), depth=np.ones((20, 20), np.float32),
                intrinsics=np.array([[100, 0, 10], [0, 100, 10], [0, 0, 1.0]]),
                camera_to_base=calibration)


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


def test_wapr_checked_tracking_is_explicitly_unsupported():
    perception = Perception.__new__(Perception)
    perception.pose_backend = "wapr"
    with pytest.raises(NotImplementedError, match="does not support background tracking"):
        perception.begin_tracking(object_id="box", frame=frame(), obj={}, camera_id="source",
                                  timestamp_s=1.)


def test_sam3_prewarm_retains_semantic_receipt_for_wapr():
    perception = Perception.__new__(Perception)
    perception.inference_lock = threading.RLock()
    perception.semantic_backend = "sam3"
    perception.pose_backend = "wapr"
    semantic = {"worker_pid": 31, "checkpoint_sha256": "sam3"}
    pose = {"backend": "wapr", "owner_thread_ident": 71}
    perception._ensure_sam3 = lambda: SimpleNamespace(prewarm=lambda: semantic)
    perception._ensure_pose_estimator = lambda: SimpleNamespace(prewarm=lambda: pose)
    result = perception.prewarm_models()
    assert result["sam3"] is semantic
    assert result["wapr"] is pose
    assert result["pose_backend"] == "wapr"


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
    installed, built = [], []
    receipt = {'policy': 'fixed_native_crop_microbatches', 'batch_size': 32}
    monkeypatch.setattr(foundationpose_crop_batches, 'install_crop_batching',
                        lambda **kwargs: installed.append(kwargs) or receipt)
    monkeypatch.setattr(trimesh, 'load', lambda *a, **k: SimpleNamespace(
        vertices=np.zeros((3, 3)), vertex_normals=np.ones((3, 3))))
    def engine(*args, **kwargs):
        built.append(kwargs)
        return SimpleNamespace(diameter=np.float64(.4))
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
