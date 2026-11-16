"""CPU contract tests for the WAPR adapter; no neural/GPU claim."""

import sys
import threading
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"perception"))

import wapr_pose  # noqa: E402
from wapr_pose import OwnedInferenceThread, WAPRPoseEstimator, upright_surface_to_center  # noqa: E402


def test_upright_surface_center_uses_camera_expression_without_ground_truth():
    camera_to_base = np.eye(4)
    camera_to_base[:3, :3] = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    surface = np.array([.2, -.1, 1.4])
    center = upright_surface_to_center(surface, camera_to_base, [0., 0., .12])
    expected = surface-camera_to_base[:3, :3].T@np.array([0., 0., 1.])*.12
    np.testing.assert_allclose(center, expected)
    assert center.dtype == np.float32


def test_owned_inference_thread_serializes_prewarm_main_background_and_cleanup():
    owner = OwnedInferenceThread()
    records, results = [], []

    def lifecycle(operation):
        records.append((operation, threading.get_ident()))
        if operation == "main":
            # An owner-side helper must execute inline, not submit and deadlock.
            owner.call(lifecycle, "nested")
        return operation

    assert owner.call(lifecycle, "prewarm") == "prewarm"
    callers = []
    for operation in ("main", "observe-ahead"):
        thread = threading.Thread(target=lambda op=operation: results.append(owner.call(lifecycle, op)))
        callers.append(thread)
        thread.start()
    for thread in callers:
        thread.join(timeout=2)
        assert not thread.is_alive()
    owner.close(lambda: lifecycle("cleanup"))
    assert set(results) == {"main", "observe-ahead"}
    assert {ident for _, ident in records} == {owner.owner_ident}
    assert [name for name, _ in records][0] == "prewarm"
    assert [name for name, _ in records][-1] == "cleanup"
    assert not owner.alive
    with pytest.raises(RuntimeError, match="closed"):
        owner.call(lifecycle, "late")


def test_owned_inference_thread_propagates_exception_and_remains_usable():
    owner = OwnedInferenceThread()
    try:
        with pytest.raises(LookupError, match="fake GPU failure"):
            owner.call(lambda: (_ for _ in ()).throw(LookupError("fake GPU failure")))
        assert owner.call(lambda: threading.get_ident()) == owner.owner_ident
    finally:
        owner.close()


def test_real_adapter_unchecked_contract_keeps_metric_camera_pose_and_shared_fit(tmp_path, monkeypatch):
    import pose_depth_fitting

    estimator = WAPRPoseEstimator.__new__(WAPRPoseEstimator)
    estimator.output, estimator.events = tmp_path, []
    estimator.inference_lock = threading.RLock()
    estimator.owner = OwnedInferenceThread()
    estimator.renderer, estimator.backend = "ogl", "torch"
    estimator.initialization, estimator.validation_mode = "native", "none"
    estimator.models = [dict(model_id="box", manifest={"dimensions_m": [.4, .3, .2],
        "top_center_in_model": [0., 0., .1], "model_sha256": "mesh"}, manifest_sha256="manifest")]
    raw = np.eye(4)
    raw[:3, 3] = [.1, -.2, 1.]
    infer_threads = []
    def infer(*_args):
        infer_threads.append(threading.get_ident())
        return raw.copy(), .75, .02, [], {"rotation_hypotheses": 12,
            "wapr_iterations": 3, "sapr_iterations": 2}
    estimator._infer_owned = infer
    monkeypatch.setattr(pose_depth_fitting, "fit_depth",
        lambda frame, mask, initial, dimensions: (initial.copy(), {
            "fit_applied": False, "optimizer_calls": 1, "validation_performed": False}))
    frame = dict(rgb=np.full((12, 12, 3), 100, np.uint8),
                 depth=np.ones((12, 12), np.float32),
                 intrinsics=np.array([[100., 0., 6.], [0., 100., 6.], [0., 0., 1.]]),
                 camera_to_base=np.eye(4))
    try:
        result = estimator.register_unchecked(frame, np.ones((12, 12), np.uint8),
                                              dimensions_xy=[.39, .31], label="source")
        np.testing.assert_allclose(result["object_pose"], raw)
        np.testing.assert_allclose(result["pose"][:3, 3], [.1, -.2, 1.1])
        assert result["pose_backend"] == "wapr"
        assert result["wapr_event"] == 0
        assert infer_threads == [estimator.owner.owner_ident]
        event = estimator.events[0]
        assert event["backend"] == "wapr.register" and event["renderer"] == "ogl"
        assert event["network_backend"] == "torch" and event["accepted"] is None
        assert event["raw_object_to_camera"] == raw.tolist()
    finally:
        estimator.owner.close()


def test_wapr_module_does_not_import_foundationpose_or_nvdiffrast():
    assert "foundation_pose" not in wapr_pose.__dict__
    assert "nvdiffrast" not in wapr_pose.__dict__


def test_invalid_upstream_pin_does_not_start_owner_thread(tmp_path, monkeypatch):
    import hashlib
    import json

    mesh = tmp_path/'object.obj'
    mesh.write_text('v 0 0 0\n')
    manifest = tmp_path/'model.json'
    manifest.write_text(json.dumps({
        'source_kind': 'independent_rgbd_reconstruction', 'model': mesh.name,
        'model_sha256': hashlib.sha256(mesh.read_bytes()).hexdigest(),
        'dimensions_m': [.4, .3, .2], 'top_center_in_model': [0., 0., .1],
        'simulator_modules_loaded': [],
    }))
    monkeypatch.setattr(wapr_pose.subprocess, 'check_output', lambda *a, **k: 'wrong-commit\n')
    monkeypatch.setattr(wapr_pose, 'OwnedInferenceThread',
                        lambda: pytest.fail('owner thread started before pin validation'))
    with pytest.raises(ValueError, match='checkout must be'):
        WAPRPoseEstimator(tmp_path/'output', manifest, repository=tmp_path,
                          cache_dir=tmp_path/'cache')
