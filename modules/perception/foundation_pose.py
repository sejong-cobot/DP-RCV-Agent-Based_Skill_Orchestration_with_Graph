"""Official FoundationPose inference using an independently scanned object.

Inputs are RGB-D, calibration and a learned/refined image mask. Local depth
registration refines the learned pose. No simulator state or fallback pose is
accepted by this adapter.
"""

import copy
import functools
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from observation_archive import savez_observation

DATA = Path("@@DATA_ROOT@@")
DEFAULT_MODEL = DATA / "assets/warehouse/foundationpose/carton_reference_01/model_manifest.json"
UPSTREAM = DATA / "vendor/FoundationPose"


class PoseAcceptanceError(ValueError):
    """Current observations cannot support an accepted pose; another view may."""


def metric_intrinsics(value):
    intrinsics = np.asarray(value, dtype=float)
    if (intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all()
            or intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0
            or not np.allclose(intrinsics[2], [0, 0, 1])):
        raise ValueError("Valid metric camera intrinsics required")
    return intrinsics


def load_reference_models(path, *, validation_mode="checked"):
    """Read a single independent scan or a hash-pinned catalog of such scans."""
    path = Path(path).resolve()
    document = json.loads(path.read_text())
    if document.get("source_kind") == "independent_rgbd_model_catalog":
        entries = document.get("models", [])
        if not entries:
            raise ValueError("Independent reference catalog is empty")
    else:
        entries = [{"model_id": document.get("model_id", path.parent.name),
                    "manifest": str(path),
                    "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}]
    models = []
    for entry in entries:
        manifest_path = (path.parent / entry["manifest"]).resolve()
        digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        if validation_mode != "none" and digest != entry.get("manifest_sha256"):
            raise ValueError("FoundationPose reference manifest hash mismatch")
        manifest = json.loads(manifest_path.read_text())
        if validation_mode != "none" and manifest.get("source_kind") != "independent_rgbd_reconstruction":
            raise ValueError("Expected an independently reconstructed RGB-D object model")
        if validation_mode != "none" and manifest.get("simulator_modules_loaded"):
            raise ValueError("Reference reconstruction must not import simulator modules")
        model = manifest_path.parent / manifest["model"]
        actual_mesh_hash = hashlib.sha256(model.read_bytes()).hexdigest()
        if validation_mode != "none" and actual_mesh_hash != manifest["model_sha256"]:
            raise ValueError("FoundationPose reference mesh hash mismatch")
        dimensions = np.asarray(manifest["dimensions_m"], dtype=float)
        offset = np.asarray(manifest["top_center_in_model"], dtype=float)
        if validation_mode != "none" and (dimensions.shape != (3,) or not np.isfinite(dimensions).all()
                or np.any(dimensions <= 0) or dimensions[0] < dimensions[1]
                or offset.shape != (3,) or not np.isfinite(offset).all()):
            raise ValueError("Independent reference has invalid metric dimensions or top offset")
        model_id = entry["model_id"]
        if validation_mode != "none" and (not isinstance(model_id, str) or not model_id
                or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for character in model_id)
                or model_id in {item["model_id"] for item in models}):
            raise ValueError("Independent reference model IDs must be unique safe names")
        if validation_mode == "none":
            manifest = {**manifest, "model_sha256": actual_mesh_hash}
        models.append({"model_id": model_id, "manifest": manifest,
                       "manifest_path": manifest_path, "manifest_sha256": digest,
                       "model_path": model})
    return models


def select_reference_model(frame, mask, models, tolerance=0.015):
    """Select by calibrated observed top extents, rejecting unobservable identity.

    The top supplies no reliable hidden height or material/mass information.
    Models sharing a footprint therefore remain ambiguous and are rejected.
    """
    if set(frame) != {"rgb", "depth", "intrinsics", "camera_to_base"}:
        raise ValueError("FoundationPose accepts only RGB-D and camera calibration")
    depth = np.asarray(frame["depth"], dtype=float)
    mask = np.asarray(mask) > 0
    if mask.shape != depth.shape:
        raise ValueError("Registered depth and top mask shapes are required")
    k = metric_intrinsics(frame["intrinsics"])
    rigid_pose(frame["camera_to_base"])
    mask &= np.isfinite(depth) & (depth > 0)
    v, u = np.nonzero(mask)
    if len(v) < 100:
        raise PoseAcceptanceError("Insufficient observed object depth for reference selection")
    x, y, width, height = cv2.boundingRect(mask.astype(np.uint8))
    if x < 8 or y < 8 or x + width > depth.shape[1] - 8 or y + height > depth.shape[0] - 8:
        raise PoseAcceptanceError("Incomplete carton top at camera image boundary")
    z = depth[v, u]
    points = np.c_[(u - k[0, 2]) * z / k[0, 0], (v - k[1, 2]) * z / k[1, 1], z]
    centered = points - np.median(points, axis=0)
    # A plane basis preserves metric lengths under camera tilt and base rotation.
    _, _, axes = np.linalg.svd(centered[::max(1, len(centered) // 10000)], full_matrices=False)
    planar = centered @ axes[:2].T
    planar = planar[np.abs(centered @ axes[2]) < 0.006]
    if len(planar) < 100:
        raise PoseAcceptanceError("Insufficient observed top plane for reference selection")
    observed = np.asarray(sorted(cv2.minAreaRect(planar.astype(np.float32))[1], reverse=True))
    comparisons, accepted = [], []
    for model in models:
        expected = np.asarray(model["manifest"]["dimensions_m"][:2])
        residual = np.abs(observed - expected)
        comparisons.append({"model_id": model["model_id"], "dimension_residual_m": residual.tolist()})
        if np.max(residual) <= tolerance:
            accepted.append(model)
    if not accepted:
        raise PoseAcceptanceError(f"No independent reference matches observed top {observed.tolist()}")
    if len(accepted) != 1:
        raise PoseAcceptanceError("Ambiguous independent references for observed top: "
                         + ", ".join(model["model_id"] for model in accepted))
    return accepted[0], {"selection_inputs": "RGB-D, camera calibration, observed top mask",
                         "observed_top_dimensions_m": observed.tolist(),
                         "dimension_tolerance_m": tolerance, "candidates": comparisons,
                         "selected_model_id": accepted[0]["model_id"]}


def rigid_pose(value):
    pose = np.asarray(value, dtype=float)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-4)):
        raise ValueError("FoundationPose must return a finite rigid object-to-camera transform")
    return pose


def centered_mesh_pose(object_to_base, camera_to_base, model_center):
    """Upstream pose_last maps centered mesh to camera, not original mesh."""
    center = np.asarray(model_center, dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("Finite upstream mesh center required")
    original_to_camera = np.linalg.inv(rigid_pose(camera_to_base)) @ rigid_pose(object_to_base)
    center_to_original = np.eye(4)
    center_to_original[:3, 3] = center
    return rigid_pose(original_to_camera @ center_to_original)


class FoundationPoseEstimator:
    def __init__(self, output, model_manifest=DEFAULT_MODEL, *, validation_mode="checked"):
        self.validation_mode = validation_mode
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        path = Path(model_manifest).resolve()
        self.models = load_reference_models(path, validation_mode=validation_mode)
        self.inference_lock = threading.RLock()
        self.estimators = {}
        self.predictors = None
        os.environ.setdefault("CUDA_HOME", str(DATA / "toolchains/cuda-12.8"))
        os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(DATA / "cache/torch_extensions"))
        os.environ.setdefault("XDG_CACHE_HOME", str(DATA / "cache"))
        sys.path.insert(0, str(UPSTREAM))
        self.register_device = "cuda:0"
        self.refine_with_depth = True
        self.events = []
        self.provenance = {"backend": "NVlabs/FoundationPose", "model_manifest": str(path),
                           "model_manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                           "reference_source": "independent_rgbd_reconstruction",
                           "model_selection": "calibrated observed top dimensions; ambiguity rejected",
                           "models": [{"model_id": model["model_id"],
                                       "manifest": str(model["manifest_path"]),
                                       "manifest_sha256": model["manifest_sha256"],
                                       "model_sha256": model["manifest"]["model_sha256"],
                                       "dimensions_m": model["manifest"]["dimensions_m"],
                                       "reference_files": model["manifest"].get("reference_files", [])}
                                      for model in self.models],
                           "pose_pipeline": "FoundationPose.register/track_one + local observed-depth registration",
                           "geometric_pose_fallback": False}
        if len(self.models) == 1:
            self.provenance["model_sha256"] = self.models[0]["manifest"]["model_sha256"]
        if validation_mode == "none":
            self.provenance.update(validation_mode="none", validation_performed=False,
                model_selection="nearest public catalog footprint; no identity acceptance",
                pose_pipeline="one FoundationPose.register plus one source RGB-D local fit; no pose acceptance or retry")
        self.provenance["upstream_commit"] = subprocess.check_output(
            ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
        self.provenance["weights_sha256"] = {}
        for checkpoint in sorted((UPSTREAM / "weights").rglob("model_best.pth")):
            with checkpoint.open("rb") as stream:
                self.provenance["weights_sha256"][str(checkpoint.relative_to(UPSTREAM))] = (
                    hashlib.file_digest(stream, "sha256").hexdigest())
        (self.output / "provenance.json").write_text(json.dumps(self.provenance, indent=2))

    def _activate_model(self, model):
        """Cache mesh-specific registrations while sharing learned predictors."""
        model_id = model["model_id"]
        if model_id not in self.estimators:
            import logging

            import trimesh
            from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor

            if self.predictors is None:
                self.predictors = (ScorePredictor(), PoseRefinePredictor())
                if getattr(self, "validation_mode", "checked") == "none":
                    from foundationpose_crop_batches import install_crop_batching
                    self.crop_batching = install_crop_batching(batch_size=32)
            mesh = trimesh.load(model["model_path"], force="mesh", process=False)
            factory = FoundationPose
            if getattr(self, 'validation_mode', 'checked') == 'none':
                from foundationpose_mesh import instantiate_native
                factory = functools.partial(instantiate_native, FoundationPose)
            engine = factory(mesh.vertices, mesh.vertex_normals, mesh=mesh,
                scorer=self.predictors[0], refiner=self.predictors[1], debug=0,
                debug_dir=str(self.output / "native_debug" / model_id))
            # NumPy 2 otherwise builds float64 crop offsets in upstream.
            engine.diameter = float(engine.diameter)
            self.estimators[model_id] = engine
            logging.getLogger().setLevel(logging.WARNING)
        self.estimator = self.estimators[model_id]
        self.manifest = model["manifest"]
        self.top_offset = np.asarray(self.manifest["top_center_in_model"], dtype=float)
        self.dimensions = np.asarray(self.manifest["dimensions_m"], dtype=float)

    def predictor_cache_ids(self):
        predictors = getattr(self, "predictors", None)
        return ({"score": id(predictors[0].model), "refiner": id(predictors[1].model)}
                if predictors is not None else {})

    def close(self):
        """Drop owned CUDA models and mesh state at an optional phase boundary."""
        import gc

        with self.inference_lock:
            self.estimators.clear()
            self.predictors = None
            self.__dict__.pop('estimator', None)
            gc.collect()
            torch = sys.modules.get('torch')
            if torch is not None and torch.cuda.is_initialized():
                torch.cuda.empty_cache()

    def prewarm(self):
        """Load learned predictors once and attest their actual CUDA tensors."""
        from graspgen_infer import resident_parameter_devices

        with self.inference_lock:
            for model in self.models:
                self._activate_model(model)
            if self.predictors is None:
                raise ValueError("FoundationPose learned predictors are not resident")
            validation_mode = getattr(self, "validation_mode", "checked")
            devices = resident_parameter_devices({"score": self.predictors[0].model,
                                                   "refiner": self.predictors[1].model}, "cuda",
                                                   validation_mode=validation_mode)
            return {"worker_pid": os.getpid(), "models_resident": True,
                    "models": list(self.estimators), "predictors_resident": True,
                    "resident_parameter_devices": devices,
                    "predictor_cache_ids": self.predictor_cache_ids(),
                    "crop_batching": copy.deepcopy(getattr(self, "crop_batching", None)),
                    "mesh_cache_ids": {key: id(engine) for key, engine in self.estimators.items()},
                    "mesh_diameter_backend": ('bounded_coordinatewise_same_native_sample'
                        if validation_mode == 'none' else 'upstream_dense_pairwise'),
                    "weights_sha256": dict(self.provenance["weights_sha256"]),
                    "model_manifest_sha256": self.provenance["model_manifest_sha256"],
                    "upstream_commit": self.provenance["upstream_commit"],
                    "validation_mode": validation_mode, "validation_performed": validation_mode != "none"}

    def estimate(self, frame, mask, **kwargs):
        with getattr(self, "inference_lock", threading.RLock()):
            return self._estimate(frame, mask, **kwargs)

    def track(self, frame, mask, *, previous, iterations=2, **kwargs):
        """Refine a lifecycle-matched accepted seed on this new RGB-D frame."""
        rigid_pose(previous["object_pose"])
        with getattr(self, "inference_lock", threading.RLock()):
            return self._estimate(frame, mask, iterations=iterations, _previous=previous, **kwargs)

    def _run_network(self, frame, mask, iterations, previous, *, validate_output=True):
        import torch

        previous_dtype = torch.get_default_dtype()
        previous_device = torch.tensor(0.0).device
        try:
            torch.set_default_device(self.register_device)
            inputs = dict(K=np.asarray(frame["intrinsics"], dtype=np.float32),
                          rgb=np.ascontiguousarray(frame["rgb"]),
                          depth=np.ascontiguousarray(frame["depth"], dtype=np.float32),
                          iteration=iterations)
            if previous is None:
                raw = self.estimator.register(ob_mask=np.ascontiguousarray(mask), **inputs)
                return rigid_pose(raw) if validate_output else np.asarray(raw, dtype=float)
            # A foreground registration for another mesh/view must never replace
            # this object's temporal seed. Store and restore in base coordinates.
            seed = centered_mesh_pose(previous["object_pose"], frame["camera_to_base"],
                                      self.estimator.model_center)
            self.estimator.pose_last = torch.as_tensor(seed, dtype=torch.float32,
                                                       device=self.register_device)
            actual_seed = self.estimator.pose_last.detach().cpu().numpy().copy()
            self._last_network_seed = {
                "previous_foundationpose_event": previous.get("foundationpose_event"),
                "previous_observation": previous.get("tracking_observation"),
                "previous_accepted_object_to_base": rigid_pose(previous.get(
                    "tracking_accepted_object_pose", previous["object_pose"])).tolist(),
                "initial_object_to_base": rigid_pose(previous["object_pose"]).tolist(),
                "mesh_center": np.asarray(self.estimator.model_center).tolist(),
                "actual_centered_object_to_camera": actual_seed.tolist(),
                "centered_seed_encoding": "float32/C-order/4x4",
                "centered_seed_sha256": hashlib.sha256(actual_seed.tobytes()).hexdigest(),
                "prior_kind": previous.get("tracking_prior_kind", "encoder_attachment_prediction; not observed pose"
                    if "tracking_encoder_top_prediction" in previous else "previous_accepted_observation"),
            }
            for source, destination in (("tracking_encoder_top_prediction", "encoder_top_prediction"),
                                        ("tracking_encoder_attachment_transform", "encoder_attachment_transform"),
                                        ("tracking_top_prediction", "top_prediction"),
                                        ("tracking_prediction_to_object", "prediction_to_object")):
                if source in previous:
                    self._last_network_seed[destination] = rigid_pose(previous[source]).tolist()
            return rigid_pose(self.estimator.track_one(**inputs))
        finally:
            torch.set_default_tensor_type(torch.FloatTensor)
            torch.set_default_dtype(previous_dtype)
            torch.set_default_device(previous_device)

    def register_unchecked(self, frame, mask, *, dimensions_xy, label="carton", iterations=5):
        """One learned registration and source RGB-D fit, without pose acceptance."""
        with self.inference_lock:
            observed = np.sort(np.asarray(dimensions_xy, dtype=float))[::-1]
            residuals = [float(np.linalg.norm(observed - np.sort(
                np.asarray(model["manifest"]["dimensions_m"][:2], dtype=float))[::-1]))
                for model in self.models]
            selected_index = int(np.argmin(residuals))
            selected = self.models[selected_index]
            self._activate_model(selected)
            mask = np.asarray(mask) > 0
            mask &= np.isfinite(frame["depth"]) & (np.asarray(frame["depth"]) > 0)
            started = time.monotonic()
            raw = self._run_network(frame, mask, iterations, None, validate_output=False)
            inference_seconds = time.monotonic() - started
            object_pose = np.asarray(frame["camera_to_base"]) @ raw
            top_pose = object_pose.copy()
            top_pose[:3, 3] += object_pose[:3, :3] @ self.top_offset
            raw_top_pose = top_pose.copy()
            from pose_depth_fitting import fit_depth
            fit_started = time.monotonic()
            top_pose, fitting = fit_depth(frame, mask, raw_top_pose, self.dimensions)
            fitting_seconds = time.monotonic() - fit_started
            object_to_camera = raw
            if fitting["fit_applied"]:
                object_pose = top_pose.copy()
                object_pose[:3, 3] -= object_pose[:3, :3] @ self.top_offset
                object_to_camera = np.linalg.inv(frame["camera_to_base"]) @ object_pose
            elapsed = time.monotonic() - started
            selection = {"method": "nearest_independent_catalog_footprint",
                         "observed_top_dimensions_m": observed.tolist(),
                         "selected_model_id": selected["model_id"],
                         "dimension_residual_l2_m": residuals[selected_index],
                         "validation_performed": False}
            event = {"label": label, "backend": "foundationpose.register", "iterations": iterations,
                     "worker_pid": os.getpid(), "predictor_cache_ids": self.predictor_cache_ids(),
                     "active_mesh_cache_id": id(self.estimator), "held_observation": False,
                     "crop_batching": copy.deepcopy(getattr(self, "crop_batching", None)),
                     "raw_object_to_camera": raw.tolist(), "object_to_camera": object_to_camera.tolist(),
                     "object_to_base": object_pose.tolist(), "raw_top_pose": raw_top_pose.tolist(),
                     "top_pose": top_pose.tolist(), "mask_pixels": int(mask.sum()),
                     "register_seconds": inference_seconds, "inference_seconds": inference_seconds,
                     "depth_fitting_seconds": fitting_seconds, "depth_refinement": fitting, "seconds": elapsed,
                     "model_sha256": self.manifest["model_sha256"],
                     "model_id": selected["model_id"], "model_selection": selection,
                     "model_manifest_sha256": selected["manifest_sha256"],
                     "model_dimensions_m": self.dimensions.tolist(),
                     "validation_mode": "none", "validation_performed": False, "accepted": None,
                     "input_hashes": {name: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
                                      for name, value in {**frame, "mask": mask}.items()}}
            self._record(frame, mask, event)
            return {"pose": top_pose, "object_pose": object_pose,
                    "pose_backend": "foundationpose+rgbd_fitting" if fitting["fit_applied"] else "foundationpose",
                    "model_id": selected["model_id"], "model_dimensions_m": self.dimensions.copy(),
                    "model_selection": selection, "foundationpose_event": len(self.events) - 1,
                    "foundationpose_operation": "register", "validation_performed": False}

    def _estimate(self, frame, mask, *, label="carton", iterations=5, held_observation=False,
                  missing_depth_policy="strict", _previous=None, observation_context=None):
        if missing_depth_policy not in {"strict", "diagnostic_only"}:
            raise ValueError("Unknown FoundationPose missing-depth policy")
        if type(held_observation) is not bool:
            raise ValueError("held_observation must be an explicit boolean")
        required = {"rgb", "depth", "intrinsics", "camera_to_base"}
        if set(frame) != required:
            raise ValueError("FoundationPose accepts only RGB-D and camera calibration")
        rgb = np.asarray(frame["rgb"])
        depth = np.asarray(frame["depth"], dtype=np.float32)
        mask = np.asarray(mask) > 0
        if rgb.dtype != np.uint8 or rgb.shape != (*depth.shape, 3) or mask.shape != depth.shape:
            raise ValueError("Registered RGB-D and mask shapes are required")
        metric_intrinsics(frame["intrinsics"])
        rigid_pose(frame["camera_to_base"])
        mask &= np.isfinite(depth) & (depth > 0)
        if np.count_nonzero(mask) < 100:
            raise PoseAcceptanceError("Insufficient observed object depth for FoundationPose")
        started = time.monotonic()
        selection = None
        if getattr(self, "models", None):
            selected, selection = select_reference_model(frame, mask, self.models)
            if _previous is not None and selected["model_id"] != _previous.get("model_id"):
                raise PoseAcceptanceError("Tracking observed reference identity changed; new object lifecycle required")
            self._activate_model(selected)
        self._last_network_seed = None
        model_to_camera = self._run_network(frame, mask, iterations, _previous)
        model_to_base = rigid_pose(frame["camera_to_base"]) @ model_to_camera
        top_pose = model_to_base.copy()
        top_pose[:3, 3] += model_to_base[:3, :3] @ self.top_offset
        inference_seconds = time.monotonic() - started
        operation = "register" if _previous is None else "track_one"
        event = {"label": label, "backend": "foundationpose." + operation, "iterations": iterations,
                 "worker_pid": os.getpid(), "predictor_cache_ids": self.predictor_cache_ids(),
                 "active_mesh_cache_id": id(self.estimator),
                 "held_observation": held_observation,
                 "raw_object_to_camera": model_to_camera.tolist(),
                 "raw_top_pose": top_pose.tolist(), "mask_pixels": int(mask.sum()),
                 "inference_seconds": inference_seconds,
                 ("register_seconds" if _previous is None else "track_seconds"): inference_seconds,
                 "model_sha256": self.manifest["model_sha256"],
                 "input_hashes": {name: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
                                  for name, value in {**frame, "mask": mask}.items()}}
        if self._last_network_seed is not None:
            event["tracking_seed"] = self._last_network_seed
        if observation_context is not None:
            event["tracking_context"] = dict(observation_context)
        if missing_depth_policy != "strict":
            event["missing_depth_policy"] = missing_depth_policy
        if selection is not None:
            event.update(model_id=selected["model_id"], model_selection=selection,
                         model_manifest_sha256=selected["manifest_sha256"],
                         model_dimensions_m=self.dimensions.tolist())
        try:
            if self.refine_with_depth:
                from pose_depth_refinement import refine_depth

                policy_arguments = ({"missing_depth_policy": missing_depth_policy}
                                    if missing_depth_policy != "strict" else {})
                top_pose, refinement = refine_depth(frame, mask, top_pose, self.dimensions,
                                                     held_observation=held_observation,
                                                     **policy_arguments)
                event["depth_refinement"] = refinement
                model_to_base = top_pose.copy()
                model_to_base[:3, 3] -= model_to_base[:3, :3] @ self.top_offset
                model_to_camera = np.linalg.inv(frame["camera_to_base"]) @ model_to_base
            event.update(object_to_camera=model_to_camera.tolist(), object_to_base=model_to_base.tolist(),
                         top_pose=top_pose.tolist(), accepted=True)
        except PoseAcceptanceError as exc:
            event.update(accepted=False, rejection=str(exc))
            raise
        finally:
            event["seconds"] = time.monotonic() - started
            self._record(frame, mask, event)
        result = {"pose": top_pose, "object_pose": model_to_base,
                  "pose_backend": "foundationpose+rgbd_refinement" if self.refine_with_depth else "foundationpose",
                  "foundationpose_event": len(self.events) - 1,
                  "foundationpose_operation": operation}
        if selection is not None:
            result.update(model_id=selected["model_id"], model_dimensions_m=self.dimensions.copy(),
                          model_selection=selection)
        return result

    def _record(self, frame, mask, event):
        capture = f"input_{len(self.events):04d}.npz"
        savez_observation(self.output / capture, **frame, mask=mask)
        event["input_file"] = capture
        self.events.append(event)
        with (self.output / "inference.jsonl").open("a") as stream:
            stream.write(json.dumps(event) + "\n")
