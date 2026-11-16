"""WAPR registration adapter with one persistent GPU/OpenGL owner thread.

WAPR returns metric original-mesh object-to-OpenCV-camera transforms.  This
adapter uses only current RGB-D, calibration and the selected current mask.
"""

import gc
import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import numpy as np
from observation_archive import savez_observation
from pose_reference import (PoseAcceptanceError, load_reference_models,
                            metric_intrinsics, nearest_reference_model,
                            rigid_pose, select_reference_model)

EXPECTED_UPSTREAM_COMMIT = "4e591be318a828c91980c58ef8bbdc34e6599881"


def upright_surface_to_center(surface_camera, camera_to_base, top_center_in_model):
    """Known-upright top surface point to original mesh origin, in camera meters."""
    up_camera = np.asarray(camera_to_base, dtype=float)[:3, :3].T @ np.array([0., 0., 1.])
    return (np.asarray(surface_camera) - up_camera*np.linalg.norm(top_center_in_model)).astype(np.float32)


class OwnedInferenceThread:
    """Synchronous calls on one persistent owner; nested owner calls run inline."""
    _STOP = object()

    def __init__(self, name="wapr-inference-owner"):
        self._queue = queue.Queue()
        self._closed = False
        self.owner_ident = None
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()
        self._ready.wait()

    def _run(self):
        self.owner_ident = threading.get_ident()
        self._ready.set()
        while True:
            item = self._queue.get()
            if item is self._STOP:
                return
            future, fn, args, kwargs = item
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(fn(*args, **kwargs))
            except BaseException as exc:
                future.set_exception(exc)

    def call(self, fn, *args, **kwargs):
        if threading.get_ident() == self.owner_ident:
            return fn(*args, **kwargs)
        if self._closed:
            raise RuntimeError("WAPR inference owner is closed")
        future = Future()
        self._queue.put((future, fn, args, kwargs))
        return future.result()

    def close(self, cleanup=None):
        if threading.get_ident() == self.owner_ident:
            raise RuntimeError("WAPR owner cannot join itself")
        if self._closed:
            return
        error = None
        if cleanup is not None:
            try:
                self.call(cleanup)
            except BaseException as exc:
                error = exc
        self._closed = True
        self._queue.put(self._STOP)
        self._thread.join()
        if error is not None:
            raise error

    @property
    def alive(self):
        return self._thread.is_alive()


class WAPRPoseEstimator:
    """External upstream WAPR, constrained to OGL and PyTorch by default."""

    @classmethod
    def from_recipe(cls, output, recipe, *, validation_mode="checked"):
        repository = recipe.get("wapr_repository") or os.environ.get("WAPR_REPOSITORY")
        cache = recipe.get("wapr_cache_dir") or os.environ.get("WAPR_CACHE_DIR")
        manifest = recipe.get("pose_model_manifest")
        if not repository:
            raise ValueError("WAPR requires WAPR_REPOSITORY or recipe wapr_repository")
        if not cache:
            raise ValueError("WAPR requires WAPR_CACHE_DIR or recipe wapr_cache_dir")
        if not manifest:
            # Importing FoundationPose merely to obtain its default would violate
            # the independent WAPR runtime path; materialized recipes must bind it.
            raise ValueError("WAPR requires an explicit pose_model_manifest")
        return cls(output, manifest, repository=repository, cache_dir=cache,
                   renderer=recipe.get("wapr_renderer", "ogl"),
                   backend=recipe.get("wapr_backend", "torch"),
                   device=recipe.get("wapr_device", "cuda:0"),
                   initialization=recipe.get("wapr_initialization", "native"),
                   validation_mode=validation_mode)

    def __init__(self, output, model_manifest, *, repository, cache_dir,
                 renderer="ogl", backend="torch", device="cuda:0",
                 initialization="native", validation_mode="checked"):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.repository = Path(repository).resolve()
        cache_path = Path(cache_dir).expanduser()
        if not self.repository.is_dir():
            raise ValueError(f"WAPR repository does not exist: {self.repository}")
        if not cache_path.is_absolute():
            raise ValueError("WAPR cache directory must be absolute")
        self.cache_dir = cache_path.resolve()
        if renderer != "ogl":
            raise ValueError("License-oriented WAPR backend requires renderer='ogl'; nvdiffrast is not loaded")
        if backend not in {"torch", "trt"}:
            raise ValueError("WAPR backend must be 'torch' or 'trt'")
        if initialization not in {"native", "upright_surface_center"}:
            raise ValueError("Unknown WAPR initialization policy")
        self.renderer, self.backend, self.device = renderer, backend, device
        self.initialization, self.validation_mode = initialization, validation_mode
        self.models = load_reference_models(model_manifest, validation_mode=validation_mode)
        self.model_manifest = Path(model_manifest).resolve()
        self.events, self.meshes = [], {}
        self.estimator = None
        self.inference_lock = threading.RLock()
        self.upstream_commit = subprocess.check_output(
            ["git", "-C", str(self.repository), "rev-parse", "HEAD"], text=True).strip()
        if self.upstream_commit != EXPECTED_UPSTREAM_COMMIT:
            raise ValueError(f"WAPR checkout must be {EXPECTED_UPSTREAM_COMMIT}; got {self.upstream_commit}")
        self.provenance = {
            "backend": "WAPR", "upstream_repository": str(self.repository),
            "upstream_commit": self.upstream_commit, "renderer": renderer,
            "network_backend": backend, "device": device, "cache_dir": str(self.cache_dir),
            "model_manifest": str(self.model_manifest),
            "model_manifest_sha256": hashlib.sha256(self.model_manifest.read_bytes()).hexdigest(),
            "initialization": initialization, "GT_used": False,
            "pose_pipeline": "WAPR register + target shared observed-depth fitting",
            "tracking_supported": False, "foundationpose_dependency": False,
        }
        (self.output/"provenance.json").write_text(json.dumps(self.provenance, indent=2)+"\n")
        self.owner = OwnedInferenceThread()

    def _initialize_owned(self):
        if self.estimator is not None:
            return
        os.environ["WAPR_CACHE_DIR"] = str(self.cache_dir)
        os.environ["WAPR_RENDERER"] = self.renderer
        os.environ["WAPR_BACKEND"] = self.backend
        repository = str(self.repository)
        if repository not in sys.path:
            sys.path.insert(0, repository)
        from wapr import WAPREstimator
        self.estimator = WAPREstimator(device=self.device)

    def _prepare_owned(self):
        self._initialize_owned()
        import trimesh
        for model in self.models:
            if model["model_id"] not in self.meshes:
                mesh = trimesh.load(model["model_path"], force="mesh", process=False)
                diameter = float(np.linalg.norm(mesh.extents))
                prepared = self.estimator.prepare_meshes([mesh])[0]
                self.meshes[model["model_id"]] = (prepared, diameter)

    def prewarm(self):
        with self.inference_lock:
            started = time.perf_counter()
            self.owner.call(self._prepare_owned)
            from wapr import recipe
            receipt = {"models": list(self.meshes), "backend": "wapr", "renderer": self.renderer,
                       "network_backend": recipe.resolve_backend(), "device": self.device,
                       "rotation_hypotheses": int(recipe.n_view*recipe.n_inplane),
                       "wapr_iterations": int(recipe.wapr_iters),
                       "sapr_iterations": int(recipe.sapr_iters),
                       "owner_thread_ident": self.owner.owner_ident,
                       "setup_seconds": time.perf_counter()-started,
                       "upstream_commit": self.upstream_commit,
                       "validation_mode": self.validation_mode,
                       "validation_performed": self.validation_mode != "none"}
            self._validate_recipe(receipt)
            return receipt

    @staticmethod
    def _validate_recipe(receipt):
        expected = (12, 3, 2)
        actual = (receipt["rotation_hypotheses"], receipt["wapr_iterations"], receipt["sapr_iterations"])
        if actual != expected:
            raise ValueError(f"WAPR recipe must be 12 hypotheses, 3 WAPR + 2 SAPR; got {actual}")

    def _translation_initialization_owned(self, frame, offset):
        """Return an enter/exit pair for the pinned API's scoped translation hook."""
        evidence = []
        if self.initialization == "native":
            return evidence, None
        from wapr import estimator as api
        original = api.guess_translations
        def observed_center(depth, masks, K, device="cpu"):
            surface = original(depth, masks, K, device=device)
            center = upright_surface_to_center(surface, frame["camera_to_base"], offset)
            evidence.append({"surface_camera_m": np.asarray(surface).tolist(),
                             "center_camera_m": center.tolist(),
                             "top_center_in_model_m": np.asarray(offset).tolist(),
                             "policy": "upright_surface_center", "GT_used": False})
            return center
        api.guess_translations = observed_center
        return evidence, (api, original)

    def _infer_owned(self, frame, mask, selected):
        self._prepare_owned()
        import torch
        from wapr import recipe
        receipt = {"rotation_hypotheses": int(recipe.n_view*recipe.n_inplane),
                   "wapr_iterations": int(recipe.wapr_iters),
                   "sapr_iterations": int(recipe.sapr_iters)}
        self._validate_recipe(receipt)
        mesh, diameter = self.meshes[selected["model_id"]]
        offset = np.asarray(selected["manifest"]["top_center_in_model"], dtype=float)
        initialization_events, patch = self._translation_initialization_owned(frame, offset)
        try:
            torch.cuda.synchronize(self.device)
            started = time.perf_counter()
            result = self.estimator.estimate_one_category_one_instance(
                np.ascontiguousarray(frame["rgb"]),
                np.ascontiguousarray(frame["depth"], dtype=np.float32),
                np.asarray(frame["intrinsics"], dtype=np.float32), mesh, diameter,
                mask=np.ascontiguousarray(mask, dtype=np.uint8), n_view=4, n_inplane=3)
            torch.cuda.synchronize(self.device)
            elapsed = time.perf_counter()-started
        finally:
            if patch is not None:
                patch[0].guess_translations = patch[1]
        raw = rigid_pose(result["pose_4x4"], backend="WAPR")
        return raw, float(result["score_6d"]), elapsed, initialization_events, receipt

    def _validate_inputs(self, frame, mask):
        required = {"rgb", "depth", "intrinsics", "camera_to_base"}
        if set(frame) != required:
            raise ValueError("WAPR accepts only RGB-D and camera calibration")
        rgb, depth = np.asarray(frame["rgb"]), np.asarray(frame["depth"], dtype=np.float32)
        mask = np.asarray(mask) > 0
        if rgb.dtype != np.uint8 or rgb.shape != (*depth.shape, 3) or mask.shape != depth.shape:
            raise ValueError("Registered RGB-D and mask shapes are required")
        metric_intrinsics(frame["intrinsics"])
        rigid_pose(frame["camera_to_base"], backend="Camera calibration")
        mask &= np.isfinite(depth) & (depth > 0)
        if not mask.any():
            raise PoseAcceptanceError("No valid masked depth pixels for WAPR")
        return mask

    def register_unchecked(self, frame, mask, *, dimensions_xy, label="carton", iterations=5):
        selected, selection = nearest_reference_model(self.models, dimensions_xy)
        return self._register(frame, mask, selected, selection, label=label,
                              iterations=iterations, checked=False)

    def estimate(self, frame, mask, *, label="carton", iterations=5, held_observation=False,
                 missing_depth_policy="strict", observation_context=None, **_kwargs):
        valid_mask = self._validate_inputs(frame, mask)
        selected, selection = select_reference_model(frame, valid_mask, self.models)
        return self._register(frame, valid_mask, selected, selection, label=label,
                              iterations=iterations, checked=True,
                              held_observation=held_observation,
                              missing_depth_policy=missing_depth_policy,
                              observation_context=observation_context)

    def track(self, *args, **kwargs):
        raise NotImplementedError("WAPR registration backend does not support tracking")

    def _register(self, frame, mask, selected, selection, *, label, iterations, checked,
                  held_observation=False, missing_depth_policy="strict", observation_context=None):
        if iterations != 5:
            raise ValueError("WAPR iterations must match the fixed 3 WAPR + 2 SAPR recipe")
        mask = self._validate_inputs(frame, mask)
        dimensions = np.asarray(selected["manifest"]["dimensions_m"], dtype=float)
        offset = np.asarray(selected["manifest"]["top_center_in_model"], dtype=float)
        with self.inference_lock:
            started = time.perf_counter()
            raw, score, inference_seconds, initialization_events, recipe_receipt = self.owner.call(
                self._infer_owned, frame, mask, selected)
            object_pose = rigid_pose(frame["camera_to_base"], backend="Camera calibration") @ raw
            raw_top = object_pose.copy()
            raw_top[:3, 3] += object_pose[:3, :3] @ offset
            fit_started = time.perf_counter()
            event = {"label": label, "backend": "wapr.register", "renderer": self.renderer,
                     "network_backend": self.backend, "owner_thread_ident": self.owner.owner_ident,
                     "model_id": selected["model_id"], "model_selection": selection,
                     "model_manifest_sha256": selected["manifest_sha256"],
                     "model_sha256": selected["manifest"]["model_sha256"],
                     "model_dimensions_m": dimensions.tolist(), "initialization": self.initialization,
                     "initialization_events": initialization_events, "GT_used": False,
                     "register_seconds": inference_seconds, "inference_seconds": inference_seconds,
                     "raw_object_to_camera": raw.tolist(), "raw_top_pose": raw_top.tolist(),
                     "score_6d": score, "mask_pixels": int(mask.sum()), **recipe_receipt,
                     "held_observation": bool(held_observation),
                     "validation_mode": self.validation_mode,
                     "validation_performed": checked,
                     "input_hashes": {name: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
                                      for name, value in {**frame, "mask": mask}.items()}}
            if observation_context is not None:
                event["observation_context"] = dict(observation_context)
            try:
                if checked:
                    from pose_depth_refinement import refine_depth
                    top, fitting = refine_depth(frame, mask, raw_top, dimensions,
                                                held_observation=held_observation,
                                                missing_depth_policy=missing_depth_policy)
                    event["accepted"] = True
                else:
                    from pose_depth_fitting import fit_depth
                    top, fitting = fit_depth(frame, mask, raw_top, dimensions)
                    event["accepted"] = None
                object_pose = top.copy()
                object_pose[:3, 3] -= object_pose[:3, :3] @ offset
                object_to_camera = np.linalg.inv(frame["camera_to_base"]) @ object_pose
                event.update(object_to_camera=object_to_camera.tolist(), object_to_base=object_pose.tolist(),
                             top_pose=top.tolist(), depth_fitting=fitting,
                             depth_fitting_seconds=time.perf_counter()-fit_started)
            except PoseAcceptanceError as exc:
                event.update(accepted=False, rejection=str(exc),
                             depth_fitting_seconds=time.perf_counter()-fit_started)
                raise
            finally:
                event["seconds"] = time.perf_counter()-started
                self._record(frame, mask, event)
            return {"pose": top, "object_pose": object_pose,
                    "pose_backend": "wapr+rgbd_refinement" if checked else
                                    ("wapr+rgbd_fitting" if fitting.get("fit_applied") else "wapr"),
                    "model_id": selected["model_id"], "model_dimensions_m": dimensions.copy(),
                    "model_selection": selection, "wapr_event": len(self.events)-1,
                    "wapr_operation": "register", "validation_performed": checked}

    def _record(self, frame, mask, event):
        capture = f"input_{len(self.events):04d}.npz"
        savez_observation(self.output/capture, **frame, mask=mask)
        event["input_file"] = capture
        self.events.append(event)
        with (self.output/"inference.jsonl").open("a") as stream:
            stream.write(json.dumps(event)+"\n")

    def _cleanup_owned(self):
        # WAPR owns renderer runtimes globally; dropping them and collecting on
        # this same thread keeps EGL/CUDA destruction on their creation thread.
        self.meshes.clear()
        self.estimator = None
        try:
            from wapr import ogl
            ogl._RUNTIMES.clear()
        except (ImportError, AttributeError):
            pass
        gc.collect()

    def close(self):
        self.owner.close(self._cleanup_owned)
