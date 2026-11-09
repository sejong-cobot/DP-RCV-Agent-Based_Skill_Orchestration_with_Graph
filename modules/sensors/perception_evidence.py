"""Lossless, presentation-only evidence from actual RGB-D inference calls.

Consumer contract (schema_version=1):
* captures.jsonl associates a capture_id/label/sensor timestamp with a frame_id,
  four input_hashes, lossless input_npz, rgb_png and depth_png display preview.
* modules.jsonl records each actual call's tool, capture_id, frame_id, input
  hashes, started/finished_wall_time_s, status, parameters, result and error.
  A result becomes displayable only at finished_wall_time_s, never at capture.
* Arrays in a result are descriptors with artifact/key/shape/dtype/sha256.
  artifact is a lossless NPZ; preview_png is a derived display PNG. SAM's
  instance stack has an instances list (including empty masks). Refined top
  components are separate module results, never substituted for raw SAM.
* All artifact paths are relative to this recorder's output directory. Missing
  historical events mean unavailable evidence; no inference is reconstructed.

DINO "raw" means every detection returned by its thresholded public API before
policy NMS. It does not mean pre-threshold transformer logits. No simulator
state or object identity is read here. Input hashes match ViewRecorder's raw
contiguous bytes and permit a join to the delivered camera observation.
"""

import copy
import functools
import hashlib
import inspect
import json
import re
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from observation_archive import savez_observation
from PIL import Image

FRAME_FIELDS = ("rgb", "depth", "intrinsics", "camera_to_base")
SEMANTICS = {
    "sam3.segment_text": "joint_text_conditioned_boxes_and_original_resolution_unmodified_instance_masks",
    "sam3.policy_nms": "policy_iou_suppression_with_aligned_box_mask_indices",
    "grounding-dino.detect": "thresholded_model_detections_before_policy_nms",
    "grounding-dino.policy_nms": "policy_iou_suppression",
    "sam2.segment_boxes": "unrefined_sam_instance_masks",
    "carton.refine_top_depth_components": "rgbd_refined_top_components",
    "geometry.mask_to_world_points": "observed_masked_depth_points_in_base_frame",
    "carton.measure_visible_top": "measured_visible_top_geometry",
    "foundationpose.register": "foundationpose_with_observed_depth_refinement",
    "carton.acceptance": "accepted_carton_candidates_and_rejection_reasons",
}


def array_hash(value):
    # Hash the same C-order bytes without allocating a second full RGB/XYZ
    # buffer. ascontiguousarray still normalizes strided views identically.
    contiguous = np.ascontiguousarray(value)
    buffer = memoryview(contiguous).cast("B") if contiguous.size else b""
    return hashlib.sha256(buffer).hexdigest()


def metadata(value):
    """Describe inputs without rewriting large tensors into JSON."""
    if isinstance(value, np.ndarray):
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "sha256": array_hash(value),
        }
    if isinstance(value, np.generic):
        return metadata(value.item())
    if isinstance(value, dict):
        return {str(key): metadata(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [metadata(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def record_capture(function):
    """Bounded instrumentation wrapper; disabled when no recorder is attached."""
    signature = inspect.signature(function)

    @functools.wraps(function)
    def wrapped(self, *args, **kwargs):
        evidence = getattr(self, "evidence", None)
        if evidence is None:
            return function(self, *args, **kwargs)
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        frame = bound.arguments["frame"]
        label = bound.arguments.get("label", function.__name__)
        with evidence.capture(frame, label, getattr(self, "capture_timestamp", None)):
            return function(self, *args, **kwargs)

    return wrapped


class PerceptionEvidence:
    def __init__(self, output, *, asynchronous=False, pending_limit=4):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / "inputs").mkdir(exist_ok=True)
        (self.output / "modules").mkdir(exist_ok=True)
        self._stack = []
        self._frames = {}
        self.asynchronous = bool(asynchronous)
        if pending_limit < 1:
            raise ValueError("Evidence writer pending limit must be positive")
        self._pending_limit = int(pending_limit)
        self._pending = deque()
        self._executor = (ThreadPoolExecutor(max_workers=1, thread_name_prefix="perception-evidence")
                          if self.asynchronous else None)
        self._closed = False
        self._failure = None
        # Resume safely without replacing any earlier sidecars.
        self._capture_index = self._next_index("captures.jsonl", "capture_id")
        self._module_index = self._next_index("modules.jsonl", "module_id")
        (self.output / "schema.json").write_text(json.dumps({
            "schema_version": 1,
            "description": __doc__,
            "result_semantics": SEMANTICS,
            "depth_preview_range_m": [0.0, 4.0],
            "wall_clock": "Unix seconds from time.time; same clock as dag/video records",
            "capture_clock": "delivered policy observation timestamp_s",
            "artifact_writer": "bounded_background_lossless_snapshot" if asynchronous else "synchronous",
            "artifact_contract": "Module finished time is actual inference completion; artifacts must be flushed before presentation. artifact_finished_wall_time_s records persistence, not inference.",
        }, indent=2))

    def submit_artifact(self, function, *args, **kwargs):
        """Persist a caller-owned snapshot, propagating errors and bounding memory.

        Callers must not mutate supplied data after submission. Module results
        and input frames below are copied before entering this queue. No worker
        thread runs inference or touches mutable perception/controller state.
        """
        if self._closed:
            raise RuntimeError("Perception evidence writer has already closed")
        if self._failure is not None:
            raise self._failure
        if self._executor is None:
            return function(*args, **kwargs)
        while self._pending and self._pending[0].done():
            self._wait_future(self._pending.popleft())
        if len(self._pending) >= self._pending_limit:
            self._wait_future(self._pending.popleft())
        self._pending.append(self._executor.submit(function, *args, **kwargs))

    def _wait_future(self, future):
        try:
            return future.result()
        except Exception as exc:
            self._failure = self._failure or exc
            raise

    def flush(self):
        """Barrier: every referenced artifact exists or the error is raised."""
        while self._pending:
            try:
                self._wait_future(self._pending.popleft())
            except Exception:
                pass
        if self._failure is not None:
            raise self._failure

    def close(self):
        if self._closed:
            return
        try:
            self.flush()
        finally:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
            self._closed = True

    def _next_index(self, filename, key):
        path = self.output / filename
        if not path.exists():
            return 0
        values = [json.loads(line)[key] for line in path.read_text().splitlines() if line]
        return max(values, default=-1) + 1

    @property
    def current(self):
        return self._stack[-1] if self._stack else None

    def _append(self, filename, record):
        with (self.output / filename).open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")

    def _frame(self, frame):
        hashes = {name: array_hash(frame[name]) for name in FRAME_FIELDS}
        frame_id = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
        if frame_id not in self._frames:
            prefix = f"inputs/{frame_id}"
            artifacts = {
                "input_npz": prefix + ".npz",
                "rgb_png": prefix + "_rgb.png",
                "depth_png": prefix + "_depth.png",
            }
            snapshot = {key: frame[key].copy() if self.asynchronous else frame[key]
                        for key in FRAME_FIELDS}
            self.submit_artifact(self._write_frame, snapshot, artifacts)
            self._frames[frame_id] = artifacts
        return {"frame_id": frame_id, "input_hashes": hashes,
                "artifacts": self._frames[frame_id]}

    def _write_frame(self, frame, artifacts):
        savez_observation(self.output / artifacts["input_npz"], **frame)
        Image.fromarray(np.asarray(frame["rgb"])).save(self.output / artifacts["rgb_png"], compress_level=1)
        depth = np.asarray(frame["depth"])
        valid = np.isfinite(depth) & (depth > 0)
        level = np.clip(np.where(valid, depth, 0) / 4.0, 0, 1)
        # Convert each channel before interleaving. The original operation
        # builds a large strided float RGB array before this same uint8 cast;
        # that copy can block the evidence writer and policy on A100 CPUs.
        colors = np.stack([(255 * level).astype(np.uint8),
                           (255 * (1 - abs(2 * level - 1))).astype(np.uint8),
                           (255 * (1 - level)).astype(np.uint8)], axis=-1)
        colors[~valid] = 0
        Image.fromarray(colors).save(self.output / artifacts["depth_png"], compress_level=1)

    @contextmanager
    def capture(self, frame, label, timestamp_s=None):
        record = {
            "schema_version": 1,
            "capture_id": self._capture_index,
            "parent_capture_id": self.current["capture_id"] if self.current else None,
            "label": str(label),
            "timestamp_s": metadata(timestamp_s),
            "started_wall_time_s": time.time(),
            **self._frame(frame),
        }
        self._capture_index += 1
        self._stack.append(record)
        try:
            yield record
        except Exception as exc:
            record.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
            raise
        else:
            record.update(status="succeeded", error=None)
        finally:
            record["finished_wall_time_s"] = time.time()
            self._stack.pop()
            self._append("captures.jsonl", record)

    def _start(self, tool, parameters):
        context = self.current or {}
        record = {
            "schema_version": 1,
            "module_id": self._module_index,
            "capture_id": context.get("capture_id"),
            "frame_id": context.get("frame_id"),
            "label": context.get("label"),
            "timestamp_s": context.get("timestamp_s"),
            "input_hashes": context.get("input_hashes", {}),
            "tool": tool,
            "result_semantics": SEMANTICS.get(tool, "module_return_value"),
            "parameters": metadata(parameters),
        }
        self._module_index += 1
        # Hashing above is instrumentation, not inference latency.
        record["started_wall_time_s"] = time.time()
        return record

    def _result(self, record, value):
        arrays = {}
        artifact = f"modules/{record['module_id']:05d}_outputs.npz"

        def preview(array, key):
            path = f"modules/{record['module_id']:05d}_{key}.png"
            # These are segmentation outputs. Save the exact uint8 values.
            image = array.astype(np.uint8)
            if array.dtype == bool:
                image = image * 255
            Image.fromarray(image).save(self.output / path, compress_level=1)
            return {"preview_png": path, "nonzero_pixels": int(np.count_nonzero(array))}

        def encode(item, key="result"):
            if isinstance(item, np.ndarray):
                name = re.sub(r"[^a-zA-Z0-9_]", "_", key)
                arrays[name] = item
                result = {"artifact": artifact, "key": name, **metadata(item)}
                if (record["tool"] in {"sam2.segment_boxes", "sam3.segment_text"}
                        and item.ndim == 3):
                    result["instances"] = [
                        {"index": index, **metadata(mask), **preview(mask, f"{name}_{index}")}
                        for index, mask in enumerate(item)
                    ]
                elif record["tool"] == "carton.refine_top_depth_components" and item.ndim == 2:
                    result.update(preview(item, name))
                return result
            if isinstance(item, dict):
                return {str(name): encode(val, f"{key}_{name}") for name, val in item.items()}
            if isinstance(item, (list, tuple)):
                if len(item) > 64:
                    try:
                        dense = np.asarray(item)
                    except (TypeError, ValueError):
                        dense = None
                    if dense is not None and dense.dtype.kind in "biuf":
                        return encode(dense, key)
                return [encode(val, f"{key}_{index}") for index, val in enumerate(item)]
            return metadata(item)

        result = encode(value)
        if arrays:
            savez_observation(self.output / artifact, **arrays)
        return result

    def call(self, tool, function, **parameters):
        record = self._start(tool, parameters)
        started = time.monotonic()
        try:
            result = function(**parameters)
        except Exception as exc:
            record.update(finished_wall_time_s=time.time(), status="failed", result=None,
                          error={"type": type(exc).__name__, "message": str(exc)},
                          seconds=time.monotonic() - started)
            self.submit_artifact(self._append, "modules.jsonl", record)
            raise
        self.last_duration_s = time.monotonic() - started
        record.update(finished_wall_time_s=time.time(), status="succeeded", error=None,
                      seconds=self.last_duration_s)
        self._queue_result(record, result)
        return result

    def _persist_result(self, record, result):
        record["result"] = self._result(record, result)
        record["artifact_finished_wall_time_s"] = time.time()
        self._append("modules.jsonl", record)

    def _queue_result(self, record, result):
        # Some callers mutate their candidate dictionaries immediately after a
        # module returns. Freeze all nested arrays/containers before returning.
        snapshot = copy.deepcopy(result) if self.asynchronous else result
        self.submit_artifact(self._persist_result, record, snapshot)

    def result(self, tool, result, **parameters):
        """Record a completed policy filter; this is not another inference call."""
        record = self._start(tool, parameters)
        record.update(finished_wall_time_s=time.time(), status="succeeded", error=None)
        self._queue_result(record, result)
