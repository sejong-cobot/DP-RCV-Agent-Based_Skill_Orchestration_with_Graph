"""Warehouse RGB-D perception; no simulator imports or hidden object state.

The selected semantic model seeds image regions. FoundationPose supplies the carton
pose; observed geometry validates visibility and measures free space/support.
"""

import functools
import importlib.util
import json
import os
import sys
import threading
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
from foundation_pose import PoseAcceptanceError
from observation_archive import savez_observation
from perception_evidence import PerceptionEvidence, array_hash, record_capture
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent / "isaac_h2017_vision"
sys.path.append(str(SHARED))
_spec = importlib.util.spec_from_file_location(
    "warehouse_shared_perception", SHARED / "perception.py"
)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)


def in_zone(points, bounds, padding=0.0):
    """A configured work area is not a source of carton coordinates."""
    bounds = np.asarray(bounds, float)
    return (
        (points[..., :2] >= bounds[0] - padding) & (points[..., :2] <= bounds[1] + padding)
    ).all(axis=-1)


class HeldObservationError(RuntimeError):
    """Measured held-carton visibility or pose acceptance is insufficient."""


class PlacementClearanceError(RuntimeError):
    """Observed obstacle returns violate the conservative release footprint."""

    def __init__(self, evidence):
        super().__init__("Measured destination clearance is inadequate: " + json.dumps(evidence))
        self.evidence = evidence


class Perception(_module.Perception):
    def __init__(self, output, recipe=None):
        self.recipe = recipe or {}
        self.semantic_backend = self.recipe.get("semantic_backend", "grounding_dino_sam2")
        if self.semantic_backend not in {"sam3", "grounding_dino_sam2"}:
            raise ValueError("Unknown semantic backend")
        super().__init__(output, semantic_backend=self.semantic_backend)
        self.sam3_service = None
        self.perception_fast = bool(self.recipe.get("perception_fast", False))
        self.evidence = PerceptionEvidence(self.output / "evidence", asynchronous=self.perception_fast)
        self.pose_backend = self.recipe.get("pose_backend", "foundationpose")
        if self.pose_backend not in {"foundationpose", "geometry"}:
            raise ValueError("Unknown carton pose backend")
        self.pose_estimator = None
        self.inference_lock = threading.RLock()
        self.pose_tracker = None
        self.tracking_evidence = None

    def call(self, name, fn, **kwargs):
        # FP upstream mutates process-global torch defaults. Every DINO/SAM/FP
        # call must share this lock, including the background tracking thread.
        with getattr(self, "inference_lock", nullcontext()):
            return super().call(name, fn, **kwargs)

    def _ensure_pose_estimator(self):
        if self.pose_estimator is None:
            from foundation_pose import DEFAULT_MODEL, FoundationPoseEstimator
            self.pose_estimator = FoundationPoseEstimator(
                self.output / "foundationpose", self.recipe.get("pose_model_manifest") or DEFAULT_MODEL)
        return self.pose_estimator

    def _ensure_sam3(self):
        if self.sam3_service is None:
            from sam3_service import Sam3Service
            required = ("sam3_python", "sam3_repo", "sam3_checkpoint")
            if not all(self.recipe.get(key) for key in required):
                raise ValueError("SAM3 requires explicit pinned Python, repository and checkpoint paths")
            self.sam3_service = Sam3Service(self.output / "sam3",
                python=self.recipe["sam3_python"], repo=self.recipe["sam3_repo"],
                checkpoint=self.recipe["sam3_checkpoint"],
                confidence_threshold=float(self.recipe.get("sam3_confidence_threshold", .5)))
        return self.sam3_service

    def semantic_instances(self, frame, query="cardboard box.", threshold=.25):
        """SAM3 returns aligned boxes and masks in one actual learned call."""
        if getattr(self, "semantic_backend", "grounding_dino_sam2") != "sam3":
            return super().semantic_instances(frame, query, threshold)
        if np.count_nonzero(frame["depth"]) < 100 or np.std(frame["rgb"]) < 1:
            raise RuntimeError("No valid RGB-D; refusing semantic inference")
        context = (self.evidence.capture(frame, "semantic_instances", getattr(self, "capture_timestamp", None))
                   if self.evidence.current is None else nullcontext())
        with self.inference_lock, context:
            result = self.call("sam3.segment_text", self._ensure_sam3().segment_text,
                               image=frame["rgb"], prompt=query.strip().rstrip('.'))
            kept, rejected = [], []
            for index in np.argsort(-result["scores"], kind="stable"):
                box = result["boxes"][index]
                if any(self.iou(box, result["boxes"][other]) > .55 for other in kept):
                    rejected.append(int(index))
                else:
                    kept.append(int(index))
            self.evidence.result("sam3.policy_nms", dict(kept_indices=kept, rejected_indices=rejected,
                inference_index=result["receipt"]["inference_index"],
                worker_pid=result["receipt"]["worker_pid"]), iou_threshold=.55)
            return ([(result["boxes"][i], float(result["scores"][i])) for i in kept],
                    result["masks"][kept])

    def prewarm_models(self):
        """Move first-use loading before the run; existing models stay resident."""
        from graspgen_infer import resident_parameter_devices

        with self.inference_lock:
            if getattr(self, "semantic_backend", "grounding_dino_sam2") == "sam3":
                semantic = self._ensure_sam3().prewarm()
                fp = self._ensure_pose_estimator().prewarm() if self.pose_backend == "foundationpose" else None
                return {"worker_pid": os.getpid(), "models_resident": True,
                        "semantic_backend": "sam3", "sam3": semantic, "foundationpose": fp}
            dino_model, dino_processor = self.dino._get_model()
            if self.sam_model is None:
                from transformers import Sam2Model, Sam2Processor
                self.sam_processor = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-small")
                self.sam_model = Sam2Model.from_pretrained("facebook/sam2.1-hiera-small").to("cuda").eval()
            devices = resident_parameter_devices({"grounding_dino": dino_model, "sam2": self.sam_model}, "cuda")
            fp = self._ensure_pose_estimator().prewarm() if self.pose_backend == "foundationpose" else None
            return {"worker_pid": os.getpid(), "models_resident": True,
                    "dino_resident": True, "sam_resident": True, "foundationpose": fp,
                    "resident_parameter_devices": devices,
                    "model_cache_ids": {"grounding_dino": id(dino_model), "sam2": id(self.sam_model)},
                    "processor_cache_ids": {"grounding_dino": id(dino_processor), "sam2": id(self.sam_processor)}}

    @staticmethod
    def _accept_carton_pose(proposal, result):
        pose = result["pose"]
        if pose[2, 2] < 0.965:
            raise PoseAcceptanceError("FoundationPose top tilt exceeds suction task limit")
        difference = float(np.linalg.norm(pose[:3, 3] - proposal["top"]))
        if difference > 0.025:
            raise PoseAcceptanceError("FoundationPose disagrees with observed top by more than 25mm")
        proposal.update(result)
        proposal.update(top=pose[:3, 3].copy(), normal=pose[:3, 2].copy(),
                        pose_vs_observed_top_m=difference)
        return proposal

    def estimate_carton_pose(self, frame, mask, proposal, label, *, held_observation=False,
                             object_id=None, camera_id=None, timestamp_s=None):
        """Run learned inference on this frame, optionally from its lifecycle seed."""
        if self.pose_backend == "geometry":
            proposal["pose_backend"] = "geometry"
            return proposal
        context = {"object_id": object_id, "camera_id": camera_id, "timestamp_s": timestamp_s}
        if any(value is not None for value in context.values()) and any(value is None for value in context.values()):
            raise ValueError("Tracking pose calls require object_id, camera_id, and timestamp_s together")
        with getattr(self, "inference_lock", nullcontext()):
            estimator = self._ensure_pose_estimator()
            tracker = getattr(self, "pose_tracker", None)
            previous = (tracker.foreground_seed(frame=frame, **context)
                        if tracker is not None and object_id is not None else None)
            depth_policy = getattr(self, "recipe", {}).get("inspection_missing_depth_policy", "strict")
            kwargs = {"missing_depth_policy": depth_policy} if depth_policy != "strict" else {}
            if object_id is not None:
                kwargs["observation_context"] = context
            if previous is not None:
                kwargs["previous"] = previous
            operation = "register" if previous is None else "track_one"
            try:
                if previous is None and tracker is not None and object_id is not None:
                    try:
                        tracker.reserve_registration(object_id)
                    except ValueError as exc:
                        raise PoseAcceptanceError(str(exc)) from exc
                result = self.call("foundationpose." + operation,
                                   estimator.estimate if previous is None else estimator.track,
                                   frame=frame, mask=mask, label=label,
                                   held_observation=held_observation, **kwargs)
                proposal = self._accept_carton_pose(proposal, result)
                if tracker is not None and object_id is not None:
                    try:
                        tracker.accept_foreground(frame=frame, obj=proposal, **context)
                    except ValueError as exc:
                        raise PoseAcceptanceError(str(exc)) from exc
            except Exception as exc:
                if tracker is not None and object_id is not None:
                    tracker.invalidate(str(exc))
                raise
            return proposal

    def begin_tracking(self, *, object_id, frame, obj, camera_id, timestamp_s):
        """Adopt an already accepted learned pose, without a second registration."""
        from persistent_tracking import LatestPoseTracker
        with self.inference_lock:
            estimator = self._ensure_pose_estimator()
            event = estimator.events[obj["foundationpose_event"]]
            if (not event.get("accepted") or not np.allclose(obj["pose"], event["top_pose"], atol=1e-9, rtol=0)
                    or not np.allclose(obj["object_pose"], event["object_to_base"], atol=1e-9, rtol=0)
                    or obj.get("model_id") != event.get("model_id")
                    or not np.allclose(obj["model_dimensions_m"], event["model_dimensions_m"], atol=1e-9, rtol=0)
                    or not all(array_hash(frame[key]) == event["input_hashes"][key] for key in frame)):
                raise PoseAcceptanceError("Tracking seed must match its accepted FoundationPose capture")
            if self.pose_tracker is None:
                self.tracking_evidence = PerceptionEvidence(self.output / "tracking/evidence", asynchronous=True)
                self.pose_tracker = LatestPoseTracker(self._process_tracking_frame,
                    min_interval_s=float(self.recipe.get("tracking_min_interval_s", .5)),
                    duty_fraction=float(self.recipe.get("tracking_duty_fraction", .25)),
                    max_gap_s=float(self.recipe.get("tracking_max_gap_s", 2.)),
                    max_registrations=int(self.recipe.get("tracking_max_registrations", 2)),
                    foreground_registration_reserve=int(self.recipe.get("tracking_foreground_registration_reserve", 0)),
                    registration_retry_interval_s=float(self.recipe.get("tracking_background_registration_retry_interval_s",
                        2. if self.semantic_backend == "sam3" else 0.)))
            self.pose_tracker.begin(object_id=object_id, frame=frame, obj=obj,
                                    camera_id=camera_id, timestamp_s=timestamp_s)

    def submit_tracking_frame(self, **request):
        return self.pose_tracker.submit(**request) if self.pose_tracker is not None else False

    def tracking_snapshot(self, *, object_id, now_s, max_age_s=2.):
        if self.pose_tracker is None:
            return {"status": "inactive", "accepted": False, "result": None, "metrics": {}}
        return self.pose_tracker.snapshot(object_id=object_id, now_s=now_s, max_age_s=max_age_s)

    def end_tracking(self, reason="released"):
        if self.pose_tracker is not None:
            self.pose_tracker.end(reason)

    def close_tracking(self):
        # Join before closing evidence; no late inference can write after close.
        if self.pose_tracker is not None:
            self.pose_tracker.close()
        if self.tracking_evidence is not None:
            self.tracking_evidence.close()
        if getattr(self, "sam3_service", None) is not None:
            self.sam3_service.close()

    def measure_tracking_frame(self, frame, previous, expected_top_pose=None):
        """Associate current measured depth with one previously semantic object.

        The projected footprint is a search prior only. Connected components,
        depth, RGB boundaries, complete image perimeter, observed dimensions and
        center agreement all come from this frame. Missing data never fills in.
        """
        from foundation_pose import rigid_pose
        expected = rigid_pose(previous["pose"] if expected_top_pose is None else expected_top_pose)
        dimensions = np.asarray(previous["model_dimensions_m"], dtype=float)
        xyz = self.organized_points(frame)
        local = (xyz - expected[:3, 3]) @ expected[:3, :3]
        valid = np.isfinite(xyz).all(axis=-1) & (frame["depth"] > 0)
        valid &= np.abs(local[..., 2]) < .02
        seed = (valid & (np.abs(local[..., :2]) < dimensions[:2] / 2).all(axis=-1)).astype(np.uint8) * 255
        candidates = []
        for mask in self.top_components(xyz, valid, seed, frame["rgb"]):
            try:
                self.complete_top_bbox(mask)
                measured = self.fit_carton(xyz[mask > 0])
            except ValueError:
                continue
            if (np.linalg.norm(measured["top"] - expected[:3, 3]) <= .06
                    and np.max(np.abs(measured["size"][:2] - dimensions[:2])) <= .015):
                candidates.append((mask, measured))
        if len(candidates) != 1:
            raise PoseAcceptanceError("Tracking requires one complete current observed top association")
        return candidates[0]

    def _process_tracking_frame(self, request, previous, operation):
        with self.inference_lock:
            frame = request["frame"]
            label = "tracking_" + request["object_id"] + "_" + request["camera_id"]
            recorder = self.tracking_evidence
            with recorder.capture(frame, label, request["timestamp_s"]):
                try:
                    mask, measured = recorder.call("carton.track_observed_association", self.measure_tracking_frame,
                        frame=frame, previous=previous, expected_top_pose=request["expected_top_pose"])
                except PoseAcceptanceError as exc:
                    from persistent_tracking import TrackingObservationUnavailable
                    raise TrackingObservationUnavailable(str(exc)) from exc
                context = {key: request[key] for key in ("object_id", "camera_id", "timestamp_s")}
                context["prior_kind"] = request.get("prior_kind", "unspecified_prediction"
                    if request["expected_top_pose"] is not None else "previous_accepted_observation")
                if request.get("view_handoff"):
                    context["view_handoff"] = request["view_handoff"]
                kwargs = dict(frame=frame, mask=mask, label=label,
                              held_observation=request["held_observation"], observation_context=context,
                              missing_depth_policy=self.recipe.get("inspection_missing_depth_policy", "strict"))
                if operation == "track":
                    network_seed = dict(previous)
                    if request["expected_top_pose"] is not None:
                        attachment = np.linalg.inv(previous["pose"]) @ previous["object_pose"]
                        network_seed["tracking_accepted_object_pose"] = previous["object_pose"].copy()
                        network_seed["tracking_prior_kind"] = context["prior_kind"]
                        network_seed["tracking_top_prediction"] = request["expected_top_pose"].copy()
                        network_seed["tracking_prediction_to_object"] = attachment
                        if context["prior_kind"] == "encoder_attachment_prediction":
                            network_seed["tracking_encoder_top_prediction"] = request["expected_top_pose"].copy()
                            network_seed["tracking_encoder_attachment_transform"] = attachment
                        network_seed["object_pose"] = request["expected_top_pose"] @ attachment
                    kwargs["previous"] = network_seed
                result = recorder.call("foundationpose." + ("track_one" if operation == "track" else "register"),
                    self.pose_estimator.track if operation == "track" else self.pose_estimator.estimate, **kwargs)
                if result.get("model_id") != previous.get("model_id"):
                    raise PoseAcceptanceError("Tracking reference identity changed; new lifecycle required")
                accepted = self._accept_carton_pose(measured, result)
                accepted["mask"] = mask
                recorder.result("carton.tracking_acceptance", {"accepted": True,
                    "pose_vs_observed_top_m": accepted["pose_vs_observed_top_m"], **context})
                return accepted

    @staticmethod
    def complete_top_bbox(mask, margin=8):
        """Require an observed rim around every side of an individual carton.

        A plane truncated by the camera boundary has no observable rectangle
        center or full dimensions. SAM's larger semantic proposal may cross the
        image border, but a pose-bearing connected top region must not.
        """
        x, y, width, height = cv2.boundingRect(mask)
        image_height, image_width = mask.shape
        if (
            width == 0
            or height == 0
            or x < margin
            or y < margin
            or x + width > image_width - margin
            or y + height > image_height - margin
        ):
            raise ValueError("Incomplete carton top at camera image boundary")
        return np.array([x, y, x + width, y + height])

    @staticmethod
    def fit_carton(points, support=None):
        """Fit an observed top rectangle; hidden carton height remains unknown."""
        p = np.asarray(points, dtype=float)
        p = p[np.isfinite(p).all(axis=1)]
        if len(p) < 100:
            raise ValueError("Insufficient valid carton depth")
        ztop = float(np.percentile(p[:, 2], 94))
        top = p[np.abs(p[:, 2] - ztop) < 0.017]
        for _ in range(3):
            if len(top) < 80:
                raise ValueError("Insufficient visible top plane")
            design = np.c_[top[:, :2], np.ones(len(top))]
            coef = np.linalg.lstsq(design, top[:, 2], rcond=None)[0]
            residual = top[:, 2] - design @ coef
            top = top[np.abs(residual) < 0.006]
        normal = np.array([-coef[0], -coef[1], 1.0])
        normal /= np.linalg.norm(normal)
        if normal[2] < 0.965:
            raise ValueError("Top surface tilt exceeds suction task limit")
        xy = top[:, :2].astype(np.float32)
        low, high = np.percentile(xy, [0.25, 99.75], axis=0)
        xy = xy[((xy >= low) & (xy <= high)).all(axis=1)]
        rect = cv2.minAreaRect(xy)
        corners = cv2.boxPoints(rect)
        edges = np.roll(corners, -1, axis=0) - corners
        lengths = np.linalg.norm(edges, axis=1)
        ix = int(np.argmax(lengths))
        direction = edges[ix] / lengths[ix]
        if direction[0] < 0:
            direction = -direction
        xaxis = np.array([*direction, float(coef[:2] @ direction)])
        xaxis /= np.linalg.norm(xaxis)
        yaxis = np.cross(normal, xaxis)
        rotation = np.column_stack([xaxis, yaxis, normal])
        center = np.r_[rect[0], float(coef[:2] @ np.array(rect[0]) + coef[2])]
        width, length = sorted(rect[1])
        if not (0.22 < length < 0.72 and 0.17 < width < 0.53):
            raise ValueError(f"Merged/invalid carton rectangle: {length:.3f} x {width:.3f}m")
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = center
        residual = top[:, 2] - np.c_[top[:, :2], np.ones(len(top))] @ coef
        return {
            "pose": pose,
            "top": center,
            "size": np.array([length, width, 0.0 if support is None else center[2] - support]),
            "normal": normal,
            "plane_rms_m": float(np.sqrt(np.mean(residual**2))),
            "cloud": p,
            "visible_points": len(p),
        }

    @record_capture
    def cartons(self, frame, label="view", support=None, zone=None, estimate_pose=True,
                height_band=None):
        self.last_semantic_mask = np.zeros(frame["depth"].shape, dtype=np.uint8)
        self.last_top_components = []
        detections, masks = self.semantic_instances(frame, threshold=0.19)
        if not detections:
            self._record(frame["rgb"], [], [], label)
            return []
        self.last_semantic_mask = np.max(masks, axis=0)
        overlay = frame["rgb"].copy()
        objects, rejected = [], []
        xyz = self.organized_points(frame)
        valid = (frame["depth"] > 0) & np.isfinite(xyz).all(axis=-1)
        if zone is not None:
            valid &= in_zone(xyz, zone)
        if height_band is not None:
            band = np.asarray(height_band, dtype=float)
            if band.shape != (2,) or not np.isfinite(band).all() or band[0] >= band[1]:
                raise ValueError("Expected a finite ordered observed-height band")
            # A held-object prior must precede the seed's height percentile:
            # even a small amount of higher tool surface can dominate p94.
            valid &= (xyz[..., 2] > band[0]) & (xyz[..., 2] < band[1])
        refine = self.top_components
        fast = getattr(self, "perception_fast", False)
        measured = {}
        if fast:
            # Identical RGB statistics shared only within this exact capture.
            # No cross-frame semantic or geometry result is reused.
            refine = functools.partial(refine,
                                       _luminance=np.asarray(frame["rgb"], dtype=np.float32).mean(axis=-1),
                                       _cache={})
        for sam_mask, (bbox, score) in zip(masks, detections, strict=True):
            components = self.call(
                "carton.refine_top_depth_components",
                refine,
                xyz=xyz,
                valid=valid,
                semantic_mask=sam_mask,
                rgb=frame["rgb"],
            )
            if not components:
                rejected.append({"box": bbox.tolist(), "reason": "No valid RGB-D top components"})
            for mask in components:
                self.last_top_components.append((mask, float(score)))
                candidate_evidence = {"box": bbox.tolist(), "mask_sha256": array_hash(mask)}
                try:
                    top_bbox = self.complete_top_bbox(mask)
                    mask_key = candidate_evidence["mask_sha256"]
                    if fast and mask_key in measured:
                        # DINO often seeds multiple closure flaps of exactly the
                        # same refined carton top. Reusing its identical measured
                        # cloud/fit changes no candidate order or rejection gate.
                        obj = dict(measured[mask_key])
                        self.evidence.result("carton.reuse_visible_top", {
                            "mask_sha256": mask_key,
                            "scope": "identical_mask_within_same_cartons_call",
                            "top": obj["top"], "size": obj["size"],
                        })
                    else:
                        cloud = self.points(frame, mask)
                        obj = self.call(
                            "carton.measure_visible_top", self.fit_carton, points=cloud, support=support
                        )
                        if fast:
                            measured[mask_key] = dict(obj)
                except ValueError as exc:
                    rejected.append({**candidate_evidence, "reason": str(exc)})
                    continue
                if any(np.linalg.norm(obj["top"] - old["top"]) < 0.08 for old in objects):
                    rejected.append({**candidate_evidence, "reason": "Duplicate measured top within 80mm"})
                    continue
                if estimate_pose:
                    try:
                        obj = self.estimate_carton_pose(frame, mask, obj, label)
                    except PoseAcceptanceError as exc:
                        rejected.append({**candidate_evidence, "reason": str(exc)})
                        continue
                obj.update(
                    score=float(score),
                    mask=mask,
                    bbox=top_bbox,
                    sam_seed_bbox=bbox.tolist(),
                    segmentation=("SAM3 joint text segmentation; connected RGB-D top plane"
                                  if getattr(self, "semantic_backend", None) == "sam3" else
                                  "DINO + SAM2 semantic seed; connected RGB-D top plane"),
                )
                i = len(objects)
                color = np.array(
                    [(i * 71 + 60) % 200 + 40, (i * 113 + 90) % 200 + 40, (i * 37 + 130) % 200 + 40]
                )
                overlay[mask > 0] = (overlay[mask > 0] * 0.55 + color * 0.45).astype(np.uint8)
                objects.append(obj)
        self._record(overlay, objects, rejected, label)
        return objects

    @staticmethod
    def require_visible_perimeter(obj, expected_size, *, missing_depth_policy="strict"):
        """Check measured dimensions and record exterior-edge visibility.

        Strict mode requires the original span coverage. Diagnostic mode lets
        learned pose registration determine whether the actual samples suffice.
        """
        if missing_depth_policy not in {"strict", "diagnostic_only"}:
            raise ValueError("Unknown held-perimeter missing-depth policy")
        # The same rigid carton was independently measured before grasp. A
        # 10mm span change would already allow a 5mm one-sided center bias,
        # the complete placement budget; greater changes are unobservable.
        if np.any(np.abs(obj["size"][:2] - np.asarray(expected_size)[:2]) > 0.010):
            raise HeldObservationError("Held top dimensions disagree with the source observation")
        pose = obj["pose"]
        local = (obj["cloud"] - pose[:3, 3]) @ pose[:3, :3]
        local = local[np.abs(local[:, 2]) < 0.006]
        half = np.asarray(obj["size"][:2]) / 2
        coverage, diagnostics = [], []
        for axis in (0, 1):
            for sign in (-1, 1):
                edge = local[np.abs(local[:, axis] - sign * half[axis]) < 0.012]
                if len(edge) < 100 and missing_depth_policy == "strict":
                    raise HeldObservationError("Held carton perimeter is insufficiently visible")
                bins = np.floor((edge[:, 1 - axis] / (2 * half[1 - axis]) + 0.5) * 10)
                counts = np.bincount(np.clip(bins.astype(int), 0, 9), minlength=10)
                fraction = float(np.count_nonzero(counts >= 3) / 10)
                span = float(np.ptp(edge[:, 1 - axis])) if len(edge) else 0.0
                minimum_span = max(0.070, 0.30 * 2 * half[1 - axis])
                span_complete = fraction >= 0.3 and span >= minimum_span
                if not span_complete and missing_depth_policy == "strict":
                    raise HeldObservationError("Held carton has an unobserved perimeter edge")
                coverage.append(fraction)
                diagnostics.append({"axis": axis, "sign": sign, "points": len(edge),
                                    "coverage_fraction": fraction, "span_m": span,
                                    "minimum_span_m": float(minimum_span),
                                    "strict_visible": bool(len(edge) >= 100 and span_complete)})
        if missing_depth_policy != "strict":
            obj["perimeter_visibility_diagnostic"] = {
                "missing_depth_policy": missing_depth_policy,
                "coverage_complete": all(edge["strict_visible"] for edge in diagnostics),
                "edges": diagnostics, "pre_registration_pose_accepted": False,
                "decision_scope": "Pre-registration visibility only; FoundationPose and measured residual gates required",
            }
        return coverage

    @record_capture
    def held_carton(self, frame, tcp_pose, expected_size, label, *, model_dimensions=None,
                    object_id=None, camera_id=None, timestamp_s=None):
        """Measure the elevated payload from real semantic and RGB-D perimeter evidence."""
        center = tcp_pose[:3, 3]
        zone = np.array([center[:2] - 0.42, center[:2] + 0.42])
        height_band = [float(center[2] - 0.050), float(center[2] + 0.050)]
        self.cartons(frame, label, zone=zone, estimate_pose=False, height_band=height_band)
        xyz = self.organized_points(frame)
        near_tool = np.abs(xyz[..., 2] - center[2]) < 0.050
        valid_roi = in_zone(xyz, zone) & (frame["depth"] > 0) & np.isfinite(xyz).all(axis=-1)
        near_tool &= valid_roi
        mask = np.zeros(frame["depth"].shape, np.uint8)
        scores, fragment_boxes = [], []
        for fragment, score in self.last_top_components:
            part = (fragment > 0) & near_tool
            if np.count_nonzero(part) >= 100:
                mask[part] = 255
                scores.append(score)
                fragment_boxes.append(list(map(int, cv2.boundingRect(part.astype(np.uint8)))))
        seeded = valid_roi & (self.last_semantic_mask > 0)
        visibility = {
            "height_prior_source": "current_encoder_tcp",
            "height_band_m": height_band,
            "height_filter_before_top_percentile": True,
            "semantic_seed_pixels_in_xy_roi": int(np.count_nonzero(seeded)),
            "semantic_seed_pixels_in_height_band": int(np.count_nonzero(seeded & near_tool)),
            "excluded_semantic_pixels_outside_height_band": int(np.count_nonzero(seeded & ~near_tool)),
            "eligible_fragment_count": len(scores),
            "observed_held_top_pixels": int(np.count_nonzero(mask)),
            "missing_depth_is_observed": False,
        }
        evidence = getattr(self, "evidence", None)
        if evidence is not None:
            evidence.result("carton.held_visibility", visibility, label=label)
        if not scores:
            raise HeldObservationError("No semantically seeded held-top depth fragments")
        try:
            bbox = self.complete_top_bbox(mask)
            obj = self.fit_carton(self.points(frame, mask))
        except ValueError as exc:
            raise HeldObservationError("Held top perimeter cannot be fitted: " + str(exc)) from exc
        if np.linalg.norm(obj["top"] - center) > 0.050:
            raise HeldObservationError("Held top fit is not near the encoder-derived suction point")
        depth_policy = (getattr(self, "recipe", {}).get("inspection_missing_depth_policy", "strict")
                        if self.pose_backend == "foundationpose" else "strict")
        obj["perimeter_coverage"] = self.require_visible_perimeter(
            obj, expected_size, missing_depth_policy=depth_policy)
        if "perimeter_visibility_diagnostic" in obj:
            visibility["perimeter_visibility_diagnostic"] = obj["perimeter_visibility_diagnostic"]
        if model_dimensions is not None:
            dimensions = np.asarray(model_dimensions, dtype=float)
            if dimensions.shape != (3,) or not np.isfinite(dimensions).all() or np.any(dimensions <= 0):
                raise ValueError("Invalid independently acquired held-carton dimensions")
            if np.any(np.abs(obj["size"][:2] - dimensions[:2]) > 0.015):
                raise HeldObservationError("Held top dimensions disagree with the independent reference")
            visibility["independent_model_dimensions_m"] = dimensions.tolist()
            visibility["independent_dimension_tolerance_m"] = 0.015
        try:
            obj = self.estimate_carton_pose(frame, mask, obj, label + "_combined",
                                            held_observation=True, object_id=object_id,
                                            camera_id=camera_id, timestamp_s=timestamp_s)
        except PoseAcceptanceError as exc:
            raise HeldObservationError("Held carton pose rejected: " + str(exc)) from exc
        if model_dimensions is not None and "model_dimensions_m" in obj:
            if not np.allclose(obj["model_dimensions_m"], dimensions, atol=1e-6, rtol=0):
                raise HeldObservationError("Held pose selected a different independent carton reference")
        visibility.update(perimeter_edge_coverage=obj["perimeter_coverage"],
                          observed_plane_rms_m=float(obj["plane_rms_m"]))
        obj.update(
            mask=mask,
            bbox=bbox,
            score=max(scores),
            merged_fragment_count=len(scores),
            fragment_pixel_boxes=fragment_boxes,
            source_dimension_tolerance_m=0.010,
            segmentation=("SAM3 coplanar top fragments at encoder-observed TCP height"
                          if getattr(self, "semantic_backend", None) == "sam3" else
                          "DINO/SAM coplanar top fragments at encoder-observed TCP height"),
            held_visibility=visibility,
        )
        overlay = frame["rgb"].copy()
        overlay[mask > 0] = (overlay[mask > 0] * 0.55 + np.array([60, 230, 140]) * 0.45).astype(
            np.uint8
        )
        self._record(overlay, [obj], [], label + "_combined")
        return obj

    @classmethod
    def placement_clearance(
        cls,
        frame,
        payload_pose,
        observed_size,
        support_z,
        edge_allowance=0.004,
        minimum_clearance=0.002,
    ):
        """Check measured obstacle returns inside a conservative descending footprint.

        The occupied volume comes from a pre-transport RGB-D observation. A top
        hidden beneath the tool is therefore never interpreted as free space.
        This checks observed clearance, not unobserved obstacle geometry.
        """
        cloud = cls.organized_points(frame)
        valid = np.isfinite(cloud).all(axis=-1) & (frame["depth"] > 0)
        local = (cloud - payload_pose[:3, 3]) @ payload_pose[:3, :3]
        half = np.asarray(observed_size[:2]) / 2 + edge_allowance
        nearby = valid & (np.abs(local[..., :2]) < half + 0.04).all(axis=-1)
        # Confirm an observed support plane covers this slot's interior.
        interior = valid & (np.abs(local[..., :2]) < half * 0.65).all(axis=-1)
        support = interior & (np.abs(cloud[..., 2] - support_z) < 0.025)
        if np.count_nonzero(support) < 100:
            raise RuntimeError("Destination support is not observable before lowering")
        obstacles = nearby & (cloud[..., 2] > support_z + 0.04)
        obstacles &= cloud[..., 2] < payload_pose[2, 3] + 0.025
        distances = np.max(np.abs(local[..., :2][obstacles]) - half, axis=1)
        violations = int(np.count_nonzero(distances < minimum_clearance))
        result = {
            "support_points": int(np.count_nonzero(support)),
            "obstacle_points": int(np.count_nonzero(obstacles)),
            "clearance_violation_points": violations,
            "minimum_observed_clearance_m": float(np.min(distances)) if len(distances) else None,
            "required_clearance_m": minimum_clearance,
            "footprint_edge_allowance_m": edge_allowance,
        }
        if violations >= 20:
            raise PlacementClearanceError(result)
        return result

    @staticmethod
    def organized_points(frame):
        """Registered optical-Z depth back-projection, preserving pixel adjacency."""
        depth = np.asarray(frame["depth"], dtype=np.float32)
        intrinsics = frame["intrinsics"]
        v, u = np.indices(depth.shape, dtype=np.float32)
        d, u, v = (value.reshape(-1) for value in (depth, u, v))
        x = (u - intrinsics[0, 2]) * d / intrinsics[0, 0]
        y = (v - intrinsics[1, 2]) * d / intrinsics[1, 1]
        transform = frame["camera_to_base"]
        dtype = np.result_type(x.dtype, y.dtype, d.dtype, transform.dtype)
        x, y, z = (value.astype(dtype, copy=False) for value in (x, y, d))
        # Compute in contiguous coordinate planes: short-axis matrix products
        # and interleaved column writes are expensive in the A100 CPU runtime.
        # Include every term to retain invalid-depth semantics.
        coordinates = [((x * transform[axis, 0] + y * transform[axis, 1])
                        + z * transform[axis, 2]) + transform[axis, 3]
                       for axis in range(3)]
        planes = np.stack(coordinates, axis=0).reshape(3, *depth.shape).transpose(1, 2, 0)
        result = np.empty((*depth.shape, 3), dtype=dtype)
        if result.size:
            # C-order byte packing avoids NumPy's strided assignment loop.
            # Return the original writable, contiguous layout so downstream
            # evidence hashing does not repeatedly convert the planar view.
            memoryview(result).cast('B')[:] = planes.tobytes(order='C')
        return result

    @staticmethod
    def restore_top_component_holes(xyz, valid, mask):
        """Restore enclosed real top samples removed by contrast/erosion.

        The existing component supplies the measured plane and its exterior.
        Eight-connected background remains exterior, including open seams.
        Missing depth and returns more than 3 mm from the observed plane are
        never added. No rectangle, model dimensions, or predicted depth fills
        an occlusion. The caller's zone/held-height validity remains binding.
        """
        result = (np.asarray(mask) > 0).astype(np.uint8) * 255
        x, y, width, height = cv2.boundingRect(result)
        if width == 0 or height == 0:
            return result
        region = result[y:y + height, x:x + width] > 0
        exterior = np.pad(region, 1).astype(np.uint8)
        cv2.floodFill(exterior, None, (0, 0), 1, flags=8)
        enclosed = exterior[1:-1, 1:-1] == 0
        if not np.any(enclosed):
            return result
        measured = np.asarray(xyz)[y:y + height, x:x + width]
        observed = (np.asarray(valid, dtype=bool)[y:y + height, x:x + width]
                    & np.isfinite(measured).all(axis=-1))
        points = measured[region & observed]
        for _ in range(3):
            if len(points) < 100:
                return result
            design = np.c_[points[:, :2], np.ones(len(points))]
            coef, _residuals, rank, _singular = np.linalg.lstsq(design, points[:, 2], rcond=None)
            if rank < 3:
                return result
            scale = float(np.linalg.norm(np.r_[coef[:2], 1.0]))
            residual = (points[:, 2] - design @ coef) / scale
            points = points[np.abs(residual) <= 0.006]
        if 1.0 / scale < 0.965:
            return result
        residual = (measured[..., 2] - measured[..., :2] @ coef[:2] - coef[2]) / scale
        restored = enclosed & observed & (np.abs(residual) <= 0.003)
        result[y:y + height, x:x + width][restored] = 255
        return result

    @staticmethod
    def top_components(xyz, valid, semantic_mask, rgb, *, _luminance=None, _cache=None):
        """Resolve carton flaps and dense stacks through observed depth continuity.

        DINO/SAM sometimes identify each closure flap as an instance. Flaps share
        one continuous top plane; adjacent cartons have observed depth edges.
        Every returned region must overlap a real DINO/SAM semantic proposal.
        No packing grid, box dimension or simulated identity defines these masks.
        """
        seed = valid & (semantic_mask > 0)
        if np.count_nonzero(seed) < 100:
            return []
        top_z = float(np.percentile(xyz[..., 2][seed], 94))
        plane = valid & (np.abs(xyz[..., 2] - top_z) < 0.010)
        # At a tightly packed rim, registered depth can bridge a subpixel gap.
        # RGB still resolves its dark edge. A relative threshold preserves the
        # lighter brown closure tape. Restore enclosed print/erosion holes only
        # after components are separated, using their actual coplanar depth.
        luminance = (np.asarray(rgb, dtype=np.float32).mean(axis=-1)
                     if _luminance is None else _luminance)
        reference = float(np.median(luminance[plane]))
        fallback = []
        fallback_cache = None
        for ratio in (0.65, 0.70, 0.75, 0.80):
            # Choose the least severe contrast cut that resolves merged tops.
            # This tolerates subpixel/antialias bridges without choosing a
            # packing count or a nominal individual carton footprint.
            key = (top_z, ratio)
            entry = _cache.get(key) if _cache is not None else None
            if entry is None:
                candidate = (plane & (luminance > reference * ratio)).astype(np.uint8)
                candidate = cv2.erode(candidate, np.ones((3, 3), np.uint8))
                count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, 8)
                entry = {"count": count, "labels": labels, "stats": stats,
                         "regions": {}, "plausible": {}, "restored": {}}
                if _cache is not None:
                    # Labels occupy one image each. Bound retained working
                    # memory even for a frame containing many depth levels.
                    if len(_cache) >= 8:
                        _cache.pop(next(iter(_cache)))
                    _cache[key] = entry
            count, labels, stats = entry["count"], entry["labels"], entry["stats"]
            overlaps = np.bincount(labels[seed], minlength=count)
            ids = [
                i
                for i in range(1, count)
                if overlaps[i] >= 100 and stats[i, cv2.CC_STAT_AREA] >= 150
            ]
            if not ids:
                continue
            largest = max(stats[i, cv2.CC_STAT_AREA] for i in ids)
            ids = [i for i in ids if stats[i, cv2.CC_STAT_AREA] >= max(150, largest * 0.06)]
            regions = []
            for i in ids:
                if i not in entry["regions"]:
                    entry["regions"][i] = (labels == i).astype(np.uint8) * 255
                regions.append(entry["regions"][i])
            if not fallback:
                fallback = regions
                fallback_cache = (entry, ids)
            plausible = []
            for i, mask in zip(ids, regions, strict=True):
                if i not in entry["plausible"]:
                    xy = np.ascontiguousarray(xyz[mask > 0, :2][::7], dtype=np.float32)
                    width, length = sorted(cv2.minAreaRect(xy)[1])
                    entry["plausible"][i] = 0.22 < length < 0.72 and 0.17 < width < 0.53
                plausible.append(entry["plausible"][i])
            if all(plausible):
                return Perception._restore_regions(xyz, valid, entry, ids)
        if fallback_cache is not None:
            return Perception._restore_regions(xyz, valid, *fallback_cache)
        return []

    @staticmethod
    def _restore_regions(xyz, valid, entry, ids):
        result = []
        for i in ids:
            if i not in entry["restored"]:
                entry["restored"][i] = Perception.restore_top_component_holes(xyz, valid, entry["regions"][i])
            result.append(entry["restored"][i])
        return result

    def _record(self, overlay, objects, rejected, label):
        evidence = getattr(self, "evidence", None)
        if evidence is not None:
            evidence.result("carton.acceptance", {
                "objects": [{**{key: value for key, value in obj.items() if key not in {"mask", "cloud"}},
                             "mask_sha256": array_hash(obj["mask"])}
                            for obj in objects],
                "rejected": rejected,
            }, label=label)
        image = Image.fromarray(overlay)
        draw = ImageDraw.Draw(image)
        for i, obj in enumerate(objects):
            draw.rectangle(tuple(obj["bbox"]), outline=(100, 255, 100), width=2)
            draw.text(tuple(obj["bbox"][:2]), f"{i}: {obj['score']:.2f}", (255, 255, 255))
        stem = f"{self.index:03d}_{label}"
        self.index += 1
        content = json.dumps(
                {
                    "timestamp_s": getattr(self, "capture_timestamp", None),
                    "objects": [
                        {
                            k: v.tolist() if isinstance(v, np.ndarray) else v
                            for k, v in obj.items()
                            if k not in {"mask", "cloud"}
                        }
                        for obj in objects
                    ],
                    "rejected": rejected,
                },
                indent=2,
            )
        arrays = dict(
            **{f"mask_{i}": obj["mask"] for i, obj in enumerate(objects)},
            **{f"cloud_{i}": obj["cloud"] for i, obj in enumerate(objects)},
        )
        fast = getattr(self, "perception_fast", False)
        if fast:
            # Candidate arrays may be augmented after this function returns.
            # Queue immutable snapshots; keep all historical dashboard artifacts.
            self.evidence.submit_artifact(self._write_record, stem, image.copy(), content,
                                          {key: value.copy() for key, value in arrays.items()}, True)
        else:
            self._write_record(stem, image, content, arrays, False)

    def _write_record(self, stem, image, content, arrays, fast):
        image.save(self.output / f"{stem}.png", compress_level=1 if fast else 6)
        (self.output / f"{stem}.json").write_text(content)
        writer = savez_observation if fast else np.savez_compressed
        writer(self.output / f"{stem}_measurements.npz", **arrays)

    @record_capture
    def full_cloud(self, frame):
        if np.count_nonzero(frame["depth"]) < 100 or np.std(frame["rgb"]) < 1:
            raise RuntimeError("RGB-D unavailable; refusing sensor fallback")
        return self.points(frame, np.full(frame["depth"].shape, 255, np.uint8))

    @staticmethod
    def require_standard_pallet_extent(bounds, standard_dimensions, tolerance=0.020):
        bounds = np.asarray(bounds, float)
        standard = np.asarray(standard_dimensions, float)
        span = bounds[1] - bounds[0]
        if not np.isfinite(bounds).all() or np.any(np.abs(span - standard) > tolerance):
            raise RuntimeError(
                f"Pallet deck does not expose its full standard extent: {span.tolist()}"
            )
        return span

    @record_capture
    def destination_pallet(self, frame, zone, height_band, standard_dimensions=(0.8, 1.2)):
        """Detect an empty pallet then measure its deck and extent using RGB-D."""
        detections, masks = self.semantic_instances(frame, "wooden pallet.", threshold=0.16)
        if not detections:
            raise RuntimeError("Destination pallet not detected")
        candidates = []
        for mask in masks:
            cloud = self.points(frame, cv2.erode(mask, np.ones((3, 3), np.uint8)))
            cloud = cloud[in_zone(cloud, zone)]
            cloud = cloud[(cloud[:, 2] > height_band[0]) & (cloud[:, 2] < height_band[1])]
            if len(cloud) >= 300:
                candidates.append((cloud, mask))
        if not candidates:
            raise RuntimeError("Detected destination pallet has insufficient valid depth")
        cloud, semantic = max(candidates, key=lambda item: len(item[0]))
        hist, edges = np.histogram(cloud[:, 2], np.arange(*height_band, 0.003))
        peak = edges[np.argmax(hist)] + 0.0015
        top = cloud[np.abs(cloud[:, 2] - peak) < 0.006]
        bounds = np.percentile(top[:, :2], [0.4, 99.6], axis=0)
        span = self.require_standard_pallet_extent(bounds, standard_dimensions)
        organized = self.organized_points(frame)
        visible = (
            (semantic > 0)
            & (frame["depth"] > 0)
            & in_zone(organized, zone)
            & (np.abs(organized[..., 2] - peak) < 0.006)
        )
        try:
            self.complete_top_bbox(visible.astype(np.uint8))
        except ValueError as exc:
            raise RuntimeError("Pallet deck is clipped at the image boundary") from exc
        result = {
            "deck_z": float(np.median(top[:, 2])),
            "bounds": bounds,
            "observed_span_m": span,
            "standard_dimensions_m": list(standard_dimensions),
            "visible_deck_points": len(top),
            "depth_rms_m": float(np.std(top[:, 2])),
        }
        (self.output / "measured_destination_pallet.json").write_text(
            json.dumps(
                {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in result.items()},
                indent=2,
            )
        )
        evidence = getattr(self, "evidence", None)
        if evidence is not None:
            evidence.result("pallet.acceptance", result)
        return result

    def exposed_support(self, frame, pick, radius=0.055):
        cloud = self.full_cloud(frame)
        observed = cloud[
            (np.linalg.norm(cloud[:, :2] - pick[:2], axis=1) < radius)
            & (cloud[:, 2] < pick[2] - 0.07)
        ]
        if len(observed) < 40:
            raise RuntimeError("Newly exposed support remains occluded")
        # A real pallet has gaps between deck boards. Select a well-supported
        # upper plane rather than averaging returns from a board and the floor.
        bins = np.arange(observed[:, 2].min() - 0.003, observed[:, 2].max() + 0.006, 0.003)
        hist, edges = np.histogram(observed[:, 2], bins)
        supported = np.flatnonzero(hist >= max(10, 0.20 * hist.max()))
        if not len(supported):
            raise RuntimeError("No supported exposed surface plane")
        peak = edges[supported[-1]] + 0.0015
        plane = observed[np.abs(observed[:, 2] - peak) < 0.009]
        z = float(np.median(plane[:, 2]))
        if len(plane) < 35 or np.std(plane[:, 2]) > 0.008:
            raise RuntimeError("Newly exposed support is not a stable plane")
        return z, len(plane)

    def top_at(self, frame, xy, expected_z, half_width=0.065):
        cloud = self.full_cloud(frame)
        local = cloud[
            (np.max(np.abs(cloud[:, :2] - xy), axis=1) < half_width)
            & (np.abs(cloud[:, 2] - expected_z) < 0.055)
        ]
        if len(local) < 60:
            raise RuntimeError("Placed carton has insufficient observed top depth")
        return float(np.median(local[:, 2])), len(local)

    @classmethod
    def verify_added_top(cls, before, after, semantic_mask, xy, footprint_xy, support_z, height):
        """Verify a new surface in a commanded slot when touching rims are ambiguous.

        The prior is the commanded slot and its camera-measured support, never
        an object ID or simulated pose. A lower surface must be observed before
        placement and a carton-class surface one measured height above it after.
        This proves changed occupancy/height, not an individually visible XY center.
        """
        xy = np.asarray(xy, float)
        half_extent = np.asarray(footprint_xy, float) * 0.43
        clouds = [cls.organized_points(frame) for frame in (before, after)]
        observed = []
        for index, (frame, cloud, expected) in enumerate(
            zip((before, after), clouds, (support_z, support_z + height), strict=True)
        ):
            valid = (frame["depth"] > 0) & np.isfinite(cloud).all(axis=-1)
            region = valid & (np.abs(cloud[..., :2] - xy) < half_extent).all(axis=-1)
            total = int(np.count_nonzero(region))
            surface = region & (np.abs(cloud[..., 2] - expected) < 0.025)
            count = int(np.count_nonzero(surface))
            fraction = count / max(1, total)
            if count < 100 or fraction < (0.40 if index == 0 else 0.78):
                raise RuntimeError("Pre/post RGB-D does not establish a new target surface")
            observed.append((float(np.median(cloud[..., 2][surface])), count, fraction))
            if index == 1:
                semantic_fraction = float(np.count_nonzero(surface & (semantic_mask > 0)) / count)
                if semantic_fraction < 0.75:
                    raise RuntimeError("The newly occupied target surface is not carton-class")
                cells = np.floor(
                    (cloud[..., :2][surface] - xy + half_extent) / (2 * half_extent) * 5
                )
                cells = np.clip(cells.astype(int), 0, 4)
                counts = np.bincount(cells[:, 0] + 5 * cells[:, 1], minlength=25)
                grid_coverage = float(np.count_nonzero(counts >= 10) / 25)
                if grid_coverage < 0.80:
                    raise RuntimeError("Target footprint is insufficiently visible")
        measured_height = observed[1][0] - observed[0][0]
        if abs(measured_height - height) > 0.025 or measured_height < 0.10:
            raise RuntimeError("Target top did not rise by the measured carton height")
        return {
            "verification_method": "rgbd_pre_post_occupancy",
            "center_observable": False,
            "observed_support_before_z_m": observed[0][0],
            "observed_top_after_z_m": observed[1][0],
            "measured_height_increase_m": measured_height,
            "before_support_points": observed[0][1],
            "after_top_points": observed[1][1],
            "after_valid_depth_fraction": observed[1][2],
            "after_semantic_fraction": semantic_fraction,
            "after_footprint_grid_coverage": grid_coverage,
            "estimated_top_height_error_m": abs(observed[1][0] - (support_z + height)),
        }
