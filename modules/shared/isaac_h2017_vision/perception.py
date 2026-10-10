"""Real model inference on RGB-D. This module has no simulator dependency."""

import importlib
import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from sensor_contract import pose_dict

from gap.skills import SkillsRegistry

HERE = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", "@@HF_CACHE@@")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("GAP_DINO_MODEL", "IDEA-Research/grounding-dino-base")


class Perception:
    def __init__(self, output, *, semantic_backend="grounding_dino_sam2"):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.registry = SkillsRegistry()
        self.registry.discover(
            HERE.parents[2] / "open-robot-skills/tools",
            kind="tool",
            only=(["grounding-dino", "geometry"] if semantic_backend == "grounding_dino_sam2" else ["geometry"]),
        )
        self.dino = (importlib.import_module("gap_skills.tools.grounding-dino.tools")
                     if semantic_backend == "grounding_dino_sam2" else None)
        self.geometry = importlib.import_module("gap_skills.tools.geometry.tools")
        self.sam_model = None
        self.sam_processor = None
        self.calls = {}
        self.timings = []
        self.index = 0

    def call(self, name, fn, **kwargs):
        evidence = getattr(self, "evidence", None)
        if evidence is not None:
            result = evidence.call(name, fn, **kwargs)
            self.calls[name] = self.calls.get(name, 0) + 1
            self.timings.append({"tool": name, "seconds": evidence.last_duration_s})
            return result
        start = time.monotonic()
        result = fn(**kwargs)
        self.calls[name] = self.calls.get(name, 0) + 1
        self.timings.append({"tool": name, "seconds": time.monotonic() - start})
        return result

    def segment_boxes(self, image, boxes):
        import torch
        from transformers import Sam2Model, Sam2Processor

        if self.sam_model is None:
            self.sam_processor = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-small")
            self.sam_model = (
                Sam2Model.from_pretrained("facebook/sam2.1-hiera-small").to("cuda").eval()
            )
        inputs = self.sam_processor(
            images=Image.fromarray(image), input_boxes=[boxes], return_tensors="pt"
        ).to("cuda")
        with torch.inference_mode():
            outputs = self.sam_model(**inputs, multimask_output=False)
        masks = self.sam_processor.post_process_masks(
            outputs.pred_masks.cpu(), inputs["original_sizes"]
        )[0]
        return masks[:, 0].numpy().astype(np.uint8) * 255

    def semantic_instances(self, frame, query="cardboard box.", threshold=.25):
        detections = (self.detect(frame, threshold=threshold) if query == "cardboard box." else
                      self.detect(frame, query, threshold=threshold))
        masks = (self.call("sam2.segment_boxes", self.segment_boxes, image=frame["rgb"],
                           boxes=[box.tolist() for box, _ in detections]) if detections else
                 np.empty((0, *frame["rgb"].shape[:2]), dtype=np.uint8))
        return detections, masks

    def points(self, frame, mask):
        result = self.call(
            "geometry.mask_to_world_points",
            self.geometry.mask_to_world_points,
            mask=mask,
            depth=frame["depth"],
            intrinsics=frame["intrinsics"],
            camera_pose=pose_dict(frame["camera_to_base"]),
        )
        return np.asarray(result["points"]["points"], dtype=float)

    @staticmethod
    def fit_carton(points, support=None):
        """Fit top-plane normal + in-plane rectangle, including all 3 orientation axes.

        The object frame is the visible top-face center, with 180-degree yaw
        symmetry. A hidden bottom has unknown height (0), never a CAD/sim prior.
        The controller measures the newly exposed support after picking it up.
        """
        if len(points) < 80:
            raise ValueError("Insufficient valid depth on instance")
        p = points[np.isfinite(points).all(axis=1)]
        if len(p) < 80:
            raise ValueError("Invalid depth")
        ztop = float(np.percentile(p[:, 2], 94))
        top = p[np.abs(p[:, 2] - ztop) < 0.012]
        if len(top) < 60:
            raise ValueError("Insufficient visible top plane")
        for _ in range(3):
            coef = np.linalg.lstsq(np.c_[top[:, :2], np.ones(len(top))], top[:, 2], rcond=None)[0]
            residual = top[:, 2] - np.c_[top[:, :2], np.ones(len(top))] @ coef
            top = top[np.abs(residual) < 0.0045]
        normal = np.array([-coef[0], -coef[1], 1.0])
        normal /= np.linalg.norm(normal)
        if normal[2] < 0.96:
            raise ValueError("Top surface tilt exceeds suction task limit")
        xy = top[:, :2].astype(np.float32)
        low, high = np.percentile(xy, [0.5, 99.5], axis=0)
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
        R = np.column_stack([xaxis, yaxis, normal])
        xycenter = np.array(rect[0])
        top_center = np.r_[xycenter, float(coef[:2] @ xycenter + coef[2])]
        width, length = sorted(rect[1])
        if not (0.16 < length < 0.37 and 0.11 < width < 0.30):
            raise ValueError(f"Not a carton-sized top plane: {length:.3f} x {width:.3f}")
        height = float(top_center[2] - support) if support is not None else 0.0
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = top_center
        return {
            "pose": T,
            "top": top_center,
            "size": np.array([length, width, height]),
            "normal": normal,
            "plane_rms_m": float(
                np.sqrt(np.mean((top[:, 2] - np.c_[top[:, :2], np.ones(len(top))] @ coef) ** 2))
            ),
            "cloud": p,
            "visible_points": len(p),
        }

    def detect(self, frame, query="cardboard box.", threshold=0.25):
        evidence = getattr(self, "evidence", None)
        context = (
            evidence.capture(frame, "detect", getattr(self, "capture_timestamp", None))
            if evidence is not None and evidence.current is None else nullcontext()
        )
        with context:
            if np.count_nonzero(frame["depth"]) < 100:
                raise RuntimeError("No valid RGB-D depth; refusing to infer a grasp")
            if np.std(frame["rgb"]) < 1:
                raise RuntimeError("Blank RGB camera; refusing to infer a grasp")
            found = self.call(
                "grounding-dino.detect",
                self.dino.detect,
                image=frame["rgb"],
                query=query,
                box_threshold=threshold,
                text_threshold=0.20,
            )["detections"]
            found = sorted(found, key=lambda x: -x["score"])
            kept, rejected = [], []
            for d in found:
                b = np.array([d["box"][k] for k in ("x1", "y1", "x2", "y2")])
                if any(self.iou(b, v[0]) > 0.55 for v in kept):
                    rejected.append({**d, "reason": "overlap_iou_gt_0.55"})
                    continue
                kept.append((b, d["score"]))
            if evidence is not None:
                evidence.result("grounding-dino.policy_nms", {
                    "kept": [{"box": box.tolist(), "score": float(score)} for box, score in kept],
                    "rejected": rejected,
                }, iou_threshold=0.55)
            return kept

    @staticmethod
    def iou(a, b):
        inter = np.prod(np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])))
        return inter / max(1, np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - inter)

    def cartons(self, frame, label="view", support=None):
        det, masks = self.semantic_instances(frame)
        if not det:
            return []
        overlay = frame["rgb"].copy()
        objects = []
        rejected = []
        for i, (mask, (bbox, score)) in enumerate(zip(masks, det, strict=True)):
            # Erode mixed depth boundary returns, as required with real RGB-D.
            clean = cv2.erode(mask, np.ones((3, 3), np.uint8))
            points = self.points(frame, clean)
            try:
                obj = self.call(
                    "carton.estimate_pose6d", self.fit_carton, points=points, support=support
                )
            except ValueError as e:
                rejected.append({"box": bbox.tolist(), "reason": str(e)})
                continue
            obj.update(score=score, mask=mask, bbox=bbox)
            # Only the calibrated robot work volume, independent of spawned poses.
            if not (0.35 < obj["top"][0] < 1.65 and -1.2 < obj["top"][1] < 1.05):
                continue
            color = np.array(
                [(i * 71 + 60) % 200 + 40, (i * 113 + 90) % 200 + 40, (i * 37 + 130) % 200 + 40]
            )
            overlay[mask > 0] = (overlay[mask > 0] * 0.55 + color * 0.45).astype(np.uint8)
            objects.append(obj)
        im = Image.fromarray(overlay)
        draw = ImageDraw.Draw(im)
        for i, o in enumerate(objects):
            draw.rectangle(tuple(o["bbox"]), outline=(100, 255, 100), width=2)
            draw.text(tuple(o["bbox"][:2]), f"{i}: {o['score']:.2f}", (255, 255, 255))
        stem = f"{self.index:03d}_{label}"
        self.index += 1
        im.save(self.output / f"{stem}.png")
        (self.output / f"{stem}.json").write_text(
            json.dumps(
                {
                    "timestamp_s": getattr(self, "capture_timestamp", None),
                    "objects": [
                        {
                            k: v.tolist() if isinstance(v, np.ndarray) else v
                            for k, v in o.items()
                            if k not in {"mask", "cloud"}
                        }
                        for o in objects
                    ],
                    "rejected": rejected,
                },
                indent=2,
            )
        )
        np.savez_compressed(
            self.output / f"{stem}_measurements.npz",
            **{f"mask_{i}": o["mask"] for i, o in enumerate(objects)},
            **{f"cloud_{i}": o["cloud"] for i, o in enumerate(objects)},
        )
        return objects

    def surfaces(self, frame):
        """Measured pallet extent and table plane; no stage paths or object IDs."""
        if np.count_nonzero(frame["depth"]) < 100:
            raise RuntimeError("No valid RGB-D depth; support estimation is unavailable")
        if np.std(frame["rgb"]) < 1:
            raise RuntimeError("Blank RGB camera; support estimation is unavailable")
        full = self.points(frame, np.full(frame["depth"].shape, 255, np.uint8))
        # Named operating zones are a real-cell recipe; all heights are measured.
        table = full[
            (full[:, 0] > 0.5)
            & (full[:, 0] < 1.5)
            & (full[:, 1] < -0.2)
            & (full[:, 1] > -1.05)
            & (full[:, 2] > 0.25)
            & (full[:, 2] < 0.53)
        ]
        if len(table) < 100:
            raise RuntimeError("Source support surface not visible")
        bins = np.arange(0.25, 0.53, 0.003)
        hist, edges = np.histogram(table[:, 2], bins)
        z0 = edges[np.argmax(hist)] + 0.0015
        table_z = float(np.median(table[np.abs(table[:, 2] - z0) < 0.005, 2]))
        tabletop = table[np.abs(table[:, 2] - table_z) < 0.008]
        table_bounds = np.percentile(tabletop[:, :2], [1, 99], axis=0)
        detections, masks = self.semantic_instances(frame, "wooden pallet.", 0.18)
        if not detections:
            raise RuntimeError("Pallet not detected")
        candidates = []
        for mask in masks:
            cloud = self.points(frame, cv2.erode(mask, np.ones((3, 3), np.uint8)))
            cloud = cloud[
                (cloud[:, 0] > 0.35)
                & (cloud[:, 0] < 1.65)
                & (cloud[:, 1] > 0.10)
                & (cloud[:, 1] < 1.05)
                & (cloud[:, 2] > 0.07)
                & (cloud[:, 2] < 0.25)
            ]
            if len(cloud) > 300:
                candidates.append(cloud)
        if not candidates:
            raise RuntimeError("No valid pallet depth")
        cloud = max(candidates, key=len)
        ztop = float(np.percentile(cloud[:, 2], 90))
        top = cloud[np.abs(cloud[:, 2] - ztop) < 0.012]
        bounds = np.percentile(top[:, :2], [1, 99], axis=0)
        center = bounds.mean(axis=0)
        width = bounds[1, 0] - bounds[0, 0]
        if width < 0.60:
            raise RuntimeError("Pallet extent is insufficiently visible")
        z = float(np.median(top[:, 2]))
        slots = np.array(
            [[center[0] - width * 0.215, center[1], z], [center[0] + width * 0.215, center[1], z]]
        )
        result = {
            "table_z": table_z,
            "table_bounds": table_bounds,
            "pallet_z": z,
            "pallet_slots": slots,
            "pallet_bounds": bounds,
        }
        (self.output / "measured_surfaces.json").write_text(
            json.dumps(
                {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in result.items()},
                indent=2,
            )
        )
        return result
