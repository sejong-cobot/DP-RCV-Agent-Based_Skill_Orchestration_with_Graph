"""Standalone official GraspGen suction inference on observed metric points.

Run in .venv-graspgen. Input NPZ: points (N,3), in any single metric frame.
Output NPZ: poses/contact_poses (M,4,4), scores (M,), points_used.
For this specific released suction model, cup base and contact/TCP coincide;
local +Z points outward from the contacted surface. No 69 mm offset is applied.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path("@@DATA_ROOT@@")
OFFICIAL_WEIGHT_SHA256 = {
    "graspgen_single_suction_cup_30mm_gen.pth": "e7ce37894bd4473545088bd1522a2b6917d220ebec45f47a156ffb38e3c4cade",
    "graspgen_single_suction_cup_30mm_dis.pth": "552f270447ef50d964ae9315ab4da9f6342f0b9eef8f6c0a28e646ac5b1f0ba5",
}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=False)
    parser.add_argument("--output", type=Path, required=False)
    parser.add_argument("--num-grasps", type=int, default=512)
    parser.add_argument("--num-points", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--vendor", type=Path, default=ROOT / "vendor/GraspGen")
    parser.add_argument(
        "--config", type=Path, default=ROOT / "models/graspgen/graspgen_single_suction_cup_30mm.yml"
    )
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--response-fd", type=int)
    parser.add_argument("--validation-mode", choices=["checked", "none"], default="checked")
    args = parser.parse_args()
    if args.serve:
        if args.response_fd is None:
            parser.error("--serve requires --response-fd")
    elif args.input is None or args.output is None:
        parser.error("--input and --output are required in standalone mode")
    if not 1 <= args.num_grasps <= 4096 or not 64 <= args.num_points <= 8192:
        raise ValueError("Expected 1..4096 grasps and 64..8192 points")
    return args


def validate_request(num_grasps, num_points, seed):
    if (not isinstance(num_grasps, int) or not 1 <= num_grasps <= 4096
            or not isinstance(num_points, int) or not 64 <= num_points <= 8192
            or not isinstance(seed, int) or not 0 <= seed < 2 ** 32):
        raise ValueError("Expected 1..4096 grasps, 64..8192 points and an unsigned 32-bit seed")


def write_metadata(output_path, metadata):
    path = Path(output_path).with_suffix(".json")
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(metadata, indent=2))
    os.replace(temporary, path)


def write_artifacts(output_path, arrays, metadata):
    """Publish complete arrays first, then the metadata which commits their hash."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(temporary, output_path)
        metadata["output_sha256"] = file_sha256(output_path)
        write_metadata(output_path, metadata)
    finally:
        temporary.unlink(missing_ok=True)


def serve(runtime, response_fd):
    """JSON request stdin + private response pipe; model logs never enter IPC."""
    with os.fdopen(response_fd, "w", buffering=1) as responses:
        responses.write(json.dumps({"status": "ready", "worker_pid": os.getpid()}) + "\n")
        request_index = 0
        models_prewarmed = False
        for line in sys.stdin:
            request = {}
            try:
                request = json.loads(line)
                if not isinstance(request, dict):
                    raise ValueError("Request must be a JSON object")
                if request.get("operation") == "shutdown":
                    return
                if request.get("operation") == "prewarm":
                    request_id = request.get("request_id")
                    if not isinstance(request_id, str) or not request_id:
                        raise ValueError("Prewarm requires a request ID")
                    receipt = runtime.prewarm()
                    models_prewarmed = receipt.get("models_resident") is True
                    responses.write(json.dumps({"ok": True, "request_id": request_id,
                                                "prewarm": receipt}) + "\n")
                    continue
                if request.get("operation") != "infer":
                    raise ValueError("Unknown worker operation")
                validate_request(request["num_grasps"], request["num_points"], request["seed"])
                metadata = runtime.infer(
                    Path(request["input"]), Path(request["output"]), seed=request["seed"],
                    num_grasps=request["num_grasps"], num_points=request["num_points"],
                    request_id=request["request_id"],
                    **({'validation_mode': 'none'} if request.get('validation_mode') == 'none' else {}),
                )
                metadata.update(worker_pid=os.getpid(), worker_request_index=request_index,
                                execution_mode="persistent_worker")
                metadata.setdefault("model_reused", request_index > 0)
                if models_prewarmed:
                    metadata.update(load_seconds=0.0, model_reused=True)
                write_metadata(Path(request["output"]), metadata)
                request_index += 1
                response = {"ok": True, "request_id": request["request_id"]}
            except Exception as exc:
                traceback.print_exc()
                response = {"ok": False, "request_id": request.get("request_id") if isinstance(request, dict) else None,
                            "error_type": type(exc).__name__, "error": str(exc)}
            responses.write(json.dumps(response) + "\n")


def resident_parameter_devices(models, device, *, validation_mode="checked"):
    """Inspect already-loaded tensors without running a neural forward pass."""
    devices = {}
    for name, model in models.items():
        if validation_mode != "none" and model is None:
            raise ValueError("Model is not resident: " + name)
        parameters = list(model.parameters())
        if validation_mode != "none" and not parameters:
            raise ValueError("Loaded model has no parameters: " + name)
        found = sorted({str(value.device) for value in [*parameters, *model.buffers()]})
        if validation_mode != "none" and any(value.split(":")[0] != str(device).split(":")[0] for value in found):
            raise ValueError("Loaded model tensors are on the wrong device: " + name)
        devices[name] = found
    return devices


class InferenceRuntime:
    """Official immutable model/config/checkpoints reused across observations."""

    def __init__(self, args):
        self.validation_mode = getattr(args, "validation_mode", "checked")
        os.environ.setdefault("HF_HOME", str(ROOT / "cache/huggingface-graspgen"))
        os.environ.setdefault("TORCH_HOME", str(ROOT / "cache/torch"))
        os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / "cache"))
        import torch

        if __package__:
            from .graspgen_portable_ops import install_portable_ops
        else:
            from graspgen_portable_ops import install_portable_ops
        install_portable_ops()
        sys.path.insert(0, str(args.vendor))
        from grasp_gen.grasp_server import load_grasp_cfg
        from grasp_gen.models.grasp_gen import GraspGen

        torch.set_num_threads(4)
        if args.device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but not available")
        cfg = load_grasp_cfg(str(args.config))
        if self.validation_mode != "none" and (
            cfg.data.gripper_name != "single_suction_cup_30mm"
            or cfg.diffusion.obs_backbone != "ptv3"
            or cfg.discriminator.obs_backbone != "ptv3"
        ):
            raise ValueError("This audited bridge requires the official single-suction PTv3 checkpoint")
        if self.validation_mode != "none" and (
            cfg.diffusion.kappa != cfg.discriminator.kappa
            or cfg.diffusion.ptv3.grid_size != cfg.discriminator.ptv3.grid_size
        ):
            raise ValueError("Generator/discriminator voxelization must agree")
        actual_weight_hashes = {}
        for checkpoint in (cfg.eval.checkpoint, cfg.discriminator.checkpoint):
            filename = Path(checkpoint).name
            digest = file_sha256(checkpoint)
            if self.validation_mode != "none" and OFFICIAL_WEIGHT_SHA256.get(filename) != digest:
                raise RuntimeError(f"Official GraspGen checkpoint SHA256 mismatch: {filename}")
            actual_weight_hashes[filename] = digest
        load_started = time.perf_counter()
        model = GraspGen.from_config(cfg.diffusion, cfg.discriminator)
        # Upstream loader uses strict state-dict matching; all pretrained parameters
        # are retained, including original KRSC sparse-convolution tensors.
        model.load_state_dict(cfg.eval.checkpoint, cfg.discriminator.checkpoint)
        model = model.to(args.device).eval()
        load_seconds = time.perf_counter() - load_started
        self.args, self.torch, self.cfg, self.model = args, torch, cfg, model
        self.load_seconds = load_seconds
        self.provenance = {
            "weights_hashes": actual_weight_hashes,
            "config_sha256": file_sha256(args.config),
            "upstream_commit": subprocess.check_output(
                ["git", "-C", str(args.vendor), "rev-parse", "HEAD"], text=True
            ).strip(),
        }
        self.requests = 0

    def prewarm(self):
        # The released model pair is loaded in __init__; ACK its actual tensors.
        validation_mode = getattr(self, "validation_mode", "checked")
        devices = resident_parameter_devices({"model_pair": self.model}, self.args.device,
                                             validation_mode=validation_mode)
        if validation_mode != "none" and self.provenance["weights_hashes"] != OFFICIAL_WEIGHT_SHA256:
            raise ValueError("Loaded official model pair hash mismatch")
        return {"models_resident": True, "model_profile": "legacy_single_cup",
                "worker_pid": os.getpid(), "model_load_count": 1,
                "model_initial_load_seconds": self.load_seconds,
                "inference_request_count": self.requests, "device": self.args.device,
                "resident_parameter_devices": devices, "validation_mode": validation_mode,
                "validation_performed": validation_mode != "none", **self.provenance}

    def infer(self, input_path, output_path, *, seed, num_grasps, num_points, request_id=None,
              validation_mode="checked"):
        args, torch, cfg, model = self.args, self.torch, self.cfg, self.model
        validate_request(num_grasps, num_points, seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if args.device == "cuda":
            torch.cuda.manual_seed_all(seed)
        input_path, output_path = Path(input_path), Path(output_path)
        model.grasp_generator.num_grasps_per_object = num_grasps
        with np.load(input_path, allow_pickle=False) as payload:
            points = np.asarray(payload["points"], dtype=np.float32)
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or len(points) < (1 if validation_mode == 'none' else 64)
            or not np.isfinite(points).all()
        ):
            raise ValueError("points must contain at least 64 finite metric XYZ observations")
        if validation_mode != 'none' and np.max(np.ptp(points, axis=0)) > 5.0:
            raise ValueError("Object point cloud exceeds 5 meters; check units and segmentation")
        # Metric voxel representatives avoid duplicate sparse indices, then sample
        # observed points only. No CAD or synthesized back-side points are inserted.
        cloud = torch.from_numpy(points).to(args.device)
        center = cloud.mean(0)
        centered = cloud - center
        scaled = centered * cfg.diffusion.kappa
        cells = (
            torch.div(
                scaled - scaled.min(0).values, cfg.diffusion.ptv3.grid_size, rounding_mode="trunc"
            )
            .long()
            .cpu()
            .numpy()
        )
        _, unique = np.unique(cells, axis=0, return_index=True)
        if validation_mode != 'none' and len(unique) < 64:
            raise ValueError("Too few observed unique voxels for suction inference")
        rng = np.random.default_rng(seed)
        selected = rng.choice(unique, min(num_points, len(unique)), replace=False)
        selected_tensor = torch.as_tensor(selected, device=args.device)
        centered = centered[selected_tensor]
        # Voxel grid origin is recomputed from the sampled subset by upstream PTv3.
        # Remove any duplicate indices caused by that origin shift, without inventing points.
        while True:
            scaled = centered * cfg.diffusion.kappa
            cells = (
                torch.div(
                    scaled - scaled.min(0).values, cfg.diffusion.ptv3.grid_size, rounding_mode="trunc"
                )
                .long()
                .cpu()
                .numpy()
            )
            _, keep = np.unique(cells, axis=0, return_index=True)
            if len(keep) == len(centered):
                break
            centered = centered[torch.as_tensor(keep, device=args.device)]
            selected = selected[keep]
        if validation_mode != 'none' and len(centered) < 64:
            raise ValueError("Too few unique observed voxels after subsampling")
        data = {
            "points": centered.unsqueeze(0),
            "inputs": torch.cat([centered, torch.zeros_like(centered)], -1).unsqueeze(0),
            "task": ["pick"],
            "grasp_key": "grasps_pred",
        }
        if args.device == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            output, _, _ = model.infer(data)
        if args.device == "cuda":
            torch.cuda.synchronize()
        inference_seconds = time.perf_counter() - started
        poses = output["grasps_pred"][0].clone()
        poses[:, :3, 3] += center
        poses[:, 3, 3] = 1.0  # Same documented fix as upstream run_inference.
        poses = poses.cpu().numpy()
        scores = output["grasp_confidence"][0, :, 0].cpu().numpy()
        if validation_mode != 'none' and (not np.isfinite(poses).all() or not np.isfinite(scores).all()):
            raise RuntimeError("GraspGen returned non-finite candidates")
        forbidden = sorted(
            name for name in sys.modules if name.split(".")[0] in {"isaacsim", "omni", "pxr"}
        )
        if validation_mode != 'none' and forbidden:
            raise RuntimeError(f"Simulator modules were unexpectedly imported: {forbidden}")
        metadata = {
            "backend": "official GraspGen diffusion + discriminator",
            "upstream_url": "https://github.com/NVlabs/GraspGen",
            **self.provenance,
            "weights_verified_sha256": getattr(self, "validation_mode", "checked") != 'none',
            "validation_mode": validation_mode, "validation_performed": validation_mode != 'none',
            "forbidden_simulator_modules_present": forbidden,
            "gripper_name": "single_suction_cup_30mm",
            "single_cup": True,
            "contact_frame_convention": "seal_origin_z_outward",
            "contact_frame_description": "origin_at_suction_contact; +Z_outward_surface_normal; approach=-Z",
            "base_to_contact": np.eye(4).tolist(),
            "torch": torch.__version__,
            "device": args.device,
            "device_name": torch.cuda.get_device_name(0) if args.device == "cuda" else "CPU",
            "sparse_operator_backend": "PyTorch exact SubMConv3d + segment_reduce (original PTv3 architecture/weights)",
            "input_sha256": file_sha256(input_path),
            "input_point_count": len(points),
            "used_point_count": len(selected),
            "input_frame": "caller-provided metric frame; unchanged by output",
            "preprocessing": "observed voxel representatives then seeded sampling; centering undone on output",
            "seed": seed,
            "num_grasps": len(poses),
            "inference_seconds": inference_seconds,
            "load_seconds": self.load_seconds if self.requests == 0 else 0.0,
            "model_initial_load_seconds": self.load_seconds,
            "model_reused": self.requests > 0,
            "worker_pid": os.getpid(),
            "request_id": request_id,
            "rng_policy": "python/numpy/torch/cuda reseeded after model initialization for every request",
            "score_semantics": "uncalibrated learned discriminator rank score; single-cup model lacks on-generator training",
            "score_min": float(scores.min()),
            "score_max": float(scores.max()),
        }
        write_artifacts(output_path, {
            "poses": poses, "contact_poses": poses, "scores": scores,
            "points_used": points[selected], "selected_input_indices": selected,
        }, metadata)
        self.requests += 1
        return metadata


def main():
    args = parse_args()
    runtime = InferenceRuntime(args)
    if args.serve:
        serve(runtime, args.response_fd)
    else:
        metadata = runtime.infer(args.input, args.output, seed=args.seed,
                                 num_grasps=args.num_grasps, num_points=args.num_points)
        print(json.dumps({"output": str(args.output), "metadata": str(args.output.with_suffix(".json")),
                          "num_grasps": metadata["num_grasps"], "inference_seconds": metadata["inference_seconds"]}))


if __name__ == "__main__":
    main()
