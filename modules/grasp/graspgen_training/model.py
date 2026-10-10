"""Observed-point adapter to the unchanged upstream GraspGen trainable models.

This module is intentionally separate from the hash-pinned production inference
adapter. Labels may use simulation ground truth during dataset construction;
the network sees only delivered observed XYZ and candidate grasp transforms.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from examples.isaac_warehouse.suction_geometry import (
    CUP_CENTERS,
    CUP_RADIUS_M,
    PLATE_DIMENSIONS_M,
    tool_geometry,
)

GRIPPER_NAME = "h2017_six_cup_contact_outward_v1"
INWARD_TO_OUTWARD = np.diag([1., -1., -1., 1.])


def assert_vendor_modules(vendor):
    vendor=Path(vendor).resolve()
    for name,module in list(sys.modules.items()):
        if name=="grasp_gen" or name.startswith("grasp_gen."):
            filename=getattr(module,"__file__",None)
            if filename is not None and not Path(filename).resolve().is_relative_to(vendor):
                raise ValueError(f"loaded GraspGen module is outside pinned vendor: {name}")


def validate_trained_metadata(state,mode):
    if (state.get("mode")!=mode or state.get("gripper_name")!=GRIPPER_NAME
            or not isinstance(state.get("step"),int) or state["step"]<0):
        raise ValueError("trained checkpoint must declare matching mode, six-cup tool and nonnegative step")
    return state["step"]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_index(root):
    root = Path(root).resolve()
    index = json.loads((root / "index.json").read_text())
    if not isinstance(index.get("samples"), list) or not index["samples"]:
        raise ValueError("dataset index needs a nonempty samples list")
    scenes = {}
    paths = set()
    for row in index["samples"]:
        if row.get("split") not in {"train", "val", "test"}:
            raise ValueError("dataset split must be train/val/test")
        scene = str(row["scene_id"])
        if scene in scenes:
            raise ValueError("duplicate scene or scene leakage across dataset splits")
        scenes[scene] = row["split"]
        path = (root / row["npz"]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("dataset NPZ must be an existing confined path")
        if path in paths:
            raise ValueError("duplicate dataset NPZ path")
        paths.add(path)
        if not row.get("npz_sha256") or sha256(path) != row["npz_sha256"]:
            raise ValueError("dataset NPZ hash differs from index")
        metadata = (root/row["metadata"]).resolve()
        if not metadata.is_relative_to(root) or not metadata.is_file():
            raise ValueError("dataset metadata must be an existing confined path")
    if {row["split"] for row in index["samples"]} != {"train", "val", "test"}:
        raise ValueError("dataset requires three disjoint splits")
    return index


def _grasps(value, name):
    value = np.asarray(value, dtype=np.float32)
    if value.ndim != 3 or value.shape[1:] != (4, 4) or not np.isfinite(value).all():
        raise ValueError(f"{name} must contain finite 4x4 poses")
    if len(value) and (
        not np.allclose(value[:, 3], [0, 0, 0, 1], atol=1e-5)
        or not np.allclose(value[:, :3, :3].transpose(0, 2, 1) @ value[:, :3, :3],
                           np.eye(3), atol=2e-4)
        or not np.allclose(np.linalg.det(value[:, :3, :3]), 1, atol=2e-4)
    ):
        raise ValueError(f"{name} contains nonrigid poses")
    return value.copy()


def prepare_points(points, *, seed, num_points, kappa, grid, validation_mode="checked"):
    """Match runtime observed-mean centering and unique observed voxel sampling."""
    points = np.asarray(points, dtype=np.float32)
    minimum = 1 if validation_mode == 'none' else 64
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < minimum
            or not np.isfinite(points).all()
            or (validation_mode != 'none' and np.max(np.ptp(points, axis=0)) > 5)):
        raise ValueError("points need >=64 finite metric XYZ observations")
    if num_points < 64 or kappa <= 0 or grid <= 0:
        raise ValueError("invalid point count or voxel scale")
    center = points.mean(0)
    centered = points-center
    scaled = centered*np.float32(kappa)
    cells = np.trunc((scaled-scaled.min(0))/np.float32(grid)).astype(np.int64)
    _, unique = np.unique(cells, axis=0, return_index=True)
    rng = np.random.default_rng(seed)
    selected = rng.choice(unique, min(num_points, len(unique)), replace=False)
    while True:
        scaled = centered[selected]*np.float32(kappa)
        cells = np.trunc((scaled-scaled.min(0))/np.float32(grid)).astype(np.int64)
        _, keep = np.unique(cells, axis=0, return_index=True)
        if len(keep) == len(selected):
            break
        selected = selected[keep]
    if validation_mode != 'none' and len(selected) < 64:
        raise ValueError("fewer than64 distinct observed voxels")
    return {"points": centered[selected].copy(), "center": center,
            "point_indices": selected, "kappa": kappa, "grid": grid}


def prepare_sample(sample, *, seed, num_points, kappa, grid):
    prepared=prepare_points(sample["points"],seed=seed,num_points=num_points,kappa=kappa,grid=grid)
    positive = _grasps(sample["positive_grasps"], "positive_grasps")
    negative = _grasps(sample["negative_grasps"], "negative_grasps")
    if not len(negative):
        raise ValueError("discriminator sample needs negative grasps")
    positive[:, :3, 3] -= prepared["center"]
    negative[:, :3, 3] -= prepared["center"]
    return {**prepared,"positive_grasps":positive,"negative_grasps":negative}


def sample_batch(samples, *, mode, grasps_per_object, seed, device):
    if mode not in {"generator", "discriminator"} or grasps_per_object < 2:
        raise ValueError("invalid training mode or grasp count")
    if mode == "discriminator" and grasps_per_object % 2:
        raise ValueError("balanced discriminator grasp count must be even")
    rng = np.random.default_rng(seed)
    point_count = min(len(row["points"]) for row in samples)
    points, grasps, labels = [], [], []
    for row in samples:
        points.append(row["points"][:point_count])
        positive, negative = row["positive_grasps"], row["negative_grasps"]
        if not len(positive):
            raise ValueError("balanced training batch requires positive grasps")
        count = grasps_per_object if mode == "generator" else grasps_per_object//2
        poses = positive[rng.choice(len(positive), count, replace=len(positive) < count)]
        if mode == "discriminator":
            bad = negative[rng.choice(len(negative), count, replace=len(negative) < count)]
            poses = np.concatenate([poses, bad])
            label = np.concatenate([np.ones(count), np.zeros(count)])[:, None]
            order = rng.permutation(len(poses))
            poses, label = poses[order], label[order]
            labels.append(torch.as_tensor(label, dtype=torch.float32, device=device))
        grasps.append(torch.as_tensor(poses, dtype=torch.float32, device=device))
    if len({(s["kappa"], s["grid"]) for s in samples}) != 1:
        raise ValueError("batch voxel scales must agree")
    point_tensor = torch.as_tensor(np.stack(points), device=device)
    # PTv3 uses one minimum coordinate across the entire batch, not per object.
    # Recheck its exact device arithmetic after combining differently sized SKUs.
    while True:
        scaled = point_tensor*samples[0]["kappa"]
        origin = scaled.reshape(-1, 3).min(0).values
        cells = torch.div(scaled-origin, samples[0]["grid"], rounding_mode="trunc").long()
        keeps = [np.sort(np.unique(row, axis=0, return_index=True)[1])
                 for row in cells.cpu().numpy()]
        common = min(map(len, keeps))
        if common == point_tensor.shape[1]:
            break
        if common < 64:
            raise ValueError("batch has fewer than64 distinct observed voxels")
        point_tensor = torch.stack([p[torch.as_tensor(k[:common], device=device)]
                                    for p, k in zip(point_tensor, keeps, strict=True)])
    data = {"points": point_tensor, "grasps": grasps}
    if labels:
        data["labels"] = labels
    return data


def six_cup_control_points():
    """Actual cup centres/rims and plate corners expressed in outward TCP frame."""
    pts = []
    for center in CUP_CENTERS:
        pts.append(center)
        for angle in np.linspace(0, 2*np.pi, 16, endpoint=False):
            pts.append(center+np.array([np.cos(angle), np.sin(angle), 0])*CUP_RADIUS_M)
    for x in (-PLATE_DIMENSIONS_M[0]/2, PLATE_DIMENSIONS_M[0]/2):
        for y in (-PLATE_DIMENSIONS_M[1]/2, PLATE_DIMENSIONS_M[1]/2):
            for z in (-.115, -.09):
                pts.append([x, y, z])
    outward = np.asarray(pts) @ INWARD_TO_OUTWARD[:3, :3]
    homogeneous = np.concatenate([outward, np.ones((len(outward), 1))], axis=1).T[None]
    metadata = {"name": GRIPPER_NAME, "cup_radius_m": CUP_RADIUS_M,
                "cup_centers_outward_m": (CUP_CENTERS @ INWARD_TO_OUTWARD[:3, :3]).tolist(),
                "plate_dimensions_m": PLATE_DIMENSIONS_M, "contact_origin_depth_m": 0.,
                "inward_to_outward": INWARD_TO_OUTWARD.tolist(),
                "control_points_outward_homogeneous": homogeneous.tolist(),
                "calibrated_geometry": tool_geometry()}
    return homogeneous.astype(np.float32), metadata


def build_model(mode, *, vendor, config, device="cuda", checkpoint=None, validation_mode="checked"):
    """Instantiate original architecture/losses and strictly load pretrained weights.

    Upstream constructor uses the released suction name solely to load its
    auxiliary geometry. We replace those non-parameter attributes with the
    calibrated six-cup geometry before any forward. No upstream source or
    architecture is modified, and all checkpoint keys remain identical.
    """
    from examples.isaac_warehouse.graspgen_infer import OFFICIAL_WEIGHT_SHA256
    from examples.isaac_warehouse.graspgen_portable_ops import install_portable_ops
    if validation_mode != 'none':
        assert_vendor_modules(vendor)
    sys.path.insert(0, str(Path(vendor).resolve()))
    install_portable_ops()
    import trimesh
    from grasp_gen.models.discriminator import GraspGenDiscriminator
    from grasp_gen.models.generator import GraspGenGenerator
    from grasp_gen.robot import GripperInfo
    from omegaconf import OmegaConf

    if validation_mode != 'none':
        assert_vendor_modules(vendor)

    cfg = OmegaConf.load(config)
    if mode not in {"generator", "discriminator"}:
        raise ValueError("mode must be generator/discriminator")
    model_cfg = cfg.diffusion if mode == "generator" else cfg.discriminator
    if validation_mode != 'none' and (model_cfg.obs_backbone != "ptv3" or model_cfg.pose_repr != "mlp"):
        raise ValueError("training adapter is scoped to released PTv3/MLP checkpoint")
    model = (GraspGenGenerator if mode == "generator" else GraspGenDiscriminator).from_config(model_cfg)
    pretrained = Path(config).parent / (cfg.eval.checkpoint if mode == "generator"
                                       else cfg.discriminator.checkpoint)
    if validation_mode != 'none' and sha256(pretrained) != OFFICIAL_WEIGHT_SHA256.get(pretrained.name):
        raise ValueError("official pretrained checkpoint SHA mismatch")
    selected = Path(checkpoint) if checkpoint else pretrained
    state = torch.load(selected, map_location="cpu", weights_only=False)
    selected_step=(state.get('step') if validation_mode == 'none' else validate_trained_metadata(state,mode)) if checkpoint else None
    model.load_state_dict(state["model"], strict=True)
    control_points, geometry = six_cup_control_points()
    meshes = []
    for p in geometry["calibrated_geometry"]["primitives"]:
        mesh = (trimesh.creation.box(extents=p["dimensions_m"]) if p["kind"] == "box"
                else trimesh.creation.cylinder(radius=p["radius_m"], height=p["height_m"], sections=32))
        mesh.apply_translation(p["center_tcp_m"])
        mesh.apply_transform(INWARD_TO_OUTWARD)
        meshes.append(mesh)
    mesh = trimesh.util.concatenate(meshes)
    ctr_pts = torch.from_numpy(control_points)
    info = GripperInfo(gripper_name=GRIPPER_NAME, collision_mesh=mesh, visual_mesh=mesh,
                       offset_transform=np.eye(4), control_points=ctr_pts, depth=0.,
                       symmetric=True, transform_from_base_link_to_tool_tcp=np.eye(4))
    model.gripper_name = GRIPPER_NAME
    model.ctr_pts = ctr_pts
    if mode == "generator":
        model.gripper_info, model.gripper_mesh = info, mesh
    provenance = {"upstream_class": type(model).__module__+"."+type(model).__name__,
                  "official_initial_checkpoint": str(pretrained),
                  "official_initial_sha256": sha256(pretrained),
                  "loaded_checkpoint": str(selected), "loaded_sha256": sha256(selected),
                  "selected_training_step":selected_step,
                  "step_zero_means": "validation retained pretrained initialization" if selected_step==0 else None,
                  "official_config_sha256": sha256(config), "gripper": geometry,
                  "loss": ("official diffusion position and rotation noise losses"
                           if mode == "generator" else "official top-k BCE, ratio0.75"),
                  "control_point_role": "geometry/metrics; MLP pose loss unchanged",
                  "all_parameters_trainable": all(p.requires_grad for p in model.parameters()),
                  "validation_mode": validation_mode, "validation_performed": validation_mode != 'none'}
    return model.to(device), cfg, provenance
