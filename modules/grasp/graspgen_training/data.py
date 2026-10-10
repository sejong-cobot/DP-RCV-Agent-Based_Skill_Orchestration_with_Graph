"""Scene-disjoint box curriculum and six-cup geometric training labels.

All simulator truth is confined to dataset authoring/evaluation. Model inputs
are visible, measured points. Geometry labels are NOT physical success labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from examples.isaac_warehouse.suction_geometry import CUP_CENTERS, CUP_RADIUS_M, tool_geometry

ROOT = Path("@@DATA_ROOT@@/training/graspgen_sixcup_v1")
CATALOG = {"A": [0.4, 0.3, 0.24], "B": [0.3, 0.25, 0.24], "C": [0.25, 0.2, 0.24]}
MASS_KG = {"A": 3.0, "B": 2.0, "C": 1.5}
OUTWARD_TO_TCP = np.diag([1.0, -1.0, -1.0, 1.0])


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def box_pose(box):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("z", box["yaw_rad"]).as_matrix()
    pose[:3, 3] = box["center_m"]
    return pose


def _packing(rng, target_sku, pattern, gap):
    """Random shelf packing: every column retains exact catalog dimensions."""
    columns = []
    y = -0.54
    first = True
    while y < 0.5:
        x, row_height = -0.54, 0.0
        while x < 0.5:
            sku = target_sku if first or pattern == "uniform" else rng.choice(list(CATALOG))
            yaw = float(rng.choice([0.0, np.pi / 2]))
            dims = CATALOG[sku]
            w, h = dims[:2] if yaw == 0 else dims[1::-1]
            if x + w > 0.54 or y + h > 0.54:
                break
            columns.append({"sku": str(sku), "xy": [x + w / 2, y + h / 2], "yaw": yaw})
            first = False
            row_height = max(row_height, h)
            x += w + gap
        if row_height == 0:
            break
        y += row_height + gap
    # Rotate the entire layout in quarter turns, preserving the square pallet.
    theta = float(rng.choice([0.0, np.pi / 2, np.pi, -np.pi / 2]))
    rot = Rotation.from_euler("z", theta).as_matrix()[:2, :2]
    shift = rng.uniform(-0.008, 0.008, 2)
    for column in columns:
        column["xy"] = (rot @ column["xy"] + shift).tolist()
        column["yaw"] += theta
    return columns


def make_manifest(seed=61005):
    scenes = []
    for sku in CATALOG:
        for layers in range(1, 6):
            for fill in (0.2, 0.4, 0.7, 1.0):
                for pattern in ("uniform", "mixed"):
                    for replicate in range(5):
                        scene_seed = seed + len(scenes) * 1009
                        rng = np.random.default_rng(scene_seed)
                        split = "train" if replicate < 3 else "val" if replicate == 3 else "test"
                        gap = 0.0 if fill == 1.0 else float(rng.choice([0.0, 0.003, 0.008, 0.015]))
                        columns = _packing(rng, sku, pattern, gap)
                        target_column = int(
                            rng.choice([i for i, c in enumerate(columns) if c["sku"] == sku])
                        )
                        # Retain a random matching target; removals create varied depletion.
                        count = max(1, int(np.ceil(len(columns) * fill)))
                        rest = rng.permutation(
                            [i for i in range(len(columns)) if i != target_column]
                        )[: count - 1]
                        chosen = [target_column, *map(int, rest)]
                        height_style = str(rng.choice(["level", "stepped", "taller_neighbor"]))
                        boxes = []
                        for column_index in chosen:
                            column = columns[column_index]
                            neighbor_max = (
                                min(5, layers + 1) if height_style == "taller_neighbor" else layers
                            )
                            height = (
                                layers
                                if column_index == target_column
                                else int(rng.integers(1, neighbor_max + 1))
                            )
                            if height_style == "level":
                                height = layers
                            dims = CATALOG[column["sku"]]
                            for level in range(height):
                                boxes.append(
                                    {
                                        "id": f"c{column_index:02d}_l{level:02d}",
                                        "sku": column["sku"],
                                        "dims_m": dims,
                                        "center_m": [*column["xy"], 0.2 + (level + 0.5) * dims[2]],
                                        "yaw_rad": column["yaw"],
                                        "mass_kg": MASS_KG[column["sku"]],
                                    }
                                )
                        scene_id = f"{sku}_L{layers}_F{int(fill * 100):03d}_{pattern}_R{replicate}"
                        scenes.append(
                            {
                                "id": scene_id,
                                "split": split,
                                "seed": scene_seed,
                                "target_sku": sku,
                                "layers": layers,
                                "requested_fill": fill,
                                "pattern": pattern,
                                "replicate": replicate,
                                "gap_m": gap,
                                "height_style": height_style,
                                "max_stack_layers": max(
                                    int(round((b["center_m"][2] - 0.2) / 0.24 + 0.5)) for b in boxes
                                ),
                                "possible_column_count": len(columns),
                                "column_count": count,
                                "actual_column_fraction": count / len(columns),
                                "boxes": boxes,
                                "target_ids": [f"c{target_column:02d}_l{layers - 1:02d}"],
                                "light_intensity_scale": float(rng.uniform(0.7, 1.3)),
                            }
                        )
    return {
        "schema_version": 1,
        "units": "m",
        "seed": seed,
        "catalog": CATALOG,
        "pallet": {"dimensions_m": [1.1, 1.1, 0.2], "deck_z_m": 0.2},
        "camera": {"height_m": 3.2, "view": "overhead"},
        "split_rule": "replicates 0/1/2 train; 3 validation; 4 test; independent scene seeds",
        "mass_scope": "website configured A=3kg/B=2kg/C=1.5kg, not measured contents",
        "tool": tool_geometry(),
        "scenes": scenes,
    }


def _rect_intersects(center_a, half_a, yaw_a, center_b, half_b, yaw_b):
    ra = Rotation.from_euler("z", yaw_a).as_matrix()[:2, :2]
    rb = Rotation.from_euler("z", yaw_b).as_matrix()[:2, :2]
    delta = np.asarray(center_b) - center_a
    for axis in [*ra.T, *rb.T]:
        extent = np.abs(ra.T @ axis) @ half_a + np.abs(rb.T @ axis) @ half_b
        if abs(delta @ axis) >= extent - 1e-7:
            return False
    return True


def label_grasps(poses, dims_m, *, margin_m=0.004):
    """Vectorized full-disk six-seal geometric labels, outward-contact convention.

    Pose/box in the same object frame (box centred at zero, local top +Z).
    Includes normal, six disk edges with 4mm rim reserve, and seal-height.
    No mass/pressure/compliance prediction is claimed by these labels.
    """
    poses = np.asarray(poses, dtype=np.float64).reshape(-1, 4, 4)
    dims = np.asarray(dims_m, dtype=float)
    # Outward local Y is reversed relative to authored TCP; cup set symmetric.
    centers = np.einsum("nij,kj->nki", poses[:, :3, :3], CUP_CENTERS) + poses[:, None, :3, 3]
    radius = CUP_RADIUS_M + margin_m
    # Projection of a circular disk onto each box axis, exact for tilted cups.
    projected = radius * np.sqrt(np.maximum(0.0, 1.0 - poses[:, :3, 2] ** 2))
    fits = np.all(
        np.abs(centers[:, :, :2]) + projected[:, None, :2] <= dims[None, None, :2] / 2, axis=(1, 2)
    )
    z_error = np.max(np.abs(centers[:, :, 2] - dims[2] / 2) + projected[:, None, 2], axis=1)
    normal = poses[:, 2, 2] >= np.cos(np.deg2rad(2.0))
    seal = z_error <= 0.003
    finite = np.isfinite(poses).all(axis=(1, 2))
    rigid = (
        np.max(
            np.abs(np.swapaxes(poses[:, :3, :3], 1, 2) @ poses[:, :3, :3] - np.eye(3)), axis=(1, 2)
        )
        < 1e-4
    )
    rigid &= np.abs(np.linalg.det(poses[:, :3, :3]) - 1.0) < 1e-4
    rigid &= np.max(np.abs(poses[:, 3, :] - [0.0, 0.0, 0.0, 1.0]), axis=1) < 1e-6
    valid = fits & normal & seal & finite & rigid
    return {
        "valid": valid,
        "six_disks_on_target": fits,
        "seal_height_ok": seal,
        "normal_ok": normal,
        "max_seal_height_error_m": z_error,
    }


def sample_grasps(dims_m, seed, count=256):
    rng = np.random.default_rng(seed)
    positives, negatives = [], []
    for _ in range(50):
        n = count * 8
        poses = np.repeat(np.eye(4)[None], n, axis=0)
        yaw = rng.uniform(-np.pi, np.pi, n)
        tilt = rng.normal(0.0, np.deg2rad(0.35), (n, 2))
        # Half regular surface candidates; half hard negatives (tilt/edge/z).
        tilt[n // 2 :] = rng.uniform(-0.35, 0.35, (n - n // 2, 2))
        poses[:, :3, :3] = Rotation.from_euler("xyz", np.c_[tilt, yaw]).as_matrix()
        poses[:, :2, 3] = rng.uniform(-0.5, 0.5, (n, 2)) * np.asarray(dims_m)[:2]
        # Construct candidate translations inside the feasible disk envelope;
        # unrestricted rejection sampling badly undersamples the smallest SKU.
        rotated = np.einsum("nij,kj->nki", poses[: n // 2, :3, :3], CUP_CENTERS)
        disk = (CUP_RADIUS_M + 0.004) * np.sqrt(np.maximum(0.0, 1.0 - poses[: n // 2, :2, 2] ** 2))
        room = np.asarray(dims_m)[:2] / 2 - np.max(np.abs(rotated[:, :, :2]), axis=1) - disk
        possible = np.all(room >= 0, axis=1)
        poses[: n // 2, :2, 3][possible] = (
            rng.uniform(-1.0, 1.0, (possible.sum(), 2)) * room[possible]
        )
        poses[:, 2, 3] = dims_m[2] / 2
        poses[3 * n // 4 :, 2, 3] += rng.uniform(-0.03, 0.035, n - 3 * n // 4)
        labels = label_grasps(poses, dims_m)["valid"]
        positives.extend(poses[labels])
        negatives.extend(poses[~labels])
        if len(positives) >= count and len(negatives) >= count:
            break
    if len(positives) < count:
        raise RuntimeError(f"Insufficient feasible six-cup poses for dimensions {dims_m}")
    positive = np.asarray(positives[:count], np.float32)
    # Retain both subtle edge negatives and easy orientation/depth negatives.
    all_negative = np.asarray(negatives, np.float32)
    negative = all_negative[rng.choice(len(all_negative), count, replace=False)]
    return positive, negative


def add_probes(manifest, count=6):
    for scene in manifest["scenes"]:
        box = next(b for b in scene["boxes"] if b["id"] == scene["target_ids"][0])
        positive, negative = sample_grasps(box["dims_m"], scene["seed"])
        selected = [(p, True) for p in positive[: count // 2]] + [
            (p, False) for p in negative[: count - count // 2]
        ]
        scene["grasps"] = [
            {
                "id": f"probe_{i:02d}",
                "target_id": box["id"],
                "contact_pose_world_4x4": (box_pose(box) @ p @ OUTWARD_TO_TCP).tolist(),
                "label_geometry": label,
            }
            for i, (p, label) in enumerate(selected)
        ]
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dataset/manifest.json")
    parser.add_argument("--seed", type=int, default=61005)
    args = parser.parse_args()
    manifest = add_probes(make_manifest(args.seed))
    write_json(args.output, manifest)
    print(
        json.dumps(
            {
                "manifest": str(args.output),
                "sha256": digest(args.output),
                "scenes": len(manifest["scenes"]),
            }
        )
    )


if __name__ == "__main__":
    main()
