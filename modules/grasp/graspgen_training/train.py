"""Fine-tune the official GraspGen models on observed six-cup box data.

Checkpoint choice uses a predetermined validation subset only. Test data is
loaded only after both choices are final. Quality numbers are geometric labels,
not measured suction success or clutter/whole-arm safety certificates.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from .data import label_grasps, write_json
from .model import GRIPPER_NAME, build_model, load_index, prepare_sample, sample_batch, sha256

ROOT = Path("@@DATA_ROOT@@")
QUALITY_SCOPE = "analytic six-cup object-only geometry; not physical hold or scene clearance"


def verify_dataset_audit(path, dataset_root):
    audit = json.loads(Path(path).read_text())
    if not (audit.get("passed") is True and audit.get("dataset_complete") is True
            and audit.get("require_complete") is True):
        raise ValueError("training needs a passed complete independent dataset audit")
    index = str((Path(dataset_root)/"index.json").resolve())
    if index not in audit.get("input_sha256", {}):
        raise ValueError("audit does not bind this dataset index")
    for filename, expected in audit["input_sha256"].items():
        if not Path(filename).is_file() or sha256(filename) != expected:
            raise ValueError(f"audited dataset evidence changed: {filename}")
    return audit


def validate_evaluation_binding(args):
    protocol_path=args.output/"protocol.json"
    protocol=json.loads(protocol_path.read_text())
    complete=json.loads((args.output/"training_complete.json").read_text())
    if complete.get("protocol_sha256") != sha256(protocol_path):
        raise ValueError("selected checkpoints do not bind current protocol")
    rows=complete["models"]
    if len(rows)!=2 or {row["mode"] for row in rows}!={"generator","discriminator"}:
        raise ValueError("exactly two distinct selected model modes are required")
    for row in rows:
        path=(args.output/row["mode"]/"best.pth").resolve()
        if Path(row["checkpoint"]).resolve()!=path or sha256(path)!=row["checkpoint_sha256"]:
            raise ValueError("selected checkpoint changed after validation selection")
    if sha256(args.config)!=protocol["official_config_sha256"]:
        raise ValueError("model config changed after validation selection")
    if args.vendor.resolve()!=Path(protocol["arguments"]["vendor"]).resolve():
        raise ValueError("upstream vendor import path changed before test access")
    for key,expected in protocol["evaluation_settings"].items():
        if getattr(args,key)!=expected:
            raise ValueError(f"predetermined evaluation setting changed: {key}")
    for path,expected in protocol["source_sha256"].items():
        if not Path(path).is_file() or sha256(path)!=expected:
            raise ValueError(f"model/training source changed before test access: {path}")
    return complete


def source_hashes(vendor):
    folder=Path(__file__).resolve().parent
    files=[folder/"train.py",folder/"model.py",folder/"data.py"]
    files.extend(folder.parent/name for name in ("graspgen_portable_ops.py",
                 "graspgen_infer.py","suction_geometry.py"))
    files.extend(sorted((Path(vendor)/"grasp_gen").rglob("*.py")))
    return {str(p.resolve()):sha256(p) for p in files}


def choose_validation(rows, *, count, seed):
    by_sku = collections.defaultdict(list)
    for row in rows:
        if row["split"] == "val":
            by_sku[row["sku"]].append(row)
    if not by_sku or count <= 0 or count % len(by_sku):
        raise ValueError("validation subset must be equally stratified by SKU")
    per_sku = count//len(by_sku)
    rng = np.random.default_rng(seed)
    selected = []
    for _sku, group in sorted(by_sku.items()):
        group.sort(key=lambda r: r["scene_id"])
        if len(group) < per_sku:
            raise ValueError("insufficient validation scenes")
        selected.extend(group[i] for i in rng.choice(len(group), per_sku, replace=False))
    return sorted(selected, key=lambda row: row["scene_id"])


def selection_key(mode, metrics):
    if metrics.get("split") != "val":
        raise ValueError("checkpoint selection accepts validation metrics only")
    if mode == "generator":
        return (metrics["any_valid_fraction"], metrics["candidate_valid_fraction"],
                -metrics["official_loss"])
    if mode == "discriminator":
        return (metrics["ap"], -metrics["official_loss"])
    raise ValueError("invalid model mode")


def aggregate_quality(rows):
    if not rows:
        raise ValueError("quality requires nonempty scenes")
    all_valid = np.concatenate([np.asarray(row["valid"], bool) for row in rows])
    result = {"scope": QUALITY_SCOPE, "scene_count": len(rows),
              "candidate_count": len(all_valid),
              "candidate_valid_fraction": float(all_valid.mean()),
              "any_valid_fraction": float(np.mean([np.any(row["valid"]) for row in rows]))}
    for budget in (32, 128, 512):
        if all(len(row["valid"]) >= budget for row in rows):
            result[f"prefix_any_valid_at_{budget}"] = float(np.mean([
                np.any(row["valid"][:budget]) for row in rows]))
    result["budget_scope"] = "prefixes of one sampled candidate set, not separate inference or measured latency"
    if all("scores" in row for row in rows):
        for count in (1, 5, 20):
            success = [np.any(np.asarray(row["valid"])[
                np.argsort(-np.asarray(row["scores"]), kind="stable")[:count]]) for row in rows]
            result[f"ranked_top{count}_any_valid_fraction"] = float(np.mean(success))
        ranks = []
        for row in rows:
            order = np.argsort(-np.asarray(row["scores"]), kind="stable")
            passing = np.flatnonzero(np.asarray(row["valid"])[order])
            if len(passing):
                ranks.append(int(passing[0])+1)
        result["mean_first_valid_score_rank"] = float(np.mean(ranks)) if ranks else None
        result["first_valid_rank_scope"] = "conditional on at least one valid candidate"
    return result


def bounded_projection(poses, dims):
    """Offline object-geometry analogue of the unchanged limited pose correction.

    The known top plane is used for this diagnostic only. This does NOT replay
    measured cup/ray visibility, clutter, IK, or robot trajectory safety gates.
    """
    raw = np.asarray(poses, dtype=np.float64)
    rigid = (np.isfinite(raw).all(axis=(1, 2))
             & (np.max(np.abs(raw[:, 3]-[0,0,0,1]), axis=1) < 1e-6)
             & (np.max(np.abs(raw[:,:3,:3].transpose(0,2,1) @ raw[:,:3,:3]-np.eye(3)),axis=(1,2)) < 1e-4)
             & (np.abs(np.linalg.det(raw[:,:3,:3])-1) < 1e-4))
    tilt = np.rad2deg(np.arccos(np.clip(raw[:,2,2], -1., 1.)))
    center_limit = np.linalg.norm(raw[:,:2,3],axis=1) <= .040
    bounded = rigid & (tilt <= 8.) & (np.abs(raw[:,2,3]-dims[2]/2) <= .010) & center_limit
    projected = raw.copy()
    projected[:,2,3] = dims[2]/2
    tangent = raw[:,:3,0].copy()
    tangent[:,2] = 0
    norm = np.linalg.norm(tangent,axis=1)
    bounded &= norm > 1e-8
    tangent /= np.maximum(norm[:,None],1e-8)
    normal = np.tile([0.,0.,1.], (len(raw),1))
    projected[:,:3,:3] = np.stack([tangent,np.cross(normal,tangent),normal],axis=-1)
    return projected, bounded & label_grasps(projected,dims)["valid"]


def merge_mined_candidates(record, poses, *, limit, seed):
    if record["split"] != "train":
        raise ValueError("generator mining is restricted to train scenes")
    if limit <= 0:
        raise ValueError("mining limit must be positive")
    poses = np.asarray(poses, dtype=np.float32)
    valid = label_grasps(poses, record["dims_m"])["valid"]
    rng = np.random.default_rng(seed)
    positive = rng.permutation(np.flatnonzero(valid))[:limit]
    negative = rng.permutation(np.flatnonzero(~valid))[:limit]
    arrays = {**record["arrays"],
              "positive_grasps": np.concatenate([record["arrays"]["positive_grasps"], poses[positive]]),
              "negative_grasps": np.concatenate([record["arrays"]["negative_grasps"], poses[negative]])}
    return {**record, "arrays": arrays}, {"positive_indices": positive.tolist(),
                "negative_indices": negative.tolist(), "raw_valid": valid.tolist()}


@torch.no_grad()
def mine_training_candidates(records, args):
    """Our geometric hard-negative mining; not upstream on-generator training."""
    if any(row["split"] != "train" for row in records):
        raise ValueError("mining received non-train scene")
    checkpoint = args.output/"generator/best.pth"
    selected=json.loads((args.output/"generator/summary.json").read_text())
    if (selected["mode"]!="generator" or sha256(checkpoint)!=selected["checkpoint_sha256"]
            or Path(selected["checkpoint"]).resolve()!=checkpoint.resolve()):
        raise ValueError("mining generator differs from validation-selected checkpoint")
    model, cfg, provenance = build_model("generator", vendor=args.vendor,config=args.config,
                                        device=args.device,checkpoint=checkpoint)
    model.eval()
    model.num_grasps_per_object = args.mining_grasps
    folder = args.output/"custom_train_mining"
    folder.mkdir()
    augmented, rows = [], []
    for i,record in enumerate(records):
        seed=args.seed+300_000+i
        seed_everything(seed)
        prepared=prepare_record(record,seed=seed,num_points=args.num_points,cfg=cfg)
        data=sample_batch([prepared],mode="generator",grasps_per_object=args.grasps_per_object,
                          seed=seed,device=args.device)
        outputs,_,_=model.infer({"points":data["points"]})
        poses=to_object(outputs["grasps_pred"][0].cpu().numpy(),prepared)
        merged,selection=merge_mined_candidates(record,poses,limit=args.mined_per_class,seed=seed)
        artifact=folder/f'{record["scene_id"]}.npz'
        np.savez_compressed(artifact,generated_contact_poses_object=poses,
            raw_geometry_valid=np.asarray(selection["raw_valid"],bool),
            positive_indices=np.asarray(selection["positive_indices"],np.int64),
            negative_indices=np.asarray(selection["negative_indices"],np.int64),
            points_model=data["points"][0].cpu().numpy(),observed_mean=prepared["center"])
        receipt={"scene_id":record["scene_id"],"split":"train","seed":seed,
                 "input_npz_sha256":record["npz_sha256"],"candidate_file":str(artifact),
                 "candidate_sha256":sha256(artifact),"generated_count":len(poses),
                 "positive_added":len(selection["positive_indices"]),
                 "negative_added":len(selection["negative_indices"])}
        append_json(folder/"scenes.jsonl",receipt)
        augmented.append(merged)
        rows.append(receipt)
    report={"scope":"Our train-only raw generator-candidate mining; not upstream unreleased on-generator recipe",
            "generator_checkpoint_sha256":sha256(checkpoint),"model":provenance,
            "scene_count":len(rows),"test_or_validation_used":False,
            "raw_candidates_projected":False,"rows":rows,
            "positive_added":sum(r["positive_added"] for r in rows),
            "negative_added":sum(r["negative_added"] for r in rows)}
    write_json(folder/"summary.json",report)
    del model
    if args.device=="cuda":
        torch.cuda.empty_cache()
    return augmented


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_records(dataset_root, rows, *, allow_test=False):
    records = []
    for row in rows:
        if row["split"] == "test" and not allow_test:
            raise ValueError("test data is inaccessible during optimization/selection")
        path = dataset_root/row["npz"]
        if sha256(path) != row["npz_sha256"]:
            raise ValueError("dataset changed after manifest validation")
        metadata = json.loads((dataset_root/row["metadata"]).read_text())
        if metadata["scene_id"] != row["scene_id"] or metadata["split"] != row["split"]:
            raise ValueError("sample metadata/index mismatch")
        with np.load(path, allow_pickle=False) as values:
            arrays = {key: values[key].copy() for key in ("points", "positive_grasps", "negative_grasps")}
        records.append({**row, "arrays": arrays, "metadata": metadata})
    return records


def prepare_record(record, *, seed, num_points, cfg, augment=False):
    # Current runtime first transforms RGB-D into FoundationPose model axes.
    # Primary validation uses this ideal object-frame analogue. Training jointly
    # augments axes about object +Z; original visible samples are retained.
    rotation = np.eye(3, dtype=np.float32)
    if augment:
        theta = np.random.default_rng(seed).uniform(-np.pi, np.pi)
        c, s = np.cos(theta), np.sin(theta)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32) @ rotation
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = rotation
    original = record["arrays"]
    source = {"points": original["points"] @ rotation.T,
              "positive_grasps": transform @ original["positive_grasps"],
              "negative_grasps": transform @ original["negative_grasps"]}
    prepared = prepare_sample(source, seed=seed, num_points=num_points,
                              kappa=cfg.diffusion.kappa, grid=cfg.diffusion.ptv3.grid_size)
    prepared["rotation"] = rotation
    return prepared


def to_object(poses, prepared):
    poses = np.asarray(poses).copy()
    poses[:, :3, 3] += prepared["center"]
    inverse = np.eye(4, dtype=poses.dtype)
    inverse[:3, :3] = prepared["rotation"].T
    return inverse @ poses


def _loss(losses):
    value = sum(weight*term for weight, term in losses.values())
    if not torch.isfinite(value):
        raise RuntimeError("nonfinite official model loss")
    return value


@torch.no_grad()
def validate_model(model, mode, records, cfg, args):
    model.eval()
    quality, all_labels, all_scores, losses = [], [], [], []
    for index, record in enumerate(records):
        seed = args.seed+100_000+index
        seed_everything(seed)
        prepared = prepare_record(record, seed=seed, num_points=args.num_points, cfg=cfg)
        data = sample_batch([prepared], mode=mode, grasps_per_object=args.grasps_per_object,
                            seed=seed, device=args.device)
        outputs, loss_dict, _ = model(data)
        losses.append(float(_loss(loss_dict)))
        if mode == "discriminator":
            all_labels.extend(data["labels"][0][:, 0].cpu().tolist())
            all_scores.extend(outputs["grasp_confidence"][0, :, 0].cpu().tolist())
        else:
            seed_everything(seed)
            model.num_grasps_per_object = args.eval_grasps
            outputs, _, _ = model.infer({"points": data["points"]})
            poses = to_object(outputs["grasps_pred"][0].cpu().numpy(), prepared)
            valid = label_grasps(poses, record["dims_m"])["valid"]
            quality.append({"scene_id": record["scene_id"], "sku": record["sku"], "valid": valid})
    result = {"split": "val", "official_loss": float(np.mean(losses)),
              "scene_ids": [r["scene_id"] for r in records]}
    if mode == "generator":
        result.update(aggregate_quality(quality))
    else:
        result["ap"] = float(average_precision_score(all_labels, all_scores))
    return result


def save_checkpoint(path, model, *, step, mode, provenance, metrics, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "step": step, "mode": mode, "gripper_name": GRIPPER_NAME,
                "provenance": provenance, "validation": metrics,
                "training_arguments": {k: str(v) if isinstance(v, Path) else v
                                       for k, v in vars(args).items()}}, temporary)
    temporary.replace(path)
    return sha256(path)


def append_json(path, value):
    with path.open("a") as stream:
        stream.write(json.dumps(value, allow_nan=False)+"\n")


def train_model(mode, train_records, validation_records, args):
    seed_everything(args.seed)
    model, cfg, provenance = build_model(mode, vendor=args.vendor, config=args.config, device=args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=.05)
    folder = args.output/mode
    folder.mkdir()
    write_json(folder/"initialization.json", provenance)
    initial = validate_model(model, mode, validation_records, cfg, args)
    best_key, best_step = selection_key(mode, initial), 0
    best_path = folder/"best.pth"
    checkpoint_hash = save_checkpoint(best_path, model, step=0, mode=mode, provenance=provenance,
                                     metrics=initial, args=args)
    append_json(folder/"validation.jsonl", {"step": 0, "metrics": initial,
                "selected": True, "checkpoint_sha256": checkpoint_hash})
    rng = np.random.default_rng(args.seed)
    timings = []
    start = time.perf_counter()
    initial_norms = {name: float(p.detach().norm()) for name, p in model.named_parameters()}
    for step in range(1, args.steps+1):
        tick = time.perf_counter()
        seed_everything(args.seed+step)
        chosen = rng.choice(len(train_records), args.batch_size, replace=len(train_records)<args.batch_size)
        records = [train_records[i] for i in chosen]
        prepared = [prepare_record(row, seed=args.seed+step*args.batch_size+i,
                                    num_points=args.num_points, cfg=cfg, augment=True)
                    for i, row in enumerate(records)]
        data = sample_batch(prepared, mode=mode, grasps_per_object=args.grasps_per_object,
                            seed=args.seed+step, device=args.device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        _, loss_dict, _ = model(data)
        loss = _loss(loss_dict)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
        if step == 1:
            gradients = {n: float(p.grad.norm()) for n, p in model.named_parameters() if p.grad is not None}
            if not any(n.startswith("object_encoder.") and v > 0 for n, v in gradients.items()):
                raise RuntimeError("official point encoder received no gradient")
            write_json(folder/"first_backward.json", {"gradient_norms": gradients,
                        "parameter_tensors": len(list(model.parameters()))})
        optimizer.step()
        if args.device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter()-tick
        timings.append(elapsed)
        append_json(folder/"training.jsonl", {"step": step, "wall_elapsed_s": time.perf_counter()-start,
                    "step_s": elapsed, "loss": float(loss.detach()), "gradient_norm": float(norm),
                    "loss_terms": {k: float(v[1].detach()) for k,v in loss_dict.items()},
                    "scene_ids": [r["scene_id"] for r in records],
                    "points_per_sample": int(data["points"].shape[1])})
        if step % args.validation_every == 0 or step == args.steps:
            metrics = validate_model(model, mode, validation_records, cfg, args)
            key = selection_key(mode, metrics)
            improved = key > best_key
            if improved:
                best_key, best_step = key, step
                checkpoint_hash = save_checkpoint(best_path, model, step=step, mode=mode,
                    provenance=provenance, metrics=metrics, args=args)
            append_json(folder/"validation.jsonl", {"step": step, "metrics": metrics,
                        "selected": improved, "current_best_step": best_step,
                        "current_best_sha256": checkpoint_hash})
            print(json.dumps({"mode": mode, "step": step, "best_step": best_step,
                              "validation": metrics, "recent_step_s": float(np.mean(timings[-50:]))}), flush=True)
        elif step % 50 == 0:
            print(json.dumps({"mode": mode, "step": step, "loss": float(loss.detach()),
                              "recent_step_s": float(np.mean(timings[-50:]))}), flush=True)
    last_hash = save_checkpoint(folder/"last.pth", model, step=args.steps, mode=mode,
                               provenance=provenance, metrics=metrics, args=args)
    changes = {n: float(p.detach().norm())-initial_norms[n] for n,p in model.named_parameters()}
    report = {"mode": mode, "steps": args.steps, "best_step": best_step,
              "checkpoint": str(best_path), "checkpoint_sha256": checkpoint_hash,
              "last_checkpoint_sha256": last_hash, "wall_s": time.perf_counter()-start,
              "mean_step_s": float(np.mean(timings)), "parameter_norm_changes": changes,
              "all_parameters_trainable": all(p.requires_grad for p in model.parameters()),
              "convergence_claim": False, "selection_scope": "predetermined validation subset only"}
    write_json(folder/"summary.json", report)
    del model, optimizer
    if args.device == "cuda":
        torch.cuda.empty_cache()
    return report


@torch.no_grad()
def evaluate_pair(records, args, *, variant):
    gen_path = args.output/"generator/best.pth" if variant == "finetuned" else None
    dis_path = args.output/"discriminator/best.pth" if variant == "finetuned" else None
    generator, cfg, gen_provenance = build_model("generator", vendor=args.vendor,
            config=args.config, device=args.device, checkpoint=gen_path)
    discriminator, _, dis_provenance = build_model("discriminator", vendor=args.vendor,
            config=args.config, device=args.device, checkpoint=dis_path)
    generator.eval()
    discriminator.eval()
    folder = args.output/"evaluation"/variant
    folder.mkdir(parents=True)
    rows, label_rows, label_scores = [], [], []
    for i, record in enumerate(records):
        seed = args.seed+200_000+i
        seed_everything(seed)
        prepared = prepare_record(record, seed=seed, num_points=args.num_points, cfg=cfg)
        data = sample_batch([prepared], mode="discriminator", grasps_per_object=args.grasps_per_object,
                            seed=seed, device=args.device)
        generator.num_grasps_per_object = args.final_eval_grasps
        outputs, _, _ = generator.infer({"points": data["points"]})
        generated = outputs["grasps_pred"]
        scored, _, _ = discriminator({"points": data["points"], "grasps": generated})
        poses = to_object(generated[0].cpu().numpy(), prepared)
        scores = scored["grasp_confidence"][0,:,0].cpu().numpy()
        valid = label_grasps(poses, record["dims_m"])["valid"]
        projected, projected_valid = bounded_projection(poses, record["dims_m"])
        # AP uses all archived geometric positives/negatives, not a cherry-picked subset.
        labels = np.r_[np.ones(len(prepared["positive_grasps"])), np.zeros(len(prepared["negative_grasps"]))]
        candidates = torch.as_tensor(np.concatenate([prepared["positive_grasps"],
                    prepared["negative_grasps"]]), device=args.device)[None]
        classified, _, _ = discriminator({"points": data["points"], "grasps": candidates})
        supplied_scores = classified["grasp_confidence"][0,:,0].cpu().numpy()
        artifact = folder/f'{record["scene_id"]}.npz'
        np.savez_compressed(artifact, generated_contact_poses_object=poses, scores=scores,
            geometry_valid=valid, label_grasps_object=np.concatenate([
                record["arrays"]["positive_grasps"],record["arrays"]["negative_grasps"]]),
            bounded_projected_contact_poses_object=projected,
            bounded_projection_geometry_valid=projected_valid,
            labels=labels, label_scores=supplied_scores,
            points_model=data["points"][0].cpu().numpy(), observed_mean=prepared["center"],
            object_to_model_rotation=prepared["rotation"])
        row = {"scene_id": record["scene_id"], "split": record["split"], "sku": record["sku"],
               "valid": valid.tolist(), "scores": scores.tolist(), "seed": seed,
               "bounded_projection_valid": projected_valid.tolist(),
               "discriminator_ap": float(average_precision_score(labels, supplied_scores)),
               "artifact": str(artifact), "artifact_sha256": sha256(artifact),
               "input_npz_sha256": record["npz_sha256"]}
        rows.append(row)
        label_rows.append(labels)
        label_scores.append(supplied_scores)
        append_json(folder/"scenes.jsonl", row)
        if (i+1)%20 == 0:
            print(json.dumps({"evaluation": variant, "completed_scenes": i+1, "total": len(records)}),flush=True)
    report = {"variant": variant, "generator": gen_provenance, "discriminator": dis_provenance,
              "scope": QUALITY_SCOPE, "splits": {}}
    for split in ("val", "test"):
        selected = [r for r in rows if r["split"] == split]
        group = aggregate_quality(selected)
        group["bounded_projection"] = aggregate_quality([
            {**r, "valid": r["bounded_projection_valid"]} for r in selected])
        group["bounded_projection"]["scope"] = (
            "offline known-top-plane projection limited to 8deg/10mm/40mm; "
            "object-only geometry, NOT full runtime RGB-D clearance gate")
        indices = [i for i,r in enumerate(rows) if r["split"] == split]
        group["discriminator_ap"] = float(average_precision_score(
            np.concatenate([label_rows[i] for i in indices]), np.concatenate([label_scores[i] for i in indices])))
        group["per_sku"] = {sku: aggregate_quality([r for r in selected if r["sku"] == sku])
                            for sku in sorted({r["sku"] for r in selected})}
        report["splits"][split] = group
    write_json(folder/"summary.json", report)
    del generator, discriminator
    if args.device == "cuda":
        torch.cuda.empty_cache()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--dataset-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vendor", type=Path, default=ROOT/"vendor/GraspGen")
    parser.add_argument("--config", type=Path, default=ROOT/"models/graspgen/graspgen_single_suction_cup_30mm.yml")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-points", type=int, default=2048)
    parser.add_argument("--grasps-per-object", type=int, default=64)
    parser.add_argument("--eval-grasps", type=int, default=256)
    parser.add_argument("--final-eval-grasps", type=int, default=512)
    parser.add_argument("--validation-every", type=int, default=250)
    parser.add_argument("--validation-count", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--mine-generator-negatives", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mining-grasps", type=int, default=512)
    parser.add_argument("--mined-per-class", type=int, default=128)
    parser.add_argument("--seed", type=int, default=71005)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--phase", choices=["train", "evaluate", "all"], default="all")
    args = parser.parse_args()
    if (min(args.steps,args.batch_size,args.validation_every,args.validation_count) <= 0
            or not 64 <= args.num_points <= 8192 or args.grasps_per_object < 2
            or args.grasps_per_object%2 or not 1 <= args.eval_grasps <= 4096
            or not 512 <= args.final_eval_grasps <= 4096
            or not 1 <= args.mining_grasps <= 4096 or args.mined_per_class <= 0):
        parser.error("invalid training budget")
    torch.set_num_threads(args.threads)
    verify_dataset_audit(args.dataset_audit, args.dataset_root)
    index = load_index(args.dataset_root)
    if not index.get("complete") or index.get("missing"):
        raise ValueError("training requires a completed actual-capture dataset")
    if sha256(index["manifest"]) != index["manifest_sha256"]:
        raise ValueError("scene manifest hash mismatch")
    if args.phase != "evaluate":
        args.output.mkdir(parents=True, exist_ok=False)
        validation = choose_validation(index["samples"], count=args.validation_count, seed=args.seed)
        protocol = {"arguments": {k: str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                    "dataset_index_sha256": sha256(args.dataset_root/"index.json"),
                    "independent_dataset_audit": str(args.dataset_audit.resolve()),
                    "independent_dataset_audit_sha256": sha256(args.dataset_audit),
                    "manifest_sha256": index["manifest_sha256"],
                    "validation_scene_ids": [r["scene_id"] for r in validation],
                    "upstream_commit": subprocess.check_output(["git","-C",str(args.vendor),"rev-parse","HEAD"],text=True).strip(),
                    "source_sha256": source_hashes(args.vendor),
                    "official_config_sha256": sha256(args.config),
                    "evaluation_settings": {k:getattr(args,k) for k in ("seed","num_points","final_eval_grasps","device")},
                    "scope": QUALITY_SCOPE, "test_used_for_checkpoint_selection": False,
                    "encoder_frozen": False, "gradient_clip_norm": 10.,
                    "augmentation": "joint points/grasps random object-yaw; no synthetic points",
                    "evaluation_frame": "ideal object axes, analogue of runtime inverse-FoundationPose; no estimated-pose-error simulation",
                    "checkpoint_selection": "generator lexicographic(anyvalid,validfraction,-official_loss); discriminator(AP,-official_loss)"}
        write_json(args.output/"protocol.json", protocol)
        train_records = load_records(args.dataset_root, [r for r in index["samples"] if r["split"]=="train"])
        val_records = load_records(args.dataset_root, validation)
        training = [train_model("generator", train_records, val_records, args)]
        if args.mine_generator_negatives:
            train_records=mine_training_candidates(train_records,args)
        training.append(train_model("discriminator",train_records,val_records,args))
        write_json(args.output/"training_complete.json", {"models": training,
                    "test_accessed": False,"protocol_sha256":sha256(args.output/"protocol.json"),
                    "custom_mining_sha256": (sha256(args.output/"custom_train_mining/summary.json")
                                              if args.mine_generator_negatives else None),
                    "dataset_index_sha256": sha256(args.dataset_root/"index.json")})
    if args.phase != "train":
        if not (args.output/"training_complete.json").is_file():
            raise ValueError("final evaluation requires completed validation-only checkpoint selection")
        completion = validate_evaluation_binding(args)
        if completion["dataset_index_sha256"] != sha256(args.dataset_root/"index.json"):
            raise ValueError("dataset changed after training")
        records = load_records(args.dataset_root, [r for r in index["samples"] if r["split"] in {"val","test"}],allow_test=True)
        results = [evaluate_pair(records,args,variant=variant) for variant in ("pretrained","finetuned")]
        validate_evaluation_binding(args)
        write_json(args.output/"final_evaluation.json", {"results":results,
                    "test_tuning":False,"scope":QUALITY_SCOPE,
                    "evaluation_files_sha256": {str(args.output/"evaluation"/variant/name):
                        sha256(args.output/"evaluation"/variant/name)
                        for variant in ("pretrained","finetuned") for name in ("scenes.jsonl","summary.json")},
                    "training_completion_sha256":sha256(args.output/"training_complete.json")})


if __name__ == "__main__":
    main()
