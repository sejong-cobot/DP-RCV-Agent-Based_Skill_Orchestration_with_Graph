"""Runtime learned-candidate selection, separate from frozen training geometry.

The calibrated geometric helpers remain byte-identical to the trained profile.
Optional transport preflight extends runtime candidate selection only.
"""

import numpy as np
from peripheral_depth_policy import tool_approach_decision
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from suction_geometry import (
    APPROACH_M,
    CUP_CENTERS,
    CUP_RADIUS_M,
    _approach_observation,
    _certify_tool_approach,
    _project,
    _rigid,
    tool_geometry,
)


def filter_candidates(frame, obj, contact_tcp_poses, scores, *, kin=None, seed=None, approach_frames=(),
                      first_feasible=False, feasibility_callback=None, missing_depth_policy="strict"):
    """Return scored candidates that have observed support beneath every cup.

    ``obj['pose']`` is FoundationPose's refined BASE<-TOP transform; ``mask``
    is the selected object's observed segmentation. Learned XY and yaw are
    retained. Up to 10 mm normal translation and 8 degrees normal alignment
    are explicit geometric refinements; larger discrepancies fail closed.
    The 40 mm grasp offset keeps existing 50 mm payload-observation/swept-volume
    limits valid. Optional IK checks contact and 100 mm pregrasp endpoints only.
    Additional approach_frames certify tool free space only; learned model and
    cup-support inputs remain the original frame. The caller must establish a
    stationary scene across these identically calibrated captures.

    first_feasible visits candidates in the same score/ID order used by the
    exhaustive result and stops only after every gate passes. Lower-ranked
    candidates are explicitly unevaluated, never labelled rejected or safe.
    An optional caller-owned transport feasibility callback runs after every
    existing gate, before acceptance. Its explicit negative result rejects
    that learned candidate; callback exceptions are infrastructure failures
    and propagate instead of being converted to geometric rejection.
    """
    if type(first_feasible) is not bool:
        raise ValueError("first_feasible must be an explicit boolean")
    if missing_depth_policy not in ("strict", "diagnostic_only"):
        raise ValueError("Unknown tool-approach missing-depth policy")
    if feasibility_callback is not None and not callable(feasibility_callback):
        raise TypeError("feasibility_callback must be callable or None")
    required = {"rgb", "depth", "intrinsics", "camera_to_base"}
    if set(frame) != required:
        raise ValueError("Suction gate accepts only registered RGB-D and calibration")
    approach_observation = _approach_observation(frame, approach_frames)
    poses, scores = np.asarray(contact_tcp_poses, float), np.asarray(scores, float)
    if poses.size == 0:
        poses = np.empty((0, 4, 4))
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or scores.shape != (len(poses),):
        raise ValueError("Contact poses and scores must have matching (N,4,4)/(N,) shapes")
    depth = np.asarray(frame["depth"], float)
    rgb, mask = np.asarray(frame["rgb"]), np.asarray(obj["mask"]) > 0
    if depth.ndim != 2 or mask.shape != depth.shape or rgb.shape != (*depth.shape, 3):
        raise ValueError("Registered RGB-D and selected mask shapes differ")
    camera, top = _rigid(frame["camera_to_base"]), _rigid(obj["pose"])
    intrinsics = np.asarray(frame["intrinsics"], float)
    if (intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all()
            or intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0):
        raise ValueError("Invalid registered camera intrinsics")
    valid = np.isfinite(depth) & (depth > 0)
    v, u = np.indices(depth.shape)
    camera_points = np.stack(((u-intrinsics[0, 2])*depth/intrinsics[0, 0],
                              (v-intrinsics[1, 2])*depth/intrinsics[1, 1], depth), axis=-1)
    cloud = camera_points @ camera[:3, :3].T + camera[:3, 3]
    normal, center = top[:3, 2].copy(), top[:3, 3]
    normal /= np.linalg.norm(normal)
    local_cloud = (cloud-center) @ top[:3, :3]
    support_points = cloud[valid & mask]
    support_local = local_cloud[valid & mask]
    # This registered observation is immutable across learned candidates.
    # Reuse its support count instead of rescanning the full image N times.
    support_count = len(support_points)
    support_tree = cKDTree(support_local[:, :2]) if len(support_local) else None
    angle = np.arange(32)*2*np.pi/32
    disk_samples = np.vstack([np.zeros((1, 3))] + [np.c_[np.cos(angle)*r, np.sin(angle)*r,
                                                       np.zeros(len(angle))]
                                                 for r in (.010, .018, CUP_RADIUS_M,
                                                           CUP_RADIUS_M+.004)])
    report = {"accepted": [], "rejected": [], "ordered_candidate_ids": [],
              "tool_geometry": tool_geometry(),
              "scope": "Observed six-cup support and calibrated tool swept-volume depth-ray certificate; optional endpoint IK only; no full-arm collision guarantee",
              "limits": {"normal_projection_m": .010, "normal_alignment_deg": 8.,
                         "top_center_offset_m": .040, "cup_surface_gap_m": .008,
                         "cup_surface_rms_m": .003, "rim_clearance_m": .004,
                         "maximum_observed_spacing_m": .003}}
    if feasibility_callback is not None:
        report["transport_preflight_required"] = True
    if missing_depth_policy != "strict":
        report["missing_depth_policy"] = missing_depth_policy
        report["scope"] = ("Observed six-cup support and calibrated tool approach obstacle/occlusion checks; "
                           "missing ray coverage is diagnostic; optional endpoint IK and transport preflight")
    candidate_order = (sorted(range(len(poses)), key=lambda index:
                             (-scores[index] if np.isfinite(scores[index]) else np.inf, index))
                       if first_feasible else range(len(poses)))
    evaluated = []
    for index in candidate_order:
        raw, score = poses[index], scores[index]
        evaluated.append(index)
        metrics = {}
        try:
            raw = _rigid(raw)
            if not np.isfinite(score):
                raise ValueError("Nonfinite learned score")
            if support_count < 100:
                raise ValueError("Insufficient observed selected-object depth")
            raw_normal = raw[:3, 2]/np.linalg.norm(raw[:3, 2])
            tilt = float(np.rad2deg(np.arccos(np.clip(-raw_normal @ normal, -1., 1.))))
            if tilt > 8.:
                raise ValueError("Learned normal exceeds bounded alignment limit")
            signed_height = float((raw[:3, 3]-center) @ normal)
            if abs(signed_height) > .010:
                raise ValueError("Learned contact requires excessive normal projection")
            refined = raw.copy()
            refined[:3, 3] -= signed_height*normal
            offset = float(np.linalg.norm(refined[:3, 3]-center))
            if offset > .040:
                raise ValueError("Learned grasp top-center offset exceeds 40mm")
            x = raw[:3, 0] - (raw[:3, 0] @ normal)*normal
            x /= np.linalg.norm(x)
            refined[:3, :3] = np.column_stack((x, np.cross(-normal, x), -normal))
            metrics.update(normal_projection_m=signed_height, normal_alignment_deg=tilt,
                           rotation_refinement_deg=float(np.rad2deg(Rotation.from_matrix(
                               raw[:3, :3].T @ refined[:3, :3]).magnitude())),
                           top_center_offset_m=offset, cups=[])
            for cup_index, cup in enumerate(CUP_CENTERS):
                samples = (disk_samples+cup) @ refined[:3, :3].T + refined[:3, 3]
                uv, inside = _project(samples, camera, intrinsics, depth.shape)
                if not np.all(inside):
                    raise ValueError(f"Cup {cup_index} support projects outside camera")
                sample_local = (samples-center) @ top[:3, :3]
                spacing, nearest = support_tree.query(sample_local[:, :2], k=1)
                if np.any(spacing > .003):
                    metrics["unobserved_cup"] = {"cup": cup_index,
                                                 "max_observed_spacing_m": float(spacing.max())}
                    raise ValueError(f"Cup {cup_index} support or rim clearance is unobserved")
                residual = (support_points[nearest]-samples) @ normal
                gap, rms = float(np.max(np.abs(residual))), float(np.sqrt(np.mean(residual**2)))
                metrics["cups"].append({"cup": cup_index, "observed_samples": len(samples),
                                        "max_surface_gap_m": gap, "surface_rms_m": rms,
                                        "max_observed_spacing_m": float(spacing.max()),
                                        "center_base_m": (cup @ refined[:3, :3].T+refined[:3, 3]).tolist()})
                if gap > .008 or rms > .003:
                    raise ValueError(f"Cup {cup_index} support surface is discontinuous or rough")
            approach = _certify_tool_approach(approach_observation, refined, mask)
            metrics["approach"] = approach
            metrics["approach_obstacle_points"] = approach["obstacle_rays"]
            metrics["approach_observed_rays"] = approach["intersected_rays"]-approach["missing_depth_rays"]
            if missing_depth_policy == "diagnostic_only":
                # Preserve the pinned geometric certificate unchanged. Only
                # missing rays cease to be a candidate-rejection condition;
                # real obstacles/nearer occlusion and six-cup inputs still gate.
                decision = tool_approach_decision(approach, missing_depth_policy)
                metrics["approach_decision"] = decision
                if not decision["passed"]:
                    raise ValueError("Tool approach rejected: " + "; ".join(decision["rejection_reasons"]))
            elif not approach["passed"]:
                raise ValueError(approach["reason"])
            if kin is not None:
                if seed is None:
                    raise ValueError("Endpoint IK requires joint encoder seed")
                pregrasp = refined[:3, 3]+normal*APPROACH_M
                q_above = kin.solve(pregrasp, np.asarray(seed), rotation=refined[:3, :3])
                q_contact = kin.solve(refined[:3, 3], q_above, rotation=refined[:3, :3])
                metrics["endpoint_ik"] = {"pregrasp_joints": np.asarray(q_above).tolist(),
                                           "contact_joints": np.asarray(q_contact).tolist(),
                                           "scope": "Two endpoints; intermediate path not checked here"}
        except (ValueError, RuntimeError) as exc:
            report["rejected"].append({"candidate_id": index, "reason": str(exc), "metrics": metrics})
            continue
        # Deliberately outside the geometric rejection handler: unexpected
        # planner/script errors must not silently consume learned candidates.
        if feasibility_callback is not None:
            proof = feasibility_callback(refined.copy())
            if not isinstance(proof, dict) or type(proof.get("passed")) is not bool:
                raise TypeError("Transport feasibility callback must return a dict with boolean passed")
            stop = proof.get("stop_candidate_search", False)
            if type(stop) is not bool or (stop and proof["passed"]):
                raise TypeError("Transport search stop requires a failed decision and boolean stop flag")
            metrics["transport_preflight"] = proof
            if not proof["passed"]:
                report["rejected"].append({
                    "candidate_id": index, "rejection_stage": "transport_preflight",
                    "reason": "transport_preflight: " + str(proof.get("reason", "unreachable loaded route")),
                    "metrics": metrics,
                })
                if stop:
                    report["transport_preflight_search_stopped"] = True
                    report["transport_preflight_stop_reason"] = str(proof.get("reason", "search budget exhausted"))
                    break
                continue
        report["accepted"].append({"candidate_id": index, "score": float(score),
                                   "raw_contact_tcp_pose": raw.tolist(),
                                   "contact_tcp_pose": refined.tolist(), "metrics": metrics})
        if first_feasible:
            break
    report["accepted"].sort(key=lambda item: (-item["score"], item["candidate_id"]))
    report["ordered_candidate_ids"] = [item["candidate_id"] for item in report["accepted"]]
    if first_feasible or report.get("transport_preflight_search_stopped", False):
        checked = set(evaluated)
        report.update(selection_mode=("score_order_first_feasible" if first_feasible else
                                      "input_order_transport_preflight_budget"), evaluated_candidate_ids=evaluated,
                      unevaluated_candidate_ids=[index for index in range(len(poses)) if index not in checked])
    return report
