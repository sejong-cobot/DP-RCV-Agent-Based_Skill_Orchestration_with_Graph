"""Local model-to-depth registration, initialized by learned FoundationPose.

Only the observed top and its four exterior edges constrain the local update.
An independently scanned rectangular model supplies the metric edge positions.
This never generates a replacement pose when learned registration fails.
"""

import json

import cv2
import numpy as np
from foundation_pose import PoseAcceptanceError
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def boundary_facing_from_mask(frame, mask, boundary, initial_top_pose):
    """Classify measured boundary sides by which side contains object pixels.

    A connected tool occlusion can create an inward-facing contour near a real
    rim. The two contours must not both fit the same carton side. Probe the
    actual selected mask 3 mm inward/outward along the learned top axes; this
    assigns existing measured samples and creates no points or hidden edges.
    Columns correspond to -X, +X, -Y, +Y in the initial top frame.
    """
    mask = np.asarray(mask) > 0
    camera = np.asarray(frame["camera_to_base"])
    intrinsics = np.asarray(frame["intrinsics"])
    boundary, initial = np.asarray(boundary), np.asarray(initial_top_pose)

    def selected_at(points):
        optical = (points - camera[:3, 3]) @ camera[:3, :3]
        projected = optical @ intrinsics.T
        valid = np.isfinite(projected).all(axis=1) & (optical[:, 2] > 0)
        uv = np.zeros((len(points), 2), dtype=int)
        uv[valid] = np.round(projected[valid, :2] / projected[valid, 2:3]).astype(int)
        valid &= ((uv >= 0) & (uv < np.array(mask.shape[::-1]))).all(axis=1)
        selected = np.zeros(len(points), bool)
        selected[valid] = mask[uv[valid, 1], uv[valid, 0]]
        return selected, valid

    facing = []
    for axis in (0, 1):
        for sign in (-1, 1):
            direction = initial[:3, axis] * sign * .003
            inward, inward_valid = selected_at(boundary - direction)
            outward, outward_valid = selected_at(boundary + direction)
            facing.append(inward_valid & outward_valid & inward & ~outward)
    return np.stack(facing, axis=1)


def refine_top_points(points, boundary, initial_top_pose, dimensions, *, boundary_facing=None,
                      held_observation=False, missing_depth_policy="strict"):
    if missing_depth_policy not in {"strict", "diagnostic_only"}:
        raise ValueError("Unknown refinement missing-depth policy")
    if type(held_observation) is not bool:
        raise ValueError("held_observation must be an explicit boolean")
    initial = np.asarray(initial_top_pose, dtype=float)
    points = (np.asarray(points) - initial[:3, 3]) @ initial[:3, :3]
    boundary = (np.asarray(boundary) - initial[:3, 3]) @ initial[:3, :3]
    points = points[np.isfinite(points).all(axis=1) & (np.abs(points[:, 2]) < 0.020)]
    boundary_valid = np.isfinite(boundary).all(axis=1) & (np.abs(boundary[:, 2]) < 0.020)
    if boundary_facing is not None:
        boundary_facing = np.asarray(boundary_facing, dtype=bool)
        if boundary_facing.shape != (len(boundary), 4):
            raise ValueError("Boundary facing must match measured contour samples and four sides")
        boundary_facing = boundary_facing[boundary_valid]
    boundary = boundary[boundary_valid]
    if len(points) < 300 or len(boundary) < 100:
        raise PoseAcceptanceError("Insufficient observed surface for local FoundationPose depth refinement")
    half = np.asarray(dimensions[:2]) / 2
    if np.any(half <= 0):
        raise ValueError("Invalid independent reference dimensions")
    edges, coverages, visible_coverages, rejected_facing = [], [], [], []
    edge_diagnostics = []
    for axis in (0, 1):
        lo, hi = np.percentile(points[:, axis], [0.5, 99.5])
        for sign, extreme in ((-1, lo), (1, hi)):
            nearby = ((np.abs(boundary[:, axis] - extreme) < 0.012)
                      & (np.abs(boundary[:, 1 - axis]) < half[1 - axis] + 0.012))
            if boundary_facing is not None:
                facing = boundary_facing[:, axis * 2 + int(sign > 0)]
                rejected_facing.append(int(np.count_nonzero(nearby & ~facing)))
                nearby &= facing
            visible = boundary[nearby]
            selected = visible[np.abs(visible[:, 1 - axis]) < half[1 - axis] * 0.85]
            # Count actual measured samples separately from optional span
            # coverage. No unobserved edge is replaced with model samples.
            if len(selected) < 30:
                raise PoseAcceptanceError("Local FoundationPose refinement requires all four visible edges")
            visible_span = float(np.ptp(visible[:, 1 - axis]))
            selected_span = float(np.ptp(selected[:, 1 - axis]))
            minimum_visible_span = float(half[1 - axis] * 0.6)
            minimum_selected_span = float(half[1 - axis] * 0.3)
            span_complete = (visible_span >= minimum_visible_span
                             and selected_span >= minimum_selected_span)
            if not span_complete and missing_depth_policy == "strict":
                raise PoseAcceptanceError("Local FoundationPose refinement requires all four visible edges")
            edge_diagnostics.append({"axis": axis, "sign": sign, "observed_samples": len(selected),
                                     "visible_samples": len(visible),
                                     "visible_span_m": visible_span,
                                     "minimum_visible_span_m": minimum_visible_span,
                                     "selected_span_m": selected_span,
                                     "minimum_selected_span_m": minimum_selected_span,
                                     "span_coverage_complete": bool(span_complete)})
            coverage = float(np.ptp(selected[:, 1 - axis]) / (2 * half[1 - axis]))
            coverages.append(coverage)
            visible_coverages.append(float(np.ptp(visible[:, 1 - axis]) / (2 * half[1 - axis])))
            edges.append((axis, sign, selected[np.linspace(0, len(selected) - 1, 300).astype(int)]))
    plane = points[np.linspace(0, len(points) - 1, 1200).astype(int)]

    def local(cloud, update):
        return (cloud - update[3:6]) @ Rotation.from_rotvec(update[:3]).as_matrix()

    def residual(update):
        # Only held observations permit nuisance offsets for measured erosion.
        # They influence orientation fitting, never the physical model or the
        # nominal-model residual acceptance below.
        fitted_half = half + update[6:8] if held_observation else half
        return np.concatenate([local(plane, update)[:, 2], *[
            local(cloud, update)[:, axis] - sign * fitted_half[axis]
            for axis, sign, cloud in edges]])

    bounds = np.r_[np.full(3, np.deg2rad(5)), np.full(3, 0.025)]
    if held_observation:
        bounds = np.r_[bounds, np.full(2, np.inf)]
    fitted = least_squares(residual, np.zeros(len(bounds)), bounds=(-bounds, bounds), loss="soft_l1",
                           f_scale=0.002, max_nfev=60, xtol=1e-10, ftol=1e-10, gtol=1e-10)
    delta = fitted.x
    angle = float(np.linalg.norm(delta[:3]))
    distance = float(np.linalg.norm(delta[3:6]))
    plane_rms = float(np.sqrt(np.mean(local(plane, delta)[:, 2] ** 2)))
    edge_rms = [float(np.sqrt(np.mean((local(cloud, delta)[:, axis] - sign * half[axis]) ** 2)))
                for axis, sign, cloud in edges]
    if (not fitted.success or angle > np.deg2rad(5) or distance > 0.025
            or plane_rms > 0.004 or max(edge_rms) > 0.006):
        # Keep acceptance unchanged; a correction-bound failure is different
        # from a poor observed plane/edge fit and needs an explicit diagnosis.
        failed = {
            "optimizer_success": not fitted.success,
            "rotation_correction_deg": angle > np.deg2rad(5),
            "translation_correction_m": distance > 0.025,
            "plane_rms_m": plane_rms > 0.004,
            "edge_rms_m": max(edge_rms) > 0.006,
        }
        evidence = {
            "failed_gates": [name for name, rejected in failed.items() if rejected],
            "failed_edge_indices": [i for i, rms in enumerate(edge_rms) if rms > 0.006],
            "edge_order": ["-X", "+X", "-Y", "+Y"],
            "metrics": {
                "optimizer_success": bool(fitted.success),
                **{name: float(value) if np.isfinite(value) else None for name, value in {
                    "rotation_correction_deg": np.rad2deg(angle),
                    "translation_correction_m": distance,
                    "plane_rms_m": plane_rms,
                }.items()},
                "edge_rms_m": [float(value) if np.isfinite(value) else None for value in edge_rms],
            },
            "limits": {"optimizer_success": True, "rotation_correction_deg": 5.0,
                       "translation_correction_m": 0.025, "plane_rms_m": 0.004,
                       "edge_rms_m": 0.006},
        }
        error = PoseAcceptanceError(
            "FoundationPose local RGB-D registration did not meet its residual limits: "
            + json.dumps(evidence, allow_nan=False)
        )
        error.evidence = evidence
        raise error
    refined = initial.copy()
    refined[:3, :3] = initial[:3, :3] @ Rotation.from_rotvec(delta[:3]).as_matrix()
    refined[:3, 3] = initial[:3, 3] + initial[:3, :3] @ delta[3:6]
    evidence = {"method": "FoundationPose-initialized point-to-plane and four-edge registration",
                     "translation_correction_m": distance, "rotation_correction_deg": np.rad2deg(angle),
                     "plane_rms_m": plane_rms, "edge_rms_m": edge_rms,
                     "edge_span_fractions": coverages, "optimizer_evaluations": fitted.nfev,
                     "visible_edge_span_fractions": visible_coverages,
                     "input_points": len(points), "independent_model_dimensions_m": list(dimensions)}
    if missing_depth_policy != "strict":
        evidence["edge_visibility_diagnostic"] = {
            "missing_depth_policy": missing_depth_policy, "edges": edge_diagnostics,
            "coverage_complete": all(edge["span_coverage_complete"] for edge in edge_diagnostics),
            "required_observed_samples_per_edge": 30,
            "synthesized_points": 0, "all_original_metric_residual_gates_retained": True,
        }
    if held_observation:
        evidence["held_edge_offsets"] = {
            "method": "two_observed_half_width_nuisance_offsets_v1",
            "half_width_offsets_m": delta[6:8].tolist(),
            "nominal_model_dimensions_unchanged": True,
            "acceptance_edge_residual_reference": "independent_nominal_model",
        }
    if boundary_facing is not None:
        evidence["edge_facing_filter"] = {
            "method": "Measured boundary with selected-mask material inward and background outward",
            "probe_distance_m": .003,
            "rejected_boundary_points_per_edge": rejected_facing,
            "synthesized_boundary_points": 0,
        }
    return refined, evidence


def refine_depth(frame, mask, initial_top_pose, dimensions, *, held_observation=False,
                 missing_depth_policy="strict"):
    depth = np.asarray(frame["depth"], dtype=float)
    k = np.asarray(frame["intrinsics"])
    mask = np.asarray(mask, dtype=np.uint8)
    # External contours exclude holes from printing or the suction tool. A
    # fragmented held top may contribute several contours; metric gates below
    # select only the four exterior edges near the learned object prediction.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    boundary = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(boundary, contours, -1, 1, 1)

    def cloud(selection):
        v, u = np.nonzero(selection & np.isfinite(depth) & (depth > 0))
        z = depth[v, u]
        optical = np.c_[(u - k[0, 2]) * z / k[0, 0], (v - k[1, 2]) * z / k[1, 1], z]
        transform = np.asarray(frame["camera_to_base"])
        return optical @ transform[:3, :3].T + transform[:3, 3]

    measured_boundary = cloud(boundary > 0)
    facing = boundary_facing_from_mask(frame, mask, measured_boundary, initial_top_pose)
    return refine_top_points(cloud(mask > 0), measured_boundary, initial_top_pose, dimensions,
                             boundary_facing=facing, held_observation=held_observation,
                             missing_depth_policy=missing_depth_policy)
