"""Source-only observed RGB-D fitting, without pose acceptance or retries.

The source (held=False) correspondence and optimizer arithmetic follows
pose_depth_refinement.py. That checked implementation remains unchanged.
Missing edges contribute no residuals. Quality and solver convergence are
diagnostics only; an undefined numerical update leaves the learned pose intact.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from pose_depth_refinement import boundary_facing_from_mask


def fit_top_points(points, boundary, initial_top_pose, dimensions, *, boundary_facing=None):
    """Fit the available observed top/edge residuals once, without quality gates."""
    initial = np.asarray(initial_top_pose, dtype=float)
    evidence = dict(method='FoundationPose-initialized point-to-plane and four-edge fitting',
                    implementation='source_rgbd_fitting_v1', held_observation=False,
                    validation_performed=False, accepted=None, quality_metrics_diagnostic_only=True,
                    synthesized_points=0, optimizer_calls=0, fit_applied=False,
                    independent_model_dimensions_m=np.asarray(dimensions).tolist())

    def raw(reason):
        evidence['numerical_status'] = reason
        return initial.copy(), evidence

    if initial.shape != (4, 4) or not np.isfinite(initial).all():
        return raw('undefined_initial_transform')
    half = np.asarray(dimensions, dtype=float)[:2]/2
    if half.shape != (2,) or not np.isfinite(half).all() or np.any(half <= 0):
        return raw('undefined_model_dimensions')
    points = (np.asarray(points).reshape(-1, 3)-initial[:3, 3])@initial[:3, :3]
    boundary = (np.asarray(boundary).reshape(-1, 3)-initial[:3, 3])@initial[:3, :3]
    # These local correspondence windows are the existing estimator's model,
    # not pose acceptance thresholds. No point count or visibility gate follows.
    points = points[np.isfinite(points).all(axis=1) & (np.abs(points[:, 2]) < .020)]
    boundary_valid = np.isfinite(boundary).all(axis=1) & (np.abs(boundary[:, 2]) < .020)
    if boundary_facing is not None:
        boundary_facing = np.asarray(boundary_facing, dtype=bool)
        if boundary_facing.shape != (len(boundary), 4):
            return raw('undefined_boundary_correspondence_shape')
        boundary_facing = boundary_facing[boundary_valid]
    boundary = boundary[boundary_valid]
    evidence.update(input_points=len(points), boundary_points=len(boundary))
    if not len(points):
        return raw('no_finite_surface_correspondences')
    edges, counts, coverages, visible_coverages, excluded_facing = [], [], [], [], []
    for axis in (0, 1):
        lo, hi = np.percentile(points[:, axis], [.5, 99.5])
        for sign, extreme in ((-1, lo), (1, hi)):
            nearby = ((np.abs(boundary[:, axis]-extreme) < .012)
                      & (np.abs(boundary[:, 1-axis]) < half[1-axis]+.012))
            if boundary_facing is not None:
                facing = boundary_facing[:, axis*2+int(sign > 0)]
                excluded_facing.append(int(np.count_nonzero(nearby & ~facing)))
                nearby &= facing
            visible = boundary[nearby]
            selected = visible[np.abs(visible[:, 1-axis]) < half[1-axis]*.85]
            counts.append(len(selected))
            coverages.append(float(np.ptp(selected[:, 1-axis])/(2*half[1-axis])) if len(selected) else None)
            visible_coverages.append(float(np.ptp(visible[:, 1-axis])/(2*half[1-axis])) if len(visible) else None)
            # Sampling may repeat existing points, as in the checked estimator;
            # an absent edge is never filled with model or synthetic samples.
            samples = selected[np.linspace(0, len(selected)-1, 300).astype(int)] if len(selected) else selected
            edges.append((axis, sign, samples))
    plane = points[np.linspace(0, len(points)-1, 1200).astype(int)]
    evidence.update(edge_observed_counts=counts, edge_span_fractions=coverages,
                    visible_edge_span_fractions=visible_coverages,
                    edge_facing_excluded_samples=excluded_facing)

    def local(cloud, update):
        return (cloud-update[3:6])@Rotation.from_rotvec(update[:3]).as_matrix()

    def residual(update):
        return np.concatenate([local(plane, update)[:, 2], *[
            local(cloud, update)[:, axis]-sign*half[axis]
            for axis, sign, cloud in edges]])

    bounds = np.r_[np.full(3, np.deg2rad(5)), np.full(3, .025)]
    evidence['optimizer_calls'] = 1
    try:
        fitted = least_squares(residual, np.zeros(len(bounds)), bounds=(-bounds, bounds), loss='soft_l1',
                               f_scale=.002, max_nfev=60, xtol=1e-10, ftol=1e-10, gtol=1e-10)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        evidence.update(numerical_error_type=type(exc).__name__, numerical_error=str(exc))
        return raw('undefined_optimizer_update')
    delta = fitted.x
    evidence.update(optimizer_success=bool(fitted.success), optimizer_evaluations=int(fitted.nfev),
                    optimizer_status=int(fitted.status))
    if not np.isfinite(delta).all():
        return raw('nonfinite_optimizer_update')
    refined = initial.copy()
    refined[:3, :3] = initial[:3, :3]@Rotation.from_rotvec(delta[:3]).as_matrix()
    refined[:3, 3] = initial[:3, 3]+initial[:3, :3]@delta[3:6]
    if not np.isfinite(refined).all():
        return raw('nonfinite_fitted_transform')
    evidence.update(fit_applied=True, numerical_status='finite_update',
                    translation_correction_m=float(np.linalg.norm(delta[3:6])),
                    rotation_correction_deg=float(np.rad2deg(np.linalg.norm(delta[:3]))),
                    plane_rms_m=float(np.sqrt(np.mean(local(plane, delta)[:, 2]**2))),
                    edge_rms_m=[float(np.sqrt(np.mean((local(cloud, delta)[:, axis]-sign*half[axis])**2)))
                                if len(cloud) else None for axis, sign, cloud in edges])
    return refined, evidence


def fit_depth(frame, mask, initial_top_pose, dimensions):
    """Use the existing selected source mask; no segmentation or capture calls."""
    depth = np.asarray(frame['depth'], dtype=float)
    k = np.asarray(frame['intrinsics'])
    mask = np.asarray(mask, dtype=np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    boundary = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(boundary, contours, -1, 1, 1)

    def cloud(selection):
        v, u = np.nonzero(selection & np.isfinite(depth) & (depth > 0))
        z = depth[v, u]
        optical = np.c_[(u-k[0, 2])*z/k[0, 0], (v-k[1, 2])*z/k[1, 1], z]
        transform = np.asarray(frame['camera_to_base'])
        return optical@transform[:3, :3].T+transform[:3, 3]

    measured_boundary = cloud(boundary > 0)
    facing = boundary_facing_from_mask(frame, mask, measured_boundary, initial_top_pose)
    return fit_top_points(cloud(mask > 0), measured_boundary, initial_top_pose, dimensions,
                          boundary_facing=facing)
