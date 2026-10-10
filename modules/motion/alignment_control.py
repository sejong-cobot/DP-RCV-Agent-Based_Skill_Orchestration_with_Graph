"""Opt-in visual correction command with a fixed desired payload height.

This computes a command from encoder TCP and accepted observed payload poses.
It neither accepts a placement nor changes the caller's 2mm/0.35degree gates,
two-correction budget, vacuum checks, collision checks, or final observation.
Desired carton rotation must already be resolved for its 180degree symmetry.

Fine rotation damping reduces the commanded response to a noisy small angular
residual. It does not remove bias or prove convergence within two observations.
After a correction, success still requires a new accepted measured pose.
"""

import numpy as np
from scipy.spatial.transform import Rotation


def _rigid_pose(value):
    pose = np.asarray(value, dtype=float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("Payload compensation requires finite 4x4 transforms")
    if (not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(pose[:3, :3]) < 0.99):
        raise ValueError("Payload compensation requires rigid transforms")
    return pose


def alignment_correction_command(tcp_pose, measured_payload_pose, desired_payload_pose,
                               *, enabled=False, fine_angle_deg=1.0, fine_gain=0.5,
                               xy_tolerance_m=0.002, z_tolerance_m=0.002):
    """Return compensated TCP, same measured attachment, and command evidence.

    The XY deadband preserves the currently measured XY coordinate. Height
    always remains the original desired payload height: replacing it with the
    achieved height on each correction would accumulate a static servo residual.
    Rotation uses the measured attachment, including induced TCP translation.
    The disabled path is exactly desired_payload @ inverse(T_tcp_payload).
    """
    if type(enabled) is not bool:
        raise ValueError("Alignment damping requires an explicit boolean")
    parameters = np.asarray([fine_angle_deg, fine_gain, xy_tolerance_m, z_tolerance_m])
    if (not np.isfinite(parameters).all() or fine_angle_deg <= 0
            or not 0 < fine_gain <= 1 or xy_tolerance_m < 0 or z_tolerance_m < 0):
        raise ValueError("Invalid finite alignment damping/deadband parameters")
    tcp, measured, desired = map(_rigid_pose,
                                 (tcp_pose, measured_payload_pose, desired_payload_pose))
    relation = np.linalg.inv(tcp) @ measured
    if np.linalg.norm(relation[:3, 3]) > 0.050:
        raise RuntimeError("Observed suction-to-carton offset exceeds 50mm")
    angular_residual = Rotation.from_matrix(measured[:3, :3].T @ desired[:3, :3]).as_rotvec()
    angle_deg = float(np.rad2deg(np.linalg.norm(angular_residual)))
    xy_error = float(np.linalg.norm(measured[:2, 3] - desired[:2, 3]))
    z_error = float(abs(measured[2, 3] - desired[2, 3]))
    gain = float(fine_gain) if enabled and angle_deg <= fine_angle_deg else 1.0
    keep_xy = bool(enabled and xy_error <= xy_tolerance_m)
    z_within_tolerance = bool(z_error <= z_tolerance_m)
    target = desired.copy()
    if enabled:
        if gain != 1.0:
            target[:3, :3] = measured[:3, :3] @ Rotation.from_rotvec(gain * angular_residual).as_matrix()
        if keep_xy:
            target[:2, 3] = measured[:2, 3]
    command = target @ np.linalg.inv(relation)
    evidence = {
        "controller": "fine_rotation_damping_fixed_desired_height_v2" if enabled else "full_pose_correction",
        "enabled": enabled,
        "original_observed_orientation_error_deg": angle_deg,
        "original_observed_xy_error_m": xy_error,
        "original_observed_z_error_m": z_error,
        "rotation_gain": gain,
        "fine_rotation_limit_deg": float(fine_angle_deg),
        "preserved_observed_payload_xy": keep_xy,
        "preserved_observed_payload_z": False,
        "observed_payload_z_within_tolerance": z_within_tolerance,
        "height_anchor": "desired_payload_pose_z",
        "desired_payload_pose": desired.tolist(),
        "measured_tcp_to_payload_pose": relation.tolist(),
        "commanded_tcp_pose": command.tolist(),
        "translation_deadband_xy_m": float(xy_tolerance_m),
        "z_diagnostic_tolerance_m": float(z_tolerance_m),
        "commanded_payload_rotation_step_deg": angle_deg * gain,
        "correction_target_payload_pose": target.tolist(),
        "rotation_pivot": "same_measured_TCP_attachment_with_fixed_desired_height",
        "acceptance_target_unchanged": True,
        "requires_fresh_observed_acceptance_after_motion": True,
        "scope": "Command construction only; not an acceptance decision or collision certificate",
    }
    return command, relation, evidence
