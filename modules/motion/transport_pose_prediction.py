"""Source-perception and seal-encoder prediction; never an in-hand observation."""

import copy

import numpy as np


def _rigid(value):
    pose = np.asarray(value, dtype=float)
    if (
        pose.shape != (4, 4)
        or not np.isfinite(pose).all()
        or not np.allclose(pose[3], [0.0, 0.0, 0.0, 1.0], atol=1e-9, rtol=0)
        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6, rtol=0)
        or not np.isclose(np.linalg.det(pose[:3, :3]), 1.0, atol=1e-6, rtol=0)
    ):
        raise ValueError("Source prediction requires finite rigid 4x4 transforms")
    return pose.copy()


def source_seal_joint_positions(sealed):
    if not isinstance(sealed, dict) or sealed.get("accepted") is not True:
        raise ValueError("Source prediction requires an accepted sealed relation")
    if sealed.get("pose_backend") not in ("foundationpose", "foundationpose+rgbd_refinement"):
        raise ValueError("Source prediction requires an accepted source FoundationPose observation")
    q = np.asarray(sealed.get("seal_joint_positions"), dtype=float)
    timestamp = sealed.get("timestamp_s")
    if (
        q.shape != (6,)
        or not np.isfinite(q).all()
        or not isinstance(timestamp, (int, float))
        or isinstance(timestamp, bool)
        or not np.isfinite(timestamp)
    ):
        raise ValueError("Source prediction requires finite seal encoders and timestamp")
    return q.copy()


def validate_source_seal(sealed, seal_tcp_pose, accepted_source_pose, active_relation):
    source_seal_joint_positions(sealed)
    seal_tcp, source, original, relation, active = map(
        _rigid,
        (
            seal_tcp_pose,
            accepted_source_pose,
            sealed.get("accepted_top_pose"),
            sealed.get("tcp_to_top"),
            active_relation,
        ),
    )
    if (
        np.linalg.norm(relation[:3, 3]) >= 0.05
        or not np.allclose(original, source, atol=1e-8, rtol=0)
        or not np.allclose(active, relation, atol=1e-8, rtol=0)
        or not np.allclose(seal_tcp @ relation, original, atol=1e-8, rtol=0)
    ):
        raise ValueError(
            "Source prediction seal relation differs from accepted source pose/encoders"
        )
    return relation


def predict_release(sealed, relation, current_tcp_pose, planned_final_tcp_pose, release_top_z):
    source_seal_joint_positions(sealed)
    attachment, current, planned = map(_rigid, (relation, current_tcp_pose, planned_final_tcp_pose))
    if not np.isfinite(release_top_z):
        raise ValueError("Source prediction requires finite release support height")
    if not np.allclose(attachment, _rigid(sealed.get("tcp_to_top")), atol=1e-8, rtol=0):
        raise ValueError("Source prediction attachment changed after validation")
    predicted = current @ attachment
    desired = planned @ attachment
    desired[2, 3] = float(release_top_z)
    release = desired @ np.linalg.inv(attachment)
    event = {
        "method": "source_foundationpose_and_seal_encoders_rigid_attachment_prediction_v1",
        "pose_observed_in_hand": False,
        "rigid_grasp_assumption": True,
        "source_seal_relation": copy.deepcopy(sealed),
        "encoder_tcp_pose": current.tolist(),
        "planned_final_tcp_pose": planned.tolist(),
        "predicted_payload_pose": predicted.tolist(),
        "desired_release_payload_pose": desired.tolist(),
        "release_tcp_pose": release.tolist(),
        "held_visual_corrections": 0,
        "scope": "Predicted rigid attachment from source FoundationPose and seal encoders; "
        "not an observed held-pose acceptance. Post-placement verification remains required.",
    }
    return release, desired, event
