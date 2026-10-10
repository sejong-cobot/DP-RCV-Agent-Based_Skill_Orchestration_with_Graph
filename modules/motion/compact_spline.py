"""One compact leg command; the controller reconstructs its checked 240 Hz path.

Only spatial coefficients, endpoint overrides and scalar time-law parameters
cross the boundary. A complete decoded float64 command hash must match the
planner's already checked dense stream before the controller can execute it.
This changes transport representation, not IK, the physical update rate or RPC
count (the dense implementation also uses one request per leg).
"""

import hashlib

import numpy as np
from spline_motion import PHYSICS_HZ, _evaluate, _smooth_cruise_progress, _speed_zone_timewarp

KIND = "compact_spline_v1"
MAX_DURATION_SECONDS = 600.0


def _digest(value):
    return hashlib.sha256(np.ascontiguousarray(value, dtype="<f8").tobytes()).hexdigest()


def encode_compact_spline(plan):
    positions = np.asarray(plan["positions"], dtype=np.float64)
    evidence = plan["spline_evidence"]
    zones = evidence.get("speed_zones")
    packet = {
        "kind": KIND,
        "physics_hz": PHYSICS_HZ,
        "sample_count": len(positions),
        "duration_seconds": evidence["duration_seconds"],
        "velocity_ramp_fraction": evidence["velocity_ramp_fraction"],
        "spatial_coefficients": np.asarray(plan["spatial_coefficients"], float).tolist(),
        "start_q": positions[0].tolist(),
        "end_q": positions[-1].tolist(),
        "speed_zones": zones,
        "cartesian_distance_m": float(
            np.linalg.norm(np.asarray(plan["goal"]) - plan["start_position"])
        ),
        "timewarp_coefficients_sha256": _digest(plan["timewarp_coefficients"]),
        "positions_sha256": _digest(positions),
        "semantics": "Reconstruct the complete already checked command stream and verify its hash before dispatch",
    }
    # Validate the encoder boundary too; no packet may describe different
    # samples than the stream the caller has just checked for collisions.
    decode_compact_spline(packet)
    return packet


def decode_compact_spline(packet):
    if not isinstance(packet, dict) or packet.get("kind") != KIND:
        raise ValueError("Unknown compact spline command")
    try:
        count = packet["sample_count"]
        duration = float(packet["duration_seconds"])
        ramp = float(packet["velocity_ramp_fraction"])
        distance = float(packet["cartesian_distance_m"])
        coefficients = np.asarray(packet["spatial_coefficients"], float)
        start, end = np.asarray(packet["start_q"], float), np.asarray(packet["end_q"], float)
        zones = packet["speed_zones"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Malformed compact spline parameters") from exc
    if (
        isinstance(count, bool)
        or not isinstance(count, int)
        or count < 3
        or count > int(MAX_DURATION_SECONDS * PHYSICS_HZ) + 1
        or packet.get("physics_hz") != PHYSICS_HZ
        or not np.isfinite([duration, ramp, distance]).all()
        or not 0 < duration <= MAX_DURATION_SECONDS
        or not 0 < ramp <= 0.5
        or distance < 0
        or abs(duration - (count - 1) / PHYSICS_HZ) > 1e-12
        or coefficients.shape not in ((6, 6), (10, 6))
        or start.shape != (6,)
        or end.shape != (6,)
        or not np.isfinite(np.r_[coefficients.ravel(), start, end]).all()
    ):
        raise ValueError("Invalid compact spline sample/time/curve bounds")
    warp = None
    warp_coefficients = np.empty((4, 0))
    if zones is not None:
        try:
            ends = np.asarray([zone["end_fraction"] for zone in zones], float)
            caps = np.asarray([zone["speed_m_s"] for zone in zones], float)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Malformed compact speed zones") from exc
        if (
            not 1 <= len(ends) <= 32
            or not np.isfinite(np.r_[ends, caps]).all()
            or ends[0] <= 0
            or ends[-1] != 1.0
            or np.any(np.diff(ends) <= 0)
            or np.any(caps <= 0)
        ):
            raise ValueError("Invalid compact speed zones")
        warp, _, arrays = _speed_zone_timewarp(coefficients, zones, distance)
        warp_coefficients = arrays["timewarp_coefficients"]
    if _digest(warp_coefficients) != packet.get("timewarp_coefficients_sha256"):
        raise ValueError("Reconstructed compact timewarp hash differs")
    t = np.linspace(0.0, 1.0, count)
    progress = _smooth_cruise_progress(t, ramp)
    if warp is not None:
        progress = warp(progress)
    progress[0], progress[-1] = 0.0, 1.0
    if not np.isfinite(progress).all() or np.any(np.diff(progress) <= 0):
        raise ValueError("Compact progress is not finite and monotone")
    positions = _evaluate(coefficients, progress)
    positions[0], positions[-1] = start, end
    if not np.isfinite(positions).all() or _digest(positions) != packet.get("positions_sha256"):
        raise ValueError("Reconstructed compact command stream hash differs")
    return positions
