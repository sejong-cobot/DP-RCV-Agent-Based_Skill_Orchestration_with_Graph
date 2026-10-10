"""Analytic feedforward for the existing, hash-checked compact position stream.

This module neither changes timing nor dispatches commands. A future controller
may pair the returned nominal velocity with its gravity-biased position target.
Every settling/hold/abort command must then explicitly set velocity targets to
zero: an omitted velocity target in Isaac keeps the previous target active.

Acceleration and jerk are command derivatives, not measured robot motion or
new safety limits. The inverse cubic warp is C2; at an internal knot its jerk
uses SciPy's right-hand piece, matching evaluation of that existing time law.
"""

import numpy as np
from compact_spline import decode_compact_spline
from spline_motion import (
    _evaluate,
    _smooth_cruise_progress,
    _smooth_cruise_velocity,
    _speed_zone_timewarp,
)


def decode_compact_spline_kinematics(packet):
    """Return exact positions and analytic rad/s, rad/s², rad/s³ at 240 Hz.

    Position bytes are returned by the existing decoder, including its original
    endpoint overrides and both hash checks. An override differing from the
    spatial curve by more than 1e-9 rad is rejected: a discontinuous endpoint
    cannot be represented by these continuous derivatives. The tolerance only
    accommodates floating-point cancellation of the fitted spatial polynomial.

    Keys are ``positions``, ``joint_velocities``, ``joint_accelerations`` and
    ``joint_jerks``. Each value is a finite float64 array of shape (N, 6).
    The start and end velocity, acceleration and jerk are exactly zero.
    """
    positions = decode_compact_spline(packet)
    coefficients = np.asarray(packet["spatial_coefficients"], dtype=float)
    polynomial_endpoints = _evaluate(coefficients, np.array([0.0, 1.0]))
    if np.max(np.abs(polynomial_endpoints - positions[[0, -1]])) > 1e-9:
        raise ValueError("Compact endpoint override is discontinuous with its spatial curve")

    duration = float(packet["duration_seconds"])
    ramp = float(packet["velocity_ramp_fraction"])
    t = np.linspace(0.0, 1.0, len(positions))
    w = _smooth_cruise_progress(t, ramp)
    w1 = _smooth_cruise_velocity(t, ramp)
    x = np.minimum(np.minimum(t, 1.0 - t) / ramp, 1.0)
    w2 = 30.0 * x**2 * (1.0 - x) ** 2 * np.where(t <= 0.5, 1.0, -1.0) / (ramp * (1.0 - ramp))
    w3 = 60.0 * x * (1.0 - x) * (1.0 - 2.0 * x) / (ramp**2 * (1.0 - ramp))

    if packet["speed_zones"] is None:
        u, u1, u2, u3 = w, w1, w2, w3
    else:
        warp, _, _ = _speed_zone_timewarp(
            coefficients, packet["speed_zones"], float(packet["cartesian_distance_m"])
        )
        u = warp(w)
        warp1, warp2, warp3 = (warp(w, order) for order in (1, 2, 3))
        u1 = warp1 * w1
        u2 = warp2 * w1**2 + warp1 * w2
        u3 = warp3 * w1**3 + 3.0 * warp2 * w1 * w2 + warp1 * w3
    u[0], u[-1] = 0.0, 1.0
    q1, q2, q3 = (_evaluate(coefficients, u, order) for order in (1, 2, 3))
    result = {
        "positions": positions,
        "joint_velocities": q1 * u1[:, None] / duration,
        "joint_accelerations": (q2 * u1[:, None] ** 2 + q1 * u2[:, None]) / duration**2,
        "joint_jerks": (q3 * u1[:, None] ** 3 + 3.0 * q2 * (u1 * u2)[:, None] + q1 * u3[:, None])
        / duration**3,
    }
    for name in ("joint_velocities", "joint_accelerations", "joint_jerks"):
        if not np.isfinite(result[name]).all():
            raise ValueError("Nonfinite compact spline derivatives")
        # The outer quintic velocity ramp has exact zero v/a/j at both ends.
        result[name][[0, -1]] = 0.0
    return result
