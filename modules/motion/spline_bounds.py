"""Signed continuous interval bounds for the same one-IK spatial joint curve.

Bernstein convex hulls enclose every polynomial value in each progress cell.
Signed interval chain rules retain local cancellation and apply ramp derivatives
at the corresponding times, instead of multiplying unrelated global maxima.
No speed, acceleration, jerk, path, or contact limit is changed here.
"""

from functools import lru_cache
from math import comb, factorial

import numpy as np


def polynomial_interval_bounds(coefficients, lower, upper, derivative=0):
    coefficients = np.asarray(coefficients, float)
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    if (
        coefficients.ndim != 2
        or coefficients.shape[1] != 6
        or len(coefficients) < 1
        or lower.ndim != 1
        or lower.shape != upper.shape
        or not np.isfinite(np.r_[coefficients.ravel(), lower, upper]).all()
        or np.any(lower > upper)
        or np.any(lower < -1e-12)
        or np.any(upper > 1 + 1e-12)
        or not isinstance(derivative, int)
        or derivative < 0
    ):
        raise ValueError("Invalid polynomial interval enclosure")
    polynomial = np.polynomial.polynomial.polyder(coefficients, derivative, axis=0)
    degree = len(polynomial) - 1
    local = []
    for k in range(degree + 1):
        values = np.polynomial.polynomial.polyval(
            lower, np.polynomial.polynomial.polyder(polynomial, k, axis=0)
        ).T
        local.append(values * ((upper - lower) ** k / factorial(k))[:, None])
    bernstein = np.asarray(
        [
            sum(local[k] * comb(i, k) / comb(degree, k) for k in range(i + 1))
            for i in range(degree + 1)
        ]
    )
    # Floating-point cushion scales with source-polynomial operation magnitude;
    # unlike an arbitrary fixed epsilon this covers large cancelling controls.
    cushion = 128 * np.finfo(float).eps * (1 + np.abs(polynomial).sum(axis=0))
    return bernstein.min(axis=0) - cushion, bernstein.max(axis=0) + cushion


def _multiply(a, b):
    products = np.asarray([a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]])
    return products.min(axis=0), products.max(axis=0)


def _add(*values):
    return sum(value[0] for value in values), sum(value[1] for value in values)


def _scale(value, factor):
    return value[0] * factor, value[1] * factor


def _chain(q, u):
    q1, q2, q3 = q
    u1, u2, u3 = u
    square, cube = _multiply(u1, u1), _multiply(_multiply(u1, u1), u1)
    return (
        _multiply(q1, u1),
        _add(_multiply(q2, square), _multiply(q1, u2)),
        _add(_multiply(q3, cube), _scale(_multiply(_multiply(q2, u1), u2), 3), _multiply(q1, u3)),
    )


def prepare_progress_bounds(coefficients, timewarp=None):
    if timewarp is None:
        u = w = np.linspace(0.0, 1.0, 1025)
        q = [polynomial_interval_bounds(coefficients, u[:-1], u[1:], d) for d in (1, 2, 3)]
    else:
        w = np.asarray(timewarp.x, float)
        c = np.asarray(timewarp.c, float)
        if (
            c.shape != (4, len(w) - 1)
            or not np.isfinite(np.r_[w, c.ravel()]).all()
            or np.any(np.diff(w) <= 0)
            or w[0] != 0.0
            or w[-1] != 1.0
        ):
            raise ValueError("Invalid C2 inverse timewarp")
        u = np.clip(timewarp(w), 0.0, 1.0)
        q = [polynomial_interval_bounds(coefficients, u[:-1], u[1:], d) for d in (1, 2, 3)]
        h = np.diff(w)
        # Bernstein coefficients of U', U'', U''' on each local cubic piece.
        first = np.array([c[2], c[2] + c[1] * h, c[2] + 2 * c[1] * h + 3 * c[0] * h * h])
        second = np.array([2 * c[1], 2 * c[1] + 6 * c[0] * h])
        third = (6 * c[0])[None]
        bounds = []
        for values in (first, second, third):
            cushion = 128 * np.finfo(float).eps * (1 + np.abs(values).max(axis=0))
            bounds.append(
                ((values.min(axis=0) - cushion)[:, None], (values.max(axis=0) + cushion)[:, None])
            )
        q = _chain(q, bounds)
    return {
        "w_edges": w,
        "derivatives_w": q,
        "method": "signed_Bernstein_progress_intervals_and_correlated_ramp_chain_v1",
        "interval_count": len(w) - 1,
    }


def _progress(t, ramp):
    distance = np.minimum(t, 1 - t)
    x = np.minimum(distance / ramp, 1.0)
    rising = ramp * (2.5 * x**4 - 3 * x**5 + x**6) / (1 - ramp)
    first = np.where(distance < ramp, rising, (distance - ramp / 2) / (1 - ramp))
    return np.where(t <= 0.5, first, 1 - first)


def _inverse_progress(w, ramp):
    return _cached_inverse_progress(np.ascontiguousarray(w, dtype="<f8").tobytes(), float(ramp))


@lru_cache(maxsize=64)
def _cached_inverse_progress(encoded_knots, ramp):
    w = np.frombuffer(encoded_knots, dtype="<f8")
    lower, upper = np.zeros_like(w), np.ones_like(w)
    # Enclose floating evaluation error before inverse mapping: a flat ramp
    # endpoint can magnify a tiny progress error into a larger time error.
    # Retain a bracket whenever floating arithmetic cannot distinguish sides.
    evaluation_guard = 256 * np.finfo(float).eps
    for _ in range(52):
        middle = (lower + upper) / 2
        value = _progress(middle, ramp)
        lower = np.where(value < w - evaluation_guard, middle, lower)
        upper = np.where(value > w + evaluation_guard, middle, upper)
    lower[0] = upper[0] = 0.0
    lower[-1] = upper[-1] = 1.0
    lower.flags.writeable = upper.flags.writeable = False
    return lower, upper


def _ramp_derivative(t, ramp, order):
    x = np.clip(np.minimum(t, 1 - t) / ramp, 0.0, 1.0)
    if order == 1:
        return x**3 * (10 - 15 * x + 6 * x * x) / (1 - ramp)
    if order == 2:
        sign = np.where(t <= 0.5, 1.0, -1.0)
        return sign * 30 * x * x * (1 - x) ** 2 / (ramp * (1 - ramp))
    return 60 * x * (1 - 3 * x + 2 * x * x) / (ramp * ramp * (1 - ramp))


def _ramp_bounds(lower, upper, ramp, order):
    critical = [0.0, ramp, 0.5, 1 - ramp, 1.0]
    if order == 2:
        critical += [ramp / 2, 1 - ramp / 2]
    if order == 3:
        x = np.array([(3 - np.sqrt(3)) / 6, (3 + np.sqrt(3)) / 6])
        critical += (ramp * x).tolist() + (1 - ramp * x).tolist()
    values = np.array([_ramp_derivative(lower, ramp, order), _ramp_derivative(upper, ramp, order)])
    lo, hi = values.min(axis=0), values.max(axis=0)
    for t in critical:
        included = (lower <= t) & (upper >= t)
        value = _ramp_derivative(np.asarray(t), ramp, order)
        lo = np.where(included, np.minimum(lo, value), lo)
        hi = np.where(included, np.maximum(hi, value), hi)
    cushion = 256 * np.finfo(float).eps * (1 + np.maximum(abs(lo), abs(hi)))
    return (lo - cushion)[:, None], (hi + cushion)[:, None]


def continuous_joint_bounds(prepared, ramp):
    if not np.isscalar(ramp) or not np.isfinite(ramp) or not 0 < ramp <= 0.5:
        raise ValueError("Invalid cruise ramp fraction")
    time_lower, time_upper = _inverse_progress(prepared["w_edges"], ramp)
    lower, upper = time_lower[:-1], time_upper[1:]
    ramp_bounds = [_ramp_bounds(lower, upper, ramp, d) for d in (1, 2, 3)]
    result = _chain(prepared["derivatives_w"], ramp_bounds)
    return tuple(np.maximum(abs(lo), abs(hi)).max(axis=0) for lo, hi in result)
