"""Fixed-window, post-policy physical settling audit; no simulator dependencies.

The caller records all commissioned bodies after every physics tick for exactly two
seconds. The first second allows settling; every sample in the second second
must satisfy the existing speed threshold and the displacement threshold.
This evaluator's inputs and results must never be supplied to the policy.
"""

import math
from collections.abc import Mapping
from numbers import Integral

SAMPLE_RATE_HZ = 240
SETTLING_SAMPLES = 240
VERIFICATION_SAMPLES = 240
REQUIRED_SAMPLES = SETTLING_SAMPLES + VERIFICATION_SAMPLES
MAX_SPEED_M_S = 0.050
MAX_DRIFT_M = 0.005
EXPECTED_IDS = tuple((station, index) for station in range(3) for index in range(16))


def evaluate_settling(series, expected_ids=EXPECTED_IDS):
    """Assess ``[{time_s, bodies: [{station, index, position, speed_m_s}, ...]}, ...]``.

    Time is relative to the recording start: 1/240, 2/240, ..., 480/240 seconds.
    Extra, absent, duplicated, reordered or nonuniform samples fail the audit.
    Drift is the greatest Euclidean displacement from each body's first
    verification sample, at 241/240 seconds. No quieter frame is selected.
    Imported source layouts supply their commissioned IDs; legacy runs default
    to three complete 16-carton source pallets.
    """
    try:
        expected_ids = tuple(tuple(identity) for identity in expected_ids)
        if not expected_ids or any(
            len(identity) != 2 or not all(
                isinstance(value, Integral) and not isinstance(value, bool) and value >= 0
                for value in identity)
            for identity in expected_ids
        ) or len(set(expected_ids)) != len(expected_ids):
            raise ValueError("invalid IDs")
    except (TypeError, ValueError) as exc:
        raise ValueError("expected_ids must contain nonempty, unique nonnegative integer pairs") from exc
    expected_set = set(expected_ids)
    series = list(series)
    checks = {
        "sample_count": len(series) == REQUIRED_SAMPLES,
        "uniform_time_grid": True,
        "all_expected_bodies": True,
        "finite_states": True,
        "verification_sample_count": len(series) - SETTLING_SAMPLES == VERIFICATION_SAMPLES,
        "speed": True,
        "drift": True,
    }
    errors = []
    error_count = 0

    def fail(check, message):
        nonlocal error_count
        checks[check] = False
        error_count += 1
        if len(errors) < 50:
            errors.append(message)

    if not checks["sample_count"]:
        fail("sample_count", f"Expected exactly {REQUIRED_SAMPLES} snapshots; got {len(series)}")
    metrics = {
        identity: {
            "station": identity[0],
            "index": identity[1],
            "verified_samples": 0,
            "max_speed_m_s": None,
            "max_drift_m": None,
            "speed_exceedances": 0,
            "drift_exceedances": 0,
        }
        for identity in expected_ids
    }
    references = {}
    for ordinal, sample in enumerate(series, start=1):
        if not isinstance(sample, Mapping):
            fail("uniform_time_grid", f"Snapshot {ordinal} is not a mapping")
            fail("all_expected_bodies", f"Snapshot {ordinal} has no body collection")
            continue
        try:
            timestamp = float(sample["time_s"])
            valid_time = math.isfinite(timestamp) and math.isclose(
                timestamp, ordinal / SAMPLE_RATE_HZ, rel_tol=0, abs_tol=1e-8
            )
        except (KeyError, TypeError, ValueError, OverflowError):
            valid_time = False
        if not valid_time:
            fail("uniform_time_grid", f"Snapshot {ordinal} is not on the fixed 240 Hz time grid")
        bodies = sample.get("bodies")
        if not isinstance(bodies, (list, tuple)):
            fail("all_expected_bodies", f"Snapshot {ordinal} has no body list")
            continue
        seen = set()
        for body in bodies:
            if not isinstance(body, Mapping) or not all(
                isinstance(body.get(key), Integral) and not isinstance(body.get(key), bool)
                for key in ("station", "index")
            ):
                fail("all_expected_bodies", f"Snapshot {ordinal} has an invalid body ID")
                continue
            identity = (int(body["station"]), int(body["index"]))
            if identity not in metrics or identity in seen:
                fail(
                    "all_expected_bodies",
                    f"Snapshot {ordinal} has unexpected/duplicate ID {identity}",
                )
                continue
            seen.add(identity)
            try:
                position = tuple(float(value) for value in body["position"])
                speed = float(body["speed_m_s"])
                valid_state = (
                    len(position) == 3
                    and all(math.isfinite(value) for value in position)
                    and math.isfinite(speed)
                    and speed >= 0
                )
            except (KeyError, TypeError, ValueError, OverflowError):
                valid_state = False
            if not valid_state:
                fail(
                    "finite_states", f"Snapshot {ordinal} has invalid position/speed for {identity}"
                )
                continue
            if not SETTLING_SAMPLES < ordinal <= REQUIRED_SAMPLES:
                continue
            metric = metrics[identity]
            metric["verified_samples"] += 1
            references.setdefault(identity, position)
            drift = math.dist(position, references[identity])
            metric["max_speed_m_s"] = max(metric["max_speed_m_s"] or 0.0, speed)
            metric["max_drift_m"] = max(metric["max_drift_m"] or 0.0, drift)
            if speed > MAX_SPEED_M_S:
                metric["speed_exceedances"] += 1
                fail(
                    "speed",
                    f"Snapshot {ordinal}, {identity}: speed {speed:.9g} exceeds {MAX_SPEED_M_S}",
                )
            if drift > MAX_DRIFT_M:
                metric["drift_exceedances"] += 1
                fail(
                    "drift",
                    f"Snapshot {ordinal}, {identity}: drift {drift:.9g} exceeds {MAX_DRIFT_M}",
                )
        if seen != expected_set:
            fail(
                "all_expected_bodies", f"Snapshot {ordinal} does not contain all {len(expected_ids)} unique body IDs"
            )
    for identity, metric in metrics.items():
        if metric["verified_samples"] != VERIFICATION_SAMPLES:
            fail(
                "verification_sample_count", f"Body {identity} lacks 240 valid verification samples"
            )
    speed_maxima = [
        item["max_speed_m_s"] for item in metrics.values() if item["max_speed_m_s"] is not None
    ]
    drift_maxima = [
        item["max_drift_m"] for item in metrics.values() if item["max_drift_m"] is not None
    ]
    return {
        "passed": all(checks.values()),
        "protocol": {
            "scope": "Offline post-policy audit; never supplied to the policy",
            "recording_seconds": 2.0,
            "settling_seconds": 1.0,
            "verification_interval_s": [1.0, 2.0],
            "verification_interval_left_open": True,
            "sample_rate_hz": SAMPLE_RATE_HZ,
            "required_samples": REQUIRED_SAMPLES,
            "required_verification_samples": VERIFICATION_SAMPLES,
            "expected_body_count": len(expected_ids),
            "max_speed_m_s": MAX_SPEED_M_S,
            "max_drift_m": MAX_DRIFT_M,
            "drift_reference_time_s": (SETTLING_SAMPLES + 1) / SAMPLE_RATE_HZ,
        },
        "checks": checks,
        "samples": len(series),
        "verification_samples": max(0, min(len(series), REQUIRED_SAMPLES) - SETTLING_SAMPLES),
        "max_speed_m_s": max(speed_maxima, default=None),
        "max_drift_m": max(drift_maxima, default=None),
        "bodies": list(metrics.values()),
        "error_count": error_count,
        "errors": errors,
    }
