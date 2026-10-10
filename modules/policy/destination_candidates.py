"""Bounded destination alternatives on one unchanged sensor observation.

Callbacks may build/check plans and record evidence, but must never observe or
dispatch motion. This helper has no motion, sensor, perception or simulator API.
Every candidate still needs its own complete clearance and nominal path checks;
nearby keys never share an IK verdict. Runtime checks remain the caller's job.
"""

from copy import deepcopy
from math import isfinite
from numbers import Real


class PreflightBoundaryError(RuntimeError):
    """A callback changed the no-motion boundary or supplied invalid proof."""


class PreflightAlternativesExhausted(RuntimeError):
    """The computation bound was reached; this is not a sensor retry request."""

    def __init__(self, last_error, evidence):
        super().__init__("Destination preflight alternatives exhausted before motion")
        self.last_error = last_error
        self.evidence = evidence


class ObservedCandidatesExhausted(RuntimeError):
    """Supported candidates failed preflight before the remaining search emptied."""

    def __init__(self, last_error, evidence):
        first = evidence["rejections"][0]
        super().__init__("Observed destination candidates exhausted after preflight rejection; "
                         f"first failure: {first['failed_leg']} ({first['cause_type']})")
        self.last_error = last_error
        self.evidence = evidence


SENSOR_REJECTION_LEGS = frozenset(("placement_clearance", "inspection_clearance"))


def refresh_observation_exclusions(excluded, records, *, previous_timestamp, fresh_timestamp):
    """Invalidate only sensor rejections proven against an older observation.

    A failed primary IK branch can be followed by an accepted equivalent branch
    and then a sensor rejection for the same candidate. Its latest rejection is
    therefore authoritative. Kinematic and unattributed exclusions survive.
    """
    keys = tuple(dict.fromkeys(_key(key) for key in excluded))
    latest = {_key(record["candidate_key"]): record for record in records}
    valid_time = all(isinstance(value, Real) and not isinstance(value, bool)
                     and isfinite(value) for value in (previous_timestamp, fresh_timestamp))
    fresh = valid_time and fresh_timestamp > previous_timestamp
    removed, retained = [], []
    for key in keys:
        proof = latest.get(key, {})
        timestamp = proof.get("timestamp_s")
        known_time = isinstance(timestamp, Real) and not isinstance(timestamp, bool) and isfinite(timestamp)
        zero_dispatch = (proof.get("phase_at_start") == "before_motion"
                         and type(proof.get("dispatch_count_delta")) is int
                         and proof["dispatch_count_delta"] == 0
                         and type(proof.get("dispatch_count_at_start")) is int
                         and proof["dispatch_count_at_start"] == proof.get("dispatch_count_at_failure"))
        invalidate = (fresh and known_time and timestamp <= previous_timestamp
                      and timestamp < fresh_timestamp and zero_dispatch
                      and proof.get("failed_leg") in SENSOR_REJECTION_LEGS)
        (removed if invalidate else retained).append(list(key))
    return {"previous_timestamp_s": previous_timestamp, "fresh_timestamp_s": fresh_timestamp,
            "fresh_observation": bool(fresh), "invalidated_sensor_keys": removed,
            "retained_keys": retained}


def _key(value):
    try:
        key = tuple(value)
    except TypeError as exc:
        raise PreflightBoundaryError("Invalid exact destination key") from exc
    if len(key) != 4 or any(
        isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) for v in key
    ):
        raise PreflightBoundaryError("Invalid exact destination key")
    return key


def _boundary(read_boundary):
    state = deepcopy(read_boundary())
    if not isinstance(state, dict):
        raise PreflightBoundaryError("Preflight requires an explicit motion/observation boundary")
    count, observation = state.get("dispatch_count"), state.get("observation_id")
    valid_observation = (
        isinstance(observation, str) and bool(observation)
        or isinstance(observation, Real) and not isinstance(observation, bool)
        and isfinite(observation)
    )
    if (state.get("phase") != "before_motion" or type(count) is not int or count < 0
            or not valid_observation):
        raise PreflightBoundaryError("Preflight requires unchanged observation before motion")
    return state


def choose_preflight_candidate(
    plan_candidate, build_and_check, *, preflight_error_type, read_boundary,
    excluded=(), max_candidates=8, candidate_exhaustion_type=None,
):
    """Return the first individually checked candidate and its prepared path.

    ``plan_candidate(excluded_keys)`` receives immutable exact keys and returns
    a mapping containing ``key``. It must use a captured, fixed observation.
    ``build_and_check(candidate)`` performs all clearance and complete nominal
    transit/inspection IK checks, returning prepared data only on success.

    Only ``preflight_error_type`` with matching zero-dispatch evidence permits
    an alternative. All other exceptions propagate immediately. The boundary
    callback returns ``phase``, monotonic ``dispatch_count`` and a scalar
    ``observation_id`` identifying that same observation; they must stay fixed.
    Successful and exhausted outcomes retain every rejection for the caller's
    audit log. Computation-bound exhaustion must abort. A specifically typed
    observed-support exhaustion preserves earlier preflight causes separately.
    """
    if type(max_candidates) is not int or max_candidates < 1:
        raise ValueError("Destination preflight bound must be a positive integer")
    if (not isinstance(preflight_error_type, type)
            or not issubclass(preflight_error_type, RuntimeError)
            or preflight_error_type is RuntimeError):
        raise ValueError("Preflight retry requires a specific typed candidate failure")
    if candidate_exhaustion_type is not None and (
            not isinstance(candidate_exhaustion_type, type)
            or not issubclass(candidate_exhaustion_type, RuntimeError)
            or candidate_exhaustion_type is RuntimeError):
        raise ValueError("Candidate exhaustion requires a specific typed support failure")
    start = _boundary(read_boundary)
    excluded_keys = tuple(dict.fromkeys(_key(key) for key in excluded))
    rejections = []
    last_error = None
    support_errors = () if candidate_exhaustion_type is None else (candidate_exhaustion_type,)

    def unchanged():
        if _boundary(read_boundary) != start:
            raise PreflightBoundaryError("Motion or observation changed during destination preflight")

    for _ in range(max_candidates):
        unchanged()
        try:
            try:
                candidate = plan_candidate(excluded_keys)
            finally:
                unchanged()
        except support_errors as exc:
            if not rejections:
                raise
            raise ObservedCandidatesExhausted(last_error, {
                "kind": "supported_candidates_rejected_by_preflight",
                "first_rejection": rejections[0], "rejections": rejections,
                "candidate_exhaustion": {"error_type": type(exc).__name__, "error": str(exc),
                                         "details": deepcopy(getattr(exc, "evidence", None))},
                "excluded_keys": [list(k) for k in excluded_keys], "boundary": start,
                "max_candidates": max_candidates, "checked_candidates": len(rejections),
            }) from exc
        key = _key(candidate["key"])
        if key in excluded_keys:
            raise PreflightBoundaryError("Planner returned an already excluded destination key")
        try:
            try:
                prepared = build_and_check(candidate)
            finally:
                unchanged()
                if _key(candidate["key"]) != key:
                    raise PreflightBoundaryError("Destination key changed while checking its path")
        except preflight_error_type as exc:
            proof = deepcopy(getattr(exc, "evidence", None))
            count = start["dispatch_count"]
            if (not isinstance(proof, dict)
                    or _key(proof.get("candidate_key")) != key
                    or proof.get("failed_leg") not in (
                        "transit", "inspection", "placement_clearance", "inspection_clearance",
                        "destination_release", "empty_retract", "empty_home",
                    )
                    or proof.get("phase_at_start") != "before_motion"
                    or any(type(proof.get(name)) is not int for name in (
                        "dispatch_count_at_start", "dispatch_count_at_failure", "dispatch_count_delta"))
                    or proof["dispatch_count_at_start"] != count
                    or proof["dispatch_count_at_failure"] != count
                    or proof["dispatch_count_delta"] != 0):
                raise PreflightBoundaryError("Invalid zero-motion destination preflight proof") from exc
            rejections.append({**proof, "candidate_key": list(key), "error": str(exc),
                               "cause_type": proof.get("cause_type", type(exc).__name__)})
            excluded_keys += (key,)
            last_error = exc
            continue
        return {"candidate": candidate, "prepared": prepared,
                "rejections": rejections, "excluded_keys": [list(k) for k in excluded_keys],
                "boundary": start}

    raise PreflightAlternativesExhausted(last_error, {
        "max_candidates": max_candidates, "first_rejection": rejections[0], "rejections": rejections,
        "excluded_keys": [list(k) for k in excluded_keys], "boundary": start,
    }) from last_error
