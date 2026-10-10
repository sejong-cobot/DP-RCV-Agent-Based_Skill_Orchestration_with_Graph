"""Error responses must not disclose the simulator's private diagnostics."""

ADAPTER_ERROR = "Command aborted; see adapter-side diagnostic log"


def adapter_error_response(_exc: BaseException) -> dict:
    """Keep exception text/type, stage paths, contacts and state in the parent."""
    return {"ok": False, "error": ADAPTER_ERROR}


def execute_guarded_trajectory(points, command, step, vacuum_feedback, *, require_vacuum=False):
    """Stop submitting joint targets on the first sampled seal loss."""
    if type(require_vacuum) is not bool:
        raise ValueError("require_vacuum must be a boolean")
    executed = 0
    for point in points:
        if require_vacuum and not vacuum_feedback():
            return {"steps_executed": executed, "vacuum_lost": True}
        command(point)
        step(1)
        executed += 1
    return {"steps_executed": executed,
            "vacuum_lost": bool(require_vacuum and not vacuum_feedback())}
