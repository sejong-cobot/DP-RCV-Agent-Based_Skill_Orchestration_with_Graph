"""Choose a loaded inspection height from the currently observed carton only."""

import numpy as np


def adaptive_inspection_height(nominal_z, place_top_z, payload_height, transit_z,
                               *, bottom_clearance_m=0.10, minimum_relative_z_m=None,
                               observed_obstacle_top_bound_m=None,
                               recovery_clearance_margin_m=0.0):
    """Keep the held bottom above the planned top of this placement.

    The target top comes from observed support plus measured carton height, not
    a scene object pose. The clearance also covers the existing 50mm grasp
    offset contract, with 50mm nominal separation left at the default setting.
    A higher existing neighbor still needs the separate RGB-D swept-volume
    check. No clipping to an inadequate/unreachable transit height is allowed.
    The optional recovery margin reserves a lower clearance-volume extension;
    it does not request a downward recovery movement. Reserving it here leaves
    the original bottom separation intact when the recovery volume is checked.
    """
    values = np.asarray([nominal_z, place_top_z, payload_height, transit_z,
                         bottom_clearance_m, recovery_clearance_margin_m], dtype=float)
    if (not np.isfinite(values).all() or payload_height <= 0
            or bottom_clearance_m < 0.10 or nominal_z > transit_z
            or recovery_clearance_margin_m < 0):
        raise ValueError("Invalid finite observed inspection-height inputs")
    lower = -payload_height - bottom_clearance_m
    geometric_separation = float(recovery_clearance_margin_m)
    if minimum_relative_z_m is not None:
        lower = float(minimum_relative_z_m)
        if not np.isfinite(lower) or lower > -payload_height:
            raise ValueError("Inspection envelope must enclose the complete measured payload")
        # This lower bound already includes tilt, attachment, geometric guard
        # and spline corridor margins. Keep another10mm above the planned top,
        # including after the optional recovery volume extends below this height.
        geometric_separation += 0.010
    support_bound = float(place_top_z)
    if observed_obstacle_top_bound_m is not None:
        if not np.isfinite(observed_obstacle_top_bound_m):
            raise ValueError("Observed obstacle height bound must be finite")
        support_bound = max(support_bound, float(observed_obstacle_top_bound_m))
    height = float(max(nominal_z, support_bound - lower + geometric_separation))
    if height > transit_z:
        raise RuntimeError("Observed loaded inspection height exceeds transit clearance")
    return height, {
        "method": "observed_current_payload_bottom_above_planned_top_v1",
        "nominal_inspection_z_base_m": float(nominal_z),
        "observed_placement_top_z_base_m": float(place_top_z),
        "observed_payload_height_m": float(payload_height),
        "observed_obstacle_top_bound_m": (None if observed_obstacle_top_bound_m is None
                                           else float(observed_obstacle_top_bound_m)),
        "nominal_bottom_clearance_m": float(bottom_clearance_m),
        "envelope_min_relative_z_m": None if minimum_relative_z_m is None else lower,
        "envelope_bottom_separation_m": geometric_separation,
        "recovery_clearance_margin_m": float(recovery_clearance_margin_m),
        "recovery_clearance_scope": "Lower clearance-volume extension; not a downward motion command",
        "inspection_z_base_m": height,
        "transit_z_base_m": float(transit_z),
        "requires_independent_swept_volume_and_path_checks": True,
    }
