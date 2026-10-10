"""Rank observed top faces; the preference is never a grasp acceptance gate."""
import numpy as np
from suction_geometry import PLATE_DIMENSIONS_M


def rank_observed_top_layer(candidates, *, preferred_margin_m=.010, layer_band_m=.025,
                            selection_policy='legacy', row_band_m=.05):
    """Order valid observed tops without certifying a grasp or copying objects.

    Legacy prefers centered plate room, then distance within the visible layer.
    Fixed row-major uses robot-base Y ascending for rows and X ascending within
    each row. A row includes Y <= its first measured Y + row_band_m; its anchor
    never follows later members. Numeric Y then Z break equal-X ties. Upstream
    sensor duplicate rejection must have removed indistinguishable same tops.
    Fixed nearest uses robot-base XY distance, then numeric X/Y/Z ties; surface
    margin and detection confidence remain validated but cannot change its rank.
    No policy predicts contact offsets or camera/approach visibility;
    every retained candidate still needs FoundationPose and all GraspGen gates.
    """
    if (not candidates or not np.isfinite([preferred_margin_m, layer_band_m]).all()
            or preferred_margin_m < 0 or layer_band_m <= 0):
        raise ValueError('Finite margin, positive layer band, and observed candidates required')
    if (selection_policy not in ('legacy', 'fixed_top_row_major', 'fixed_top_nearest')
            or not np.isfinite(row_band_m) or row_band_m <= 0):
        raise ValueError('Known selection policy and positive finite row band required')
    plate = np.sort(np.asarray(PLATE_DIMENSIONS_M[:2], dtype=float))
    ranked = []
    for item in candidates:
        top, size = np.asarray(item['top'], dtype=float), np.asarray(item['size'], dtype=float)
        score = float(item['score'])
        if (top.shape != (3,) or size.shape != (3,) or not np.isfinite(top).all()
                or not np.isfinite(size[:2]).all() or np.any(size[:2] <= 0) or not np.isfinite(score)):
            raise ValueError('Source priority requires finite observed top, planar dimensions and score')
        margin = float(np.min((np.sort(size[:2]) - plate) / 2))
        # Accommodate floating-point roundoff at the inclusive boundary only.
        preferred = bool(margin >= preferred_margin_m - 1e-12)
        ranked.append((item, margin, float(np.linalg.norm(top[:2])), score, float(top[2]), preferred, top))
    highest = max(row[4] for row in ranked)
    ranked = [row for row in ranked if row[4] > highest - layer_band_m]
    row_metadata = []
    if selection_policy == 'legacy':
        ranked.sort(key=lambda row: (not row[5], row[2], -row[3]))
        order = 'highest_visible_layer_then_surface_margin_tier_then_nearest_robot_then_detection_score'
    elif selection_policy == 'fixed_top_nearest':
        ranked.sort(key=lambda row: (row[2], *row[6]))
        order = 'highest_visible_layer_then_robot_base_xy_distance_then_base_x_y_z_ascending'
    else:
        remaining = sorted(ranked, key=lambda row: tuple(row[6][[1, 0, 2]]))
        ranked = []
        row_index = 0
        while remaining:
            anchor = float(remaining[0][6][1])
            members = [row for row in remaining if row[6][1] <= anchor + row_band_m]
            remaining = [row for row in remaining if row[6][1] > anchor + row_band_m]
            ranked.extend(sorted(members, key=lambda row: tuple(row[6])))
            row_metadata.extend([{'row_index': row_index, 'row_anchor_y_m': anchor}] * len(members))
            row_index += 1
        order = 'highest_visible_layer_then_base_y_anchored_rows_then_base_x_y_z_ascending'
    evidence = {
        'selection_policy': selection_policy,
        'order': order,
        'plate_footprint_m': list(PLATE_DIMENSIONS_M[:2]),
        'preferred_centered_margin_m': preferred_margin_m,
        'layer_band_m': layer_band_m,
        'scope': 'Ordering prior only; no candidate discarded for margin and no grasp certified',
        'ranked_candidates': [
            {'top': np.asarray(item['top'], dtype=float).tolist(),
             'dimensions_xy': np.asarray(item['size'], dtype=float)[:2].tolist(),
             'centered_plate_margin_m': margin, 'preferred_margin_met': preferred}
            for item, margin, _, _, _, preferred, _ in ranked
        ],
    }
    if selection_policy == 'fixed_top_row_major':
        evidence.update(coordinate_frame='robot_base', row_band_m=row_band_m,
                        row_anchor_rule='minimum_remaining_observed_y_inclusive_band_no_chaining')
        for candidate, metadata in zip(evidence['ranked_candidates'], row_metadata, strict=True):
            candidate.update(metadata)
    elif selection_policy == 'fixed_top_nearest':
        evidence.update(coordinate_frame='robot_base', distance_axes=['x', 'y'],
                        tie_breaker='base_x_y_z_ascending', ranking_uses_surface_margin_or_score=False)
        for candidate, row in zip(evidence['ranked_candidates'], ranked, strict=True):
            candidate['robot_base_xy_distance_m'] = row[2]
    return [item for item, *_ in ranked], evidence
