"""Measured tool-approach certificate versus user-selected decision policy.

Original frozen suction_geometry certificate is preserved unchanged by callers.
This helper never manufactures a ray, changes a learned pose/score, or weakens
selected-object/six-cup contact input gates. Observed occlusion stays blocking.
"""


def tool_approach_decision(certificate, missing_depth_policy='strict'):
    if missing_depth_policy not in ('strict', 'diagnostic_only'):
        raise ValueError('Unknown tool-approach missing-depth policy')
    counts = {}
    for key in ('intersected_rays', 'missing_depth_rays', 'obstacle_rays', 'occluded_rays'):
        value = certificate[key]
        if type(value) is not int or value < 0:
            raise ValueError('Tool-approach counters must be nonnegative integer observations')
        counts[key] = value
    outside = certificate['outside_camera']
    strict_passed = certificate['passed']
    if type(outside) is not bool or type(strict_passed) is not bool:
        raise ValueError('Tool-approach certificate flags must be explicit booleans')
    if any(counts[k] > counts['intersected_rays']
           for k in ('missing_depth_rays', 'obstacle_rays', 'occluded_rays')):
        raise ValueError('Tool-approach counters exceed the evaluated ray union')
    reasons = []
    if outside:
        reasons.append('tool_sweep_outside_calibrated_camera')
    if counts['intersected_rays'] == 0:
        reasons.append('no_intersecting_tool_sweep_rays')
    if counts['obstacle_rays']:
        reasons.append('observed_obstacle')
    if counts['occluded_rays']:
        reasons.append('observed_nearer_surface_occlusion')
    if missing_depth_policy == 'strict' and counts['missing_depth_rays']:
        reasons.append('missing_depth')
    passed = strict_passed if missing_depth_policy == 'strict' else not reasons
    return {'method': 'tool_approach_missing_depth_policy_v1',
            'missing_depth_policy': missing_depth_policy, 'passed': bool(passed),
            'strict_certificate_passed': strict_passed,
            'coverage_complete': bool(not outside and counts['intersected_rays'] > 0
                                      and counts['missing_depth_rays'] == 0),
            'observed_obstacle_clear': counts['obstacle_rays'] == 0,
            'observed_occlusion_clear': counts['occluded_rays'] == 0,
            'camera_contains_tool_sweep': not outside,
            'decision_scope': 'missing_depth_only_nonblocking' if missing_depth_policy == 'diagnostic_only'
                              else 'strict_original_depth_certificate',
            'diagnostics': ['missing_tool_approach_depth'] if counts['missing_depth_rays'] else [],
            'rejection_reasons': reasons, **counts}
