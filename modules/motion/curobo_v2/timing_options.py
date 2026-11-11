"""Explicit opt-in timing settings; configured robot limits stay authoritative."""
import copy
import math
import os


def timing_options(env=None):
    env = os.environ if env is None else env
    mode = env.get('GAP_MOTION_TIMING', 'legacy')
    if mode not in ('legacy', 'optimized'):
        raise ValueError('Unknown motion timing mode')
    factor = float(env.get('GAP_MOTION_SPEED_FACTOR', '10'))
    if not math.isfinite(factor) or factor < 1:
        raise ValueError('Motion speed factor must be finite and >= 1')
    return mode, factor


def scaled_request(request, factor):
    if not math.isfinite(factor) or factor < 1:
        raise ValueError('Motion speed factor must be finite and >= 1')
    result = copy.deepcopy(request)
    for key, ceiling in (('speed_limit_m_s', 1.), ('joint_velocity_fraction', 1.)):
        value = float(result[key])
        if not math.isfinite(value) or value <= 0:
            raise ValueError('Positive finite '+key+' required')
        result[key] = min(ceiling, value*factor)
    for zone in result.get('speed_zones') or []:
        value = float(zone['speed_m_s'])
        if not math.isfinite(value) or value <= 0:
            raise ValueError('Positive finite zone speed required')
        zone['speed_m_s'] = min(1., value*factor)
    return result
