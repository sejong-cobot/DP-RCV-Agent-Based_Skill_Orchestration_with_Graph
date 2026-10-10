"""Exact dense native derivatives; this is not the custom compact-spline format."""
import hashlib
import numpy as np

JOINT_NAMES = [f'joint_{i}' for i in range(1, 7)]
DT = 1 / 240
FIELDS = ('positions', 'velocities', 'accelerations', 'jerks')
SCHEMA = 'curobo_v2_native_trajectory_v1'


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value, dtype='<f8').tobytes()).hexdigest()


def _arrays(values):
    result = {key: np.ascontiguousarray(values[key], dtype='<f8') for key in FIELDS}
    shape = result['positions'].shape
    if (len(shape) != 2 or shape[1] != 6 or not 2 <= shape[0] <= 50000
            or any(a.shape != shape or not np.isfinite(a).all() for a in result.values())):
        raise ValueError('Native trajectory requires finite matching N by 6 derivative arrays')
    if np.max(np.abs(result['accelerations'])) > 2.0001 or np.max(np.abs(result['jerks'])) > 10.0001:
        raise ValueError('Native trajectory exceeds commissioned acceleration/jerk limits')
    return result


def encode_packet(values, *, start_q, plan_id):
    data = _arrays(values)
    start = np.asarray(start_q, dtype=float)
    if (start.shape != (6,) or not np.isfinite(start).all() or not isinstance(plan_id, str)
            or not plan_id or not np.allclose(data['positions'][0], start, atol=2e-5, rtol=0)):
        raise ValueError('Native trajectory does not begin at its measured six-joint start')
    return {'schema': SCHEMA, 'joint_names': JOINT_NAMES.copy(), 'dt_s': DT,
            'sample_count': len(data['positions']), 'plan_id': plan_id, 'start_q': start.tolist(),
            'array_sha256': {k: array_sha(v) for k, v in data.items()},
            **{k: v.tolist() for k, v in data.items()}}


def decode_packet(packet):
    if (packet.get('schema') != SCHEMA or packet.get('joint_names') != JOINT_NAMES
            or packet.get('dt_s') != DT):
        raise ValueError('Wrong native planner packet schema/joint order/sample period')
    data = _arrays(packet)
    if packet.get('sample_count') != len(data['positions']):
        raise ValueError('Truncated native trajectory')
    if packet.get('array_sha256') != {k: array_sha(v) for k, v in data.items()}:
        raise ValueError('Native trajectory derivative bytes changed')
    encode_packet(data, start_q=packet['start_q'], plan_id=packet['plan_id'])
    return data


def _executable_arrays(values):
    data = {key: np.ascontiguousarray(values[key], dtype='<f8') for key in FIELDS}
    shape = data['positions'].shape
    if (len(shape) != 2 or shape[1] != 6 or shape[0] < 2
            or any(a.shape != shape or not np.isfinite(a).all() for a in data.values())):
        raise ValueError('Native controller requires finite matching N by 6 arrays')
    return data


def encode_packet_unchecked(values, *, start_q, plan_id):
    data = _executable_arrays(values)
    return {'schema': SCHEMA, 'joint_names': JOINT_NAMES.copy(), 'dt_s': DT,
            'sample_count': len(data['positions']), 'plan_id': plan_id,
            'start_q': np.asarray(start_q).tolist(), 'array_sha256': {},
            'runtime_verification': 'none', 'checks_run': [],
            **{key: value.tolist() for key, value in data.items()}}


def decode_packet_unchecked(packet):
    if (packet.get('schema') != SCHEMA or packet.get('joint_names') != JOINT_NAMES
            or packet.get('dt_s') != DT):
        raise ValueError('Unsupported native controller packet format')
    return _executable_arrays(packet)
