"""Issue explicit contact intent from the policy's accepted camera observations.

This is task authority, not geometric collision acceptance. The independent
native guard must still prove the continuous full-payload contact and all other
world/self pairs. No simulator object state or nearest-obstacle discovery enters.
"""
import hashlib
import json

import numpy as np

from curobo_v2.support_contact import support_contact_bindings
from planning_scene import attached_payload, collision_dimensions, observed_world


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    return value


def _bytes(value):
    return (json.dumps(_plain(value), sort_keys=True, allow_nan=False, indent=2) + '\n').encode()


def _hash(value):
    return hashlib.sha256(_bytes(value)).hexdigest()


def _array_pin(value):
    array = np.ascontiguousarray(value)
    return {'sha256': hashlib.sha256(array.tobytes()).hexdigest(),
            'shape': list(array.shape), 'dtype': str(array.dtype)}


def _archive(policy, record):
    data = _bytes(record)
    digest = hashlib.sha256(data).hexdigest()
    folder = policy.output / 'support_contact_receipts'
    folder.mkdir(exist_ok=True)
    path = folder / (record['role'] + '_' + digest + '.json')
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError('Immutable support observation receipt changed')
    else:
        with path.open('xb') as stream:
            stream.write(data)
    return {'path': path, 'sha256': digest}


def _source_context(policy):
    current = policy.current
    index = policy.selected_source_observation_index
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
        raise ValueError('Explicit source observation index required')
    if not 0 <= index < len(policy.observed_source_tops):
        raise ValueError('Selected source observation index is stale')
    observed = policy.observed_source_tops[index]
    if np.linalg.norm(np.asarray(observed['top']) - current['top']) >= .04:
        raise ValueError('Current accepted pose no longer matches the selected observation')
    return {'selected_source_observation_index': int(index),
            'observed_top': _plain(observed['top']), 'observed_top_pose': _plain(observed['pose']),
            'observed_size': _plain(observed['size']),
            'current_collision_height_m': float(collision_dimensions(policy)[2]),
            'source_deck_z_m': float(policy.recipe['source_pallet_deck_z']),
            'accepted_top_pose': _plain(current['pose']),
            'model_dimensions_m': _plain(current.get('model_dimensions_m', current['size'])),
            'camera': current['camera'], 'pose_backend': current.get('pose_backend')}


def _named(world, name):
    supports = [item for item in world if item['name'] == name]
    if len(supports) != 1:
        raise ValueError('Explicit observed support must occur once in the current world')
    return supports[0]


def record_source_support(policy, observation):
    """Called immediately after pose acceptance, before any grasp candidate RPC."""
    context = _source_context(policy)
    current = policy.current
    frame = observation['cameras'][current['camera']]
    remaining = (float(policy.observed_source_tops[context['selected_source_observation_index']]['top'][2])
                 - float(policy.recipe['source_pallet_deck_z'])
                 - float(context['current_collision_height_m']))
    support_name = ('observed_source_' + str(context['selected_source_observation_index'])
                    if remaining > .003 else 'commissioned_source_pallet')
    record = {'schema': 'policy_observed_support_authority_v1', 'role': 'source_lift',
              'support_name': support_name, 'timestamp_s': float(observation['timestamp_s']),
              'original_support_cuboid': _named(observed_world(policy), support_name),
              'context': context, 'context_sha256': _hash(context),
              'camera_arrays': {key: _array_pin(frame[key]) for key in
                                ('rgb', 'depth', 'intrinsics', 'camera_to_base')},
              'accepted_mask': _array_pin(current['mask']),
              'occluded_height_source': 'accepted object model until live exposed-support measurement',
              'source': 'accepted RGB-D/pose selection; commissioned source deck; no scene object state'}
    policy.source_support_receipt = _archive(policy, record)
    return policy.source_support_receipt


def _destination_context(policy):
    plan = policy.placement_plan
    reference = plan.get('support_reference', {})
    kind = reference.get('kind')
    if kind == 'commissioned_target_pallet':
        support_name = kind
        support = _plain(policy.pallet)
    elif kind == 'verified_target':
        index = reference.get('history_index')
        if (isinstance(index, bool) or not isinstance(index, int)
                or not 0 <= index < len(policy.placement_history)):
            raise ValueError('Explicit verified destination history index required')
        support_name = 'verified_target_' + str(index)
        support = _plain(policy.placement_history[index])
    else:
        raise ValueError('Native release requires one single explicit observed support face')
    return {'placement_plan': _plain(plan), 'support_name': support_name,
            'support_evidence': support,
            'timestamp_s': float(policy.before_placement['timestamp_s'])}


def record_destination_support(policy):
    """Bind the accepted online candidate and its actual fresh RGB-D captures."""
    context = _destination_context(policy)
    captures = _destination_captures(policy)
    record = {'schema': 'policy_observed_support_authority_v1', 'role': 'destination_release',
              'support_name': context['support_name'], 'context': context,
              'original_support_cuboid': _named(observed_world(policy), context['support_name']),
              'context_sha256': _hash(context), 'raw_capture_files': captures,
              'source': 'accepted online observed-support plan and verified history only'}
    policy.destination_support_receipt = _archive(policy, record)
    return policy.destination_support_receipt


def _destination_captures(policy):
    captures = {}
    for camera, relative in policy.before_placement_capture_paths.items():
        path = (policy.output / relative).resolve()
        if not path.is_relative_to(policy.output.resolve()) or not path.is_file():
            raise ValueError('Actual local preplacement capture is required')
        captures[camera] = {'path': relative,
                            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    if not captures:
        raise ValueError('Observed destination requires actual RGB-D captures')
    return captures


def issue_support_contact(policy, role, world, payload):
    """An explicit loaded lift/release may ask the independent guard for proof."""
    if role is None:
        return None, None
    if role not in ('source_lift', 'destination_release') or payload is None:
        raise ValueError('Named support contact requires an explicit loaded lift or release')
    attr = 'source_support_receipt' if role == 'source_lift' else 'destination_support_receipt'
    receipt = getattr(policy, attr, None)
    if receipt is None:
        raise ValueError('Accepted policy support receipt is missing')
    data = receipt['path'].read_bytes()
    if hashlib.sha256(data).hexdigest() != receipt['sha256']:
        raise ValueError('Immutable support observation receipt changed')
    record = json.loads(data)
    context = _source_context(policy) if role == 'source_lift' else _destination_context(policy)
    if record['role'] != role or record['context_sha256'] != _hash(context):
        raise ValueError('Support observation receipt does not match current policy context')
    if role == 'destination_release' and record['raw_capture_files'] != _destination_captures(policy):
        raise ValueError('Destination capture binding changed after observed support acceptance')
    support = _named(world, record['support_name'])
    if _hash(support) != _hash(record['original_support_cuboid']):
        raise ValueError('Original observed support geometry changed after acceptance')
    if _hash(payload) != _hash(attached_payload(policy)):
        raise ValueError('Supplied payload differs from current accepted dimensions and attachment')
    bindings = support_contact_bindings(payload, support)
    contract = {'schema': 'named_payload_support_top_contact_v1', 'role': role,
                'intent': 'separate' if role == 'source_lift' else 'approach',
                'support_name': record['support_name'], 'frame': 'h1_robot_base', 'face': '+Z',
                **bindings, 'policy_observation_receipt_sha256': receipt['sha256'],
                'max_normal_penetration_m': .002, 'minimum_endpoint_clearance_m': .005,
                'minimum_overlap_fraction': .95}
    return contract, receipt['sha256']
