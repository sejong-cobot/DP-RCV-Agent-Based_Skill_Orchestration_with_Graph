"""Compose strict whole-box checks with one explicitly certified support pair."""
import hashlib
import json

from .payload_world_guard import validate_payload_world_path
from .support_contact import validate_named_support_contact


def validate_payload_acceptance(positions, *, payload, world,
        max_joint_acceleration_bound_rad_s2, sample_position_error_bound_rad,
        dt=1/240, support_contact=None, policy_observation_receipt_sha256=None):
    common=dict(dt=dt,payload=payload,
        max_joint_acceleration_bound_rad_s2=max_joint_acceleration_bound_rad_s2,
        sample_position_error_bound_rad=sample_position_error_bound_rad)
    proof=validate_named_support_contact(positions,world=world,contact=support_contact,
        expected_policy_observation_receipt_sha256=policy_observation_receipt_sha256,**common)
    strict_world=world
    if support_contact is not None:
        if (proof.get('enabled') is not True or proof.get('eligible') is not True
                or proof.get('passed') is not True or proof.get('contact')!=support_contact):
            raise ValueError('Explicit support pair lacks its matching continuous certificate')
        name=support_contact['support_name']
        if sum(row['name']==name for row in world)!=1:
            raise ValueError('Exactly one original world row must match certified support')
        strict_world=[row for row in world if row['name']!=name]
    elif proof.get('enabled') is not False:
        raise ValueError('Support certificate cannot be enabled without explicit intent')
    strict=validate_payload_world_path(positions,world=strict_world,**common)
    if strict.get('passed') is not True:
        raise ValueError('Remaining full-box world and self checks did not pass')
    return {'method':'composed_full_payload_world_and_self_v1','passed':True,
        'world_obstacle_names':[row['name'] for row in world],
        'strict_world_obstacle_names':[row['name'] for row in strict_world],
        'original_world_sha256':hashlib.sha256(json.dumps(world,sort_keys=True,
            allow_nan=False).encode()).hexdigest(),
        'strict_world_and_self_guard':strict,'named_support_guard':proof,
        'scope':'The unchanged full box passes strict checks against every other world object and all nonadjacent robot links. Only an explicitly named support pair can instead use its bound continuous finite-face certificate. Native world geometry is not modified by this composition.'}
