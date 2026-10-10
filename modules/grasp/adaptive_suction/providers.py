"""Lightweight immutable model-profile and points-only evidence contracts.

No torch, simulator or neural model import is needed in the policy process.
The approved v1 profile is deliberately pinned to the reviewed selected pair.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

DEFAULT_TRAINING_RUN=Path('@@GRASPGEN_TRAINING_RUN@@')
PROFILE_IDS=('legacy_single_cup','finetuned_six_cup_v1')


def sha(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):
            result.update(block)
    return result.hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def approved_profile(name):
    if name not in PROFILE_IDS:
        raise ValueError('Unknown GraspGen model profile')
    profile={'id':name,'contact_frame_convention':'seal_origin_z_outward',
             'active_cup_mask':[True]*6,
             'tool_geometry_sha256':'bd77cc2d31adbc7e06c5d94b8e35d3de79181bdb78cbaec64346b9fb2db37f9c'}
    if name=='finetuned_six_cup_v1':
        profile.update(gripper_name='h2017_six_cup_contact_outward_v1',
            protocol_sha256='8d6715690cbc48a6b2fb549ba4ceb70d142abb499616fa741ecdf74ed6b66340',
            training_complete_sha256='ad31dc3a7f65fdc864a5f1c3277dddcec89e10c60746165f249a73815e968e6c',
            config_sha256='9b47604119188f6de12ba1d30bdb2c5b26af8c6a2de69356861c0b916132859f',
            weights_sha256={'generator':'6638ecadd4e9f950004aab05d4f103faa2bbff77f37a9253209564d28b6fbc21',
                            'discriminator':'1b5e04808baf7a546b080b9ce1a2a61e0ba12c0aff54a60c5e401f512f48fd5b'},
            score_semantics='uncalibrated learned six-cup geometry ranking; not physical success probability')
    else:
        profile.update(gripper_name='single_suction_cup_30mm',
                       score_semantics='uncalibrated single-cup ranking score')
    profile['profile_sha256']=canonical_sha(profile)
    return profile


def validate_profile_binding(profile,binding):
    for name in ('protocol_sha256','training_complete_sha256','config_sha256'):
        if binding.get(name)!=profile[name]:
            raise ValueError('Selected training binding differs from approved model profile: '+name)
    if set(binding.get('weights',{}))!={'generator','discriminator'}:
        raise ValueError('Model profile requires exactly generator and discriminator')
    for mode,expected in profile['weights_sha256'].items():
        if binding['weights'][mode].get('sha256')!=expected:
            raise ValueError('Checkpoint differs from approved model profile: '+mode)


def read_training_binding(training_run):
    """Read configured model paths and record actual hashes without accepting pins."""
    root = Path(training_run).resolve()
    protocol = json.loads((root/'protocol.json').read_text())
    completed = json.loads((root/'training_complete.json').read_text())
    config = Path(protocol['arguments']['config'])
    return dict(training_run=str(root), vendor=protocol['arguments']['vendor'], config=str(config),
        config_sha256=sha(config), protocol_sha256=sha(root/'protocol.json'),
        training_complete_sha256=sha(root/'training_complete.json'),
        weights={row['mode']: dict(path=row['checkpoint'], sha256=sha(row['checkpoint']))
                 for row in completed['models']})


def verify_training_profile(profile,training_run,*,validation_mode="checked"):
    """Validate approved artifacts and all frozen dependencies without torch."""
    if validation_mode == 'none':
        return read_training_binding(training_run)
    root=Path(training_run).resolve()
    for name,key in (('protocol.json','protocol_sha256'),('training_complete.json','training_complete_sha256')):
        if sha(root/name)!=profile[key]:
            raise ValueError('Training artifact differs from approved model profile: '+name)
    protocol=json.loads((root/'protocol.json').read_text())
    completed=json.loads((root/'training_complete.json').read_text())
    config=Path(protocol['arguments']['config'])
    if sha(config)!=profile['config_sha256']:
        raise ValueError('Model profile config mismatch')
    if len(completed['models'])!=2 or {r['mode'] for r in completed['models']}!={'generator','discriminator'}:
        raise ValueError('Model profile requires exactly two selected models')
    weights={}
    for row in completed['models']:
        mode=row['mode']
        checkpoint=root/mode/'best.pth'
        if Path(row['checkpoint']).resolve()!=checkpoint or sha(checkpoint)!=profile['weights_sha256'][mode]:
            raise ValueError('Selected checkpoint differs from model profile: '+mode)
        weights[mode]={'path':str(checkpoint),'sha256':profile['weights_sha256'][mode]}
    for path,expected in protocol['source_sha256'].items():
        if sha(path)!=expected:
            raise ValueError('Frozen training source changed: '+path)
    from examples.isaac_warehouse.suction_geometry import tool_geometry
    if canonical_sha(tool_geometry())!=profile['tool_geometry_sha256']:
        raise ValueError('Calibrated tool differs from model profile')
    binding={'training_run':str(root),'vendor':protocol['arguments']['vendor'],'config':str(config),
             'config_sha256':profile['config_sha256'],'protocol_sha256':profile['protocol_sha256'],
             'training_complete_sha256':profile['training_complete_sha256'],'weights':weights}
    validate_profile_binding(profile,binding)
    return binding


def publish_metadata(path,metadata):
    path=Path(path)
    temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(metadata,indent=2))
    os.replace(temporary,path)


def point_only_input(source,target,*,validation_mode="checked"):
    source,target=Path(source).resolve(),Path(target).resolve()
    before=sha(source)
    with np.load(source,allow_pickle=False) as archive:
        points=archive['points'].copy()
    minimum = 1 if validation_mode == 'none' else 64
    if points.dtype!=np.float32 or points.ndim!=2 or points.shape[1]!=3 or len(points)<minimum or not np.isfinite(points).all():
        raise ValueError('Expected at least64 finite float32 observed XYZ samples')
    with target.open('xb') as stream:
        np.savez_compressed(stream,points=points)
    if validation_mode != 'none' and sha(source)!=before:
        raise ValueError('Sensor evidence changed while creating model input')
    return {'policy_input_file':str(source),'policy_input_sha256':before,
            'model_input_file':str(target),'input_sha256':sha(target),
            'model_points_array_sha256':hashlib.sha256(np.ascontiguousarray(points).tobytes()).hexdigest(),
            'model_points_shape':list(points.shape),'model_points_dtype':str(points.dtype),
            'input_boundary':'Neural process reads points-only NPZ; full sensor archive is evidence only',
            'validation_mode':validation_mode, 'validation_performed':validation_mode != 'none'}


def validate_result(profile,metadata):
    for name,expected in (('model_profile',profile['id']),('profile_sha256',profile['profile_sha256']),
                          ('tool_geometry_sha256',profile['tool_geometry_sha256']),
                          ('contact_frame_convention',profile['contact_frame_convention']),
                          ('gripper_name',profile['gripper_name'])):
        if metadata.get(name)!=expected:
            raise ValueError('Grasp result model/tool/frame provenance mismatch: '+name)
    validate_profile_binding(profile,metadata['training_binding'])
    actual = metadata.get('model_provenance', {})
    if set(actual) != {'generator', 'discriminator'}:
        raise ValueError('Missing actual loaded model provenance')
    for mode, expected in profile['weights_sha256'].items():
        if (actual[mode].get('loaded_sha256') != expected
                or actual[mode].get('official_config_sha256') != profile['config_sha256']):
            raise ValueError('Actually loaded model/config differs from approved profile: ' + mode)
    if (metadata.get('active_cup_mask') != [True] * 6
            or not np.array_equal(np.asarray(metadata.get('base_to_contact')), np.eye(4))):
        raise ValueError('Trained provider requires all six cups and the outward contact origin')
    if (metadata.get('single_cup') is not False or metadata.get('model_load_count')!=1
            or metadata.get('forbidden_simulator_modules_present')!=[]):
        raise ValueError('Unexpected embodiment, model lifecycle or simulator import in trained provider')
