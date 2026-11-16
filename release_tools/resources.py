"""Prepare external resource paths before the unchecked runtime is assembled.

This adapter uses only the standard library. It never imports model code,
changes a source asset, or installs packages. Original model hashes are checked
by the caller against the release lock; generated JSON has separate identities.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tempfile


# These children are composed at runtime from DATA_ROOT, so substituting a
# more-specific token elsewhere in the source cannot relocate them.
COMMON_DATA_LINKS = {
    'vendor/GraspGen': 'GRASPGEN_REPOSITORY',
    'models/graspgen': 'GRASPGEN_MODEL_ROOT',
    'outputs/final/h2017_vision_assets/h2017_six_cup_pbr.usdc': 'H2017_ROBOT_USD',
    'assets/warehouse/a0912_stationary.usdc': 'A0912_ROBOT_USD',
    'toolchains/cuda-12.8': 'CUDA_TOOLKIT',
    'cache': 'CACHE_ROOT',
    'huggingface': 'HF_CACHE',
}
POSE_DATA_LINKS = {
    'foundationpose': {'vendor/FoundationPose': 'FOUNDATIONPOSE_REPOSITORY'},
    'wapr': {'vendor/WAPR': 'WAPR_REPOSITORY', 'wapr': 'WAPR_CACHE_DIR'},
}


def prepare_resources(target, bindings, *, pose_backend='foundationpose'):
    """Return effective bindings and a receipt for a new immutable resource view.

    ``target`` should be a per-snapshot directory beside the assembled runtime.
    The caller validates original resource hashes first, then passes returned
    ``bindings`` to source materialization, command construction and launch.
    Only the commissioned ``validation_mode=none`` training path uses this view;
    original training acceptance hashes remain historical provenance.
    """
    if pose_backend not in POSE_DATA_LINKS:
        raise ValueError('Pose backend must be foundationpose or wapr')
    target = Path(target).expanduser().absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError(f'Resource snapshots are immutable: {target}')
    data_links = {**COMMON_DATA_LINKS, **POSE_DATA_LINKS[pose_backend]}
    required = set(data_links.values()) | {'GRASPGEN_PYTHON', 'GRASPGEN_TRAINING_RUN'}
    if pose_backend == 'wapr':
        required.add('WAPR_PYTHON')
    missing = required - bindings.keys()
    if missing:
        raise ValueError('Missing resource bindings: ' + ', '.join(sorted(missing)))
    values = dict(bindings)

    def source(token):
        # Preserve venv/bin/python spelling; resolving it can select base Python.
        path = Path(values[token]).expanduser().absolute()
        if path == target or path.is_relative_to(target):
            raise ValueError(f'Resource binding points into its generated view: {token}')
        return path

    original_root = source('GRASPGEN_TRAINING_RUN')
    original_bytes = {name: (original_root / name).read_bytes()
                      for name in ('protocol.json', 'training_complete.json')}
    protocol = json.loads(original_bytes['protocol.json'])
    completed = json.loads(original_bytes['training_complete.json'])
    models = completed.get('models', [])
    if (len(models) != 2 or {row.get('mode') for row in models}
            != {'generator', 'discriminator'}):
        raise ValueError('Selected models must contain exactly one generator and one discriminator')
    config_name = Path(protocol['arguments']['config']).name
    config = source('GRASPGEN_MODEL_ROOT') / config_name
    if not config.is_file():
        raise FileNotFoundError(f'Missing original GraspGen config: {config}')
    selected = {mode: original_root / mode / 'best.pth'
                for mode in ('generator', 'discriminator')}
    for path in selected.values():
        if not path.is_file():
            raise FileNotFoundError(f'Missing selected checkpoint: {path}')

    links = []
    for child, token in data_links.items():
        path = source(token)
        writable = token in {'CACHE_ROOT', 'HF_CACHE', 'WAPR_CACHE_DIR'}
        if not writable and not path.exists():
            raise FileNotFoundError(f'Missing resource {token}: {path}')
        if writable and path.exists() and not path.is_dir():
            raise NotADirectoryError(path)
        links.append({'destination': 'data/' + child, 'source': str(path),
                      'writable_cache': writable})
    python = source('GRASPGEN_PYTHON')
    if not python.is_file():
        raise FileNotFoundError(f'Missing GraspGen interpreter: {python}')
    links.append({'destination': 'data/envs/graspgen',
                  'source': str(python.parent.parent), 'writable_cache': False})

    training = target / 'graspgen-training'
    protocol['arguments']['vendor'] = str(source('GRASPGEN_REPOSITORY'))
    protocol['arguments']['config'] = str(config)
    for row in models:
        mode = row['mode']
        row['checkpoint'] = str(training / mode / 'best.pth')
        links.append({'destination': f'graspgen-training/{mode}/best.pth',
                      'source': str(selected[mode]), 'writable_cache': False})
    generated = {
        'protocol.json': (json.dumps(protocol, indent=2, ensure_ascii=False) + '\n').encode(),
        'training_complete.json': (json.dumps(completed, indent=2, ensure_ascii=False) + '\n').encode(),
    }
    values.update(DATA_ROOT=str(target / 'data'), GRASPGEN_TRAINING_RUN=str(training))
    receipt = {
        'schema_version': 1,
        'resource_root': str(target),
        'original_bindings': dict(bindings),
        'effective_bindings': values,
        'links': links,
        'original_json': {name: {'source': str(original_root / name),
                                'archived_as': 'originals/graspgen/' + name,
                                'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
                          for name, data in original_bytes.items()},
        'generated_json': {name: {'path': str(training / name), 'bytes': len(data),
                                 'sha256': hashlib.sha256(data).hexdigest()}
                           for name, data in generated.items()},
        'rewritten_fields': ['protocol.arguments.vendor', 'protocol.arguments.config',
                             'training_complete.models[mode].checkpoint'],
        'hash_semantics': 'Original JSON bytes and their hashes are archived unchanged. '
                          'Generated JSON hashes identify only this relocated runtime view. '
                          'training_complete.protocol_sha256 still identifies the original protocol.',
        'original_lock_validation': 'Caller checks original resources against release locks before preparation.',
        'runtime_validation_mode': 'none',
    }
    if pose_backend == 'foundationpose':
        receipt['foundationpose_weights'] = (
            'Bound FoundationPose checkout must contain its intended weights tree; '
            'upstream resolves weights relative to real source paths.')
    else:
        wapr_python = source('WAPR_PYTHON')
        if not wapr_python.is_file():
            raise FileNotFoundError(f'Missing WAPR interpreter: {wapr_python}')
        receipt['pose_backend'] = 'wapr'
        receipt['wapr'] = {'repository': str(source('WAPR_REPOSITORY')),
                           'python': str(wapr_python),
                           'cache': str(source('WAPR_CACHE_DIR')),
                           'backend': 'torch', 'renderer': 'ogl',
                           'foundationpose_required': False}

    # No source/model mutation: only declared cache directories may be created.
    for row in links:
        if row['writable_cache']:
            Path(row['source']).mkdir(parents=True, exist_ok=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.resources-', dir=target.parent) as temporary:
        staging = Path(temporary)
        for name, data in original_bytes.items():
            path = staging / 'originals/graspgen' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        for name, data in generated.items():
            path = staging / 'graspgen-training' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        for row in links:
            path = staging / row['destination']
            path.parent.mkdir(parents=True, exist_ok=True)
            linked = Path(row['source'])
            path.symlink_to(linked, target_is_directory=linked.is_dir())
        (staging / 'resource_build.json').write_text(json.dumps(receipt, indent=2) + '\n')
        target.mkdir()
        try:
            for path in staging.iterdir():
                path.rename(target / path.name)
        except BaseException:
            shutil.rmtree(target)
            raise
    return {'bindings': values, 'receipt': receipt,
            'receipt_path': str(target / 'resource_build.json')}
