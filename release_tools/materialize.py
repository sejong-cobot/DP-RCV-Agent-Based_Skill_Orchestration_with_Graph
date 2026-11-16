"""Assemble the import-compatible runtime from the editable module source tree.

Only declared filesystem bindings are substituted. Inference and control code
is not transformed. This runs before the simulator, never in its control loop.
"""
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile

TOKEN = re.compile(r'@@([A-Z][A-Z0-9_]*)@@')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def expand(text, bindings):
    missing = set(TOKEN.findall(text)) - set(bindings)
    if missing:
        raise ValueError('Missing path bindings: ' + ', '.join(sorted(missing)))
    return TOKEN.sub(lambda match: str(bindings[match.group(1)]), text)


def relative_path(value, label):
    path = PurePosixPath(value)
    if path.is_absolute() or '..' in path.parts or not path.parts:
        raise ValueError(f'Invalid {label}: {value}')
    return Path(*path.parts)


def materialize(repository, target, bindings, *, runtime_links=(), strict_source=False,
                pose_backend='foundationpose'):
    if pose_backend not in ('foundationpose', 'wapr'):
        raise ValueError('Pose backend must be foundationpose or wapr')
    repository, target = Path(repository).resolve(), Path(target).absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError(f'Runtime snapshots are immutable: {target}')
    values = {**bindings, 'RUNTIME_ROOT': str(target)}
    manifest = json.loads((repository / 'manifests/source-map.json').read_text())
    prepared, modified, seen = [], [], set()
    for record in manifest['files']:
        source = repository / relative_path(record['source'], 'source')
        destination = relative_path(record['destination'], 'destination')
        if destination in seen:
            raise ValueError(f'Duplicate runtime destination: {destination}')
        seen.add(destination)
        content = source.read_bytes()
        if digest(content) != record.get('template_sha256', digest(content)):
            modified.append(record['source'])
        rendered = expand(content.decode('utf-8'), values)
        if destination.suffix == '.py':
            compile(rendered, str(target / destination), 'exec')
        prepared.append((destination, rendered.encode('utf-8')))
    if strict_source and modified:
        raise ValueError('Source differs from release lock: ' + ', '.join(modified))
    resources = [row for row in manifest.get('external_resources', [])
                 if row.get('placement', 'runtime') == 'runtime'
                 and pose_backend in row.get('pose_backends', ('foundationpose', 'wapr'))]
    resources += list(runtime_links)
    links = []
    for row in resources:
        destination = relative_path(row['destination'], 'resource destination')
        if destination in seen:
            raise ValueError(f'Duplicate runtime destination: {destination}')
        seen.add(destination)
        source = Path(expand(row['source'], values)).absolute()
        if not source.exists():
            if row.get('required', True):
                raise FileNotFoundError(f'Missing runtime resource {destination}: {source}')
            continue
        # Keep executable/venv path spelling: resolving bin/python symlinks would
        # switch the interpreter to its base environment.
        links.append((destination, source))
    target.parent.mkdir(parents=True, exist_ok=True)
    receipt = {'schema_version': 1, 'runtime': str(target), 'pose_backend': pose_backend,
               'files_written': len(prepared), 'links_created': len(links),
               'modified_source_files': modified,
               'source_manifest_sha256': digest((repository / 'manifests/source-map.json').read_bytes()),
               'generated_sha256': {str(path): digest(data) for path, data in prepared},
               'bindings': values}
    with tempfile.TemporaryDirectory(prefix='.assemble-', dir=target.parent) as temp:
        staging = Path(temp)
        for path, data in prepared:
            dest = staging / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        for path, source in links:
            dest = staging / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(source, target_is_directory=source.is_dir())
        (staging / 'release_build.json').write_text(json.dumps(receipt, indent=2) + '\n')
        # mkdir claims the destination atomically, even if another invocation
        # chose the same name while this one was compiling its templates.
        target.mkdir()
        try:
            for path in staging.iterdir():
                path.rename(target / path.name)
        except BaseException:
            shutil.rmtree(target)
            raise
    return receipt
