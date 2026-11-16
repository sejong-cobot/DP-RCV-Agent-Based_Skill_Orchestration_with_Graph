"""Install checked-in scene assets and fetch pinned model files.

The lock uses repository-level or per-file ``group`` (models/assets). An empty
``relative_path`` denotes a file binding; other paths are beneath a directory
binding. ``local_files`` paths are confined to this repository's assets directory.
Originals are never rewritten. Network libraries are imported only when a
missing remote file actually needs downloading.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tempfile
from urllib.parse import urlsplit
from urllib.request import urlopen


def _relative(value, *, allow_empty=False):
    if not isinstance(value, str) or '\\' in value or '\x00' in value:
        raise ValueError('Download paths must use relative POSIX filenames')
    if allow_empty and value == '':
        return value
    path = PurePosixPath(value)
    if (not value or path.is_absolute() or '..' in path.parts
            or any(part in {'', '.'} for part in value.split('/'))):
        raise ValueError('Download path must be a confined relative filename')
    return value


def _destination(entry, bindings):
    token = entry['binding']
    if token not in bindings or not isinstance(bindings[token], str) or not bindings[token]:
        raise ValueError(f'Missing resource binding: {token}')
    bound = Path(bindings[token]).expanduser().absolute()
    relative = entry['relative_path']
    if not relative:
        return bound
    root = bound.resolve()
    target = root / relative
    if not target.resolve().is_relative_to(root):
        raise ValueError(f'Resource destination escapes binding: {token}/{relative}')
    return target


def _local_source(entry, repository):
    root = repository.resolve() / 'assets'
    source = repository / entry['path']
    if root.resolve() != root or not source.resolve().is_relative_to(root):
        raise ValueError(f'Local resource source escapes repository assets: {entry["path"]}')
    return source


def _entries(lock, bindings, only, repository, pose_backend):
    if lock.get('schema_version') != 1:
        raise ValueError('Unsupported downloads lock schema')
    if only not in {'all', 'models', 'assets'}:
        raise ValueError('Resource group must be all, models or assets')
    if pose_backend not in {'foundationpose', 'wapr'}:
        raise ValueError('Pose backend must be foundationpose or wapr')
    entries = []
    for repo in lock.get('repositories', []):
        if (repo.get('repo_type') not in {'model', 'dataset'}
                or not isinstance(repo.get('repo_id'), str)
                or not re.fullmatch(r'[\w.-]+/[\w.-]+', repo['repo_id'])
                or not re.fullmatch(r'[0-9a-f]{40}', repo.get('revision', ''))):
            raise ValueError('Hugging Face repository must have an exact commit revision')
        for item in repo['files']:
            entry = {**item, 'provider': 'huggingface',
                     'repo_id': repo['repo_id'], 'repo_type': repo['repo_type'],
                     'revision': repo['revision'], 'group': item.get('group', repo.get('group')),
                     'pose_backends': item.get('pose_backends', repo.get('pose_backends'))}
            _relative(entry.get('path'))
            entries.append(entry)
    for item in lock.get('direct_files', []):
        if bool(item.get('url')) == bool(item.get('gdrive_id')):
            raise ValueError('Direct download needs exactly one URL or Google Drive file ID')
        if item.get('gdrive_id'):
            if not re.fullmatch(r'[A-Za-z0-9_-]+', item['gdrive_id']):
                raise ValueError('Invalid Google Drive file ID')
            provider = 'gdrive'
        else:
            url = urlsplit(item['url'])
            if url.scheme != 'https' or not url.hostname or url.username or url.password:
                raise ValueError('Direct download requires an HTTPS URL without credentials')
            provider = 'https'
        entries.append({**item, 'provider': provider})
    for item in lock.get('local_files', []):
        path = PurePosixPath(_relative(item.get('path')))
        if len(path.parts) < 2 or path.parts[0] != 'assets':
            raise ValueError('Local resource paths must be beneath repository assets/')
        entries.append({**item, 'provider': 'local'})

    selected, destinations = [], set()
    for entry in entries:
        backends = entry.get('pose_backends')
        if backends is not None:
            if (not isinstance(backends, list) or not backends
                    or any(value not in {'foundationpose', 'wapr'} for value in backends)):
                raise ValueError('Download pose_backends must select foundationpose and/or wapr')
            if pose_backend not in backends:
                continue
        if entry.get('group') not in {'models', 'assets'}:
            raise ValueError('Every download needs a models/assets group')
        if (not isinstance(entry.get('binding'), str) or not entry['binding']
                or not re.fullmatch(r'[0-9a-f]{64}', entry.get('sha256', ''))
                or type(entry.get('bytes')) is not int or entry['bytes'] < 0):
            raise ValueError('Each download needs a binding, byte count and SHA-256')
        _relative(entry.get('relative_path'), allow_empty=True)
        if only != 'all' and entry['group'] != only:
            continue
        if entry['provider'] == 'local':
            _local_source(entry, repository)
        target = _destination(entry, bindings)
        identity = target.resolve()
        if identity in destinations:
            raise ValueError(f'Duplicate resource destination: {entry["binding"]}/{entry["relative_path"]}')
        destinations.add(identity)
        selected.append((entry, target))
    return selected


def _matches(path, entry):
    if not path.is_file() or path.stat().st_size != entry['bytes']:
        return False
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest() == entry['sha256']


def _fetch(entry, destination, bindings, repository):
    """Write one transfer to staging; authentication stays in upstream clients."""
    if entry['provider'] == 'local':
        shutil.copyfile(_local_source(entry, repository), destination)
    elif entry['provider'] == 'huggingface':
        if not bindings.get('HF_CACHE') or not bindings.get('CACHE_ROOT'):
            raise ValueError('HF_CACHE and CACHE_ROOT bindings are required for Hugging Face downloads')
        # Set data-cache locations before lazy imports; leave HF_HOME/token
        # configuration alone so the user's existing login remains available.
        os.environ['HF_XET_CACHE'] = str(Path(bindings['CACHE_ROOT']).expanduser().absolute() / 'huggingface-xet')
        os.environ['HF_ASSETS_CACHE'] = str(Path(bindings['CACHE_ROOT']).expanduser().absolute() / 'huggingface-assets')
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as error:
            raise RuntimeError('Install requirements-setup.txt to download Hugging Face resources') from error
        cached = hf_hub_download(repo_id=entry['repo_id'], repo_type=entry['repo_type'],
                                 revision=entry['revision'], filename=entry['path'],
                                 cache_dir=str(Path(bindings['HF_CACHE']).expanduser().absolute()))
        shutil.copyfile(cached, destination)
    elif entry['provider'] == 'gdrive':
        try:
            import gdown
        except ImportError as error:
            raise RuntimeError('Install requirements-setup.txt to download FoundationPose resources') from error
        # Passing our stream avoids gdown's additional .part files. Cookies and
        # their cache are disabled; the only transfer output is our staging file.
        with destination.open('wb') as output:
            result = gdown.download(id=entry['gdrive_id'], output=output,
                                    quiet=True, use_cookies=False, resume=False)
        if result is None:
            raise OSError('Google Drive did not return the requested file')
    else:
        with urlopen(entry['url'], timeout=120) as source, destination.open('wb') as output:
            shutil.copyfileobj(source, output, length=1024 * 1024)


def download_resources(repository, bindings, *, only='all', verify_only=False, fetch=None,
                       pose_backend='foundationpose'):
    """Verify or acquire the selected lock entries; ``fetch`` is an offline test seam.

    Fetch receives a validated descriptor and a temporary Path to populate.
    Publication uses an exclusive hard link, so concurrent new files are never
    replaced. Verification needs only the Python standard library.
    """
    repository = Path(repository)
    lock = json.loads((repository / 'environments/downloads.lock.json').read_text())
    selected = _entries(lock, bindings, only, repository, pose_backend)
    existing = set()
    # Refuse changed originals before downloading any other missing resource.
    for entry, target in selected:
        if target.exists() or target.is_symlink():
            if not _matches(target, entry):
                raise FileExistsError(f'Existing resource differs from lock; preserved: {target}')
            existing.add(target)

    files = []
    for entry, target in selected:
        row = {key: entry[key] for key in ('binding', 'relative_path', 'bytes', 'sha256')}
        if target in existing:
            row['status'] = 'verified'
        elif verify_only:
            row['status'] = 'missing'
        else:
            # Recheck containment immediately before filesystem mutations.
            if _destination(entry, bindings) != target:
                raise ValueError('Resource binding changed during acquisition')
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(prefix='.gap-download-', dir=target.parent)
            os.close(fd)
            staging = Path(temporary)
            try:
                if fetch is None:
                    _fetch(entry, staging, bindings, repository)
                else:
                    fetch(entry, staging)
                if not _matches(staging, entry):
                    raise ValueError(f'Download hash or size differs from lock: {entry["binding"]}/{entry["relative_path"]}')
                if _destination(entry, bindings) != target:
                    raise ValueError('Resource binding changed during acquisition')
                with staging.open('rb') as stream:
                    os.fsync(stream.fileno())
                os.link(staging, target)
            finally:
                staging.unlink(missing_ok=True)
            row['status'] = 'installed' if entry['provider'] == 'local' else 'downloaded'
        files.append(row)
    return {'schema_version': 1, 'ok': all(row['status'] != 'missing' for row in files),
            'only': only, 'verify_only': verify_only, 'pose_backend': pose_backend, 'files': files}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bindings', type=Path, required=True,
                        help='Private bindings JSON or configured JSON containing a bindings object')
    parser.add_argument('--only', choices=['models', 'assets', 'all'], default='all')
    parser.add_argument('--verify-only', action='store_true',
                        help='Check existing files without network or filesystem writes')
    parser.add_argument('--pose-backend', choices=('foundationpose', 'wapr'), default='foundationpose',
                        help='Select backend-specific model resources (default: foundationpose)')
    args = parser.parse_args(argv)
    try:
        bindings = json.loads(args.bindings.read_text())
        bindings = bindings.get('bindings', bindings)
        result = download_resources(Path(__file__).resolve().parents[1], bindings,
                                    only=args.only, verify_only=args.verify_only,
                                    pose_backend=args.pose_backend)
    except (OSError, ValueError, RuntimeError) as error:
        print(f'Resource acquisition failed: {error}', file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0 if result['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
