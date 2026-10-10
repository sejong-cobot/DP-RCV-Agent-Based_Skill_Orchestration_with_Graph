"""Compare installed cuRobo Python/config bytes to the pinned checkout, on CPU."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess


def inspect(repository):
    repository = Path(repository)
    distribution = importlib.metadata.distribution('nvidia-curobo')
    paths = subprocess.check_output(['git', '-C', str(repository), 'ls-files', '-z', 'curobo'],
                                    text=True).split('\0')
    suffixes = {'.py', '.yaml', '.yml', '.json', '.urdf', '.toml'}
    selected = sorted(path for path in paths if Path(path).suffix in suffixes)
    missing, changed, records = [], [], {}
    for relative in selected:
        installed = Path(distribution.locate_file(relative))
        source = repository / relative
        if not installed.is_file():
            missing.append(relative)
            continue
        data = installed.read_bytes()
        records[relative] = hashlib.sha256(data).hexdigest()
        if data != source.read_bytes():
            changed.append(relative)
    return {'passed': bool(selected) and not missing and not changed,
            'files_compared': len(records), 'missing': missing, 'different': changed,
            'installed_root': str(distribution.locate_file('curobo')),
            'file_hashes_sha256': hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest(),
            'scope': 'All tracked installed Python/config files; CUDA extension binaries are host builds'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', type=Path, required=True)
    args = parser.parse_args()
    report = inspect(args.repository)
    print(json.dumps(report))
    raise SystemExit(0 if report['passed'] else 1)
