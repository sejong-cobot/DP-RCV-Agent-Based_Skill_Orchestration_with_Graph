"""Read-only dependency checks and CPU-only assembled import-origin check."""
import json
import hashlib
from pathlib import Path
import subprocess
import tempfile

from .materialize import expand
from .project import (file_hash, materialize_runtime, read_json,
                      runtime_environment, runtime_links)
from .resources import prepare_resources


def inspect(repository, config, *, hash_assets=False, pose_backend=None):
    root = Path(config['artifact_root']) / 'doctor'
    root.mkdir(parents=True, exist_ok=True)
    # Metadata probes need the launcher's clean search path, even before the
    # application sources can be assembled. No model code is imported here.
    with tempfile.TemporaryDirectory(prefix='metadata-', dir=root) as temporary:
        return _inspect(repository, config, Path(temporary), hash_assets=hash_assets,
                        pose_backend=pose_backend or config.get('pose_backend', 'foundationpose'))


def _inspect(repository, config, metadata_root, *, hash_assets=False,
             pose_backend='foundationpose'):
    if pose_backend not in ('foundationpose', 'wapr'):
        raise ValueError('Pose backend must be foundationpose or wapr')
    bindings = config['bindings']
    required = set(read_json(repository / 'manifests/source-map.json')['required_tokens'])
    required |= {'ISAAC_PYTHON', 'GRASPGEN_PYTHON', 'SAM3_PYTHON',
                 'OPEN_ROBOT_SKILLS_REPOSITORY', 'DOOSAN_REPOSITORY', 'BASELINE_ROBOT_ASSETS',
                 'VISION_TEXTURES', 'SOURCE_SCENARIO', 'SAM3_CHECKPOINT', 'SAM3_REPOSITORY',
                 'FOUNDATIONPOSE_REFERENCE_ROOT', 'RUNTIME_ASSET_ROOT'}
    required |= ({'FOUNDATIONPOSE_PYTHON'}
                 if pose_backend == 'foundationpose' else
                 {'WAPR_PYTHON', 'WAPR_REPOSITORY', 'WAPR_CACHE_DIR'})
    missing = sorted(required - set(bindings))
    if missing:
        return {'passed': False, 'missing_bindings': missing}
    metadata_env = runtime_environment(metadata_root, bindings)
    records = []
    for token in sorted(required):
        path = Path(bindings[token])
        records.append({'check': 'binding', 'token': token, 'path': str(path), 'passed': path.exists()})
    resources = read_json(repository / 'manifests/source-map.json')['external_resources']
    if pose_backend == 'wapr':
        resources = [row for row in resources
                     if '@@FOUNDATIONPOSE_REPOSITORY@@' not in row.get('path', row.get('source', ''))]
    models = read_json(repository / 'environments/models.lock.json')['files']
    models = [row for row in models if not (
        pose_backend == 'wapr' and row['path'].startswith('@@FOUNDATIONPOSE_MODEL_ROOT@@/'))
        and not (pose_backend == 'foundationpose' and row['path'].startswith('@@WAPR_CACHE_DIR@@/'))]
    for row in [*resources, *models]:
        value = row.get('path', row.get('source'))
        try:
            path = Path(expand(value, bindings))
        except ValueError as error:
            records.append({'check': 'resource', 'template': value, 'passed': False, 'error': str(error)})
            continue
        passed = path.exists() or not row.get('required', True)
        record = {'check': 'resource', 'path': str(path), 'passed': passed}
        if hash_assets and path.is_file() and row.get('sha256'):
            record['actual_sha256'] = file_hash(path)
            record['expected_sha256'] = row['sha256']
            record['passed'] = record['actual_sha256'] == row['sha256']
        records.append(record)
    # FoundationPose loads weights relative to its real checkout, independently
    # of the model-root binding. Check that actual-opened location as well.
    for row in models if pose_backend == 'foundationpose' else []:
        prefix = '@@FOUNDATIONPOSE_MODEL_ROOT@@/'
        if not row['path'].startswith(prefix):
            continue
        path = Path(bindings['FOUNDATIONPOSE_REPOSITORY']) / 'weights' / row['path'][len(prefix):]
        record = {'check': 'actual_foundationpose_weight', 'path': str(path), 'passed': path.is_file()}
        if hash_assets and path.is_file():
            record.update(actual_sha256=file_hash(path), expected_sha256=row['sha256'])
            record['passed'] = record['actual_sha256'] == row['sha256']
        records.append(record)
    source_lock = read_json(repository / 'environments/sources.lock.json')
    for row in source_lock['repositories']:
        if (pose_backend == 'wapr' and row['name'] in {'FoundationPose', 'pytorch3d', 'nvdiffrast'}) \
                or (pose_backend == 'foundationpose' and row['name'] == 'WAPR'):
            continue
        template = row.get('path_template')
        if not template or '@@RUNTIME_ROOT@@' in template:
            continue
        try:
            path = expand(template, bindings)
        except ValueError:
            # Optional build-only checkout; binary/package ABI locks still apply.
            continue
        record = {'check': 'vendor_source_identity', 'component': row['name'], 'path': path}
        try:
            commit = subprocess.run(['git', '-C', path, 'rev-parse', 'HEAD'],
                                    capture_output=True, text=True, timeout=15)
            diff = subprocess.run(['git', '-C', path, 'diff', '--binary', 'HEAD'],
                                  capture_output=True, timeout=15)
            record.update(commit=commit.stdout.strip(), expected_commit=row['commit'],
                          patch_sha256=hashlib.sha256(diff.stdout).hexdigest(),
                          expected_patch_sha256=row['patch_sha256'])
            record['passed'] = (commit.returncode == 0 and diff.returncode == 0
                                and record['commit'] == row['commit']
                                and record['patch_sha256'] == row['patch_sha256'])
        except (OSError, subprocess.TimeoutExpired) as error:
            record.update(passed=False, error=str(error))
        records.append(record)
    for row in (read_json(repository / 'environments/native-extensions.lock.json')['files']
                if pose_backend == 'foundationpose' else []):
        value = row['path']
        env_prefix = '@@ENV_ROOT@@/foundationpose/'
        if value.startswith(env_prefix):
            path = Path(bindings['FOUNDATIONPOSE_PYTHON']).parent.parent / value[len(env_prefix):]
        else:
            path = Path(expand(value, bindings))
        record = {'check': 'native_extension_file', 'path': str(path),
                  'passed': path.is_file() and '.cpython-312-x86_64-linux-gnu.so' in path.name,
                  'scope': 'File/ABI name check; native loading is exercised by the inference smoke run'}
        if hash_assets and path.is_file():
            record.update(actual_sha256=file_hash(path), observed_reference_sha256=row['sha256'])
            record['matches_observed_build'] = record['actual_sha256'] == row['sha256']
        records.append(record)
    if pose_backend == 'wapr':
        native_root = Path(bindings['WAPR_CACHE_DIR']) / 'cache/native_build/ogl'
        libraries = list(native_root.glob('*/_gpu_render*.so'))
        records.append({'check': 'wapr_opengl_renderer', 'path': str(native_root),
                        'passed': bool(libraries),
                        'libraries': [str(path) for path in libraries],
                        'scope': 'Pinned WAPR defaults to OpenGL; nvdiffrast is not imported or checked'})
    try:
        result = subprocess.run([bindings['CUROBO_PYTHON'],
                                str(repository / 'release_tools/curobo_source_check.py'),
                                '--repository', bindings['CUROBO_REPOSITORY']],
                                env=metadata_env, cwd=metadata_root,
                                capture_output=True, text=True, timeout=30)
        detail = json.loads(result.stdout) if result.returncode == 0 else {'stderr': result.stderr,
                                                                        'stdout': result.stdout}
        records.append({'check': 'installed_curobo_source_identity',
                        'passed': result.returncode == 0 and detail.get('passed') is True, 'detail': detail})
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        records.append({'check': 'installed_curobo_source_identity', 'passed': False, 'error': str(error)})
    index = read_json(repository / 'environments/environment-lock.json')
    for entry in index['environments']:
        if entry['role'] != 'runtime':
            continue
        if entry['name'] == ('wapr' if pose_backend == 'foundationpose' else 'foundationpose'):
            continue
        lock = read_json(repository / 'environments' / entry['lock_file'])
        try:
            executable = expand(lock['python_executable_template'], bindings)
            versions = entry['selected_visible_distributions']
            code = ('import importlib.metadata as m,json,platform,sys; '
                    'names=json.loads(sys.argv[1]); '
                    'print(json.dumps({"python":platform.python_version(), '
                    '"versions":{n:m.version(n) for n in names}}))')
            result = subprocess.run([executable, '-c', code, json.dumps(list(versions))],
                                    env=metadata_env, cwd=metadata_root,
                                    capture_output=True, text=True, timeout=30)
            actual = json.loads(result.stdout) if result.returncode == 0 else {}
            passed = (result.returncode == 0 and actual.get('versions') == versions
                      and actual.get('python') == index['python'])
            records.append({'check': 'effective_environment_versions', 'environment': entry['name'],
                            'passed': passed, 'actual': actual, 'expected': versions,
                            'stderr': result.stderr})
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            records.append({'check': 'effective_environment_versions', 'environment': entry['name'],
                            'passed': False, 'error': str(error)})
    if all(row['passed'] for row in records):
        root = Path(config['artifact_root']) / 'doctor'
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='cpu-', dir=root) as temp:
            runtime = Path(temp) / 'graph-as-policy'
            view = prepare_resources(Path(temp) / 'resources', bindings,
                                     pose_backend=pose_backend)
            effective = view['bindings']
            build = materialize_runtime(repository, runtime, effective,
                                        runtime_links=runtime_links(effective, pose_backend=pose_backend),
                                        pose_backend=pose_backend)
            code = (
                'import importlib.util,json,sys; from pathlib import Path; '
                'root=Path(sys.argv[1]).resolve(); '
                'origins={name:importlib.util.find_spec(name).origin for name in ("gap","gap_core")}; '
                'ok=all(Path(v).resolve().is_relative_to(root) for v in origins.values()); '
                'print(json.dumps({"origins":origins,"passed":ok,"prefix":sys.prefix})); '
                'sys.exit(0 if ok else 1)'
            )
            for token in ['ISAAC_PYTHON', 'FOUNDATIONPOSE_PYTHON' if pose_backend == 'foundationpose'
                          else 'WAPR_PYTHON']:
                try:
                    result = subprocess.run([bindings[token], '-c', code, str(runtime)],
                        env=runtime_environment(runtime, effective), cwd=runtime,
                        capture_output=True, text=True, timeout=60)
                    records.append({'check': 'effective_import_origins', 'python': token,
                                    'passed': result.returncode == 0, 'stdout': result.stdout,
                                    'stderr': result.stderr, 'returncode': result.returncode})
                except (OSError, subprocess.TimeoutExpired) as error:
                    records.append({'check': 'effective_import_origins', 'python': token,
                                    'passed': False, 'error': str(error)})
            records.append({'check': 'source_assembly', 'passed': True,
                            'files': build['files_written'], 'links': build['links_created'],
                            'modified_sources': build['modified_source_files']})
    return {'passed': all(row['passed'] for row in records), 'hash_assets': hash_assets,
            'pose_backend': pose_backend,
            'scope': 'CPU paths, optional hashes and effective GaP import origins; no GPU inference test',
            'checks': records}
