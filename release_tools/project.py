"""Portable configuration and immutable native experiment launch (stdlib only)."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from .materialize import expand, materialize
from .resources import prepare_resources


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def utc():
    return datetime.now(timezone.utc).isoformat()


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def reuse_bindings(data):
    """Existing installation convention, without a machine/user-specific prefix."""
    data = Path(data).expanduser().absolute()
    relative = {
        'CACHE_ROOT': 'cache', 'HF_CACHE': 'huggingface',
        'SAM3_CHECKPOINT': 'outputs/warehouse/sam3_curobov2_lift100_unchecked_01/models/sam3/sam3.pt',
        'SAM3_REPOSITORY': 'outputs/warehouse/sam3_curobov2_lift100_unchecked_01/vendor/sam3',
        'SOURCE_SCENARIO': 'outputs/warehouse/web_layouts_03/site/02_uniform_default/scenario.json',
        'H2017_ROBOT_USD': 'outputs/final/h2017_vision_assets/h2017_six_cup_pbr.usdc',
        'A0912_ROBOT_USD': 'assets/warehouse/a0912_stationary.usdc',
        'FOUNDATIONPOSE_REFERENCE_ROOT': 'assets/warehouse/foundationpose/web_layouts_03',
        'FOUNDATIONPOSE_MODEL_ROOT': 'models/foundationpose',
        'WAPR_CACHE_DIR': 'wapr',
        'GRASPGEN_TRAINING_RUN': 'training/graspgen_sixcup_v1/models/run_01',
        'VISION_TEXTURES': 'assets/h2017_vision/textures',
        'ZIVID_ASSET_ROOT': 'assets/warehouse/zivid',
        'BASELINE_ROBOT_ASSETS': 'assets/h2017_baseline',
        'DOOSAN_REPOSITORY': 'vendor/h2017/doosan-robot2',
        'FOUNDATIONPOSE_REPOSITORY': 'vendor/FoundationPose',
        'WAPR_REPOSITORY': 'vendor/WAPR',
        'GRASPGEN_REPOSITORY': 'vendor/GraspGen',
        'CUROBO_REPOSITORY': 'vendor/curobo-v0.8.0',
        'GRASPGEN_MODEL_ROOT': 'models/graspgen',
        'CUDA_TOOLKIT': 'toolchains/cuda-12.8',
        'RUNTIME_ASSET_ROOT': 'release-assets/runtime-resources',
        'PERCEPTION_ENV': 'envs/perception',
    }
    for token, name in [('ISAAC', 'isaac-overlay'), ('FOUNDATIONPOSE', 'foundationpose'), ('WAPR', 'wapr'),
                        ('GRASPGEN', 'graspgen'), ('SAM3', 'sam3-lift100-01'), ('CUROBO', 'curobo-v080')]:
        relative[token + '_PYTHON'] = f'envs/{name}/bin/python'
    return {'DATA_ROOT': str(data), **{k: str(data / v) for k, v in relative.items()}}


def configure(repository, *, bindings_file=None, reuse_data=None, data_root=None,
              zivid_repo=None, skills_repo=None, pose_backend='foundationpose'):
    if pose_backend not in ('foundationpose', 'wapr'):
        raise ValueError('Pose backend must be foundationpose or wapr')
    values = reuse_bindings(reuse_data) if reuse_data else {}
    if bindings_file:
        document = read_json(bindings_file)
        values.update(document.get('bindings', document))
    for key, value in [('ZIVID_REPOSITORY', zivid_repo), ('OPEN_ROBOT_SKILLS_REPOSITORY', skills_repo)]:
        if value:
            values[key] = str(Path(value).expanduser().absolute())
    if not values:
        raise ValueError('Provide --bindings or --reuse-data-root; see docs/environment.md')
    # Keep venv/bin/python spelling. Resolving it changes sys.prefix to the base interpreter.
    for key, value in values.items():
        if not re.fullmatch(r'[A-Z][A-Z0-9_]*', key) or not isinstance(value, str):
            raise ValueError(f'Invalid path binding: {key}')
        values[key] = str(Path(value).expanduser().absolute())
    values.pop('RUNTIME_ROOT', None)
    if pose_backend == 'foundationpose':
        values.setdefault('FOUNDATIONPOSE_MODEL_ROOT', str(Path(values['DATA_ROOT']) / 'models/foundationpose'))
    output = Path(data_root or (Path(values['DATA_ROOT']) / 'release-runs')).expanduser().absolute()
    if output.is_relative_to(repository):
        raise ValueError('Keep generated artifacts outside this repository, under /DATA when available')
    # These bindings are writable output locations, not downloaded inputs.
    # Prepare them before doctor checks their existence and before saving a
    # configuration that could otherwise be unusable on a newly set-up host.
    for token in ('CACHE_ROOT', 'HF_CACHE'):
        if token in values:
            Path(values[token]).mkdir(parents=True, exist_ok=True)
    # Legacy FoundationPose binding files are accepted here and diagnosed by
    # doctor as before. A WAPR selection is new and must never silently fall
    # back to FoundationPose paths.
    required = () if pose_backend == 'foundationpose' else ('WAPR_PYTHON', 'WAPR_REPOSITORY', 'WAPR_CACHE_DIR')
    missing = [token for token in required if token not in values]
    if missing:
        raise ValueError(f'Missing {pose_backend} bindings: {", ".join(missing)}')
    config = {'schema_version': 1, 'artifact_root': str(output),
              'pose_backend': pose_backend, 'bindings': values}
    write_json(repository / '.local/config.json', config)
    output.mkdir(parents=True, exist_ok=True)
    link = repository / '.local/artifacts'
    if link.is_symlink():
        link.unlink()
    if not link.exists():
        link.symlink_to(output, target_is_directory=True)
    return config


def load_config(repository):
    path = repository / '.local/config.json'
    if not path.is_file():
        raise ValueError('Run configure first; see README.md')
    return read_json(path)


def runtime_links(bindings, *, pose_backend='foundationpose'):
    if pose_backend not in ('foundationpose', 'wapr'):
        raise ValueError('Pose backend must be foundationpose or wapr')
    links = []
    pose = ('foundationpose', 'FOUNDATIONPOSE') if pose_backend == 'foundationpose' else ('wapr', 'WAPR')
    for name, token in [('isaac', 'ISAAC'), pose,
                        ('graspgen', 'GRASPGEN'), ('sam3', 'SAM3')]:
        links.append({'destination': f'.venv-{name}',
                      'source': str(Path(bindings[token + '_PYTHON']).parent.parent), 'required': True})
    for destination, token in [
        ('examples/isaac_h2017_palletizing/vendor/doosan-robot2', 'DOOSAN_REPOSITORY'),
        ('examples/isaac_h2017_vision/textures', 'VISION_TEXTURES'),
        ('examples/isaac_h2017_palletizing/assets', 'BASELINE_ROBOT_ASSETS'),
    ]:
        links.append({'source': bindings[token], 'destination': destination, 'required': True})
    return links


def materialize_runtime(repository, target, bindings, *, runtime_links, pose_backend):
    """Pass backend selection when supported by the source-map assembler."""
    options = {'runtime_links': runtime_links}
    if 'pose_backend' in inspect.signature(materialize).parameters:
        options['pose_backend'] = pose_backend
    return materialize(repository, target, bindings, **options)


def runtime_environment(runtime, bindings, parent=None):
    env = dict(os.environ if parent is None else parent)
    # Put exported engines first; don't leak an old workspace's PYTHONPATH.
    env.update(PYTHONPATH=os.pathsep.join(map(str, [runtime, runtime / 'gap-core/src'])),
               GAP_SKILLS_PATH=bindings['OPEN_ROBOT_SKILLS_REPOSITORY'],
               PYTHONDONTWRITEBYTECODE='1', HF_HOME=bindings['HF_CACHE'],
               XDG_CACHE_HOME=bindings['CACHE_ROOT'], CUDA_HOME=bindings['CUDA_TOOLKIT'],
               CUDA_PATH=bindings['CUDA_TOOLKIT'],
               TORCH_EXTENSIONS_DIR=str(Path(bindings['CACHE_ROOT']) / 'torch_extensions'),
               TORCH_HOME=str(Path(bindings['CACHE_ROOT']) / 'torch'),
               WAPR_CACHE_DIR=bindings.get('WAPR_CACHE_DIR', str(Path(bindings['CACHE_ROOT']) / 'wapr')),
               WAPR_BACKEND='torch', WAPR_RENDERER='ogl')
    if 'WAPR_REPOSITORY' in bindings:
        env['WAPR_REPOSITORY'] = bindings['WAPR_REPOSITORY']
    else:
        env.pop('WAPR_REPOSITORY', None)
    toolkit = Path(bindings['CUDA_TOOLKIT'])
    for name, subdirectory in [('PATH', 'bin'), ('LD_LIBRARY_PATH', 'lib64')]:
        selected = str(toolkit / subdirectory)
        inherited = [p for p in env.get(name, '').split(os.pathsep) if p and p != selected]
        env[name] = os.pathsep.join([selected, *inherited])
    return env


def validate_name(name):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', name):
        raise ValueError('Use a unique run name containing letters, digits, underscore or hyphen')
    return name


def command_for(runtime, run, boxes, profile, bindings, *, gui=True):
    if type(boxes) is not int or not 1 <= boxes <= 24:
        raise ValueError('boxes must be an integer in 1..24')
    values = dict(bindings, RUNTIME_ROOT=str(runtime))
    # The public display mode takes precedence over profile flags. The native
    # runner uses absence of --gui for headless mode and has no --headless flag.
    arguments = [expand(str(value), values) for value in profile['arguments']
                 if str(value) not in ('--gui', '--headless')]
    if gui:
        arguments.append('--gui')
    return [str(runtime / '.venv-isaac/bin/python'),
            str(runtime / 'examples/isaac_warehouse/launch_trial.py'),
            '--output', str(run), '--timeout-seconds', str(profile['timeout_seconds']),
            '--limit', str(boxes), *arguments]


def profile_pose_backend(profile):
    arguments = list(map(str, profile.get('arguments', [])))
    indexes = [index for index, value in enumerate(arguments) if value == '--pose-backend']
    if not indexes:
        return 'foundationpose'
    if len(indexes) != 1 or indexes[0] + 1 >= len(arguments):
        raise ValueError('Profile must select exactly one --pose-backend')
    backend = arguments[indexes[0] + 1]
    if backend not in ('foundationpose', 'wapr'):
        raise ValueError(f'Unsupported profile pose backend: {backend}')
    return backend


def source_hashes(snapshot):
    suffixes = {'.py', '.json', '.yaml', '.yml', '.urdf', '.toml', '.usd', '.usda',
                '.usdc', '.npz', '.obj', '.stl', '.ply'}
    return {str(p.relative_to(snapshot)): file_hash(p)
            for p in sorted(snapshot.rglob('*')) if p.is_file() and not p.is_symlink()
            and p.suffix in suffixes and '__pycache__' not in p.parts
            and not any(x.startswith('.venv') for x in p.parts)}


def resource_sample():
    sample = {'utc': utc()}
    for name, query in [('gpu', '--query-gpu=name,memory.used,memory.total,utilization.gpu'),
                        ('processes', '--query-compute-apps=pid,process_name,used_memory')]:
        try:
            result = subprocess.run(['nvidia-smi', query, '--format=csv,noheader'],
                                    capture_output=True, text=True, timeout=5)
            sample[name] = {'returncode': result.returncode, 'output': result.stdout.strip()}
        except (OSError, subprocess.TimeoutExpired) as error:
            sample[name] = {'probe_error': str(error)}
    return sample


def preview_launch(repository, *, name, boxes=24, profile_path=None, graph_path=None, gui=True,
                   pose_backend=None):
    """Resolve launch inputs without creating a run, checking a GPU, or spawning Isaac."""
    from .graphs import read_build
    name = validate_name(name)
    config = load_config(repository)
    artifact = read_build(repository, graph_path) if graph_path else None
    root = Path(config['artifact_root'])
    runtime = root / 'snapshots' / name / 'graph-as-policy'
    run = root / 'runs' / name
    if run.exists() or runtime.parent.exists():
        raise FileExistsError('Run names are immutable; choose a new name')
    configured = config.get('pose_backend', 'foundationpose')
    selected = pose_backend or configured
    profile = read_json(profile_path or repository / ('configs/organized24-wapr.json'
                        if selected == 'wapr' else 'configs/organized24.json'))
    if profile_pose_backend(profile) != selected or selected != configured:
        raise ValueError('Launch profile, --pose-backend and configured setup backend must match')
    return {'executed': False, 'dependencies_checked': False, 'run': str(run), 'gui': gui,
            'graph': artifact['path'] if artifact else None,
            'graph_sha256': artifact['sha256'] if artifact else None,
            'command': command_for(runtime, run, boxes, profile, config['bindings'], gui=gui),
            'note': 'Actual launch creates relocated resource views before using these arguments'}


def launch(repository, *, name, boxes=24, profile_path=None, graph_path=None, gui=True,
           pose_backend=None):
    from .graphs import read_build, install_built_graph
    name = validate_name(name)
    config = load_config(repository)
    graph_artifact = read_build(repository, graph_path) if graph_path else None
    bindings = config['bindings']
    root = Path(config['artifact_root'])
    run, snapshot = root / 'runs' / name, root / 'snapshots' / name
    if run.exists() or snapshot.exists():
        raise FileExistsError('Run names are immutable; choose a new name')
    configured = config.get('pose_backend', 'foundationpose')
    selected = pose_backend or configured
    profile_path = profile_path or repository / ('configs/organized24-wapr.json'
                         if selected == 'wapr' else 'configs/organized24.json')
    profile = read_json(profile_path)
    if profile_pose_backend(profile) != selected or selected != configured:
        raise ValueError('Launch profile, --pose-backend and configured setup backend must match')
    runtime = snapshot / 'graph-as-policy'
    # Isaac Sim requires X11/XWayland on Linux and otherwise silently forces
    # --no-window, even when WAYLAND_DISPLAY is available.
    if gui and sys.platform.startswith('linux') and not os.environ.get('DISPLAY'):
        raise ValueError('Isaac Sim GUI requires DISPLAY from an X11/XWayland desktop session. '
                         'Run from that desktop session, or add --headless to run without a window.')
    # Setup validation is outside the task graph; no online task verification.
    from .doctor import inspect
    setup_report = inspect(repository, config, hash_assets=True, pose_backend=selected)
    if not setup_report['passed']:
        failed = [row for row in setup_report.get('checks', []) if not row['passed']]
        raise ValueError('Dependency setup check failed: ' + json.dumps(failed or setup_report))
    resources = prepare_resources(snapshot / 'resources', bindings, pose_backend=selected)
    bindings = resources['bindings']
    command = command_for(runtime, run, boxes, profile, bindings, gui=gui)
    # All path/compile checks finish before starting the simulator.
    build = materialize_runtime(repository, runtime, bindings,
                                runtime_links=runtime_links(bindings, pose_backend=selected),
                                pose_backend=selected)
    if graph_artifact:
        install_built_graph(runtime, graph_artifact, build)
    run.mkdir(parents=True)
    source = source_hashes(snapshot)
    write_json(run / 'source_manifest.json', source)
    write_json(run / 'profile.json', profile)
    write_json(run / 'setup_check.json', setup_report)
    receipt = {'started_utc': utc(), 'command': command, 'runtime': str(runtime),
               'launcher_sha256': file_hash(Path(__file__)),
               'source_count': len(source), 'source_manifest_sha256': file_hash(run / 'source_manifest.json'),
               'capture_only': False, 'gui': gui, 'requested_transfers': boxes, 'runtime_verification': 'none',
               'resource_policy': 'Shared GPU; contention recorded. No controlled speedup claim.',
               'completion_semantics': 'Command execution; physical outcomes evaluated offline only',
               'profile_sha256': file_hash(run / 'profile.json'),
               'resource_build_sha256': file_hash(resources['receipt_path']),
               'release_build_sha256': file_hash(runtime / 'release_build.json')}
    if graph_artifact:
        receipt['graph_artifact'] = {'path': graph_artifact['path'], 'sha256': graph_artifact['sha256']}
    write_json(run / 'launch_receipt.json', receipt)
    print(json.dumps({'run': str(run), 'snapshot': str(runtime),
                      'modified_sources': build.get('modified_source_files', [])}), flush=True)
    env = runtime_environment(runtime, bindings)
    start = time.monotonic()
    with (run / 'supervisor.log').open('w') as log, (run / 'resource_monitor.jsonl').open('w') as monitor:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=runtime, env=env)
        receipt['pid'] = process.pid
        write_json(run / 'launch_receipt.json', receipt)
        while True:
            monitor.write(json.dumps(resource_sample()) + '\n')
            monitor.flush()
            try:
                code = process.wait(timeout=30)
                break
            except subprocess.TimeoutExpired:
                continue
    receipt.update(closed_utc=utc(), returncode=code, wall_seconds=time.monotonic() - start,
                   snapshot_sources_unchanged=source_hashes(snapshot) == source)
    write_json(run / 'launch_closure.json', receipt)
    return code, run
