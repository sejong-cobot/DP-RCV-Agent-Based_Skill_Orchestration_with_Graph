"""Opt-in manual control configuration and source snapshots (stdlib only)."""
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess


def from_args(repository, args):
    keyboard = getattr(args, 'keyboard_intervention', False)
    if not args.vr_intervention and (args.vr_teleop_repo or args.vr_xr_experience):
        raise ValueError('VR paths require --vr-intervention')
    if not args.vr_intervention and not keyboard:
        return None
    if not math.isfinite(args.intervention_timeout) or args.intervention_timeout <= 0:
        raise ValueError('--intervention-timeout must be finite and positive')
    common = {'trigger': args.intervention_trigger, 'timeout_s': args.intervention_timeout}
    if keyboard:
        if args.vr_intervention:
            raise ValueError('Choose keyboard or VR intervention')
        if args.headless:
            raise ValueError('--keyboard-intervention requires the simulator GUI; omit --headless')
        return {'backend': 'keyboard', **common}
    if not 1 <= args.vr_port <= 65535:
        raise ValueError('--vr-port must be in 1..65535')
    root = (args.vr_teleop_repo or repository.parent / 'DP-RCV-VR_Teleoperation').expanduser().resolve()
    config = repository / '.local/config.json'
    bindings = json.loads(config.read_text()).get('bindings', {}) if config.is_file() else {}
    isaaclab = Path(bindings.get('ISAACLAB_REPOSITORY', root.parent / 'IsaacLab'))
    experience = args.vr_xr_experience or isaaclab / 'apps' / (
        'isaaclab.python.xr.openxr.headless.kit' if args.headless else 'isaaclab.python.xr.openxr.kit')
    options = {'backend': 'vr', 'vr_repo': str(root), 'xr_experience': str(experience.expanduser().resolve()),
               **common,
               'controller': args.vr_controller, 'host': args.vr_host,
               'port': args.vr_port, 'namespace': args.vr_namespace}
    validate(options)
    return options


def validate(options, runtime=False):
    backend = options.get('backend', 'vr')
    if backend not in ('vr', 'keyboard'):
        raise ValueError('Intervention backend must be vr or keyboard')
    if options.get('trigger', 'both') not in ('both', 'request', 'error'):
        raise ValueError('Intervention trigger must be both, request or error')
    timeout = float(options.get('timeout_s', 900))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('Intervention timeout must be finite and positive')
    if backend == 'keyboard':
        return
    root = Path(options['vr_repo'])
    if not (root / 'src/doosan_teleop/teleop/embedded.py').is_file():
        raise ValueError('VR checkout needs the embedded handover API: ' + str(root))
    if runtime:
        if not Path(options['xr_experience']).is_file():
            raise ValueError('Install the VR repository IsaacLab revision, or set --vr-xr-experience')
        resource = ('.ros2/install/setup.bash' if options['controller'] == 'ros'
                    else '.ros2/sdk/libdoosan_ik.so')
        if not (root / resource).is_file():
            raise ValueError('Prepare the VR repository IK backend: missing ' + str(root / resource))


def prepare(runtime, options):
    """Freeze VR Python sources; keep installed native SDK/ROS resources external."""
    from .project import write_json
    validate(options, runtime=True)
    if options.get('backend', 'vr') == 'keyboard':
        write_json(runtime / 'intervention.json', options)
        return dict(options)
    source = Path(options['vr_repo'])
    target = runtime / 'vr-teleop'
    target.mkdir()
    for relative in ('src/doosan_teleop/__init__.py', 'LICENSE'):
        dest = target / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, dest)
    shutil.copytree(source / 'src/doosan_teleop/teleop', target / 'src/doosan_teleop/teleop',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (target / 'scripts').mkdir()
    for name in ('doosan_sdk_ik_worker.py', 'doosan_ik_worker.py'):
        shutil.copy2(source / 'scripts' / name, target / 'scripts' / name)
    (target / '.ros2').symlink_to(source / '.ros2', target_is_directory=True)
    code = {str(p.relative_to(target)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in target.rglob('*.py') if '.ros2' not in p.parts}
    commit = subprocess.run(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True, capture_output=True)
    write_json(target / 'source_receipt.json', {'repository': str(source),
        'base_commit': commit.stdout.strip() if commit.returncode == 0 else None,
        'source_sha256': code, 'native_resources': str(source / '.ros2'),
        'xr_experience_sha256': hashlib.sha256(Path(options['xr_experience']).read_bytes()).hexdigest(),
        'native_entry_sha256': hashlib.sha256((source / (
            '.ros2/install/setup.bash' if options['controller'] == 'ros'
            else '.ros2/sdk/libdoosan_ik.so')).read_bytes()).hexdigest(),
        'note': 'Local source edits are included and hashed; native SDK/ROS resources remain external'})
    relocated = dict(options, vr_repo=str(target))
    write_json(runtime / 'intervention.json', relocated)
    return relocated
