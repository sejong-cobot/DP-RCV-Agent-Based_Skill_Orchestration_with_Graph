"""Read-only physical evaluation of a closed, individually snapshotted migration run."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

if __package__:
    from .source_fidelity import audit_source_fidelity
else:
    from source_fidelity import audit_source_fidelity


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class Evidence:
    def __init__(self):
        self.hashes = {}
        self.absent = set()

    def bind(self, path, expected=None):
        path = Path(path).resolve()
        digest = sha(path)
        require(path not in self.absent, f'Previously absent evidence appeared: {path}')
        require(path not in self.hashes or self.hashes[path] == digest, f'Evidence changed: {path}')
        require(expected is None or digest == expected, f'Evidence hash differs: {path}')
        self.hashes[path] = digest
        return digest

    def read(self, path, default=None, lines=False):
        path = Path(path).resolve()
        if not path.is_file():
            require(path not in self.hashes, f'Evidence disappeared: {path}')
            self.absent.add(path)
            return default
        digest = self.bind(path)
        data = path.read_bytes()
        require(hashlib.sha256(data).hexdigest() == digest, f'Evidence changed during read: {path}')
        return [json.loads(row) for row in data.splitlines() if row.strip()] if lines else json.loads(data)

    def read_bytes(self, path):
        path = Path(path).resolve()
        digest = self.bind(path)
        data = path.read_bytes()
        require(hashlib.sha256(data).hexdigest() == digest, f'Evidence changed during read: {path}')
        return data

    def verify(self):
        for path, digest in list(self.hashes.items()):
            self.bind(path, digest)
        require(not any(p.exists() for p in self.absent), 'Previously absent evidence appeared')


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _json_scalar(value):
    # The frozen evaluator can return NumPy scalar verdicts on failed placements.
    # Keep NumPy optional for the release's stdlib-only tooling and unit tests.
    try:
        from numpy import generic
    except ImportError:
        pass
    else:
        if isinstance(value, generic):
            return value.item()
    raise TypeError(f'Object of type {type(value).__name__} is not JSON serializable')


def write_summary(output, summary):
    text = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False,
                      default=_json_scalar) + '\n'
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        stream.write(text)


def open_closed(run, evidence):
    launch = evidence.read(run/'launch_receipt.json')
    closure = evidence.read(run/'launch_closure.json')
    process = evidence.read(run/'process_status.json')
    require(all(isinstance(x, dict) for x in (launch, closure, process)), 'Native process closure is missing')
    require(type(process.get('returncode')) is int and type(closure.get('returncode')) is int
            and closure.get('closed_utc'), 'Native process is not closed')
    require(closure['returncode'] == (0 if process.get('clean_exit') is True else 1),
            'Supervisor closure differs from native clean-exit contract')
    require(closure.get('snapshot_sources_unchanged') is True, 'Snapshot changed during native run')
    for key in ('runtime', 'source_manifest_sha256', 'command', 'capture_only', 'requested_transfers'):
        require(key in launch and launch[key] == closure.get(key), f'Launch and closure differ: {key}')
    runtime = Path(closure['runtime']).resolve()
    manifest = evidence.read(run/'source_manifest.json')
    require(isinstance(manifest, dict) and bool(manifest), 'Missing source manifest')
    evidence.bind(run/'source_manifest.json', closure['source_manifest_sha256'])
    for name, digest in manifest.items():
        relative = Path(name)
        require(not relative.is_absolute() and '..' not in relative.parts, 'Source manifest path escape')
        evidence.bind(runtime.parent/relative, digest)
    command = closure['command']
    require(command[:2] == [str(runtime/'.venv-isaac/bin/python'),
                           str(runtime/'examples/isaac_warehouse/launch_trial.py')], 'Unknown native launcher')
    options = []
    i = 2
    while i < len(command):
        if command[i] in ('--output', '--timeout-seconds'):
            require(i+1 < len(command), 'Truncated launch option')
            i += 2
        else:
            options.append(command[i])
            i += 1
    require(process.get('command') == [str(runtime/'.venv-isaac/bin/python'),
            str(runtime/'examples/isaac_warehouse/run.py'), '--output', str(run), *options],
            'Actual native command differs from recorded launch')
    return closure, process, runtime, manifest


def barrier_report(run, runtime, evidence):
    result = evidence.read(run/'result.json')
    if result.get('runtime_verification') == 'none':
        rows = evidence.read(run/'sensor_captures.jsonl', [], lines=True)
        return {'passed': None, 'required': False, 'runtime_verification': 'none',
                'checks': {}, 'recorded_captures': len(rows),
                'scope': 'Runtime capture approval disabled by request; no fresh-frame acceptance claimed.'}
    path = runtime/'examples/isaac_warehouse/audit_sensor_capture_barrier.py'
    evidence.bind(path)
    auditor = load(path, 'migration_capture_barrier_auditor')
    result = evidence.read(run/'result.json')
    rows = evidence.read(run/'sensor_captures.jsonl', [], lines=True)
    records = [auditor.inspect_row(row) for row in rows]
    rejections = sorted((run/'sensor_capture_rejections').glob('*.json'))
    for path in rejections:
        evidence.bind(path)
    declaration = result.get('sensor_capture_barrier', {})
    checks = {
        'run_declares_barrier': not auditor.profile_errors(declaration),
        'all_captures_use_declared_profile': all(row.get('capture_barrier', {}).get('profile', {}).get('profile')
            == declaration.get('profile') for row in rows),
        'captures_present': bool(records),
        'all_accepted_capture_clocks_pass': all(row['passed'] for row in records),
        'all_four_products_per_capture': sum(len(row['products']) for row in records) == len(records)*4,
        'no_capture_timeouts': not rejections,
    }
    return dict(passed=all(checks.values()), checks=checks, accepted_captures=len(records),
                native_products_checked=sum(len(row['products']) for row in records),
                capture_timeout_count=len(rejections), records=records,
                input_sha256={name: evidence.bind(run/name) for name in ('result.json', 'sensor_captures.jsonl')},
                scope='Saved foreground native camera/projector clocks only; background feed is separate.')


def validate_station_scope(evaluator, result, evaluation, closure):
    """Bind the evaluator's station coverage to its frozen scene contract.

    Legacy snapshots must still report three stations. Reduced coverage needs
    both a capable frozen evaluator and an explicit matching native launch.
    """
    resolver = getattr(evaluator, 'scene_contract', None)
    if callable(resolver):
        contract = resolver(result)
        require(evaluation.get('scene_contract') == contract,
                'Evaluator scene contract differs from the recorded result')
    else:
        require('scene_profile' not in result
                and result.get('layout', {}).get('instantiated_station_indices', [0, 1, 2]) == [0, 1, 2],
                'Frozen evaluator cannot validate an explicit reduced scene')
        contract = {'profile': 'warehouse', 'instantiated_station_indices': [0, 1, 2],
                    'idle_robot_indices': [0, 1, 2, 3], 'explicit': False}
    command = closure.get('command', [])
    require(isinstance(command, list), 'Native command is malformed')
    declared = [i for i, value in enumerate(command) if value == '--scene-profile']
    require(len(declared) <= 1 and (not declared or declared[0] + 1 < len(command)),
            'Native scene profile option is duplicated or truncated')
    launched = command[declared[0] + 1] if declared else 'warehouse'
    require(launched == contract['profile'], 'Native launch and evaluated scene profile differ')
    stations = evaluation.get('stations', [])
    expected = [i + 1 for i in contract['instantiated_station_indices']]
    require(isinstance(stations, list) and all(isinstance(s, dict) for s in stations)
            and [s.get('station') for s in stations] == expected,
            'Evaluator station coverage differs from the declared scene')
    require(all(s.get('requested_transfers') == 0 for s in stations[1:]), 'Idle stations requested work')
    return contract


def build(run, output):
    run, output = Path(run).resolve(), Path(output).resolve()
    require(not output.exists() and not output.is_relative_to(run), 'Use a fresh output outside the native run')
    evidence = Evidence()
    closure, process, runtime, manifest = open_closed(run, evidence)
    result = evidence.read(run/'result.json')
    policy = evidence.read(run/'h1/policy_result.json')
    require(isinstance(result, dict), 'Missing final native result; no reconstructed success is permitted')
    require(closure['capture_only'] or isinstance(policy, dict), 'Missing final policy result')
    if result.get('runtime_verification') == 'none':
        # No settling window or online evaluator capture is scheduled in none.
        # The final saved simulator state is still available for offline outcome.
        evidence.read(run/'evaluation_observations.jsonl', [], lines=True)
    else:
        evidence.bind(run/'evaluation_observations.jsonl')
    warehouse = runtime/'examples/isaac_warehouse'
    sys.path[:0] = [str(warehouse), str(runtime), str(runtime/'gap-core/src')]
    barrier = barrier_report(run, runtime, evidence)
    evaluator_path = warehouse/'evaluate.py'
    evaluator_hash = evidence.bind(evaluator_path)
    evaluator = load(evaluator_path, 'migration_snapshot_evaluator')

    def reader(path, default=None):
        if Path(path).resolve() == (run/'sensor_capture_barrier_audit.json').resolve():
            return barrier
        return evidence.read(path, default)

    evaluator.read_json = reader
    evaluation = evaluator.evaluate(run)
    require(Path(evaluation['output']).resolve() == run, 'Evaluator output belongs to another run')
    stations = evaluation.get('stations', [])
    scene = validate_station_scope(evaluator, result, evaluation, closure)
    if not closure['capture_only']:
        require(result.get('requested_stations') == [1]
                and stations[0]['requested_transfers'] == closure['requested_transfers']
                == result.get('transfers_per_station'), 'Requested transfer goal differs')
    evidence.bind(run/'ready.usdc', evaluation['environment'].get('usd_sha256'))
    source = result.get('layout', {}).get('source_layout')
    independent_source = None
    if source:
        source_digest = evidence.bind(source['source_file'], source['source_sha256'])
        original = evidence.read_bytes(run/'source_layout.original.json')
        setup = evidence.read(run/'setup_check.json')
        setup_row = None
        for row in (setup or {}).get('checks', []):
            if (row.get('check') == 'resource' and row.get('path')
                    and Path(row['path']).resolve() == Path(source['source_file']).resolve()):
                # Keep the original row path; compare its resolved file identity
                # with the loader's canonical path without rewriting evidence.
                evidence.bind(row['path'], row.get('actual_sha256'))
                setup_row = dict(row, recorded_path=row['path'],
                                 path=source['source_file'], path_resolution='canonical filesystem identity')
                break
        independent_source = audit_source_fidelity(
            original_bytes=original, imported=source,
            frozen_source_audit=evaluation['environment'].get('source_layout', {}),
            evidence={'source_bytes_sha256': source_digest, 'setup_source_resource': setup_row,
                      'require_setup_hash': 'release_build_sha256' in closure})
        evidence.bind(audit_source_fidelity.__code__.co_filename)
    for module in list(sys.modules.values()):
        file = getattr(module, '__file__', None)
        if isinstance(file, str):
            path = Path(file).resolve()
            if path.is_relative_to(runtime) and path.suffix == '.py':
                key = str(path.relative_to(runtime.parent))
                require(key in manifest, f'Unbound evaluator dependency: {key}')
                evidence.bind(path, manifest[key])
    evidence.bind(Path(__file__))
    evidence.verify()
    summary = dict(schema='migration_physical_summary_v1', created_utc=datetime.now(timezone.utc).isoformat(),
        run=str(run), source_manifest_sha256=closure['source_manifest_sha256'],
        evaluator_source_sha256=evaluator_hash, evaluator_source=str(evaluator_path),
        evaluation=evaluation, independent_capture_barrier=barrier,
        requested_transfers=closure['requested_transfers'], capture_only=closure['capture_only'],
        native_returncode=process['returncode'], launch_wall_seconds=closure.get('wall_seconds'),
        simulated_seconds=result.get('simulated_seconds'),
        physical_valid_placements=stations[0]['physical_valid_placements'],
        remaining_on_source=stations[0]['remaining_on_source'],
        raw_destination_xy_occupancy=stations[0]['physically_on_destination'],
        policy_verified_count=len({e['transfer'] for e in (policy or {}).get('events', []) if e.get('success') is True}),
        runtime_verification=result.get('runtime_verification', 'full'),
        scene_contract=scene,
        independent_source_fidelity=independent_source,
        independent_source_fidelity_pass=(independent_source['pass'] if independent_source else None),
        command_sequences_completed=sum(bool(e.get('command_sequence_complete'))
                                        for e in (policy or {}).get('events', [])),
        offline_placement_outcome_pass=evaluation.get('offline_placement_outcome_pass'),
        task_acceptance_pass=evaluation['task_acceptance_pass'],
        full_station_transfer_complete=evaluation['full_station_transfer_complete'],
        lift100=result.get('lift100'),
        input_sha256={str(p.relative_to(run)): d for p, d in evidence.hashes.items() if p.is_relative_to(run)},
        external_input_sha256={str(p): d for p, d in evidence.hashes.items() if not p.is_relative_to(run)},
        absent_evidence=sorted(map(str, evidence.absent)),
        scope='Offline simulator-state evaluation only; never supplied to policy. Frozen acceptance code is unchanged. '
              'Only its capture-barrier lookup is supplied with the external saved-clock audit. '
              'A held carton over target XY is not a valid placement. No neural or complete trajectory audit claimed.')
    write_summary(output, summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    summary = build(args.run, args.output)
    print(json.dumps({k: summary[k] for k in ('run', 'physical_valid_placements', 'task_acceptance_pass')}))
