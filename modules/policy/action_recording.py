"""Opt-in, local pre-action records for the unchecked policy.

The recorder copies policy RGB-D inputs, the actual generated TCP candidates,
and the argmax selection before motion. ``allowed`` means eligible for this
unchecked selector; it is not a collision, reachability or safety judgment.
No model probabilities, object truth or physical outcomes are inferred.

Config validation uses only the standard library so public CLI validation does
not load the policy environment. Numeric dependencies are imported on demand.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import time


SCHEMA_VERSION = '0.1.0'
REQUIRED_CONFIG = frozenset({'run_id', 'action_frame', 'gripper_tool_id', 'sensor_frame_id'})
VERSION_CONFIG = frozenset({'model_version', 'calibration_version', 'candidate_generator_version'})
CONFIG_FIELDS = REQUIRED_CONFIG | VERSION_CONFIG | {'data_origin'}


def canonical_json(value):
    """Exactly the JSON representation used by the downstream action contract."""
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(',', ':'), allow_nan=False)


def stable_id(kind, *parts):
    digest = hashlib.sha256(canonical_json(parts).encode('utf-8')).hexdigest()
    return f'urn:doosan:{kind}:{digest}'


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{name} must be a non-empty string')
    if any(ord(char) < 32 or 0xD800 <= ord(char) <= 0xDFFF for char in value):
        raise ValueError(f'{name} contains control or surrogate characters')
    return value


def validate_config(config):
    """Return a detached normalized config; reject typos and unknown versions."""
    if not isinstance(config, dict) or set(config) - CONFIG_FIELDS or REQUIRED_CONFIG - set(config):
        raise ValueError('action_recording requires exactly the documented config fields')
    result = {key: _text(config[key], f'action_recording.{key}') for key in REQUIRED_CONFIG}
    origin = config.get('data_origin', 'recorded')
    if origin not in ('recorded', 'synthetic'):
        raise ValueError('action_recording.data_origin must be recorded or synthetic')
    result['data_origin'] = origin
    for key in VERSION_CONFIG:
        result[key] = None if config.get(key) is None else _text(config[key], f'action_recording.{key}')
    return json.loads(canonical_json(result))


def _seconds(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be finite Unix seconds')
    try:
        datetime.fromtimestamp(value, timezone.utc)
    except (ValueError, OverflowError, OSError) as exc:
        raise ValueError(f'{name} is outside the supported timestamp range') from exc
    return float(value)


def _timestamp(value):
    return datetime.fromtimestamp(value, timezone.utc).isoformat().replace('+00:00', 'Z')


def _ordinal(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f'{name} must be a non-negative integer')
    return value


def _matrix(value, shape, name):
    import numpy as np
    raw = np.asarray(value)
    if raw.shape != shape or raw.dtype.kind not in 'fiu' or not np.isfinite(raw).all():
        raise ValueError(f'{name} must be a finite numeric array of shape {shape}')
    return np.array(raw, dtype=np.float64, copy=True, order='C')


def _rigid(value, name):
    import numpy as np
    pose = _matrix(value, (4, 4), name)
    rotation = pose[:3, :3]
    if (not np.allclose(pose[3], [0., 0., 0., 1.], rtol=0., atol=1e-8)
            or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0., atol=1e-6)
            or not np.isclose(np.linalg.det(rotation), 1., rtol=0., atol=1e-6)):
        raise ValueError(f'{name} must be a rigid homogeneous transform')
    return pose


def _file_hash(path):
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
    descriptor = os.open(path, flags)
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError('recording artifact must be a regular file')
        digest = hashlib.sha256()
        count = 0
        while block := os.read(descriptor, min(1024 * 1024, before.st_size - count + 1)):
            digest.update(block)
            count += len(block)
            if count > before.st_size:
                raise ValueError('recording artifact changed while hashing')
        after = os.fstat(descriptor)
        current = os.stat(path, follow_symlinks=False)
        fields = lambda entry: (entry.st_dev, entry.st_ino, entry.st_size, entry.st_mtime_ns, entry.st_ctime_ns)
        if fields(before) != fields(after) or fields(after) != fields(current) or count != before.st_size:
            raise ValueError('recording artifact changed while hashing')
        return digest.hexdigest()
    finally:
        os.close(descriptor)


def _write_exclusive(path, write):
    with path.open('xb') as stream:
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())
    path.chmod(0o444)


class ActionRecorder:
    """Single-worker recorder, with one immutable observation/choice per transfer.

    Capture time is simulator-host observation completion, not sensor exposure
    time. Availability is the policy-worker receipt time. Disagreeing host
    clocks fail explicitly; timestamps are never clamped or backdated.
    """

    def __init__(self, output, config, recipe, *, clock=time.time):
        self.config = validate_config(config)
        if not isinstance(recipe, dict):
            raise ValueError('action recording recipe must be an object')
        if recipe.get('human_intervention'):
            raise ValueError('action recording does not support human_intervention or reselection')
        try:
            self.recipe_hash = hashlib.sha256(canonical_json(recipe).encode('utf-8')).hexdigest()
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError('action recording recipe must contain finite JSON values') from exc
        if not callable(clock):
            raise ValueError('clock must be callable')
        self.clock = clock
        self.output = Path(output).absolute()
        # The audit reader refuses symlinks in every ancestor; do the same here.
        for part in (self.output, *self.output.parents):
            if part.is_symlink():
                raise ValueError('action recording output cannot traverse symlinks')
        self.output.mkdir(parents=True, exist_ok=True)
        self.observation_root = self.output / 'action_observations'
        self.log_path = self.output / 'action_decisions.jsonl'
        if self.observation_root.exists() or self.log_path.exists() or self.log_path.is_symlink():
            raise ValueError('action recording output already exists; choose a new run')
        self.observation_root.mkdir()
        with self.log_path.open('xb') as stream:
            stream.flush()
            os.fsync(stream.fileno())
        self._log_digest = hashlib.sha256()
        self._log_sha256 = self._log_digest.hexdigest()
        self._current_transfer = None
        self._observations = None
        self._decision_json = None
        self._selected_pose = None
        self._failed = False

    def _usable(self):
        if self._failed:
            raise ValueError('action recorder previously failed; use a new run')

    def begin_observation(self, transfer, observation, available_wall_time_s):
        import numpy as np
        self._usable()
        transfer = _ordinal(transfer, 'transfer')
        if self._current_transfer is not None and transfer <= self._current_transfer:
            raise ValueError('observation transfer was already recorded or is stale')
        if self._current_transfer is not None and self._decision_json is None:
            raise ValueError('previous observation has no recorded decision')
        if not isinstance(observation, dict):
            raise ValueError('observation must be an object')
        capture = _seconds(observation.get('capture_wall_time_s'), 'capture_wall_time_s')
        available = _seconds(available_wall_time_s, 'available_wall_time_s')
        now = _seconds(self.clock(), 'recorder clock')
        if not capture <= available <= now:
            raise ValueError('capture/availability/recorder clocks disagree')
        cameras = observation.get('cameras')
        frame = cameras.get('source') if isinstance(cameras, dict) else None
        if not isinstance(frame, dict):
            raise ValueError('observation requires cameras.source policy inputs')
        rgb, depth = np.asarray(frame.get('rgb')), np.asarray(frame.get('depth'))
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not all(rgb.shape):
            raise ValueError('source RGB must be a non-empty HxWx3 uint8 array')
        if depth.ndim != 2 or depth.shape != rgb.shape[:2] or depth.dtype.kind not in 'fiu':
            raise ValueError('source depth must be a numeric HxW array matching RGB')
        # Invalid-depth NaNs/zeros are preserved verbatim as sensor input, not
        # silently sanitized. No object pose or other simulator state is saved.
        rgb, depth = np.array(rgb, copy=True, order='C'), np.array(depth, copy=True, order='C')
        intrinsics = _matrix(frame.get('intrinsics'), (3, 3), 'source intrinsics')
        if intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0:
            raise ValueError('source intrinsics focal lengths must be positive')
        camera_to_base = _rigid(frame.get('camera_to_base'), 'camera_to_base')
        sim_timestamp = observation.get('timestamp_s')
        if sim_timestamp is not None:
            sim_timestamp = _seconds(sim_timestamp, 'simulator timestamp_s')
        folder = self.observation_root / f'transfer_{transfer:04d}'
        if folder.exists() or folder.is_symlink():
            raise ValueError('observation transfer artifact directory already exists')
        self._decision_json = None
        self._selected_pose = None
        self._observations = None
        try:
            folder.mkdir()
            rows = []
            for kind, array in (('rgb', rgb), ('depth', depth)):
                path = folder / f'{kind}.npy'
                _write_exclusive(path, lambda stream, array=array: np.save(stream, array, allow_pickle=False))
                rows.append({
                    'observation_id': stable_id('observation', self.config['run_id'], transfer, 'source', kind),
                    'kind': kind, 'uri': path.as_uri(), 'sha256': _file_hash(path),
                    'captured_at': _timestamp(capture), 'available_at': _timestamp(available),
                    'frame_id': self.config['sensor_frame_id'],
                })
            metadata = {
                'schema_version': '0.1.0', 'transfer': transfer,
                'input_boundary': 'policy_observations_only',
                'source_frame_id': self.config['sensor_frame_id'],
                'action_frame': self.config['action_frame'],
                'intrinsics': intrinsics.tolist(), 'camera_to_base': camera_to_base.tolist(),
                'simulator_timestamp_s': sim_timestamp,
                'capture_wall_time_s': capture, 'available_wall_time_s': available,
                'capture_time_scope': 'simulator_host_observation_completion_not_sensor_exposure',
                'availability_time_scope': 'policy_worker_observation_receipt',
                'depth_values': 'original_numeric_input_including_invalid_values',
                'files': [{key: row[key] for key in ('kind', 'uri', 'sha256')} for row in rows],
            }
            raw_metadata = (canonical_json(metadata) + '\n').encode('utf-8')
            _write_exclusive(folder / 'metadata.json', lambda stream: stream.write(raw_metadata))
        except BaseException:
            self._failed = True
            raise
        self._current_transfer = transfer
        self._available_time = available
        self._observations = json.loads(canonical_json(rows))
        self._observation_files = [(folder / f'{row["kind"]}.npy', row['sha256']) for row in rows]
        return json.loads(canonical_json(rows))

    def record_decision(self, transfer, *, candidate_poses, scores, selected_index, selected_pose):
        import numpy as np
        from scipy.spatial.transform import Rotation
        self._usable()
        transfer = _ordinal(transfer, 'transfer')
        if transfer != self._current_transfer or self._observations is None:
            raise ValueError('decision requires the current transfer observation')
        if self._decision_json is not None:
            raise ValueError('decision already recorded for this transfer')
        poses = np.asarray(candidate_poses)
        if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not len(poses):
            raise ValueError('candidate_poses must be a non-empty Nx4x4 array')
        poses = np.stack([_rigid(pose, f'candidate_poses[{index}]') for index, pose in enumerate(poses)])
        rank_scores = _matrix(scores, (len(poses),), 'scores')
        selected_index = _ordinal(selected_index, 'selected_index')
        if selected_index >= len(poses) or selected_index != int(np.argmax(rank_scores)):
            raise ValueError('selected_index must be the actual argmax with first-tie selection')
        selected_pose = _rigid(selected_pose, 'selected_pose')
        if not np.array_equal(selected_pose, poses[selected_index]):
            raise ValueError('selected_pose differs from the selected candidate TCP')
        instant = _seconds(self.clock(), 'decision clock')
        if instant < self._available_time:
            raise ValueError('decision clock precedes observation availability')
        candidates = []
        for index, (pose, score) in enumerate(zip(poses, rank_scores)):
            candidates.append({
                'candidate_id': f'graspgen-{index}', 'position_m': pose[:3, 3].tolist(),
                'orientation_xyzw': Rotation.from_matrix(pose[:3, :3]).as_quat().tolist(),
                'allowed': True, 'rejection_reasons': [], 'score': float(score),
            })
        decision = {
            'schema_version': SCHEMA_VERSION,
            'decision_id': stable_id('decision', self.config['run_id'], transfer, 0),
            'run_id': self.config['run_id'],
            'attempt_id': stable_id('attempt', self.config['run_id'], transfer, 0),
            'data_origin': self.config['data_origin'], 'decided_at': _timestamp(instant),
            'clock_domain': 'unix_utc', 'input_boundary': 'policy_observations_only',
            'action_frame': self.config['action_frame'], 'gripper_tool_id': self.config['gripper_tool_id'],
            'observations': self._observations, 'candidates': candidates,
            'selection': {
                'candidate_id': candidates[selected_index]['candidate_id'], 'mode': 'deterministic',
                'probabilities': [{'candidate_id': row['candidate_id'],
                                   'probability': 1.0 if index == selected_index else 0.0}
                                  for index, row in enumerate(candidates)],
            },
            'policy': {'policy_id': 'dp-rcv-unchecked-graspgen-argmax',
                       'model_version': self.config['model_version'],
                       'recipe_version': 'sha256:' + self.recipe_hash,
                       'calibration_version': self.config['calibration_version'],
                       'candidate_generator_version': self.config['candidate_generator_version']},
        }
        encoded = canonical_json(decision)
        try:
            for path, expected in self._observation_files:
                if _file_hash(path) != expected:
                    raise ValueError('observation artifact changed before decision recording')
            if _file_hash(self.log_path) != self._log_sha256:
                raise ValueError('action decision log was changed outside the recorder')
            flags = os.O_WRONLY | os.O_APPEND | getattr(os, 'O_NOFOLLOW', 0)
            descriptor = os.open(self.log_path, flags)
            raw_record = (encoded + '\n').encode('utf-8')
            with os.fdopen(descriptor, 'ab') as stream:
                stream.write(raw_record)
                stream.flush()
                os.fsync(stream.fileno())
            expected_digest = self._log_digest.copy()
            expected_digest.update(raw_record)
            if _file_hash(self.log_path) != expected_digest.hexdigest():
                raise ValueError('action decision log changed while the decision was being recorded')
            self._log_digest = expected_digest
            self._log_sha256 = expected_digest.hexdigest()
        except BaseException:
            self._failed = True
            raise
        self._decision_json = encoded
        self._selected_pose = selected_pose.copy()
        return json.loads(encoded)

    def assert_pre_action(self, transfer, wall_time_s):
        """Check the actual first physical boundary before its log or motion.

        The boundary time must be taken by the worker at this call site. This
        catches backward host clocks before the pregrasp move, rather than
        discovering the chronology error only at the later contact dispatch.
        """
        self._usable()
        transfer = _ordinal(transfer, 'transfer')
        if transfer != self._current_transfer or self._decision_json is None:
            raise ValueError('physical boundary requires the current transfer decision')
        boundary_time = _seconds(wall_time_s, 'physical boundary time')
        decision = json.loads(self._decision_json)
        expected_attempt = stable_id('attempt', self.config['run_id'], transfer, 0)
        if decision['attempt_id'] != expected_attempt or decision['run_id'] != self.config['run_id']:
            raise ValueError('physical boundary decision identity differs from its transfer')
        if (datetime.fromisoformat(_timestamp(boundary_time).replace('Z', '+00:00'))
                <= datetime.fromisoformat(decision['decided_at'].replace('Z', '+00:00'))):
            raise ValueError('decision must strictly precede the first physical boundary')
        if _file_hash(self.log_path) != self._log_sha256:
            self._failed = True
            raise ValueError('action decision log was changed before the physical boundary')

    def bind_contact(self, command, *, position, rotation):
        """Bind only the caller-identified contact dispatch to its selected TCP."""
        import numpy as np
        self._usable()
        if not isinstance(command, dict):
            raise ValueError('command must be an object')
        transfer = _ordinal(command.get('transfer'), 'command.transfer')
        _ordinal(command.get('sequence'), 'command.sequence')
        if transfer != self._current_transfer or self._decision_json is None:
            raise ValueError('contact dispatch requires the current transfer decision')
        if command.get('dispatch_attempted') is not True or command.get('runtime_verification') != 'none':
            raise ValueError('binding requires an unchecked dispatch attempt archive')
        if 'action_binding' in command:
            raise ValueError('command already has action_binding')
        target = _matrix(position, (3,), 'contact position')
        orientation = _matrix(rotation, (3, 3), 'contact rotation')
        if (not np.array_equal(target, self._selected_pose[:3, 3])
                or not np.array_equal(orientation, self._selected_pose[:3, :3])):
            raise ValueError('contact request differs from selected TCP')
        dispatch_time = _seconds(command.get('before_dispatch_wall_time_s'), 'dispatch time')
        decision = json.loads(self._decision_json)
        expected_attempt = stable_id('attempt', self.config['run_id'], transfer, 0)
        if decision['attempt_id'] != expected_attempt or decision['run_id'] != self.config['run_id']:
            raise ValueError('contact decision identity differs from its transfer')
        # Compare the exact microsecond representation used by downstream logs.
        if (datetime.fromisoformat(_timestamp(dispatch_time).replace('Z', '+00:00'))
                <= datetime.fromisoformat(decision['decided_at'].replace('Z', '+00:00'))):
            raise ValueError('decision must strictly precede contact dispatch')
        if _file_hash(self.log_path) != self._log_sha256:
            self._failed = True
            raise ValueError('action decision log was changed before dispatch')
        chosen = next(row for row in decision['candidates']
                      if row['candidate_id'] == decision['selection']['candidate_id'])
        binding = {
            'schema_version': SCHEMA_VERSION, 'decision_id': decision['decision_id'],
            'decision_sha256': hashlib.sha256(self._decision_json.encode('utf-8')).hexdigest(),
            'candidate_id': chosen['candidate_id'], 'action_frame': decision['action_frame'],
            'gripper_tool_id': decision['gripper_tool_id'],
            'position_m': chosen['position_m'], 'orientation_xyzw': chosen['orientation_xyzw'],
        }
        return json.loads(canonical_json({**command, 'action_binding': binding}))
