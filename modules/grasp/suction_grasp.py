"""GraspGen proposals joined to FoundationPose and observed six-cup geometry.

Only measured RGB-D points enter the learned model. The explicit model profile
chooses the released single-cup or selected trained six-cup pair; learned scores
rank proposals and are not calibrated physical success probabilities.
"""
import atexit
import hashlib
import json
import os
import selectors
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
from foundation_pose import rigid_pose
from observation_archive import savez_observation

DATA = Path('@@DATA_ROOT@@')
PYTHON = DATA / 'envs/graspgen/bin/python'
BRIDGE = Path(__file__).with_name('graspgen_infer.py')
TRAINED_BRIDGE = Path(__file__).parent / 'adaptive_suction/inference_server.py'
FLIP_TO_APPROACH = np.diag([1., -1., -1., 1.])


class GraspGenRuntimeError(RuntimeError):
    """Inference infrastructure/provenance failed; never a geometric rejection."""


class NoFeasibleGraspError(RuntimeError):
    """Completed model inference and geometric gates found no executable grasp."""

    def __init__(self, details):
        super().__init__('GraspGen produced no observed, reachable six-cup candidate; motion refused')
        self.details = details


def prepare_model_points(frame, obj):
    """Backproject a measured mask, then express its points in FP model axes."""
    if set(frame) != {'rgb', 'depth', 'intrinsics', 'camera_to_base'}:
        raise ValueError('GraspGen accepts only RGB-D and camera calibration')
    if not str(obj.get('pose_backend', '')).startswith('foundationpose'):
        raise ValueError('Accepted FoundationPose object pose required for GraspGen')
    camera_to_base = rigid_pose(frame['camera_to_base'])
    object_to_base = rigid_pose(obj['object_pose'])
    top_to_base = rigid_pose(obj['pose'])
    rgb, depth = np.asarray(frame['rgb']), np.asarray(frame['depth'], dtype=float)
    mask, k = np.asarray(obj['mask']) > 0, np.asarray(frame['intrinsics'], dtype=float)
    if depth.ndim != 2 or rgb.shape != (*depth.shape, 3) or rgb.dtype != np.uint8 or mask.shape != depth.shape:
        raise ValueError('Registered RGB-D and instance mask shapes required')
    if (k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0
            or not np.allclose(k[2], [0, 0, 1])):
        raise ValueError('Valid metric camera intrinsics required')
    valid = mask & np.isfinite(depth) & (depth > 0)
    if np.count_nonzero(valid) < 512:
        raise ValueError('Insufficient observed instance depth for GraspGen')
    v, u = np.nonzero(valid)
    rays = np.linalg.solve(k, np.stack([u, v, np.ones_like(u)]))
    camera_points = rays.T * depth[v, u, None]
    base_points = camera_points @ camera_to_base[:3, :3].T + camera_to_base[:3, 3]
    base_to_object = np.linalg.inv(object_to_base)
    model_points = base_points @ base_to_object[:3, :3].T + base_to_object[:3, 3]
    reconstructed = model_points @ object_to_base[:3, :3].T + object_to_base[:3, 3]
    error = float(np.max(np.linalg.norm(reconstructed - base_points, axis=1)))
    if not np.isfinite(model_points).all() or error > 1e-8:
        raise ValueError('FoundationPose point-cloud transform did not round-trip')
    # Deterministic cap retains measured samples, without CAD or hidden surfaces.
    if len(model_points) > 24000:
        indices = np.random.default_rng(0).choice(len(model_points), 24000, replace=False)
        model_points = model_points[indices]
    return model_points.astype(np.float32), {
        'observed_points': int(valid.sum()), 'model_input_points': len(model_points),
        'point_roundtrip_error_m': error, 'object_to_base': object_to_base.tolist(),
        'top_to_base': top_to_base.tolist(), 'input_point_source': 'masked calibrated RGB-D only',
    }


def contact_poses_to_base(contact_poses, object_to_base, convention):
    """Official suction seal origin is the TCP; +z points away from the surface."""
    if convention != 'seal_origin_z_outward':
        raise ValueError('Unverified GraspGen suction contact convention')
    object_to_base = rigid_pose(object_to_base)
    poses = np.asarray(contact_poses, dtype=float)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError('Expected GraspGen contact poses with shape (N,4,4)')
    result = []
    for pose in poses:
        # No 69 mm offset: the official suction-specific TCP transform is identity.
        result.append(rigid_pose(object_to_base @ rigid_pose(pose) @ FLIP_TO_APPROACH))
    return np.asarray(result, dtype=float).reshape(-1, 4, 4)


def dumpable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: dumpable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [dumpable(v) for v in value]
    return value


class SuctionGraspEstimator:
    def __init__(self, output, *, kin=None, num_grasps=4096, seed=0, timeout_s=480,
                 model_profile='legacy_single_cup', training_run=None, validation_mode="checked"):
        from adaptive_suction.providers import DEFAULT_TRAINING_RUN, approved_profile

        self.profile = approved_profile(model_profile)
        self.model_profile = model_profile
        self.validation_mode = validation_mode
        if training_run is not None and model_profile != 'finetuned_six_cup_v1':
            raise ValueError('training_run requires the explicit finetuned_six_cup_v1 profile')
        self.training_run = Path(training_run or DEFAULT_TRAINING_RUN).resolve()
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.kin, self.num_grasps, self.seed, self.timeout_s = kin, num_grasps, seed, timeout_s
        self.events = []
        self._process = None
        self._response_fd = None
        self._response_buffer = b''
        self._closed = False
        self._request_count = 0
        self._log_path = self.output / 'worker.log'
        atexit.register(self.close)

    def _receive(self, deadline):
        with selectors.DefaultSelector() as selector:
            selector.register(self._response_fd, selectors.EVENT_READ)
            while b'\n' not in self._response_buffer:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise GraspGenRuntimeError(f'GraspGen worker timeout; log: {self._log_path}')
                chunk = os.read(self._response_fd, 65536)
                if not chunk:
                    code = self._process.poll()
                    raise GraspGenRuntimeError(f'GraspGen worker exited ({code}); log: {self._log_path}')
                self._response_buffer += chunk
                if len(self._response_buffer) > 1024 * 1024:
                    raise GraspGenRuntimeError('GraspGen worker response exceeded protocol limit')
        line, self._response_buffer = self._response_buffer.split(b'\n', 1)
        try:
            response = json.loads(line)
        except (UnicodeError, ValueError) as exc:
            raise GraspGenRuntimeError('Malformed GraspGen worker response') from exc
        if not isinstance(response, dict):
            raise GraspGenRuntimeError('Malformed GraspGen worker response object')
        return response

    def _start(self, deadline):
        bridge = TRAINED_BRIDGE if self.model_profile == 'finetuned_six_cup_v1' else BRIDGE
        if not PYTHON.is_file() or not bridge.is_file():
            raise GraspGenRuntimeError('GraspGen environment/bridge unavailable; no geometric fallback')
        read_fd, write_fd = os.pipe()
        self._response_fd = read_fd
        try:
            with self._log_path.open('w') as log:
                command = [str(PYTHON), '-u', str(bridge), '--serve', '--response-fd', str(write_fd)]
                if self.validation_mode == 'none':
                    command += ['--validation-mode', 'none']
                if self.model_profile == 'finetuned_six_cup_v1':
                    command += ['--training-run', str(self.training_run)]
                self._process = subprocess.Popen(
                    command,
                    stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                    pass_fds=(write_fd,), text=True,
                )
        finally:
            os.close(write_fd)
        response = self._receive(deadline)
        if response.get('status') != 'ready':
            raise GraspGenRuntimeError(f'GraspGen worker did not become ready: {response}')

    def close(self):
        """Release the model process; also runs automatically on normal exit."""
        self._closed = True
        process = self._process
        if process is not None:
            if process.stdin is not None and not process.stdin.closed:
                try:
                    if process.poll() is None:
                        process.stdin.write('{"operation":"shutdown"}\n')
                        process.stdin.flush()
                    process.stdin.close()
                except (OSError, BrokenPipeError):
                    pass
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2)
        if self._response_fd is not None:
            os.close(self._response_fd)
            self._response_fd = None
        atexit.unregister(self.close)

    def prewarm(self):
        """Ask the worker to load and attest the selected model pair, not infer."""
        if self._closed:
            raise GraspGenRuntimeError('GraspGen estimator is closed')
        deadline = time.monotonic() + self.timeout_s
        if self._process is None:
            self._start(deadline)
        if self._process.poll() is not None:
            raise GraspGenRuntimeError('GraspGen resident worker exited during prewarm')
        self._request_count += 1
        request_id = f'{os.getpid()}-prewarm-{self._request_count}'
        self._process.stdin.write(json.dumps({'operation': 'prewarm', 'request_id': request_id}) + '\n')
        self._process.stdin.flush()
        response = self._receive(deadline)
        if response.get('request_id') != request_id or not response.get('ok'):
            raise GraspGenRuntimeError(f'GraspGen prewarm failed or mismatched request: {response}')
        metadata = response.get('prewarm', {})
        if getattr(self, 'validation_mode', 'checked') == 'none':
            return metadata
        devices = metadata.get('resident_parameter_devices', {})
        if (metadata.get('models_resident') is not True or metadata.get('worker_pid') != self._process.pid
                or metadata.get('model_load_count') != 1 or metadata.get('model_profile') != self.model_profile
                or metadata.get('device') != 'cuda' or not devices
                or any(not values or any(str(value).split(':')[0] != 'cuda' for value in values)
                       for values in devices.values())):
            raise GraspGenRuntimeError('GraspGen prewarm did not attest the selected resident GPU models')
        try:
            if self.model_profile == 'finetuned_six_cup_v1':
                from adaptive_suction.providers import validate_result
                validate_result(self.profile, metadata)
            else:
                from graspgen_infer import OFFICIAL_WEIGHT_SHA256
                if metadata.get('weights_hashes') != OFFICIAL_WEIGHT_SHA256:
                    raise ValueError('Loaded official checkpoint hashes differ')
        except ValueError as exc:
            raise GraspGenRuntimeError('GraspGen prewarm provenance rejected: ' + str(exc)) from exc
        return metadata

    def infer(self, input_path, output_path, seed, *, validation_mode="checked"):
        if self._closed:
            raise GraspGenRuntimeError('GraspGen estimator is closed')
        input_path, output_path = Path(input_path).resolve(), Path(output_path).resolve()
        started = time.monotonic()
        deadline = started + self.timeout_s
        self._request_count += 1
        request_id = f'{os.getpid()}-{self._request_count}'
        try:
            model_input, input_link = input_path, None
            if self.model_profile == 'finetuned_six_cup_v1':
                from adaptive_suction.providers import point_only_input
                model_input = output_path.with_name(output_path.stem + '.points_input.npz')
                input_link = point_only_input(input_path, model_input, validation_mode=validation_mode)
            if self._process is None:
                self._start(deadline)
            if self._process.poll() is not None:
                raise GraspGenRuntimeError(f'GraspGen worker exited ({self._process.returncode})')
            request = {'operation': 'infer', 'request_id': request_id,
                       'input': str(model_input), 'output': str(output_path),
                       'seed': int(seed), 'num_grasps': self.num_grasps, 'num_points': 2048}
            if validation_mode == 'none':
                request['validation_mode'] = 'none'
            self._process.stdin.write(json.dumps(request) + '\n')
            self._process.stdin.flush()
            response = self._receive(deadline)
            if response.get('request_id') != request_id:
                raise GraspGenRuntimeError('GraspGen worker response request ID mismatch')
            if not response.get('ok'):
                raise GraspGenRuntimeError(
                    f"GraspGen worker {response.get('error_type')}: {response.get('error')}; log: {self._log_path}")
            metadata = json.loads(output_path.with_suffix('.json').read_text())
            if validation_mode != 'none' and (metadata.get('request_id') != request_id or metadata.get('seed') != int(seed)
                    or metadata.get('input_sha256') != hashlib.sha256(model_input.read_bytes()).hexdigest()
                    or metadata.get('output_sha256') != hashlib.sha256(output_path.read_bytes()).hexdigest()):
                raise GraspGenRuntimeError('GraspGen output request/input/output hash provenance mismatch')
            if input_link is not None:
                from adaptive_suction.providers import publish_metadata, sha, validate_result
                if validation_mode != 'none':
                    validate_result(self.profile, metadata)
                if validation_mode != 'none' and (metadata.get('model_points_array_sha256') != input_link['model_points_array_sha256']
                        or metadata.get('model_input_file') != str(model_input)
                        or sha(input_path) != input_link['policy_input_sha256']):
                    raise GraspGenRuntimeError('Points-only model input is not bound to unchanged sensor evidence')
                metadata.update(input_link)
                publish_metadata(output_path.with_suffix('.json'), metadata)
            with np.load(output_path, allow_pickle=False) as data:
                poses, scores = data['contact_poses'].copy(), data['scores'].copy()
            if validation_mode != 'none' and (poses.shape != (self.num_grasps, 4, 4) or scores.shape != (self.num_grasps,)
                    or not np.isfinite(poses).all() or not np.isfinite(scores).all()):
                raise GraspGenRuntimeError('GraspGen output contains invalid candidate arrays')
            output_path.with_suffix('.log').write_text(json.dumps({
                'request_id': request_id, 'worker_log': str(self._log_path),
                'worker_pid': metadata['worker_pid'], 'request_wall_seconds': time.monotonic() - started,
            }, indent=2))
            return poses, scores, metadata
        except Exception as exc:
            self.close()
            if isinstance(exc, GraspGenRuntimeError):
                raise
            raise GraspGenRuntimeError(f'GraspGen inference infrastructure failed: {exc}') from exc

    def estimate_unchecked(self, frame, obj, *, label, timestamp_s, record_candidates=False):
        """One real inference; highest raw learned score, without geometric edits."""
        index = len(self.events)
        event = {'label': label, 'timestamp_s': float(timestamp_s), 'started_wall_time_s': time.time(),
                 'backend': 'NVlabs/GraspGen', 'model_profile': self.model_profile,
                 'trained_embodiment': self.profile['gripper_name'],
                 'score_semantics': self.profile['score_semantics'],
                 'profile_sha256': self.profile['profile_sha256'], 'attempts': [],
                 'validation_mode': 'none', 'validation_performed': False, 'accepted': None,
                 'selection_mode': 'highest_model_score', 'geometric_fallback': False,
                 'input_hashes': {key: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
                                  for key, value in {**frame, 'mask': obj['mask']}.items()}}
        try:
            depth = np.asarray(frame['depth'])
            valid = (np.asarray(obj['mask']) > 0) & np.isfinite(depth) & (depth > 0)
            v, u = np.nonzero(valid)
            rays = np.linalg.solve(frame['intrinsics'], np.stack([u, v, np.ones_like(u)]))
            camera_points = rays.T * depth[v, u, None]
            camera = np.asarray(frame['camera_to_base'])
            points_base = camera_points @ camera[:3, :3].T + camera[:3, 3]
            inverse = np.linalg.inv(obj['object_pose'])
            points = points_base @ inverse[:3, :3].T + inverse[:3, 3]
            if len(points) > 24000:
                points = points[np.random.default_rng(0).choice(len(points), 24000, replace=False)]
            points = np.asarray(points, dtype=np.float32)
            input_path = self.output / f'input_{index:03d}.npz'
            output_path = self.output / f'candidates_{index:03d}_0.npz'
            savez_observation(input_path, points=points, **frame, mask=obj['mask'],
                              object_to_base=obj['object_pose'], top_to_base=obj['pose'])
            event.update(input_file=input_path.name, observed_points=int(valid.sum()),
                         model_input_points=len(points), object_to_base=np.asarray(obj['object_pose']).tolist(),
                         top_to_base=np.asarray(obj['pose']).tolist(),
                         input_point_source='masked calibrated RGB-D only')
            inference_start = time.time()
            raw, scores, metadata = self.infer(input_path, output_path, self.seed, validation_mode='none')
            event['attempts'].append({'seed': self.seed, 'raw_output_file': output_path.name,
                                     'raw_candidate_count': len(raw), 'model': metadata,
                                     'started_wall_time_s': inference_start,
                                     'inference_finished_wall_time_s': time.time(),
                                     'validation_performed': False})
            selected = int(np.argmax(scores))  # Stable first index on equal scores.
            contact = np.asarray(obj['object_pose']) @ np.asarray(raw[selected]) @ FLIP_TO_APPROACH
            top_to_tcp = np.linalg.inv(obj['pose']) @ contact
            tcp_to_top = np.linalg.inv(contact) @ obj['pose']
            cups = metadata.get('active_cup_mask', [True] * 6)
            event.update(selected_candidate_id=selected, selected_attempt=0, selected_score=float(scores[selected]),
                         selected_tcp_pose=contact.tolist(), top_to_tcp=top_to_tcp.tolist(),
                         tcp_to_top=tcp_to_top.tolist(), cup_mask=cups, inference_completed=True)
            result = {'contact_tcp_pose': contact, 'top_to_tcp': top_to_tcp, 'tcp_to_top': tcp_to_top,
                      'candidate_id': selected, 'attempt': 0, 'score': float(scores[selected]),
                      'cup_mask': cups, 'event_index': index, 'validation_performed': False,
                      'backend': 'graspgen raw learned score selection'}
            if record_candidates:
                # Preserve the actual generated candidate order and the same
                # TCP transform used above, without re-running model inference.
                # This opt-in payload is consumed before perception evidence
                # serialization; it is not added to the model event archive.
                result['recording_candidates'] = {
                    'candidate_poses': np.asarray([
                        np.asarray(obj['object_pose']) @ np.asarray(candidate) @ FLIP_TO_APPROACH
                        for candidate in raw]),
                    'scores': np.asarray(scores).copy(),
                    'selected_index': selected,
                }
            return result
        except Exception as exc:
            event.update(error=str(exc), error_type=type(exc).__name__)
            raise
        finally:
            event['finished_wall_time_s'] = time.time()
            self.events.append(event)
            with (self.output / 'inference.jsonl').open('a') as stream:
                stream.write(json.dumps(dumpable(event)) + '\n')

    def estimate(self, frame, obj, *, label, timestamp_s, joint_seed=None,
                 approach_frames=None, approach_metadata=None, feasibility_callback=None,
                 missing_depth_policy="strict", primary_observation_metadata=None):
        from grasp_candidate_selection import filter_candidates

        if missing_depth_policy not in ('strict', 'diagnostic_only'):
            raise ValueError('Unknown tool-approach missing-depth policy')
        index = len(self.events)
        started = time.time()
        event = {'label': label, 'timestamp_s': float(timestamp_s), 'started_wall_time_s': started,
                 'backend': 'NVlabs/GraspGen', 'trained_embodiment': self.profile['gripper_name'],
                 'execution_embodiment': 'H2017 six-cup tool', 'score_semantics': self.profile['score_semantics'],
                 'model_profile': self.model_profile, 'profile_sha256': self.profile['profile_sha256'],
                 'geometric_fallback': False, 'attempts': [], 'accepted': False,
                 'input_hashes': {k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
                                  for k, v in {**frame, 'mask': obj['mask']}.items()}}
        if missing_depth_policy != 'strict':
            event['missing_depth_policy'] = missing_depth_policy
        try:
            if primary_observation_metadata is not None:
                primary = primary_observation_metadata
                required = {'timestamp_s', 'joint_positions', 'joint_velocities', 'camera', 'vacuum_ok'}
                if not isinstance(primary, dict) or set(primary) != required:
                    raise ValueError('Invalid primary grasp capture metadata fields')
                q0, qd0 = (np.asarray(primary[key], dtype=float)
                           for key in ('joint_positions', 'joint_velocities'))
                if (q0.shape != (6,) or qd0.shape != (6,)
                        or not np.isfinite(np.r_[q0, qd0, primary['timestamp_s']]).all()
                        or float(primary['timestamp_s']) != float(timestamp_s)
                        or np.max(np.abs(qd0)) >= .01 or primary['vacuum_ok'] is not False
                        or primary['camera'] not in {'source', 'target'}):
                    raise ValueError('Primary grasp capture must be stationary and unloaded')
                if not approach_frames and (joint_seed is None or not np.array_equal(q0, joint_seed)):
                    raise ValueError('Single-frame grasp warm seed must match captured encoders')
                event['primary_observation_metadata'] = dumpable(primary)
            points, mapping = prepare_model_points(frame, obj)
            event.update(mapping)
            extra_frames = list(approach_frames) if approach_frames is not None else []
            extra_metadata = list(approach_metadata) if approach_metadata is not None else []
            if len(extra_frames) != len(extra_metadata) or len(extra_frames) > 3:
                raise ValueError('Every supplemental approach frame requires stationary capture metadata (at most three)')
            previous_timestamp = float(timestamp_s)
            required_metadata = {'timestamp_s', 'joint_positions', 'joint_velocities',
                                 'reference_joint_positions', 'reference_joint_velocities',
                                 'reference_timestamp_s', 'camera', 'vacuum_ok',
                                 'max_joint_delta_rad', 'max_joint_speed_rad_s'}
            reference = None
            for extra, capture in zip(extra_frames, extra_metadata, strict=True):
                if set(extra) != {'rgb', 'depth', 'intrinsics', 'camera_to_base'}:
                    raise ValueError('Supplemental approach frames accept only RGB-D and camera calibration')
                if (np.asarray(extra['rgb']).dtype != np.uint8
                        or any(np.asarray(extra[key]).shape != np.asarray(frame[key]).shape for key in frame)
                        or np.asarray(extra['depth']).dtype.kind != 'f'
                        or not np.array_equal(extra['intrinsics'], frame['intrinsics'])
                        or not np.array_equal(extra['camera_to_base'], frame['camera_to_base'])):
                    raise ValueError('Supplemental approach RGB-D requires identical camera shape and calibration')
                if (not isinstance(capture, dict) or not required_metadata <= set(capture)
                        or set(capture) - required_metadata - {'assumption'}):
                    raise ValueError('Invalid supplemental approach capture metadata fields')
                joints = np.asarray(capture['joint_positions'], dtype=float)
                velocities = np.asarray(capture['joint_velocities'], dtype=float)
                reference_joints = np.asarray(capture['reference_joint_positions'], dtype=float)
                reference_velocities = np.asarray(capture['reference_joint_velocities'], dtype=float)
                timestamp = float(capture['timestamp_s'])
                delta, speed = float(capture['max_joint_delta_rad']), float(capture['max_joint_speed_rad_s'])
                vectors = (joints, velocities, reference_joints, reference_velocities)
                if (any(vector.shape != (6,) or not np.isfinite(vector).all() for vector in vectors)
                        or not np.isfinite([timestamp, previous_timestamp, delta, speed]).all()
                        or timestamp <= previous_timestamp or not 0 <= delta <= .0005
                        or not 0 <= speed < .01 or capture['vacuum_ok'] is not False
                        or capture['camera'] not in {'source', 'target'}
                        or float(capture['reference_timestamp_s']) != float(timestamp_s)):
                    raise ValueError('Supplemental approach capture must be fresh, stationary and unloaded')
                if (not np.isclose(np.max(np.abs(joints-reference_joints)), delta, rtol=0, atol=1e-12)
                        or not np.isclose(np.max(np.abs(velocities)), speed, rtol=0, atol=1e-12)
                        or np.max(np.abs(reference_velocities)) >= .01):
                    raise ValueError('Supplemental approach encoder vectors disagree with stationary bounds')
                identity = (reference_joints.tolist(), reference_velocities.tolist(), capture['camera'])
                if reference is not None and identity != reference:
                    raise ValueError('Supplemental approach captures must share one reference pose and camera')
                reference = identity
                previous_timestamp = timestamp
            if extra_frames:
                extra_path = self.output / f'approach_frames_{index:03d}.npz'
                savez_observation(extra_path, **{
                    f'{key}_{i}': value for i, extra in enumerate(extra_frames) for key, value in extra.items()
                })
                event.update(
                    approach_frames_file=extra_path.name,
                    approach_frames_file_sha256=hashlib.sha256(extra_path.read_bytes()).hexdigest(),
                    approach_frame_hashes=[{
                        key: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
                        for key, value in extra.items()
                    } for extra in extra_frames],
                    approach_metadata=dumpable(extra_metadata),
                    approach_evidence_scope='Additional observed stationary RGB-D for tool clearance only; original neural input unchanged',
                )
            input_path = self.output / f'input_{index:03d}.npz'
            savez_observation(input_path, points=points, **frame, mask=obj['mask'],
                                object_to_base=obj['object_pose'], top_to_base=obj['pose'])
            event['input_file'] = input_path.name
            for attempt in range(2):
                output_path = self.output / f'candidates_{index:03d}_{attempt}.npz'
                inference_start = time.time()
                raw, scores, metadata = self.infer(input_path, output_path, self.seed + attempt)
                inference_end = time.time()
                if scores.shape != (len(raw),) or not np.isfinite(scores).all():
                    raise ValueError('Invalid GraspGen candidate scores')
                candidates = contact_poses_to_base(raw, obj['object_pose'], metadata['contact_frame_convention'])
                extra_arguments = {'approach_frames': extra_frames} if extra_frames else {}
                if missing_depth_policy != 'strict':
                    extra_arguments['missing_depth_policy'] = missing_depth_policy
                if feasibility_callback is not None:
                    extra_arguments['feasibility_callback'] = feasibility_callback
                filtered = filter_candidates(frame, obj, candidates, scores, kin=self.kin,
                                             seed=joint_seed, first_feasible=True, **extra_arguments)
                record = {'seed': self.seed + attempt, 'raw_output_file': output_path.name,
                          'started_wall_time_s': inference_start, 'inference_finished_wall_time_s': inference_end,
                          'raw_candidate_count': len(raw), 'model': metadata, **dumpable(filtered)}
                event['attempts'].append(record)
                if not filtered['accepted']:
                    if filtered.get('transport_preflight_search_stopped', False):
                        event['transport_preflight_search_stopped'] = True
                        break
                    continue
                selected = filtered['accepted'][0]
                contact = rigid_pose(selected['contact_tcp_pose'])
                top_to_tcp = np.linalg.inv(rigid_pose(obj['pose'])) @ contact
                tcp_to_top = np.linalg.inv(contact) @ rigid_pose(obj['pose'])
                if np.linalg.norm(tcp_to_top[:3, 3]) >= .05:
                    raise ValueError('Suction offset exceeds held-payload observation contract')
                event.update(accepted=True, selected_candidate_id=selected['candidate_id'],
                             selected_attempt=attempt, selected_score=float(selected['score']),
                             selected_tcp_pose=contact.tolist(), top_to_tcp=top_to_tcp.tolist(),
                             tcp_to_top=tcp_to_top.tolist(), geometry=selected['metrics'])
                return {'contact_tcp_pose': contact, 'top_to_tcp': top_to_tcp, 'tcp_to_top': tcp_to_top,
                        'candidate_id': selected['candidate_id'], 'attempt': attempt,
                        'score': float(selected['score']), 'geometry': selected['metrics'],
                        'event_index': index, 'backend': 'graspgen + observed six-cup validation'}
            counts = Counter(item['reason'] for attempt in event['attempts'] for item in attempt['rejected'])
            raise NoFeasibleGraspError({
                'kind': 'no_feasible_grasp',
                'reason': ('transport_preflight_search_stopped' if event.get('transport_preflight_search_stopped')
                           else 'all_learned_candidates_failed_observed_tool_gates'),
                'motion_dispatched': False, 'event_index': index, 'label': label,
                'attempt_count': len(event['attempts']),
                'raw_candidate_count': sum(item['raw_candidate_count'] for item in event['attempts']),
                'rejection_counts': dict(counts),
                'evidence_file': str(self.output / 'inference.jsonl'),
            })
        except Exception as exc:
            event['error'] = str(exc)
            event['error_type'] = type(exc).__name__
            if isinstance(exc, NoFeasibleGraspError):
                event['error_details'] = exc.details
            raise
        finally:
            event['finished_wall_time_s'] = time.time()
            self.events.append(event)
            with (self.output / 'inference.jsonl').open('a') as stream:
                stream.write(json.dumps(dumpable(event)) + '\n')
