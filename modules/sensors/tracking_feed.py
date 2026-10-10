"""Latest measured RGB-D to the learned tracker, with sensor-derived priors.

Visibility selection is only a bounded association hint. It never estimates or
accepts an object pose; the perception service owns masks, inference and gates.
"""
import json
import threading
from pathlib import Path

import numpy as np
from latest_rgbd_bridge import LatestRGBDReader


def _rigid(value):
    result = np.asarray(value, dtype=float)
    if (result.shape != (4, 4) or not np.isfinite(result).all()
            or not np.allclose(result[3], [0., 0., 0., 1.])
            or not np.allclose(result[:3, :3].T @ result[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(result[:3, :3]), 1., atol=1e-5)):
        raise ValueError('A finite rigid top pose or attachment is required')
    return result.copy()


def _dimensions(value):
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all() or np.any(result <= 0):
        raise ValueError('Three positive finite model dimensions are required')
    return result.copy()


def select_tracking_view(cameras, expected_top_pose, dimensions, current_camera):
    """Prefer the current complete view; measured depth can disqualify occlusion.

    The four projected top corners must all lie at least two pixels inside the
    actual image. Twenty-five interior samples check only for some depth near
    the prediction. They are never a generated mask or observed pose.
    """
    top = _rigid(expected_top_pose)
    size = _dimensions(dimensions)
    corners = np.array([[-.5, -.5, 0.], [-.5, .5, 0.], [.5, -.5, 0.], [.5, .5, 0.]]) * size
    samples = np.array([[x, y, 0.] for x in np.linspace(-.45, .45, 5)
                        for y in np.linspace(-.45, .45, 5)]) * size
    corners_base = corners @ top[:3, :3].T + top[:3, 3]
    samples_base = samples @ top[:3, :3].T + top[:3, 3]
    diagnostics, eligible = {}, []
    for name in ('source', 'target'):
        item = {'complete_top_in_frame': False, 'depth_support_samples': 0,
                'bbox_pixels': None}
        diagnostics[name] = item
        if name not in cameras:
            item['reason'] = 'missing_view'
            continue
        frame = cameras[name]
        camera = _rigid(frame['camera_to_base'])
        k = np.asarray(frame['intrinsics'], dtype=float)
        depth = np.asarray(frame['depth'])
        if (k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0
                or not np.allclose(k[2], [0., 0., 1.]) or depth.ndim != 2 or min(depth.shape) <= 0):
            raise ValueError('Metric camera calibration and registered depth are required')
        xyz = (corners_base - camera[:3, 3]) @ camera[:3, :3]
        if np.any(xyz[:, 2] <= 1e-6):
            item['reason'] = 'top_behind_camera'
            continue
        projected = xyz @ k.T
        pixels = projected[:, :2] / projected[:, 2:3]
        low, high = pixels.min(axis=0), pixels.max(axis=0)
        item['bbox_pixels'] = [float(low[0]), float(low[1]), float(high[0]), float(high[1])]
        height, width = depth.shape
        if (np.any(low < 2.) or np.any(high > [width - 3., height - 3.])
                or np.any(high - low < 2.)):
            item['reason'] = 'incomplete_projected_top'
            continue
        item['complete_top_in_frame'] = True
        sample_xyz = (samples_base - camera[:3, 3]) @ camera[:3, :3]
        projected = sample_xyz @ k.T
        sample_uv = np.rint(projected[:, :2] / projected[:, 2:3]).astype(int)
        measured = depth[sample_uv[:, 1], sample_uv[:, 0]]
        supported = (np.isfinite(measured) & (measured > 0)
                     & (np.abs(measured - sample_xyz[:, 2]) <= .05))
        item['depth_support_samples'] = int(np.count_nonzero(supported))
        if not supported.any():
            item['reason'] = 'no_current_depth_near_prior'
            continue
        item['reason'] = 'complete_projection_with_current_depth_support'
        eligible.append(name)
    if current_camera in eligible:
        return current_camera, diagnostics
    chosen = max(eligible, key=lambda name: diagnostics[name]['depth_support_samples'], default=None)
    return chosen, diagnostics


class PolicyTrackingFeed:
    def __init__(self, descriptor, perception, kin, output):
        self.reader = LatestRGBDReader(descriptor)
        self.perception, self.kin = perception, kin
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._context = None
        self._generation = 0
        self._last_sequence = 0
        self._metrics = {'active_object_id': None, 'frames_read': 0, 'submitted': 0,
                         'wrong_object': 0, 'stale_timestamps': 0, 'no_visible_view': 0,
                         'overwritten_frames': 0, 'submission_rejected': 0, 'view_switches': 0,
                         'retired_context_frames': 0, 'read_errors': 0, 'processing_errors': 0,
                         'audit_errors': 0, 'last_capture_sequence': None,
                         'last_capture_timestamp_s': None, 'last_camera_id': None, 'closed': False}
        self._thread = threading.Thread(target=self._run, name='policy-latest-rgbd-feed', daemon=True)
        self._thread.start()

    @property
    def metrics(self):
        with self._lock:
            return dict(self._metrics)

    def begin(self, object_id, top_pose, dimensions, camera_id):
        if (not isinstance(object_id, str) or not object_id or len(object_id) > 256
                or camera_id not in ('source', 'target')):
            raise ValueError('A bounded object lifetime ID and actual camera ID are required')
        context = {'object_id': object_id, 'top_pose': _rigid(top_pose),
                   'dimensions': _dimensions(dimensions), 'camera_id': camera_id,
                   'attachment': None, 'prior_kind': 'accepted_selection_seed',
                   'last_timestamp_s': None}
        with self._lock:
            if self._metrics['closed']:
                raise RuntimeError('Tracking feed is closed')
            self._generation += 1
            self._context = context
            self._metrics['active_object_id'] = object_id

    def attach(self, tcp_to_top):
        relation = _rigid(tcp_to_top)
        with self._lock:
            if self._context is None:
                raise ValueError('No active tracking object to attach')
            self._generation += 1
            self._context['attachment'] = relation

    def set_stationary(self, top_pose):
        top = _rigid(top_pose)
        with self._lock:
            if self._context is None:
                raise ValueError('No active tracking object to release')
            self._generation += 1
            self._context.update(top_pose=top, attachment=None,
                                 prior_kind='stationary_release_prediction')

    def end(self):
        with self._lock:
            self._generation += 1
            self._context = None
            self._metrics['active_object_id'] = None

    def _receipt(self, value):
        try:
            with (self.output / 'feed_receipts.jsonl').open('a') as stream:
                stream.write(json.dumps(value, allow_nan=False) + '\n')
        except (OSError, ValueError, TypeError):
            with self._lock:
                self._metrics['audit_errors'] += 1

    def _consume(self, item):
        observation = item['observation']
        stamp = float(observation['timestamp_s'])
        with self._lock:
            self._metrics['frames_read'] += 1
            self._metrics['overwritten_frames'] += max(0, item['sequence'] - self._last_sequence - 1)
            self._last_sequence = item['sequence']
            self._metrics.update(last_capture_sequence=item['sequence'], last_capture_timestamp_s=stamp)
            context = self._context
            if context is None or item['object_id'] != context['object_id']:
                self._metrics['wrong_object'] += 1
                return
            if (not np.isfinite(stamp) or (context['last_timestamp_s'] is not None
                                          and stamp <= context['last_timestamp_s'])):
                self._metrics['stale_timestamps'] += 1
                return
            context['last_timestamp_s'] = stamp
            # Writers replace context arrays rather than mutating them. Keep
            # these read-only references while FK/projection executes unlocked.
            context, generation = dict(context), self._generation
        held = observation['vacuum_ok']
        if type(held) is not bool:
            raise ValueError('Measured vacuum status must be an explicit boolean')
        q = np.asarray(observation['joint_positions'], dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError('Six finite measured encoders are required')
        expected = context['top_pose'].copy()
        prior_kind = context['prior_kind']
        if held and context['attachment'] is not None:
            expected = _rigid(self.kin.fk(q)) @ context['attachment']
            prior_kind = 'encoder_attachment_prediction'
        chosen, diagnostics = select_tracking_view(observation['cameras'], expected,
                                                   context['dimensions'], context['camera_id'])
        receipt = {'sequence': item['sequence'], 'timestamp_s': stamp, 'object_id': item['object_id'],
                   'camera_id': chosen, 'held_observation': held, 'prior_kind': prior_kind,
                   'expected_top_pose': expected.tolist(), 'joint_positions': q.tolist(),
                   'view_diagnostics': diagnostics}
        with self._lock:
            if generation != self._generation or self._context is None:
                self._metrics['retired_context_frames'] += 1
                return
            if chosen is None:
                self._metrics['no_visible_view'] += 1
                receipt['status'] = 'no_visible_view'
            else:
                # The memfd reader already returned owned arrays. Protect these
                # buffers without another copy; the service owns its own input.
                frame = {key: np.asarray(value) for key, value in observation['cameras'][chosen].items()}
                for array in frame.values():
                    array.flags.writeable = False
                expected.flags.writeable = False
                accepted = self.perception.submit_tracking_frame(object_id=item['object_id'],
                    frame=frame, camera_id=chosen, timestamp_s=stamp,
                    expected_top_pose=expected, held_observation=held, prior_kind=prior_kind)
                if accepted:
                    self._metrics['submitted'] += 1
                    self._metrics['view_switches'] += int(chosen != self._context['camera_id'])
                    self._context['camera_id'] = chosen
                    self._metrics['last_camera_id'] = chosen
                    receipt['status'] = 'submitted_for_observed_acceptance'
                else:
                    self._metrics['submission_rejected'] += 1
                    receipt['status'] = 'submission_rejected'
        self._receipt(receipt)

    def _run(self):
        while not self._stop.is_set():
            with self._lock:
                active = self._context is not None
                after_sequence = self._last_sequence
            if active:
                try:
                    item = self.reader.read_latest(after_sequence=after_sequence)
                except Exception as error:
                    with self._lock:
                        self._metrics['read_errors'] += 1
                        self._metrics['last_error'] = f'{type(error).__name__}: {error}'
                else:
                    if item is not None:
                        try:
                            self._consume(item)
                        except Exception as error:
                            with self._lock:
                                self._metrics['processing_errors'] += 1
                                self._metrics['last_error'] = f'{type(error).__name__}: {error}'
            self._stop.wait(.05)

    def close(self):
        self._stop.set()
        self._thread.join()
        with self._lock:
            if self._metrics['closed']:
                return
            self._context = None
            self._metrics.update(active_object_id=None, closed=True)
            self.reader.close()
            (self.output / 'feed_summary.json').write_text(json.dumps(self._metrics, indent=2, allow_nan=False) + '\n')
