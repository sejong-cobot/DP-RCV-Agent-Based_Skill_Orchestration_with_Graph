"""A bounded, latest-frame-only lifecycle for observation-backed pose tracking.

Sensor time controls freshness; monotonic wall time controls compute duty. An
invalid pose is retained only as an association prior, never returned as a pose.
The processor must perform new inference and observed acceptance on each input.
"""
import hashlib
import threading
import time
from collections import deque
from copy import deepcopy

import numpy as np


class TrackingObservationUnavailable(ValueError):
    """Current RGB-D cannot be associated; no neural inference was attempted."""


class LatestPoseTracker:
    def __init__(self, process, *, min_interval_s=.5, duty_fraction=.25,
                 max_gap_s=2., max_registrations=2, foreground_registration_reserve=0,
                 registration_retry_interval_s=0.):
        if min_interval_s < 0 or not 0 < duty_fraction <= 1 or max_gap_s <= 0 or max_registrations < 1:
            raise ValueError('Invalid tracking rate, freshness, or registration budget')
        if (not 0 <= foreground_registration_reserve <= max_registrations
                or not np.isfinite(registration_retry_interval_s) or registration_retry_interval_s < 0):
            raise ValueError('Invalid foreground registration reserve or retry interval')
        self.process = process
        self.min_interval_s = float(min_interval_s)
        self.duty_fraction = float(duty_fraction)
        self.max_gap_s = float(max_gap_s)
        self.max_registrations = int(max_registrations)
        self.foreground_registration_reserve = int(foreground_registration_reserve)
        self.registration_retry_interval_s = float(registration_retry_interval_s)
        self._cv = threading.Condition()
        self._pending = None
        self._active = None
        self._busy = False
        self._closed = False
        self._generation = 0
        self._next_wall = 0.
        self._thread = threading.Thread(target=self._run, name='foundationpose-latest', daemon=True)
        self._thread.start()

    @staticmethod
    def _calibration(frame):
        return tuple(np.asarray(frame[key]).tobytes() for key in ('intrinsics', 'camera_to_base'))

    def begin(self, *, object_id, frame, obj, camera_id, timestamp_s):
        if not isinstance(object_id, str) or not object_id or not camera_id or not np.isfinite(timestamp_s):
            raise ValueError('Explicit object lifetime, camera, and finite sensor timestamp required')
        with self._cv:
            if self._closed:
                raise RuntimeError('Tracking service is closed')
            self._generation += 1
            self._pending = None
            self._active = dict(object_id=object_id, camera_id=camera_id, timestamp_s=float(timestamp_s),
                calibration=self._calibration(frame), result=self._observed_result(obj, object_id, camera_id, timestamp_s),
                history=deque(maxlen=8), accepted=True, identity_valid=True, status='seeded',
                submitted_s=float(timestamp_s), registration_attempts=0,
                background_registration_attempts=0, foreground_registration_attempts=0,
                last_background_registration={},
                metrics=dict(submitted_frames=0, dropped_frames=0, maximum_pending_frames=0,
                             tracked_frames=0, registered_frames=0, rejected_frames=0,
                             view_handoff_attempts=0, accepted_view_handoffs=0,
                             track_seconds=0., register_seconds=0., registration_cooldown_skips=0))
            self._remember(self._active)
            self._cv.notify_all()

    @staticmethod
    def _observed_result(obj, object_id, camera_id, timestamp_s):
        result = deepcopy(obj)
        result['tracking_observation'] = dict(object_id=object_id, camera_id=camera_id,
                                              timestamp_s=float(timestamp_s))
        return result

    @staticmethod
    def _remember(state):
        state['history'].append(dict(timestamp_s=state['timestamp_s'], camera_id=state['camera_id'],
                                     calibration=state['calibration'], result=deepcopy(state['result'])))

    def submit(self, *, object_id, frame, camera_id, timestamp_s,
               expected_top_pose=None, held_observation=False, prior_kind=None):
        if not np.isfinite(timestamp_s) or not camera_id or type(held_observation) is not bool:
            raise ValueError('Finite capture time, camera, and explicit held status required')
        if prior_kind is None:
            prior_kind = 'unspecified_prediction' if expected_top_pose is not None else 'previous_accepted_observation'
        if prior_kind not in {'accepted_selection_seed', 'stationary_release_prediction',
                              'encoder_attachment_prediction', 'previous_accepted_observation',
                              'unspecified_prediction'}:
            raise ValueError('Unknown tracking prediction source')
        if set(frame) != {'rgb', 'depth', 'intrinsics', 'camera_to_base'}:
            raise ValueError('Tracking accepts only RGB-D and camera calibration')
        with self._cv:
            state = self._active
            if (self._closed or state is None or object_id != state['object_id']
                    or timestamp_s <= state['submitted_s']):
                return False
            request = dict(object_id=object_id, camera_id=str(camera_id), timestamp_s=float(timestamp_s),
                frame={key: np.array(value, copy=True) for key, value in frame.items()},
                expected_top_pose=None if expected_top_pose is None else np.array(expected_top_pose, copy=True),
                held_observation=held_observation, prior_kind=prior_kind, generation=self._generation)
            if self._pending is not None:
                state['metrics']['dropped_frames'] += 1
            self._pending = request
            state['submitted_s'] = float(timestamp_s)
            state['metrics']['submitted_frames'] += 1
            state['metrics']['maximum_pending_frames'] = 1
            self._cv.notify_all()
            return True

    def snapshot(self, *, object_id, now_s, max_age_s=2.):
        if not np.isfinite(now_s) or max_age_s < 0:
            raise ValueError('Finite current sensor time and nonnegative max age required')
        with self._cv:
            state = self._active
            if state is None or state['object_id'] != object_id:
                return dict(status='inactive', accepted=False, result=None, metrics={})
            age = float(now_s - state['timestamp_s'])
            accepted = state['accepted'] and 0 <= age <= max_age_s
            return dict(status=state['status'] if not state['accepted'] or accepted else 'stale',
                accepted=bool(accepted), result=deepcopy(state['result']) if accepted else None,
                timestamp_s=state['timestamp_s'], age_s=age, object_id=object_id,
                camera_id=state['camera_id'], metrics=dict(state['metrics']),
                registration_budget=dict(total_limit=self.max_registrations,
                    total_used=state['registration_attempts'],
                    background_limit=self.max_registrations-self.foreground_registration_reserve,
                    background_used=state['background_registration_attempts'],
                    foreground_used=state['foreground_registration_attempts'],
                    foreground_reserve=self.foreground_registration_reserve),
                confidence={'kind': 'observed_acceptance_gates', 'passed': bool(accepted)},
                rejection=state.get('rejection'))

    def foreground_seed(self, *, object_id, frame, camera_id, timestamp_s):
        """Find a same-view accepted seed no newer than this capture.

        Background captures can overtake a foreground semantic pass. Bounded
        history preserves the correct temporal direction without rewinding the
        latest accepted result or paying for another global registration.
        """
        with self._cv:
            state = self._active
            if state is None or state['object_id'] != object_id or not state['identity_valid']:
                return None
            calibration = self._calibration(frame)
            matches = [entry for entry in state['history']
                       if entry['camera_id'] == camera_id and entry['calibration'] == calibration
                       and entry['result'].get('model_id') == state['result'].get('model_id')
                       and 0 <= timestamp_s - entry['timestamp_s'] <= self.max_gap_s]
            if not matches:
                return None
            return deepcopy(max(matches, key=lambda entry: entry['timestamp_s'])['result'])

    def reserve_registration(self, object_id, *, owner='foreground'):
        with self._cv:
            state = self._active
            if state is None or state['object_id'] != object_id:
                raise ValueError('Tracking object identity is not active')
            if owner not in {'foreground', 'background'}:
                raise ValueError('Unknown registration budget owner')
            if not state['identity_valid']:
                raise ValueError('Tracking reference identity changed; new lifecycle required')
            if (owner == 'background' and state['background_registration_attempts']
                    >= self.max_registrations-self.foreground_registration_reserve):
                status = ('background_registration_budget_exhausted' if self.foreground_registration_reserve
                          else 'registration_budget_exhausted')
                state.update(accepted=False, status=status)
                raise ValueError('Background tracking registration budget exhausted')
            if state['registration_attempts'] >= self.max_registrations:
                state.update(accepted=False, status='registration_budget_exhausted')
                raise ValueError('Tracking registration budget exhausted')
            state['registration_attempts'] += 1
            state[owner + '_registration_attempts'] += 1

    def _other_view_seed(self, request, state):
        """An encoder prior may initialize fresh observed tracking in a new view.

        Same-view history remains first choice. A changed calibration for a
        known view, rejected state, stale/future pose or stationary prediction
        cannot authorize this handoff. The processor still applies every
        current RGB-D/model/depth gate before publishing any result.
        """
        if (not state['accepted'] or not request['held_observation']
                or request['prior_kind'] != 'encoder_attachment_prediction'
                or request['expected_top_pose'] is None):
            return None
        from foundation_pose import metric_intrinsics, rigid_pose
        try:
            rigid_pose(request['expected_top_pose'])
            rigid_pose(request['frame']['camera_to_base'])
            metric_intrinsics(request['frame']['intrinsics'])
        except ValueError:
            return None
        calibration = self._calibration(request['frame'])
        known_view = [entry for entry in state['history'] if entry['camera_id'] == request['camera_id']]
        if known_view and max(known_view, key=lambda entry: entry['timestamp_s'])['calibration'] != calibration:
            return None
        matches = [entry for entry in state['history']
                   if entry['camera_id'] != request['camera_id']
                   and entry['result'].get('model_id') == state['result'].get('model_id')
                   and 0 <= request['timestamp_s'] - entry['timestamp_s'] <= self.max_gap_s]
        if not matches:
            return None
        entry = max(matches, key=lambda value: value['timestamp_s'])
        def hashes(values):
            return {key: hashlib.sha256(value).hexdigest()
                    for key, value in zip(('intrinsics', 'camera_to_base'), values, strict=True)}
        request['view_handoff'] = dict(decision='fresh_held_encoder_cross_camera_track',
            source_camera_id=entry['camera_id'], target_camera_id=request['camera_id'],
            source_timestamp_s=entry['timestamp_s'], target_timestamp_s=request['timestamp_s'],
            source_calibration_hashes=hashes(entry['calibration']), target_calibration_hashes=hashes(calibration),
            source_foundationpose_event=entry['result'].get('foundationpose_event'),
            model_id=entry['result'].get('model_id'), prior_kind=request['prior_kind'])
        return deepcopy(entry['result'])

    def accept_foreground(self, *, object_id, frame, obj, camera_id, timestamp_s):
        """Publish newly inferred foreground evidence and discard older work."""
        with self._cv:
            state = self._active
            if state is None or state['object_id'] != object_id:
                raise ValueError('Tracking object identity is not active')
            if not state['identity_valid']:
                raise ValueError('Tracking reference identity changed; new lifecycle required')
            if obj.get('model_id') != state['result'].get('model_id'):
                state.update(accepted=False, identity_valid=False, status='invalid',
                             rejection='Observed reference identity changed')
                self._generation += 1
                self._pending = None
                raise ValueError('Tracking reference identity changed; new lifecycle required')
            if timestamp_s < state['timestamp_s']:
                return False
            self._generation += 1
            if self._pending:
                state['metrics']['dropped_frames'] += 1
            self._pending = None
            state.update(result=self._observed_result(obj, object_id, camera_id, timestamp_s),
                         camera_id=camera_id, timestamp_s=float(timestamp_s),
                         calibration=self._calibration(frame), accepted=True, status='foreground',
                         submitted_s=max(float(timestamp_s), state['submitted_s']))
            self._remember(state)
            self._cv.notify_all()
            return True

    def invalidate(self, reason):
        with self._cv:
            if self._active:
                self._generation += 1
                self._pending = None
                self._active.update(accepted=False, status='invalid', rejection=str(reason))
            self._cv.notify_all()

    def end(self, reason='released'):
        with self._cv:
            self._generation += 1
            self._pending = None
            self._active = None
            self._cv.notify_all()

    def wait_idle(self, timeout_s):
        with self._cv:
            return self._cv.wait_for(lambda: self._pending is None and not self._busy, timeout_s)

    def close(self):
        with self._cv:
            self._closed = True
            self._generation += 1
            self._pending = None
            self._active = None
            self._cv.notify_all()
        self._thread.join()

    def _run(self):
        while True:
            with self._cv:
                while not self._closed:
                    delay = self._next_wall - time.monotonic()
                    if self._pending is not None and delay <= 0:
                        break
                    self._cv.wait(timeout=max(.001, delay) if self._pending is not None else None)
                if self._closed:
                    return
                request, self._pending = self._pending, None
                state = self._active
                if state is None or request['generation'] != self._generation:
                    continue
                previous = self.foreground_seed(object_id=request['object_id'], frame=request['frame'],
                                                camera_id=request['camera_id'], timestamp_s=request['timestamp_s'])
                if previous is None:
                    previous = self._other_view_seed(request, state)
                operation = 'track'
                if previous is None:
                    operation = 'register'
                    last_attempt = state['last_background_registration'].get(request['camera_id'], -np.inf)
                    if request['timestamp_s']-last_attempt < self.registration_retry_interval_s:
                        state['metrics']['registration_cooldown_skips'] += 1
                        self._cv.notify_all()
                        continue
                    try:
                        self.reserve_registration(request['object_id'], owner='background')
                    except ValueError:
                        self._cv.notify_all()
                        continue
                    state['last_background_registration'][request['camera_id']] = request['timestamp_s']
                    previous = deepcopy(state['result'])
                self._busy = True
            started = time.monotonic()
            observation_unavailable = False
            try:
                result = self.process(request, previous, operation)
                if not isinstance(result, dict):
                    raise ValueError('Tracker processor must return accepted observed result')
                error = None
            except Exception as exc:
                observation_unavailable = isinstance(exc, TrackingObservationUnavailable)
                result, error = None, f'{type(exc).__name__}: {exc}'
            elapsed = time.monotonic() - started
            with self._cv:
                self._next_wall = time.monotonic() + max(self.min_interval_s - elapsed,
                                                        elapsed * (1 / self.duty_fraction - 1), 0)
                state = self._active
                if state is not None and request['generation'] == self._generation:
                    state['metrics'][operation + '_seconds'] += elapsed
                    if request.get('view_handoff'):
                        state['metrics']['view_handoff_attempts'] += 1
                        state['metrics']['accepted_view_handoffs'] += int(error is None)
                    if not observation_unavailable:
                        state['metrics']['tracked_frames' if operation == 'track' else 'registered_frames'] += 1
                    elif operation == 'register':
                        state['registration_attempts'] -= 1
                        state['background_registration_attempts'] -= 1
                    if error:
                        state.update(accepted=False, status='invalid', rejection=error)
                        state['metrics']['rejected_frames'] += 1
                    else:
                        state.update(result=self._observed_result(result, request['object_id'],
                                     request['camera_id'], request['timestamp_s']), accepted=True, status=operation,
                                     timestamp_s=request['timestamp_s'], camera_id=request['camera_id'],
                                     calibration=self._calibration(request['frame']), rejection=None)
                        self._remember(state)
                self._busy = False
                self._cv.notify_all()
