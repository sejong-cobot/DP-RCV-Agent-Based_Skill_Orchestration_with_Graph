"""Bounded native RGB-D sampling on existing render ticks for held tracking.

This adapter never advances physics, calls the renderer directly, waits for a
capture, or reads scene objects. Pending requests use the plant's existing
15 Hz render slots, including when video is disabled. Render costs are counted;
the owning process retains writer lifetime.
"""
import json
import math
import time

import numpy as np

from sensor_contract import validate_observation
from zivid_sensor import capture_freshness


class NativeTrackingStream:
    def __init__(self, plant, writer, *, hz=2.):
        if isinstance(hz, bool) or not math.isfinite(hz) or not 0 < hz <= 2.:
            raise ValueError('Tracking stream rate must be finite and between 0 and 2 Hz')
        self.plant, self.writer = plant, writer
        self.period_s = 1. / float(hz)
        self.next_due_s = float(plant.world.current_time)
        self.pending = None
        self.object_id = None
        self.noise_generators = {}
        self.output = plant.output / 'tracking_stream'
        self.output.mkdir(parents=True, exist_ok=True)
        self.stats = {'enabled': True, 'hz': float(hz), 'active_object_id': None,
                      'requests': 0, 'fresh_captures': 0, 'unchecked_captures': 0, 'published': 0,
                      'dropped_busy': 0, 'stale_frames': 0, 'expired_requests': 0,
                      'cancelled_requests': 0, 'capture_errors': 0, 'audit_errors': 0,
                      'render_calls_while_pending': 0, 'stream_only_render_calls': 0,
                      'capture_cpu_time_s': 0., 'capture_wall_time_s': 0.,
                      'last_native_time_s': None, 'last_encoder_time_s': None,
                      'encoder_minus_native_time_s': None,
                      'noise_profile': 'Same calibrated native noise; separate jumped RNG per camera'}

    def _update_products(self):
        self.plant.set_render_products(sensor_station=(self.plant.active
            if self.plant.capture_requested else None))

    def configure(self, object_id):
        if object_id is not None and (not isinstance(object_id, str)
                                      or not object_id or len(object_id) > 256):
            raise ValueError('Tracking requires a bounded policy object lifetime ID or None')
        if self.pending is not None and object_id != self.object_id:
            self.stats['cancelled_requests'] += 1
            self._finish('object_changed')
        self.object_id = object_id
        self.stats['active_object_id'] = object_id
        self._update_products()

    def before_render(self):
        if not self.stats['enabled'] or self.object_id is None:
            return
        if self.plant.capture_requested:
            if self.pending is not None:
                self.stats['cancelled_requests'] += 1
                self._finish('foreground_capture')
            return
        now = float(self.plant.world.current_time)
        if self.pending is not None:
            if self.pending['station'] != self.plant.active:
                self.stats['cancelled_requests'] += 1
                self._finish('station_changed')
            return
        if now + 1e-9 < self.next_due_s:
            return
        self.pending = {'object_id': self.object_id, 'station': self.plant.active,
                        'request_time_s': now,
                        'frames_before_enable': self.plant.native_frame_tags()}
        self.next_due_s = now + self.period_s
        self.stats['requests'] += 1
        self._update_products()

    def after_render(self, *, stream_only=False):
        pending = self.pending
        if pending is None or self.plant.capture_requested:
            return
        self.stats['render_calls_while_pending'] += 1
        self.stats['stream_only_render_calls'] += int(stream_only)
        if pending['object_id'] != self.object_id or pending['station'] != self.plant.active:
            self.stats['cancelled_requests'] += 1
            self._finish('object_or_station_changed')
            return
        after = self.plant.native_frame_tags()
        verify = getattr(self.plant, 'runtime_verification', 'full') != 'none'
        freshness = (capture_freshness(pending['frames_before_enable'], after,
                                      pending['request_time_s']) if verify else
                     {'checked': False, 'runtime_verification': 'none'})
        if verify and not freshness['passed']:
            self.stats['stale_frames'] += 1
            if float(self.plant.world.current_time) - pending['request_time_s'] >= max(1., 2 * self.period_s):
                self.stats['expired_requests'] += 1
                self._finish('freshness_timeout', frames_after_capture=after, freshness=freshness)
            return
        try:
            rig = self.plant.rigs[self.plant.active]
            original_rngs = {name: camera.rng for name, camera in rig.cameras.items()}
            cpu_started, wall_started = time.process_time(), time.perf_counter()
            try:
                for name, camera in rig.cameras.items():
                    key = (self.plant.active, name)
                    if key not in self.noise_generators:
                        # jumped() returns a disjoint generator without changing
                        # the foreground generator or its deterministic sequence.
                        self.noise_generators[key] = np.random.Generator(camera.rng.bit_generator.jumped())
                    camera.rng = self.noise_generators[key]
                cameras = rig.capture()
            finally:
                for name, camera in rig.cameras.items():
                    camera.rng = original_rngs[name]
                self.stats['capture_cpu_time_s'] += time.process_time() - cpu_started
                self.stats['capture_wall_time_s'] += time.perf_counter() - wall_started
            self.stats['fresh_captures' if verify else 'unchecked_captures'] += 1
            native_time = (min(float(product['rendering_time'])
                              for view in after.values() for product in view.values()) if verify
                           else float(self.plant.world.current_time))
            world_to_base = np.eye(4)
            world_to_base[:3, 3] = -self.plant.bases[self.plant.active]
            robot = self.plant.robots[self.plant.active]
            observation = {
                'cameras': {name: {'rgb': frame['rgb'], 'depth': frame['depth'],
                    'intrinsics': frame['intrinsics'],
                    'camera_to_base': world_to_base @ frame['camera_to_world']}
                    for name, frame in cameras.items()},
                'joint_positions': robot.get_joint_positions().copy(),
                'joint_velocities': robot.get_joint_velocities().copy(),
                'vacuum_ok': self.plant.vacuum_ok(), 'timestamp_s': native_time}
            if verify:
                observation = validate_observation(observation)
            encoder_time = self.plant.tick / 240
            self.stats.update(last_native_time_s=native_time if verify else None,
                              last_encoder_time_s=encoder_time,
                              encoder_minus_native_time_s=encoder_time - native_time if verify else None,
                              timestamp_scope=('Oldest fresh native product' if verify else
                                  'Capture simulation/encoder clock; product freshness not checked'))
            published = self.writer.publish(observation, object_id=pending['object_id'])
            self.stats['published' if published else 'dropped_busy'] += 1
            self._finish('published' if published else 'writer_busy',
                         frames_after_capture=after, freshness=freshness,
                         native_time_s=native_time if verify else None, encoder_time_s=encoder_time,
                         encoder_minus_native_time_s=encoder_time - native_time if verify else None)
        except Exception as error:
            # Optional tracking cannot stop the physical controller. Foreground
            # sensor validation retains its existing fail-closed behavior.
            self.stats['capture_errors'] += 1
            self.stats['last_error'] = f'{type(error).__name__}: {error}'
            self._finish('capture_error', error=self.stats['last_error'],
                         frames_after_capture=after, freshness=freshness)

    def _finish(self, status, **details):
        pending, self.pending = self.pending, None
        self.next_due_s = float(self.plant.world.current_time) + self.period_s
        self._update_products()
        if pending is not None:
            receipt = {**pending, 'status': status, 'simulation_time_s': self.plant.tick / 240,
                       **details}
            try:
                with (self.output / 'receipts.jsonl').open('a') as stream:
                    stream.write(json.dumps(receipt, allow_nan=False) + '\n')
            except (OSError, ValueError, TypeError):
                self.stats['audit_errors'] += 1

    def close(self):
        self.configure(None)
        self.stats['enabled'] = False
        try:
            (self.output / 'summary.json').write_text(json.dumps(self.stats, indent=2, allow_nan=False) + '\n')
        except (OSError, ValueError, TypeError):
            self.stats['audit_errors'] += 1
