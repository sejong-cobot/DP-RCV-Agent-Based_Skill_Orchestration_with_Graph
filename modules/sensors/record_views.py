"""Record native robot video clocks and the exact RGB-D delivered to policy.

Presentation-only: never changes observations, physics, actions or policy inputs.
Camera panels are sampled policy observations, not continuous sensor video.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image


class ViewRecorder:
    def __init__(self, plant, output):
        self.plant, self.output = plant, Path(output)
        (self.output / 'views').mkdir(parents=True, exist_ok=True)
        self.frame_count = self.observation_count = 0

    def write(self, name, value):
        with (self.output / name).open('a') as stream:
            stream.write(json.dumps(value, default=lambda x: x.item() if isinstance(x, np.generic)
                                   else x.tolist() if isinstance(x, np.ndarray) else str(x))+'\n')

    def configure_camera(self):
        if getattr(self.plant, 'camera_topology', 'all') == 'active-pair':
            self.write('view_config.jsonl', {
                'camera_topology': 'active-pair',
                'presentation_source': 'active_zivid_pair_rgb',
                'scope': 'Robot motion from the two actual overhead Zivid RGB views',
                'video_panels': [{'position': position, 'camera': name,
                    'camera_to_world': self.plant.rigs[self.plant.active].cameras[name].camera_to_world.tolist()}
                    for position, name in (('left', 'source'), ('right', 'target'))],
                'presentation_max_panel_size': 704,
                'camera_panels': 'Exact delivered observations held until next capture',
                'depth_display_range_m': [0, 4], 'video_fps': 15})
            return
        from scipy.spatial.transform import Rotation
        from zivid_sensor import look_at_cv
        base = np.asarray(self.plant.bases[self.plant.active])
        transform = look_at_cv(base + [3.65, 2.8, 2.35], base + [.45, 0, .15])
        self.plant.review_camera.set_world_pose(transform[:3, 3],
            Rotation.from_matrix(transform[:3, :3]).as_quat()[[3, 0, 1, 2]], camera_axes='ros')
        self.plant.review_camera.prim.GetAttribute('focalLength').Set(13.0)
        self.write('view_config.jsonl', {'observer_camera_to_world': transform.tolist(),
            'scope': 'External robot observer; policy Zivid cameras/calibration unchanged',
            'camera_panels': 'Exact delivered observations held until next capture',
            'depth_display_range_m': [0, 4], 'video_fps': 15})

    def video_proxy(self, writer):
        recorder = self

        class Proxy:
            def append_data(self, image):
                # Plant supplies contiguous RGB; other callers get one conversion.
                # The encoder and digest share this same unchanged pixel buffer.
                image = np.ascontiguousarray(image)
                paired = getattr(recorder.plant, 'camera_topology', 'all') == 'active-pair'
                frame = {} if paired else recorder.plant.review_camera.get_current_frame()
                pair_metadata = {}
                if paired:
                    clocks = recorder.plant.video_native_frames
                    # Existing dashboards align observations to one native
                    # clock. The older real panel clock is conservative for
                    # BOTH displayed views; retain each exact clock as well.
                    clock_camera = None
                    if all(clocks[name].get('rendering_time') is not None
                           and np.isfinite(clocks[name]['rendering_time'])
                           for name in ('source', 'target')):
                        clock_camera = min(('source', 'target'),
                                           key=lambda name: clocks[name]['rendering_time'])
                        frame = clocks[clock_camera]
                    pair_metadata = {'presentation_source': 'active_zivid_pair_rgb',
                                     'native_camera_frames': clocks,
                                     'presentation_clock_basis': 'oldest_active_zivid_camera',
                                     'presentation_clock_camera': clock_camera}
                writer.append_data(image)
                recorder.write('video_frames.jsonl', {
                    'frame': recorder.frame_count, 'video_time_s': recorder.frame_count / 15,
                    'simulation_time_s': recorder.plant.tick / 240, 'wall_time_s': time.time(),
                    'native_rendering_time_s': frame.get('rendering_time'),
                    'native_rendering_frame': frame.get('rendering_frame'),
                    'rgb_sha256': hashlib.sha256(memoryview(image)).hexdigest(),
                    **pair_metadata})
                recorder.frame_count += 1

            def close(self):
                writer.close()
        return Proxy()

    def observation(self, data):
        views = {}
        for name, frame in data['cameras'].items():
            prefix = f'views/{self.observation_count:03d}_{name}'
            Image.fromarray(frame['rgb']).save(self.output / (prefix + '_rgb.png'), compress_level=1)
            depth = np.asarray(frame['depth'])
            valid = np.isfinite(depth) & (depth > 0)
            level = np.clip(np.where(valid, depth, 0) / 4, 0, 1)
            color = np.stack([255 * level, 255 * (1 - abs(2*level - 1)),
                              255 * (1-level)], axis=-1).astype(np.uint8)
            color[~valid] = 0
            Image.fromarray(color).save(self.output / (prefix + '_depth.png'), compress_level=1)
            views[name] = {'rgb': prefix+'_rgb.png', 'depth': prefix+'_depth.png',
                           'valid_depth_pixels': int(valid.sum()),
                           'rgb_sha256': hashlib.sha256(memoryview(np.ascontiguousarray(frame['rgb']))).hexdigest(),
                           'depth_sha256': hashlib.sha256(memoryview(np.ascontiguousarray(depth))).hexdigest()}
        # Archive only the delivered policy encoders/switch. Never copy arbitrary
        # response keys or query simulator state to fill missing observations.
        delivered = {key: data[key] for key in
                     ('joint_positions', 'joint_velocities', 'vacuum_ok') if key in data}
        self.write('view_observations.jsonl', {'capture': self.observation_count,
            'timestamp_s': float(data['timestamp_s']), 'wall_time_s': time.time(),
            'views': views, **delivered})
        self.observation_count += 1

    def response(self, request, data):
        self.write('view_commands.jsonl', {'op': request['op'],
            'timestamp_s': self.plant.tick / 240, 'wall_time_s': time.time(),
            'vacuum_ok': bool(data.get('vacuum_ok', False))})
        if request['op'] == 'observe':
            self.observation(data)

    def summary(self):
        scope = ('New live physics rollout; robot motion from the two actual overhead Zivid RGB views '
                 '+ sampled delivered policy RGB-D'
                 if getattr(self.plant, 'camera_topology', 'all') == 'active-pair' else
                 'New live physics rollout; timestamped native observer video + sampled delivered policy RGB-D')
        return {'video_frames': self.frame_count, 'policy_observations': self.observation_count,
                'video_fps': 15, 'video': 'rollout.mp4',
                'scope': scope}
