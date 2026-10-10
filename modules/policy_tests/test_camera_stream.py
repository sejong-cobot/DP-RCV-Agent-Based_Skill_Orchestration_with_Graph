"""Tracking scheduling runs against native sensor boundaries, without Isaac."""
from copy import deepcopy
import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from camera_topology import native_pair_rgb, set_pair_updates
from test_camera_topology import pair_rig, plant_class


def streaming_plant(tmp_path, *, writer_result=True, stale_projector=False):
    cls = plant_class(native_pair_rgb=native_pair_rgb, set_pair_updates=set_pair_updates,
                      deepcopy=deepcopy)
    plant = cls.__new__(cls)
    rig, natives = pair_rig()
    for camera in rig.cameras.values():
        camera.rng = np.random.default_rng(21)
    for native in natives:
        native.clock = {'rendering_time': 0., 'rendering_frame': 0}
        native.get_current_frame = lambda native=native: deepcopy(native.clock)
    captured = []
    def capture():
        captured.append(plant.tick)
        return {name: {'rgb': np.full((8, 8, 3), 20, np.uint8),
                       'depth': np.full((8, 8), camera.rng.uniform(1., 2.), np.float32),
                       'intrinsics': np.eye(3), 'camera_to_world': np.eye(4)}
                for name, camera in rig.cameras.items()}
    rig.capture = capture
    plant.camera_topology = 'active-pair'
    plant.camera_station_indices = (0,)
    plant.rigs = [rig, None, None]
    plant.active = 0
    plant.main_thread = threading.get_ident()
    plant.tick = plant.frames = 0
    plant.capture_requested = False
    plant.contacts = []
    plant.max_velocity_ratio = 0.
    plant.kin = SimpleNamespace(velocity=np.ones(6), lower=-np.ones(6), upper=np.ones(6))
    plant.robots = [SimpleNamespace(get_joint_positions=lambda: np.zeros(6),
                                   get_joint_velocities=lambda: np.zeros(6))]
    plant.vacuum_ok = lambda: True
    plant.bases = [np.array([1.75, 1.8, .1])]
    plant.review_camera = plant.overview_camera = None
    plant.output = tmp_path
    steps, renders, published = [], [], []
    def step(**kwargs):
        steps.append((plant.tick, kwargs))
        plant.world.current_time = plant.tick / 240
    def render():
        renders.append(plant.tick)
        for index, native in enumerate(natives):
            if native.enabled and not (stale_projector and index == 3):
                native.clock = {'rendering_time': plant.world.current_time,
                                'rendering_frame': plant.tick}
    plant.world = SimpleNamespace(current_time=0., step=step, render=render,
                                  stop=lambda: None)
    plant.app = SimpleNamespace(update=lambda: None)
    plant.video = SimpleNamespace(append_data=lambda image: None, close=lambda: None)
    def publish(observation, *, object_id):
        published.append((object_id, observation))
        return writer_result
    writer = SimpleNamespace(publish=publish)
    plant.enable_tracking_stream(writer, hz=2.)
    plant.set_render_products()
    return plant, natives, captured, steps, renders, published


def test_stream_publishes_only_fresh_sensor_frames_at_bounded_rate_without_extra_steps(tmp_path):
    plant, natives, captured, steps, renders, published = streaming_plant(tmp_path)
    ack = plant.configure_tracking_stream('transfer-0')
    assert set(ack) == {'joint_positions', 'joint_velocities', 'vacuum_ok', 'timestamp_s'}
    plant.step(480)
    assert len(steps) == 480 and all(kwargs == {'render': False} for _, kwargs in steps)
    assert renders == list(range(16, 481, 16))
    assert captured == [16, 144, 272, 400]
    assert len(published) == 4 and all(object_id == 'transfer-0' for object_id, _ in published)
    for _, observation in published:
        assert set(observation) == {'cameras', 'joint_positions', 'joint_velocities', 'vacuum_ok', 'timestamp_s'}
        assert set(observation['cameras']) == {'source', 'target'}
        assert set(observation['cameras']['source']) == {'rgb', 'depth', 'intrinsics', 'camera_to_base'}
        np.testing.assert_allclose(observation['cameras']['source']['camera_to_base'][:3, 3], [-1.75, -1.8, -.1])
    assert [n.enabled for n in natives] == [True, False, True, False]
    assert plant.tracking_stream_stats['published'] == 4
    assert plant.tracking_stream_stats['encoder_minus_native_time_s'] == 0.
    assert len((tmp_path / 'tracking_stream' / 'receipts.jsonl').read_text().splitlines()) == 4


def test_one_stale_projector_defers_capture_and_no_physics_or_render_is_added(tmp_path):
    plant, natives, captured, steps, renders, published = streaming_plant(tmp_path, stale_projector=True)
    plant.configure_tracking_stream('transfer-0')
    plant.step(32)
    assert captured == [] and published == []
    assert len(steps) == 32 and renders == [16, 32]
    assert all(n.enabled for n in natives)
    assert plant.tracking_stream_stats['stale_frames'] == 2
    plant.configure_tracking_stream(None)
    assert [n.enabled for n in natives] == [True, False, True, False]
    assert plant.tracking_stream_stats['active_object_id'] is None


def test_busy_writer_drops_one_capture_without_retrying_or_blocking_physics(tmp_path):
    plant, _, captured, steps, renders, published = streaming_plant(tmp_path, writer_result=False)
    plant.configure_tracking_stream('transfer-0')
    plant.step(64)
    assert len(steps) == 64 and len(renders) == 4
    assert captured == [16] and len(published) == 1
    assert plant.tracking_stream_stats['published'] == 0
    assert plant.tracking_stream_stats['dropped_busy'] == 1


def test_foreground_capture_suspends_stream_and_keeps_original_sensor_rng(tmp_path):
    plant, _, captured, _, _, published = streaming_plant(tmp_path)
    original_states = [deepcopy(c.rng.bit_generator.state) for c in plant.rigs[0].cameras.values()]
    plant.configure_tracking_stream('transfer-0')
    plant.capture_requested = True
    plant.set_render_products(sensor_station=0)
    plant.step(32)
    assert captured == [] and published == []
    plant.capture_requested = False
    plant.step(16)
    assert captured == [48]
    assert [c.rng.bit_generator.state for c in plant.rigs[0].cameras.values()] == original_states


def test_stream_object_switch_discards_pending_previous_object_and_close_leaves_writer_owned_by_parent(tmp_path):
    plant, _, captured, _, _, published = streaming_plant(tmp_path, stale_projector=True)
    plant.configure_tracking_stream('transfer-old')
    plant.step(16)
    plant.configure_tracking_stream('transfer-new')
    plant.step(16)
    assert not captured and not published
    assert plant.tracking_stream_stats['active_object_id'] == 'transfer-new'
    assert plant.tracking_stream_stats['cancelled_requests'] == 1
    plant.close()
    assert plant.tracking_stream_stats['enabled'] is False
    assert plant.tracking_stream_stats['active_object_id'] is None
    json.dumps(plant.tracking_stream_stats, allow_nan=False)


def test_stream_configuration_rejects_invalid_rate_and_object_lifetime_ids(tmp_path):
    plant, *_ = streaming_plant(tmp_path)
    for bad in ('', 9, 'x' * 257):
        with pytest.raises(ValueError):
            plant.configure_tracking_stream(bad)
    for hz in (0., -1., 3., float('nan')):
        with pytest.raises(ValueError):
            plant.enable_tracking_stream(SimpleNamespace(publish=lambda *a, **kw: True), hz=hz)


def test_headless_stream_uses_only_due_render_ticks_and_never_adds_physics_steps(tmp_path):
    plant, _, captured, steps, renders, published = streaming_plant(tmp_path)
    plant.video = None
    plant.set_render_products()
    plant.configure_tracking_stream('transfer-0')
    plant.step(480)
    assert len(steps) == 480
    assert renders == [16, 144, 272, 400]
    assert captured == renders and len(published) == 4
    assert plant.tracking_stream_stats['render_calls_while_pending'] == 4
    assert plant.tracking_stream_stats['stream_only_render_calls'] == 4
    assert plant.tracking_stream_stats['capture_cpu_time_s'] >= 0.
    assert plant.tracking_stream_stats['capture_wall_time_s'] >= 0.


def test_pending_stream_survives_product_restore_but_foreground_capture_has_priority(tmp_path):
    plant, natives, _, _, _, _ = streaming_plant(tmp_path, stale_projector=True)
    plant.configure_tracking_stream('transfer-0')
    plant.step(16)
    plant.set_render_products()
    assert all(native.enabled for native in natives)
    plant.capture_requested = True
    plant.set_render_products(sensor_station=0)
    plant.step(16)
    assert plant._tracking_stream.pending is None
    assert all(native.enabled for native in natives)
    assert plant.tracking_stream_stats['cancelled_requests'] == 1
    plant.capture_requested = False
    plant.set_render_products()
    assert [n.enabled for n in natives] == [True, False, True, False]


def test_capture_failure_restores_foreground_rng_and_does_not_stop_control(tmp_path):
    plant, natives, _, steps, renders, _ = streaming_plant(tmp_path)
    original_rngs = {name: camera.rng for name, camera in plant.rigs[0].cameras.items()}
    def fail_capture():
        raise RuntimeError('temporarily missing native RGB-D')
    plant.rigs[0].capture = fail_capture
    plant.configure_tracking_stream('transfer-0')
    plant.step(32)
    assert len(steps) == 32 and renders == [16, 32]
    assert plant.tracking_stream_stats['capture_errors'] == 1
    assert all(camera.rng is original_rngs[name] for name, camera in plant.rigs[0].cameras.items())
    assert [n.enabled for n in natives] == [True, False, True, False]


def test_stream_uses_oldest_native_clock_and_records_encoder_skew(tmp_path):
    plant, natives, _, _, _, published = streaming_plant(tmp_path, stale_projector=True)
    plant.configure_tracking_stream('transfer-0')
    plant.step(16)
    # A later native update makes the previously stale projector post-request.
    # Its older timestamp remains the observation clock, not the encoder clock.
    natives[3].clock = {'rendering_time': 17 / 240, 'rendering_frame': 17}
    plant.step(16)
    assert published[0][1]['timestamp_s'] == 17 / 240
    assert plant.tracking_stream_stats['last_encoder_time_s'] == 32 / 240
    assert plant.tracking_stream_stats['encoder_minus_native_time_s'] == pytest.approx(15 / 240)


def test_stream_publishes_through_real_memfd_and_drops_a_locked_reader(tmp_path):
    import fcntl
    from latest_rgbd_bridge import LatestRGBDReader, LatestRGBDWriter
    plant, _, _, steps, _, _ = streaming_plant(tmp_path)
    with LatestRGBDWriter() as writer, LatestRGBDReader(writer.descriptor) as reader:
        plant.enable_tracking_stream(writer)
        plant.configure_tracking_stream('transfer-memfd')
        fcntl.flock(reader.fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        try:
            plant.step(16)
        finally:
            fcntl.flock(reader.fd, fcntl.LOCK_UN)
        assert reader.read_latest() is None
        assert plant.tracking_stream_stats['dropped_busy'] == 1
        plant.step(128)
        item = reader.read_latest()
        assert item['object_id'] == 'transfer-memfd' and item['sequence'] == 1
        assert item['observation']['timestamp_s'] == .6
        assert len(steps) == 144
        assert plant.tracking_stream_stats['published'] == 1
        plant.close()
        assert writer.mapping is not None  # Only the parent owns writer lifetime.
