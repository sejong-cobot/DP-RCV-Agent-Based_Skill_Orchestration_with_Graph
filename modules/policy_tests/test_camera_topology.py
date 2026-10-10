"""CPU-only camera lifecycle checks; never start Isaac or encode media."""
import ast
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def plant_class(**dependencies):
    # Native imports require the GPU-owned SimulationApp. Execute the real
    # lifecycle methods against narrow native-device boundary doubles instead.
    source = Path(__file__).with_name('plant.py')
    tree = ast.parse(source.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'WarehousePlant')
    namespace = {'np': np, 'threading': threading, 'json': json, **dependencies}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), namespace)
    return namespace['WarehousePlant']


def native_device(value, clock):
    rgba = np.full((8, 8, 4), value, np.uint8)
    native = SimpleNamespace(enabled=None, destroyed=False)
    native.get_rgba = lambda: rgba
    native.get_current_frame = lambda: clock.copy()
    native.destroy = lambda: setattr(native, 'destroyed', True)
    native._render_product = SimpleNamespace(hydra_texture=SimpleNamespace(
        set_updates_enabled=lambda state: setattr(native, 'enabled', state)))
    return native


def pair_rig():
    natives = [native_device(i, {'rendering_time': 2.0 + i / 100,
                                'rendering_frame': 30 + i}) for i in (1, 2, 3, 4)]
    cameras = {}
    for i, name in enumerate(('source', 'target')):
        cameras[name] = SimpleNamespace(
            camera=SimpleNamespace(get_camera_sensor=lambda i=i: natives[2*i]),
            projector=SimpleNamespace(get_camera_sensor=lambda i=i: natives[2*i+1]))
    return SimpleNamespace(cameras=cameras, destroy=lambda: None), natives


def test_active_pair_rejects_multiple_stations_and_preserves_legacy_default():
    from camera_topology import station_camera_indices
    assert station_camera_indices('all', 3) == (0, 1, 2)
    assert station_camera_indices('active-pair', 3, [0]) == (0,)
    assert station_camera_indices('active-pair', 3, [2]) == (2,)
    for indices in (None, [], [0, 1], [-1], [3], [True], [0.5]):
        with pytest.raises(ValueError):
            station_camera_indices('active-pair', 3, indices)


def test_active_pair_creation_allocates_two_devices_and_no_observer(monkeypatch):
    import zivid_sensor
    from test_zivid_geometry import NominalCamera
    constructed = []
    class NativeBoundaryCamera(NominalCamera):
        def __init__(self, prim_path, pose, **kwargs):
            constructed.append(prim_path)
            super().__init__(prim_path, pose, **kwargs)
    monkeypatch.setattr(zivid_sensor, 'ZividXL250', NativeBoundaryCamera)
    monkeypatch.setattr(zivid_sensor, 'enable_zivid_extension', lambda *args: {})
    def forbidden_observer(*args, **kwargs):
        raise AssertionError('active-pair must not instantiate observer cameras')
    cls = plant_class(Camera=forbidden_observer, box=lambda *args: None)
    plant = cls.__new__(cls)
    plant.camera_topology = 'active-pair'
    plant.camera_station_indices = (0,)
    plant.bases = [np.array([1., y, .1]) for y in (2., 6., 10.)]
    plant.source_layout = None
    plant.stage = object()
    plant.materials = {'metal': object()}
    plant._create_cameras(sensor_resolution=1408, seed=7, camera_mount='overhead',
                          camera_height_m=3.2, observation_top_z_m=1.754)
    assert constructed == ['/World/Sensors/h1/source', '/World/Sensors/h1/target']
    assert len(plant.rigs[0].cameras) == 2
    for name, y in (('source', 1.375), ('target', 2.625)):
        camera = plant.rigs[0].cameras[name]
        np.testing.assert_allclose(camera.camera_to_world[:3, 3], [1.625, y, 3.2])
        np.testing.assert_allclose(camera.camera_to_world[:3, 2], [0., 0., -1.])
        assert camera.resolution == 1408
    assert plant.rigs[1:] == [None, None]
    assert plant.review_camera is None and plant.overview_camera is None


def test_video_enables_only_two_rgb_products_and_capture_restores_both_projectors():
    from camera_topology import set_pair_updates
    rig, natives = pair_rig()
    set_pair_updates(rig, capture=False, rgb=True)
    assert [native.enabled for native in natives] == [True, False, True, False]
    set_pair_updates(rig, capture=True, rgb=True)
    assert [native.enabled for native in natives] == [True, True, True, True]
    set_pair_updates(rig, capture=False, rgb=False)
    assert [native.enabled for native in natives] == [False, False, False, False]


def test_pair_video_contains_actual_native_rgb_and_each_native_clock():
    from camera_topology import native_pair_rgb
    rig, natives = pair_rig()
    pixels, clocks = native_pair_rgb(rig, max_panel_size=4)
    assert pixels.shape == (4, 8, 3) and pixels.flags.c_contiguous
    assert np.all(pixels[:, :4] == 1)
    assert np.all(pixels[:, 4:] == 3)
    assert clocks == {'source': {'rendering_time': 2.01, 'rendering_frame': 31},
                      'target': {'rendering_time': 2.03, 'rendering_frame': 33}}
    assert all(np.all(native.get_rgba() == value) for native, value in zip(natives, (1, 2, 3, 4)))


def test_incomplete_pair_does_not_create_a_fake_video_panel():
    from camera_topology import native_pair_rgb
    rig, natives = pair_rig()
    natives[2].get_rgba = lambda: None
    pixels, clocks = native_pair_rgb(rig)
    assert pixels is None and clocks == {}


def test_active_pair_selection_never_renders_or_selects_an_absent_idle_rig():
    cls = plant_class()
    plant = cls.__new__(cls)
    plant.camera_topology = 'active-pair'
    plant.camera_station_indices = (0,)
    plant.rigs = [object(), None, None]
    plant.active = 0
    plant.set_render_products = lambda: None
    plant.select_station(0)
    assert plant.active == 0
    with pytest.raises(ValueError, match='camera'):
        plant.select_station(1)
    assert plant.active == 0


@pytest.mark.parametrize('target_time,expected_time,clock_camera',
                         [(2.01, 2., 'source'), (1.99, 1.99, 'target')])
def test_active_pair_video_proxy_records_two_clocks_without_an_observer(
        tmp_path, target_time, expected_time, clock_camera):
    from record_views import ViewRecorder
    frames, closed = [], []
    plant = SimpleNamespace(tick=480, active=0, camera_topology='active-pair', review_camera=None,
                            video_native_frames={'source': {'rendering_time': 2., 'rendering_frame': 12},
                                                 'target': {'rendering_time': target_time, 'rendering_frame': 13}})
    recorder = ViewRecorder(plant, tmp_path)
    proxy = recorder.video_proxy(SimpleNamespace(append_data=frames.append, close=lambda: closed.append(True)))
    rgb = np.ones((4, 8, 3), np.uint8)
    proxy.append_data(rgb)
    proxy.close()
    row = json.loads((tmp_path / 'video_frames.jsonl').read_text())
    assert frames[0] is rgb and closed == [True]
    assert row['native_camera_frames'] == plant.video_native_frames
    assert row['native_rendering_time_s'] == expected_time
    assert row['native_rendering_frame'] == plant.video_native_frames[clock_camera]['rendering_frame']
    assert row['presentation_clock_basis'] == 'oldest_active_zivid_camera'
    assert row['presentation_clock_camera'] == clock_camera
    assert row['presentation_source'] == 'active_zivid_pair_rgb'
    assert row['simulation_time_s'] == 2.
    assert 'observer' not in recorder.summary()['scope'].lower()


def test_close_releases_only_allocated_pair_and_native_products():
    from camera_topology import set_pair_updates
    cls = plant_class(set_pair_updates=set_pair_updates)
    plant = cls.__new__(cls)
    rig, natives = pair_rig()
    events = []
    plant.camera_topology = 'active-pair'
    plant.rigs = [rig, None, None]
    plant.active = 0
    plant.review_camera = plant.overview_camera = None
    plant.video = SimpleNamespace(close=lambda: events.append('video closed'))
    plant.world = SimpleNamespace(stop=lambda: events.append('world stopped'))
    plant.app = SimpleNamespace(update=lambda: events.append('update'))
    plant.close()
    assert all(native.destroyed for native in natives)
    assert all(native.enabled is False for native in natives)
    assert events == ['video closed', 'world stopped', 'update', 'update', 'update', 'update']


def test_active_pair_end_snapshot_uses_current_pair_and_overview_never_replays_ready(tmp_path):
    from camera_topology import native_pair_rgb, set_pair_updates
    saved, exports = [], []
    def fromarray(image):
        return SimpleNamespace(save=lambda path: saved.append((path.name, image.copy())))
    cls = plant_class(native_pair_rgb=native_pair_rgb, set_pair_updates=set_pair_updates,
                      Image=SimpleNamespace(fromarray=fromarray),
                      export_textured=lambda stage, path: exports.append(path.name))
    plant = cls.__new__(cls)
    rig, natives = pair_rig()
    plant.camera_topology = 'active-pair'
    plant.rigs = [rig, None, None]
    plant.active = 0
    plant.tick = 32
    plant.output = tmp_path
    plant.robots = []
    plant.stage = object()
    plant.review_camera = plant.overview_camera = plant.video = None
    plant.evaluator_state = lambda: []
    rendered = []
    plant.world = SimpleNamespace(render=lambda: rendered.append(True))
    plant.snapshot('after_h1')
    assert exports == ['after_h1.usdc']
    assert saved[0][0] == 'after_h1.png'
    assert np.all(saved[0][1][:, :8] == 1) and np.all(saved[0][1][:, 8:] == 3)
    assert all(native.enabled is False for native in natives)
    natives[0].get_rgba = lambda: np.full((8, 8, 4), 7, np.uint8)
    plant.tick += 16
    plant.overview('later_overhead_pair')
    assert saved[-1][0] == 'later_overhead_pair.png'
    assert np.all(saved[-1][1][:, :8] == 7)
    assert all(native.enabled is False for native in natives)


def test_active_pair_motion_video_keeps_physics_and_encoder_check_cadence():
    from camera_topology import native_pair_rgb
    cls = plant_class(native_pair_rgb=native_pair_rgb)
    plant = cls.__new__(cls)
    plant.rigs = [pair_rig()[0], None, None]
    plant.camera_topology = 'active-pair'
    plant.active = 0
    plant.main_thread = threading.get_ident()
    plant.tick = plant.frames = 0
    plant.capture_requested = False
    plant.contacts = []
    plant.max_velocity_ratio = 0.
    plant.kin = SimpleNamespace(velocity=np.ones(6), lower=-np.ones(6), upper=np.ones(6))
    encoders = []
    def joints():
        encoders.append(plant.tick)
        return np.zeros(6)
    plant.robots = [SimpleNamespace(get_joint_positions=joints,
                                   get_joint_velocities=lambda: np.full(6, .2))]
    actions, images = [], []
    plant.world = SimpleNamespace(step=lambda **kw: actions.append(('step', plant.tick, kw)),
                                  render=lambda: actions.append(('render', plant.tick)))
    plant.video = SimpleNamespace(append_data=images.append)
    plant.step(48)
    assert plant.tick == 48 and plant.frames == 3
    assert len([action for action in actions if action[0] == 'step']) == 48
    assert [action[1] for action in actions if action[0] == 'render'] == [16, 32, 48]
    assert encoders == [24, 48]
    assert plant.max_velocity_ratio == .2
    assert all(np.all(image[:, :8] == 1) and np.all(image[:, 8:] == 3) for image in images)


def test_active_pair_config_labels_actual_views_without_reposing_either(tmp_path):
    from record_views import ViewRecorder
    rig, _ = pair_rig()
    for camera in rig.cameras.values():
        camera.camera_to_world = np.eye(4)
    # Presentation has an explicit source-left order even if device discovery
    # happens to enumerate the target first.
    rig.cameras = dict(reversed(list(rig.cameras.items())))
    plant = SimpleNamespace(camera_topology='active-pair', rigs=[rig, None, None], active=0)
    recorder = ViewRecorder(plant, tmp_path)
    recorder.configure_camera()
    config = json.loads((tmp_path / 'view_config.jsonl').read_text())
    assert config['presentation_source'] == 'active_zivid_pair_rgb'
    assert [(panel['position'], panel['camera']) for panel in config['video_panels']] == [
        ('left', 'source'), ('right', 'target')]
    assert config['presentation_max_panel_size'] == 704


def test_active_pair_capture_keeps_four_product_freshness_and_sensor_only_contract(tmp_path):
    from copy import deepcopy
    from camera_topology import set_pair_updates
    from sensor_contract import validate_observation
    cls = plant_class(set_pair_updates=set_pair_updates, deepcopy=deepcopy,
                      validate_observation=validate_observation)
    plant = cls.__new__(cls)
    rig, natives = pair_rig()
    frames = {name: {'rgb': np.full((8, 8, 3), value, np.uint8),
                     'depth': np.full((8, 8), 2., np.float32),
                     'intrinsics': np.eye(3), 'camera_to_world': np.eye(4)}
              for name, value in (('source', 10), ('target', 20))}
    captures, steps = [], []
    def capture():
        assert all(native.enabled for native in natives)
        captures.append(plant.tick)
        return frames
    rig.capture = capture
    for camera in rig.cameras.values():
        camera.last_diagnostics = {}
    plant.camera_topology = 'active-pair'
    plant.rigs = [rig, None, None]
    plant.active = 0
    plant.capture_profile = 'adaptive'
    plant.tick = 480
    plant.world = SimpleNamespace(current_time=2.)
    plant.video = object()
    plant.review_camera = plant.overview_camera = None
    plant.output = tmp_path
    plant.bases = [np.array([1.75, 1.8, .1])]
    plant.robots = [SimpleNamespace(get_joint_positions=lambda: np.arange(6.),
                                   get_joint_velocities=lambda: np.zeros(6))]
    plant.vacuum_ok = lambda: False
    plant.evaluator_state = lambda: [{'only_in_offline_evaluation': True}]
    def advance(n):
        steps.append(n)
        plant.tick += n
        plant.world.current_time = plant.tick / 240
        for native in natives:
            native.get_current_frame = lambda: {'rendering_time': plant.tick / 240,
                                                'rendering_frame': plant.tick}
    plant.step = advance
    observation = plant.sensors()
    assert steps == [16] and captures == [496]
    assert observation['timestamp_s'] == 496 / 240
    assert set(observation) == {'cameras', 'joint_positions', 'joint_velocities',
                                'vacuum_ok', 'timestamp_s'}
    assert list(observation['cameras']) == ['source', 'target']
    assert observation['cameras']['source']['rgb'] is frames['source']['rgb']
    assert observation['cameras']['target']['depth'] is frames['target']['depth']
    np.testing.assert_array_equal(observation['cameras']['source']['camera_to_base'][:3, 3],
                                  [-1.75, -1.8, -.1])
    assert [native.enabled for native in natives] == [True, False, True, False]
    assert plant.capture_requested is False
    audit = json.loads((tmp_path / 'sensor_captures.jsonl').read_text())
    assert audit['capture_barrier']['passed']
    assert len(audit['capture_barrier']['history'][0]['products']) == 4


def test_legacy_render_switching_keeps_observers_and_all_station_indices():
    cls = plant_class()
    plant = cls.__new__(cls)
    states = [None, None, None]
    plant.rigs = [SimpleNamespace(set_updates_enabled=lambda value, i=i: states.__setitem__(i, value))
                  for i in range(3)]
    plant.camera_topology = 'all'
    plant.review_camera = native_device(1, {})
    plant.overview_camera = native_device(2, {})
    plant.video = object()
    plant.set_render_products(sensor_station=1)
    assert states == [False, True, False]
    assert plant.review_camera.enabled is True and plant.overview_camera.enabled is False
    plant.video = None
    plant.set_render_products(overview=True)
    assert states == [False, False, False]
    assert plant.review_camera.enabled is False and plant.overview_camera.enabled is True


def test_startup_overview_can_reuse_exact_ready_pair_without_render_or_encoding(tmp_path):
    cls = plant_class()
    plant = cls.__new__(cls)
    plant.camera_topology = 'active-pair'
    plant.output = tmp_path
    (tmp_path / 'ready.png').write_bytes(b'previously encoded native pair')
    plant.overview('overview', snapshot_name='ready')
    assert (tmp_path / 'overview.png').read_bytes() == b'previously encoded native pair'


def test_observation_hashes_contiguous_arrays_without_intermediate_byte_copies(tmp_path, monkeypatch):
    import hashlib
    import record_views
    from PIL import Image
    inputs = []
    real_hash = hashlib.sha256
    def digest(value):
        inputs.append(value)
        return real_hash(value)
    monkeypatch.setattr(record_views.hashlib, 'sha256', digest)
    monkeypatch.setattr(Image.Image, 'save', lambda *args, **kwargs: None)
    rgb = np.arange(8*8*3, dtype=np.uint8).reshape(8, 8, 3)
    depth = np.full((8, 8), 2., np.float32)
    recorder = record_views.ViewRecorder(SimpleNamespace(), tmp_path)
    recorder.observation({'timestamp_s': 2., 'cameras': {'source': {'rgb': rgb, 'depth': depth}}})
    assert all(isinstance(value, memoryview) for value in inputs)
    assert inputs[0].obj is rgb and inputs[1].obj is depth
    row = json.loads((tmp_path / 'view_observations.jsonl').read_text())
    assert row['views']['source']['rgb_sha256'] == real_hash(rgb.tobytes()).hexdigest()
    assert row['views']['source']['depth_sha256'] == real_hash(depth.tobytes()).hexdigest()
