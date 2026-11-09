"""Scene publication boundaries preserve physics, camera freshness and handover."""
from types import SimpleNamespace

import numpy as np
import pytest

from scene_output import DeferredSceneOutput, complete_native_render, motion_scene_output
from test_step_profile import profiled_plant


class Settings:
    def __init__(self, transforms=True, velocities=True):
        self.values = dict(zip(DeferredSceneOutput.PATHS, (transforms, velocities)))

    def get(self, path):
        return self.values.get(path)

    def set_bool(self, path, value):
        self.values[path] = value


@pytest.mark.parametrize('local_velocities', [False, True])
def test_native_publisher_updates_render_cache_and_usd_without_stepping(monkeypatch, local_velocities):
    import sys
    from types import ModuleType
    from step_profile import StepProfile
    from test_camera_topology import plant_class

    settings = ModuleType('carb.settings')
    settings.get_settings = lambda: SimpleNamespace(get=lambda path: local_velocities)
    carb = ModuleType('carb')
    carb.settings = settings
    monkeypatch.setitem(sys.modules, 'carb', carb)
    monkeypatch.setitem(sys.modules, 'carb.settings', settings)
    calls, elapsed = [], [0.]
    def native_publish(*args):
        calls.append(args)
        elapsed[0] += .012
    interface = SimpleNamespace(update_transformations=native_publish)
    cls = plant_class(omni=SimpleNamespace(physx=SimpleNamespace(get_physx_interface=lambda: interface)))
    plant = cls.__new__(cls)
    plant._step_profile = StepProfile(clock=lambda: elapsed[0])
    plant._publish_native_scene()
    assert calls == [(True, True, True, local_velocities)]
    timing = plant.step_profile_summary['components']['scene_output_publish']
    assert timing['calls'] == 1 and timing['wall_seconds'] == pytest.approx(.012)


@pytest.mark.parametrize('original,fail', [(True, False), (False, False), (True, True)])
def test_completed_render_disables_physics_and_restores_it_on_native_failure(monkeypatch, original, fail):
    import sys
    from types import ModuleType

    path = '/app/player/playSimulations'
    values, calls = {path: original}, []
    settings = SimpleNamespace(get=values.get, set_bool=values.__setitem__)
    carb_settings = ModuleType('carb.settings')
    carb_settings.get_settings = lambda: settings
    carb = ModuleType('carb')
    carb.settings = carb_settings
    core = ModuleType('omni.replicator.core')
    def render(**kwargs):
        assert values[path] is False
        calls.append(kwargs)
        if fail:
            raise RuntimeError('native render failed')
    core.orchestrator = SimpleNamespace(step=render)
    monkeypatch.setitem(sys.modules, 'carb', carb)
    monkeypatch.setitem(sys.modules, 'carb.settings', carb_settings)
    monkeypatch.setitem(sys.modules, 'omni.replicator.core', core)
    if fail:
        with pytest.raises(RuntimeError, match='native render failed'):
            complete_native_render()
    else:
        complete_native_render()
    assert values[path] is original
    assert calls == [dict(rt_subframes=1, delta_time=0., pause_timeline=False, wait_for_render=True)]


def test_deferred_snapshot_completes_native_frame_before_reading_rgb(tmp_path, monkeypatch):
    import scene_output

    plant, calls = profiled_plant(video=False, stream=False)
    attach(plant, calls)
    plant.output, plant.stage, plant.robots = tmp_path, object(), []
    plant.set_render_products = lambda **kwargs: None
    plant.evaluator_state = lambda: []
    def completed():
        calls.append(('complete', plant.tick, {}))
    def read():
        calls.append(('read_rgb', plant.tick, {}))
        return np.zeros((2, 2, 3), np.uint8)
    plant.robot_video_frame = read
    monkeypatch.setattr(scene_output, 'complete_native_render', completed)
    namespace = type(plant).snapshot.__globals__
    namespace['Image'] = SimpleNamespace(fromarray=lambda image: SimpleNamespace(save=lambda path: None))
    namespace['export_textured'] = lambda *args: None
    plant.snapshot('after')
    assert [name for name, _, _ in calls] == ['render']*3 + ['complete', 'read_rgb']
    assert plant.tick == 0
    assert plant.step_profile_summary['components']['render_external']['calls'] == 4


@pytest.mark.parametrize('velocities', [True, False])
def test_nested_motion_restores_original_flags_and_publishes_only_dirty_state(velocities):
    settings, publications = Settings(velocities=velocities), []
    original = settings.values.copy()
    output = DeferredSceneOutput(settings, lambda: publications.append('latest_native_pose'))
    with output.motion():
        assert set(settings.values.values()) == {False}
        assert not output.flush()
        output.mark_dirty()
        assert output.flush()
        assert not output.flush()
        with output.motion():
            output.mark_dirty()
        assert publications == ['latest_native_pose']
        assert set(settings.values.values()) == {False}
    assert publications == ['latest_native_pose']*2
    assert settings.values == original and output.depth == 0
    assert not output.pending


def test_publish_failure_still_restores_native_settings():
    settings = Settings()
    def fail():
        raise RuntimeError('Native publication failed')
    output = DeferredSceneOutput(settings, fail)
    with pytest.raises(RuntimeError, match='publication failed'):
        with output.motion():
            output.mark_dirty()
    assert set(settings.values.values()) == {True} and output.depth == 0
    assert output.pending  # No false receipt of a successful publication.


def test_unavailable_native_settings_do_not_disable_anything():
    settings, calls = Settings(), []
    settings.values.pop(DeferredSceneOutput.PATHS[0])
    original = settings.values.copy()
    output = DeferredSceneOutput(settings, lambda: calls.append(True))
    with pytest.raises(RuntimeError, match='unavailable'):
        with output.motion():
            pytest.fail('Unsupported native output settings')
    assert settings.values == original and not calls and output.depth == 0


def attach(plant, calls, settings=None):
    settings = settings or Settings()
    plant._scene_output = DeferredSceneOutput(settings,
        lambda: calls.append(('publish', plant.tick, {})))
    return settings


def test_real_plant_loop_publishes_before_gui_and_at_exit_without_extra_steps():
    plant, calls = profiled_plant(video=False, stream=False)
    settings = attach(plant, calls)
    with motion_scene_output(plant):
        plant.step(2)
        assert not any(name == 'publish' for name, _, _ in calls)
        plant.render_scene('gui_render_external')
        assert [name for name, _, _ in calls][-2:] == ['publish', 'render']
        assert plant.tick == 2
        plant.step(1)
    assert [tick for name, tick, _ in calls if name == 'publish'] == [2, 3]
    assert [tick for name, tick, _ in calls if name == 'physics'] == [1, 2, 3]
    assert set(settings.values.values()) == {True}


def test_real_plant_loop_restores_scene_when_a_native_step_raises():
    plant, calls = profiled_plant(video=False, stream=False, fail='physics')
    settings = attach(plant, calls)
    with pytest.raises(RuntimeError, match='physics'):
        with motion_scene_output(plant):
            plant.step(3)
    assert plant.tick == 1
    assert [name for name, _, _ in calls] == ['physics', 'publish']
    assert set(settings.values.values()) == {True}


def test_user_handover_unwinds_publication_before_returning_control(tmp_path):
    from human_intervention import InterventionRequested
    from unchecked_plant import handle

    plant, calls = profiled_plant(video=False, stream=False)
    settings = attach(plant, calls)
    plant.output, plant.active = tmp_path, 0
    plant.joint_velocity_feedforward = False
    plant.gravity_model = SimpleNamespace(drive_targets=lambda q, **kw: q.copy())
    commands, checkpoints = [], []
    plant._command_drive_target = lambda *args: commands.append(args[1])
    def checkpoint():
        checkpoints.append(plant.tick)
        if len(checkpoints) == 2:
            raise InterventionRequested('F1')
    plant.human_intervention = SimpleNamespace(checkpoint=checkpoint)
    with pytest.raises(InterventionRequested):
        handle(plant, dict(op='trajectory', positions=np.zeros((5, 6))))
    assert plant.tick == 1 and len(commands) == 1
    assert [tick for name, tick, _ in calls if name == 'publish'] == [1]
    assert set(settings.values.values()) == {True}
    assert not (tmp_path/'motion_audit.jsonl').exists()


def test_native_paired_capture_publishes_before_render_and_reads_no_extra_frame(tmp_path, monkeypatch):
    import unchecked_plant

    calls = []
    image = np.zeros((2, 2, 3), np.uint8)
    frame = dict(rgb=image, depth=np.ones((2, 2)), intrinsics=np.eye(3), camera_to_world=np.eye(4))
    def capture():
        calls.append('capture')
        return {'source': frame, 'target': frame}
    plant = SimpleNamespace(active=0, output=tmp_path, bases=[np.zeros(3)], capture_requested=False,
        rigs=[SimpleNamespace(capture=capture)], set_render_products=lambda **kw: None,
        world=SimpleNamespace(current_time=2.),
        robots=[SimpleNamespace(get_joint_positions=lambda: np.zeros(6),
                                get_joint_velocities=lambda: np.zeros(6))], vacuum_ok=lambda: False)
    settings = Settings()
    plant._scene_output = DeferredSceneOutput(settings, lambda: calls.append('publish'))
    monkeypatch.setattr(unchecked_plant, 'render_sensor_pair_once', lambda: calls.append('render'))
    with motion_scene_output(plant):
        plant._scene_output.mark_dirty()
        result = unchecked_plant.sensors_once(plant)
        assert calls == ['publish', 'render', 'capture']
    assert calls == ['publish', 'render', 'capture']
    assert result['cameras']['source']['rgb'] is image
    assert result['timestamp_s'] == 2. and not plant.capture_requested
    assert set(settings.values.values()) == {True}
