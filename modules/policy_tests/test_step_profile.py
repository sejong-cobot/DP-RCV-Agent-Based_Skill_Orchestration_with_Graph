"""Host step timing tests execute the real plant loop without Isaac or encoding."""
import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from test_camera_topology import plant_class


def profiled_plant(*, video=True, stream=True, pending=True, fail=None):
    from step_profile import StepProfile

    elapsed = [0.]
    calls = []
    def work(name, seconds, result=None):
        def run(*args, **kwargs):
            calls.append((name, plant.tick, kwargs))
            elapsed[0] += seconds
            if name == fail:
                raise RuntimeError('boundary failure: ' + name)
            return result
        return run

    cls = plant_class()
    plant = cls.__new__(cls)
    plant.main_thread = threading.get_ident()
    plant.tick = plant.frames = 0
    plant.capture_requested = False
    plant.contacts = []
    plant.max_velocity_ratio = 0.
    plant.kin = SimpleNamespace(velocity=np.ones(6), lower=-np.ones(6), upper=np.ones(6))
    plant.robots = [SimpleNamespace(get_joint_positions=work('encoders', .007, np.zeros(6)),
                                   get_joint_velocities=lambda: np.zeros(6))]
    plant.world = SimpleNamespace(step=work('physics', .001), render=work('render', .002))
    plant.video = SimpleNamespace(append_data=work('append', .006)) if video else None
    plant.robot_video_frame = work('frame', .005, np.zeros((2, 2, 3), np.uint8))
    if stream:
        plant._tracking_stream = SimpleNamespace(before_render=work('before', .003),
            after_render=work('after', .004), pending=object() if pending else None)
    plant._step_profile = StepProfile(clock=lambda: elapsed[0])
    return plant, calls


def test_step_profile_separates_host_components_without_changing_cadence():
    plant, calls = profiled_plant()
    plant.step(17)
    plant.step(31)
    rows = plant.step_profile_summary['components']
    expected = {'world_step': (48, .048, .001), 'world_render': (3, .006, .002),
                'stream_before_render': (3, .009, .003), 'stream_after_render': (3, .012, .004),
                'video_frame': (3, .015, .005), 'video_append': (3, .018, .006),
                'encoder_audit': (2, .014, .007), 'step_total': (48, .122, .028)}
    for name, (count, total, maximum) in expected.items():
        assert rows[name]['calls'] == count
        assert rows[name]['wall_seconds'] == pytest.approx(total)
        assert rows[name]['max_wall_seconds'] == pytest.approx(maximum)
    assert [tick for name, tick, _ in calls if name == 'render'] == [16, 32, 48]
    assert [tick for name, tick, _ in calls if name == 'encoders'] == [24, 48]
    assert all(kwargs == {'render': False} for name, _, kwargs in calls if name == 'physics')
    assert plant.frames == 3
    json.dumps(plant.step_profile_summary, allow_nan=False)


@pytest.mark.parametrize('stream,pending,renders', [(False, False, 0), (True, False, 0), (True, True, 3)])
def test_step_profile_keeps_headless_pending_stream_render_cadence(stream, pending, renders):
    plant, calls = profiled_plant(video=False, stream=stream, pending=pending)
    plant.step(48)
    rows = plant.step_profile_summary['components']
    assert rows['world_step']['calls'] == rows['step_total']['calls'] == 48
    assert rows['world_render']['calls'] == rows['stream_after_render']['calls'] == renders
    assert rows['stream_before_render']['calls'] == (3 if stream else 0)
    assert rows['video_frame']['calls'] == rows['video_append']['calls'] == plant.frames == 0
    assert [tick for name, tick, _ in calls if name == 'render'] == ([16, 32, 48] if renders else [])
    assert all(kwargs == {'stream_only': True} for name, _, kwargs in calls if name == 'after')


@pytest.mark.parametrize('boundary,ticks,component', [('physics', 1, 'world_step'),
    ('append', 16, 'video_append'), ('encoders', 24, 'encoder_audit')])
def test_step_profile_retains_failed_call_timing_and_original_exception(boundary, ticks, component):
    plant, _ = profiled_plant(fail=boundary)
    with pytest.raises(RuntimeError, match='boundary failure: ' + boundary):
        plant.step(48)
    rows = plant.step_profile_summary['components']
    assert plant.tick == ticks
    assert rows['step_total']['calls'] == ticks
    assert rows[component]['calls'] == 1
    assert rows[component]['wall_seconds'] > 0


def test_step_profile_is_created_lazily_for_unmodified_plant_constructors():
    plant, _ = profiled_plant(video=False, stream=False)
    del plant._step_profile
    plant.step(1)
    assert plant.step_profile_summary['components']['world_step']['calls'] == 1
