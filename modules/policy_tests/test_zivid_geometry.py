"""CPU-only regression for full-stack and in-hand camera visibility envelopes."""

import itertools
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zivid_sensor as sensor  # noqa: E402


class NominalCamera:
    """Replace Isaac construction, retaining the adapter's projection audit."""

    coverage = sensor.ZividXL250.coverage

    def __init__(self, prim_path, camera_to_world, *, resolution, **kwargs):
        self.camera_to_world = camera_to_world
        self.resolution = resolution
        f = resolution / (2 * np.tan(np.deg2rad(sensor.CAMERA_FOV_DEG / 2)))
        self.intrinsics = np.array([[f, 0, resolution / 2], [0, f, resolution / 2], [0, 0, 1]])
        self.projector_extrinsics = SimpleNamespace(
            t=np.array([sensor.BASELINE_M, 0, 0]),
            rot=SimpleNamespace(to_matrix=Rotation.from_euler("y", -5, degrees=True).as_matrix),
        )
        focal = np.array([1000, 720]) / (
            2 * np.tan(np.deg2rad(np.array(sensor.PROJECTOR_FOV_DEG) / 2))
        )
        matrix = np.array([[focal[0], 0, 500], [0, focal[1], 360], [0, 0, 1]])
        self.calibration = SimpleNamespace(
            projector_model=SimpleNamespace(
                camera_matrix=SimpleNamespace(to_array=lambda: matrix),
                resolution=SimpleNamespace(as_tuple=lambda: (1000, 720)),
            )
        )


def test_authorized_source_camera_offset_keeps_target_camera_and_optics(monkeypatch):
    monkeypatch.setattr(sensor, "enable_zivid_extension", lambda *_: {})
    monkeypatch.setattr(sensor, "ZividXL250", NominalCamera)
    rig = sensor.ZividRig("test", [1.75,1.8,0], camera_mount="overhead", camera_height_m=3.2,
                         observation_top_z_m=1.46, source_pallet_size_m=[1.1,1.1,.15],
                         source_pallet_offset_xy_m=[.12,0])
    assert rig.cameras["source"].camera_to_world[:3,3] == pytest.approx([2.495,1.175,3.2])
    assert rig.cameras["target"].camera_to_world[:3,3] == pytest.approx([2.375,2.425,3.2])
    assert rig.cameras["source"].camera_to_world[:3,2] == pytest.approx([0,0,-1])
    assert all(rig._coverage["source"][k] for k in ["all_corners_in_camera","all_corners_in_projector","all_corners_in_recommended_range"])


@pytest.mark.parametrize("resolution", [704, 1408, 2816])
def test_both_pallet_views_include_held_payload_without_widening_optics(monkeypatch, resolution):
    monkeypatch.setattr(sensor, "enable_zivid_extension", lambda *_: {})
    monkeypatch.setattr(sensor, "ZividXL250", NominalCamera)
    for floor_y in (1.8, 5.4, 9.0):
        rig = sensor.ZividRig("test", [1.75, floor_y, 0], resolution=resolution)
        for name, camera in rig.cameras.items():
            audit = rig._coverage[name]
            assert audit["all_corners_in_camera"]
            assert audit["all_corners_in_projector"]
            assert audit["all_corners_in_recommended_range"]
            assert audit["minimum_image_margin_pixels"] > 0.045 * resolution
            assert audit["minimum_projector_image_margin_pixels"] > 67
            assert audit["camera_depth_range_m"] == pytest.approx([1.86737955, 3.58635909])
            assert audit["envelope_floor_z_m"] == [0.144, 1.754]
            assert camera.camera_to_world[0, 3] == pytest.approx(
                0.575 if name == "source" else 4.175
            )
            assert camera.camera_to_world[1, 3] == pytest.approx(
                floor_y + (-0.625 if name == "source" else 0.625)
            )
            assert camera.camera_to_world[2, 3] == 3.0


def test_old_static_stack_view_cannot_cover_payload_at_transfer_height():
    camera = NominalCamera("/old", sensor.look_at_cv([-0.45, 0, 3], [0.7, 0, 0.8]), resolution=1408)
    footprint = ((0.3, 1.1), (-0.6, 0.6))
    static = camera.coverage(np.array(list(itertools.product(*footprint, (0.144, 1.344)))))
    carried = camera.coverage(np.array(list(itertools.product(*footprint, (0.144, 1.754)))))
    assert static["all_corners_in_camera"] and static["all_corners_in_recommended_range"]
    assert not carried["all_corners_in_camera"]
    assert not carried["all_corners_in_projector"]
    assert not carried["all_corners_in_recommended_range"]


def test_new_view_does_not_claim_unlimited_height_coverage():
    camera = NominalCamera(
        "/new", sensor.look_at_cv([-1.175, 0, 3], [0.625, 0, 1.1]), resolution=1408
    )
    excessive = np.array(list(itertools.product((0.225, 1.025), (-0.6, 0.6), (0.144, 2.2))))
    audit = camera.coverage(excessive)
    assert not audit["all_corners_in_camera"]


def test_front_target_camera_and_projector_rays_cannot_cross_pedestal(monkeypatch):
    monkeypatch.setattr(sensor, "enable_zivid_extension", lambda *_: {})
    monkeypatch.setattr(sensor, "ZividXL250", NominalCamera)
    rig = sensor.ZividRig("test", [0, 0, 0], resolution=1408)
    camera = rig.cameras["target"]
    pose = camera.camera_to_world
    projector_origin = pose[:3, 3] + pose[:3, :3] @ camera.projector_extrinsics.t
    corners = np.array(list(itertools.product((0.225, 1.025), (0.025, 1.225), (0.144, 1.754))))
    # Entire straight-ray corridor stays beyond the 35cm pedestal's X=.175 face.
    for origin in (pose[:3, 3], projector_origin):
        assert np.min(np.minimum(origin[0], corners[:, 0])) - 0.175 == pytest.approx(0.05)
    # Positive control: a previous rear-view ray crosses the pedestal volume.
    old_origin = np.array([-1.175, 0.625, 3])
    near_corner = np.array([0.225, 0.025, 0.144])
    intersection = old_origin + (near_corner - old_origin) * ((0.15 + 1.175) / (0.225 + 1.175))
    assert np.all(intersection >= [-0.175, -0.175, 0])
    assert np.all(intersection <= [0.175, 0.175, 0.75])


def test_overhead_optics_are_exactly_vertical_and_keep_real_coverage_limits(monkeypatch):
    monkeypatch.setattr(sensor, 'enable_zivid_extension', lambda *_: {})
    monkeypatch.setattr(sensor, 'ZividXL250', NominalCamera)
    rig = sensor.ZividRig('overhead', [1.75, 1.8, 0], camera_mount='overhead')
    for name, camera in rig.cameras.items():
        assert camera.camera_to_world[:3, 3] == pytest.approx(
            [2.375, 1.8 + (-.625 if name == 'source' else .625), 3.0])
        assert camera.camera_to_world[:3, 2] == pytest.approx([0, 0, -1])
        assert not rig._coverage[name]['all_corners_in_camera']
        assert not rig._coverage[name]['all_corners_in_recommended_range']


def test_320cm_overhead_covers_initial_stack_but_preserves_held_range_limit(monkeypatch):
    monkeypatch.setattr(sensor, 'enable_zivid_extension', lambda *_: {})
    monkeypatch.setattr(sensor, 'ZividXL250', NominalCamera)
    rig = sensor.ZividRig('raised', [0, 0, 0], camera_mount='overhead', camera_height_m=3.2)
    for name, camera in rig.cameras.items():
        py = -.625 if name == 'source' else .625
        assert camera.camera_to_world[:3, 3] == pytest.approx([.625, py, 3.2])
        assert camera.camera_to_world[:3, 2] == pytest.approx([0, 0, -1])
        corners = np.array(list(itertools.product((.225, 1.025), (py-.6, py+.6), (1.344,))))
        coverage = camera.coverage(corners)
        assert coverage['all_corners_in_camera']
        assert coverage['all_corners_in_projector']
        assert coverage['all_corners_in_recommended_range']
        assert not rig._coverage[name]['all_corners_in_recommended_range']


def test_320cm_overhead_covers_lowered_inspection_without_changing_optics(monkeypatch):
    monkeypatch.setattr(sensor, 'enable_zivid_extension', lambda *_: {})
    monkeypatch.setattr(sensor, 'ZividXL250', NominalCamera)
    rig = sensor.ZividRig('inspection', [0, 0, 0], camera_mount='overhead',
                          camera_height_m=3.2, observation_top_z_m=1.46)
    for coverage in rig._coverage.values():
        assert coverage['all_corners_in_camera']
        assert coverage['all_corners_in_projector']
        assert coverage['all_corners_in_recommended_range']
        assert not coverage['includes_nominal_held_payload_at_transfer_height']
    for coverage in rig._transit_coverage.values():
        assert not coverage['all_corners_in_camera']
        assert not coverage['all_corners_in_recommended_range']


def test_translation_only_source_footprint_is_audited_without_rotating_cameras(monkeypatch):
    monkeypatch.setattr(sensor, 'enable_zivid_extension', lambda *_: {})
    monkeypatch.setattr(sensor, 'ZividXL250', NominalCamera)
    rig = sensor.ZividRig('original_axes', [1.75, 1.8, 0], camera_mount='overhead',
                         camera_height_m=3.2, observation_top_z_m=1.46,
                         source_pallet_size_m=(1.2, .8, .144))
    source = rig._coverage['source']
    assert source['envelope_xy_size_m'] == [1.2, .8]
    assert rig._coverage['target']['envelope_xy_size_m'] == [.8, 1.2]
    assert rig.cameras['source'].camera_to_world[:3, 3] == pytest.approx([2.375, 1.175, 3.2])
    assert rig.cameras['source'].camera_to_world[:3, 2] == pytest.approx([0, 0, -1])
    corners = np.array(list(itertools.product((1.775, 2.975), (.775, 1.575), (.144, 1.46))))
    actual = rig.cameras['source'].coverage(corners)
    for key in ('all_corners_in_camera', 'all_corners_in_projector',
                'all_corners_in_recommended_range', 'minimum_image_margin_pixels',
                'minimum_projector_image_margin_pixels'):
        assert source[key] == pytest.approx(actual[key])
