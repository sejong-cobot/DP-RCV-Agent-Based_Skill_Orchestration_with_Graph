"""CPU contracts for fixed-calibration rays and unchanged per-frame data/noise."""

import importlib
import importlib.util
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest


def implementation():
    assert importlib.util.find_spec("calibrated_unprojection") is not None, "ray cache missing"
    return importlib.import_module("calibrated_unprojection")


def lens(shape=(5, 7), matrix=None, distortion=None):
    matrix = np.array([[9., 0., 3.], [0., 8., 2.], [0., 0., 1.]]) if matrix is None else matrix
    distortion = np.zeros(12) if distortion is None else distortion
    return SimpleNamespace(
        resolution=SimpleNamespace(height=shape[0], width=shape[1]),
        camera_matrix=SimpleNamespace(to_array=lambda: matrix),
        distortion_coefficients=SimpleNamespace(to_array=lambda: distortion))


def upstream_xyz(depth, model):
    """Independent frozen upstream RGBDSensor/projection arithmetic, including NaNs."""
    h, w = model.resolution.height, model.resolution.width
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    pixels = np.stack((x, y), axis=-1, dtype=np.float32)
    rays = cv2.undistortPoints(pixels.reshape(-1, 2), model.camera_matrix.to_array(),
                             model.distortion_coefficients.to_array()).reshape(h, w, 2)
    valid = np.isfinite(depth)
    safe = np.where(valid, depth, 0)
    xyz = np.stack((rays[..., 0] * safe, rays[..., 1] * safe, safe), axis=-1)
    return np.where(valid[..., None], np.where(valid[..., None], xyz, 1), np.nan)


def test_cache_reuses_exact_calibration_and_rejects_mutating_backing_store():
    cache = implementation().RayGridCache()
    k = lens().camera_matrix.to_array()
    d = np.zeros(12)
    first = cache.rays((5, 7), k, d)
    assert cache.rays((5, 7), k.copy(), d.copy()) is first
    np.testing.assert_array_equal(first[2, 3], [0., 0.])
    with pytest.raises(ValueError):
        first[0, 0] = 0
    with pytest.raises(ValueError):
        first.setflags(write=True)
    with pytest.raises(ValueError):
        first.base.setflags(write=True)


@pytest.mark.parametrize("changed", ["K", "distortion", "resolution", "dtype"])
def test_exact_calibration_change_never_reuses_stale_rays(changed):
    cache = implementation().RayGridCache()
    k, d, shape = lens().camera_matrix.to_array(), np.zeros(12), (5, 7)
    initial = cache.rays(shape, k, d)
    if changed == "K":
        k[0, 0] = np.nextafter(k[0, 0], np.inf)
    elif changed == "distortion":
        d[0] = .1
    elif changed == "resolution":
        shape = (6, 7)
    else:
        k = k.astype(np.float32)
    assert cache.rays(shape, k, d) is not initial
    assert cache.info()["misses"] == 2
    # Mutation of caller-owned calibration cannot change an old cached array.
    np.testing.assert_array_equal(initial[2, 3], [0., 0.])


def test_lru_limits_entry_count_bytes_and_does_not_retain_oversize_maps():
    cls = implementation().RayGridCache
    k, d = lens().camera_matrix.to_array(), np.zeros(12)
    cache = cls(max_entries=2, max_bytes=2 * 5 * 7 * 2 * 4)
    a = cache.rays((5, 7), k, d)
    cache.rays((4, 7), k, d)
    assert cache.rays((5, 7), k, d) is a  # recent A protects it from eviction
    cache.rays((3, 7), k, d)
    assert cache.rays((5, 7), k, d) is a
    info = cache.info()
    assert info["entries"] == 2 and info["bytes"] <= 560
    misses = info["misses"]
    cache.rays((4, 7), k, d)
    assert cache.info()["misses"] == misses + 1
    oversize = cache.rays((20, 20), k, d)
    assert cache.rays((20, 20), k, d) is not oversize
    assert cache.info()["bytes"] <= 560
    byte_cache = cls(max_entries=9, max_bytes=280)
    byte_cache.rays((5, 7), k, d)
    byte_cache.rays((4, 7), k, d)
    assert byte_cache.info()["entries"] == 1


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("distorted", [False, True])
def test_xyz_is_bitwise_upstream_identical_with_invalids_and_changing_depth(dtype, distorted):
    module = implementation()
    cache = module.RayGridCache()
    coefficients = np.zeros(12)
    if distorted:
        coefficients[:5] = [.02, -.001, .0001, -.0002, .00001]
    model = lens(distortion=coefficients)
    depth = np.linspace(1.4, 4.1, 35, dtype=dtype).reshape(5, 7)
    depth.flat[:5] = [np.nan, np.inf, -np.inf, 0, -1]
    saved = depth.copy()
    for offset in (0., .02):
        frame = depth + offset
        actual = module.unproject_depth(frame, model, cache=cache)
        expected = upstream_xyz(frame, model)
        assert actual.dtype == expected.dtype
        assert actual.tobytes() == expected.tobytes()
    np.testing.assert_array_equal(depth, saved)
    assert cache.info()["misses"] == 1 and cache.info()["hits"] == 1


def test_shape_mismatch_is_rejected_before_unprojection():
    with pytest.raises(ValueError, match="shape"):
        implementation().unproject_depth(np.ones((4, 7)), lens())


@pytest.mark.parametrize("add_noise", [False, True])
def test_capture_retains_diagnostics_noise_rng_and_dynamic_pose(monkeypatch, add_noise):
    module = implementation()
    import zivid_sensor

    # Isaac getters are the external boundary. Retain the actual adapter's
    # complete capture/noise/diagnostics implementation on both sides.
    class Frame:
        def __init__(self, rgb, xyz):
            self.rgb, self.xyz = rgb, xyz

        def get_data_rgb(self, clone=False):
            return self.rgb.copy() if clone else self.rgb

        def get_data_xyz(self):
            return self.xyz

    monkeypatch.setitem(sys.modules, "isaacsim.zivid.frame", SimpleNamespace(Frame=Frame))
    monkeypatch.setitem(sys.modules, "isaacsim.zivid.camera._impl.zivid_camera_impl",
                        SimpleNamespace(_points_visible=lambda xyz, projector, calibration:
                                        np.isfinite(xyz).all(axis=-1) & (xyz[..., 2] < 3.8)))
    model = lens((7, 7))
    depth = np.linspace(1.3, 4.2, 49, dtype=np.float32).reshape(7, 7)
    depth[0, :4] = [np.nan, np.inf, 0., -1.]
    rgb = np.arange(7 * 7 * 3, dtype=np.uint8).reshape(7, 7, 3)

    def forbidden_xyz():
        raise AssertionError("capture must use depth plus immutable cached rays")

    native = SimpleNamespace(get_data_depth=lambda: depth, get_lens_model=lambda: model,
                             get_data_rgb=lambda: rgb, get_data_xyz=forbidden_xyz)

    def rig():
        return SimpleNamespace(camera=native, projector=native, calibration=None,
                               resolution=7, strict_range=True, rng=np.random.default_rng(739),
                               intrinsics=model.camera_matrix.to_array(), camera_to_world=np.eye(4))

    cached, reference = rig(), rig()
    cached_getter = module.sensor_xyz
    for frame in range(2):
        depth[1, 1] += .04
        for obj in (cached, reference):
            obj.camera_to_world[0, 3] = frame * .1
        monkeypatch.setattr(module, "sensor_xyz", cached_getter)
        actual = zivid_sensor.ZividXL250.capture(cached, add_noise=add_noise)
        monkeypatch.setattr(module, "sensor_xyz", lambda s: upstream_xyz(s.get_data_depth(), s.get_lens_model()))
        expected = zivid_sensor.ZividXL250.capture(reference, add_noise=add_noise)
        for key in actual:
            assert actual[key].tobytes() == expected[key].tobytes(), key
        assert cached.last_diagnostics == reference.last_diagnostics
        assert cached.rng.bit_generator.state == reference.rng.bit_generator.state
    components = cached.capture_host_timing["components"]
    assert set(components) == {"rgb_getter", "camera_depth_and_xyz", "projector_depth_and_xyz",
                               "raw_diagnostics", "projector_visibility", "frame_and_range",
                               "noise", "final_diagnostics_and_payload", "capture_total"}
    assert all(row["calls"] == 2 and row["wall_seconds"] >= row["max_wall_seconds"] >= 0
               for row in components.values())
    assert components["capture_total"]["wall_seconds"] >= sum(
        row["wall_seconds"] for name, row in components.items() if name != "capture_total")
