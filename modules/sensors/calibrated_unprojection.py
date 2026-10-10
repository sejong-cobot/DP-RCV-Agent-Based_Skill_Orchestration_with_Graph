"""Bounded immutable camera-space rays; depth and all sensor effects stay live.

Preserves the Zivid extension's OpenCV pixel construction and floating-point
arithmetic, including nonfinite-depth handling. This cache contains no frames,
poses, timestamps, visibility masks, noise or reconstructed observations.
"""

from collections import OrderedDict
from threading import Lock

import cv2
import numpy as np


class RayGridCache:
    """LRU keyed by exact resolution and calibration array dtype/shape/bytes."""

    def __init__(self, *, max_entries=8, max_bytes=128 * 1024 * 1024):
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0
               for v in (max_entries, max_bytes)):
            raise ValueError("Cache limits must be positive integers")
        self._max_entries, self._max_bytes = max_entries, max_bytes
        self._entries = OrderedDict()
        self._bytes = self._hits = self._misses = 0
        self._lock = Lock()

    def rays(self, shape, matrix, distortion):
        h, w = shape
        if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v <= 0
               for v in (h, w)):
            raise ValueError("Ray shape must contain positive integer height and width")
        # Snapshot the tiny mutable calibration arrays; a caller's later edit
        # cannot alter the key or the calibration used to construct its value.
        matrix = np.array(matrix, copy=True, order="C")
        distortion = np.array(distortion, copy=True, order="C")
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or not np.isfinite(distortion).all():
            raise ValueError("Calibration must have finite 3x3 intrinsics and distortion")
        key = ((int(h), int(w)), matrix.dtype.str, matrix.shape, matrix.tobytes(),
               distortion.dtype.str, distortion.shape, distortion.tobytes())
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                self._entries.move_to_end(key)
                self._hits += 1
                return existing
            self._misses += 1
            x, y = np.meshgrid(np.arange(w), np.arange(h))
            pixels = np.stack((x, y), axis=-1, dtype=np.float32)
            rays = cv2.undistortPoints(pixels.reshape(-1, 2), matrix, distortion).reshape(h, w, 2)
            # bytes-backed arrays cannot be made writeable through either the
            # returned view or its ndarray base, unlike setflags(False) alone.
            immutable = np.frombuffer(rays.tobytes(), dtype=rays.dtype).reshape(h, w, 2)
            if immutable.nbytes <= self._max_bytes:
                while self._entries and (len(self._entries) >= self._max_entries
                                         or self._bytes + immutable.nbytes > self._max_bytes):
                    _, removed = self._entries.popitem(last=False)
                    self._bytes -= removed.nbytes
                self._entries[key] = immutable
                self._bytes += immutable.nbytes
            return immutable

    def info(self):
        """Small diagnostics; byte limit covers retained grids, not temporaries."""
        with self._lock:
            return {"entries": len(self._entries), "bytes": self._bytes,
                    "hits": self._hits, "misses": self._misses,
                    "max_entries": self._max_entries, "max_bytes": self._max_bytes}


_RAYS = RayGridCache()


def unproject_depth(depth, lens_model, *, cache=None):
    """Match RGBDSensor.get_data_xyz, using the current depth and lens model."""
    shape = (lens_model.resolution.height, lens_model.resolution.width)
    if depth.shape != shape:
        raise ValueError(f"Depth shape {depth.shape} does not match lens model resolution {shape}")
    rays = (_RAYS if cache is None else cache).rays(
        shape, lens_model.camera_matrix.to_array(), lens_model.distortion_coefficients.to_array())
    valid = np.isfinite(depth)
    safe = np.where(valid, depth, 0)
    xyz = np.stack((rays[..., 0] * safe, rays[..., 1] * safe, safe), axis=-1)
    xyz = np.where(valid[..., None], xyz, 1)
    return np.where(valid[..., None], xyz, np.nan)


def sensor_xyz(sensor):
    """Read the existing native depth product once; never render or step."""
    return unproject_depth(sensor.get_data_depth(), sensor.get_lens_model())
