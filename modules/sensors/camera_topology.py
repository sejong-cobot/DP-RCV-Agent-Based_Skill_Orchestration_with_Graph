"""Camera allocation and presentation without creating additional viewpoints.

The active pair is two physical Zivid devices. Each device retains the native
camera and projector render products needed by its structured-light RGB-D path.
Presentation reads native RGB only and never invokes capture or sensor noise.
"""
import math
from numbers import Integral

import numpy as np


def station_camera_indices(topology, station_count, requested_indices=None):
    if topology == 'all':
        return tuple(range(station_count))
    if topology != 'active-pair':
        raise ValueError(f'Unknown camera topology: {topology}')
    selected = tuple(() if requested_indices is None else requested_indices)
    if (len(selected) != 1 or isinstance(selected[0], bool)
            or not isinstance(selected[0], Integral)
            or not 0 <= selected[0] < station_count):
        raise ValueError('active-pair camera topology requires exactly one valid station index')
    return (int(selected[0]),)


def set_pair_updates(rig, *, capture, rgb):
    """Keep projector work restricted to captures, with RGB available for video."""
    for camera in rig.cameras.values():
        for kind in ('camera', 'projector'):
            native = getattr(camera, kind).get_camera_sensor()
            native._render_product.hydra_texture.set_updates_enabled(
                bool(capture or (rgb and kind == 'camera')))


def native_pair_rgb(rig, *, max_panel_size=704):
    """Return source-left/target-right live RGB and both clocks; no RGB-D capture.

    Nearest-pixel stride is presentation-only. The delivered policy arrays and
    calibration retain the configured sensor resolution. An incomplete pair
    produces no image rather than substituting a stale or invented panel.
    """
    panels, clocks = [], {}
    for name in ('source', 'target'):
        native = rig.cameras[name].camera.get_camera_sensor()
        rgba = native.get_rgba()
        if (rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4
                or not rgba.shape[0] or not rgba.shape[1]):
            return None, {}
        stride = max(1, math.ceil(max(rgba.shape[:2]) / max_panel_size))
        panels.append(rgba[::stride, ::stride, :3])
        frame = native.get_current_frame()
        clocks[name] = {key: frame.get(key) for key in ('rendering_time', 'rendering_frame')}
    if panels[0].shape != panels[1].shape:
        return None, {}
    return np.concatenate(panels, axis=1), clocks
