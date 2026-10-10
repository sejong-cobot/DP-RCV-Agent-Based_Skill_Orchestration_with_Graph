"""Commissioned, stationary Lift100 v2 mount and planner geometry.

Dimensions: official OnRobot Lift100 datasheet v1.4, pages 2, 3 and 6.
The 730 mm datum is the documented robot mounting height. No extra adapter
height is silently added. This configuration is calibration, not an encoder
observation or a claim that the lift axis is dynamically controlled.
"""
import math

import numpy as np

DATASHEET_URL = 'https://onrobot.com/storage/datasheets/lift/datasheet_lift100_v1.4_en.pdf'
DATASHEET_SHA256 = 'e8b10394da980392f548dafcc97c05e3c35d24a901a739b6b278f5c96f557af6'
CAD_URL = 'https://onrobot.com/storage/lift100.step'
CAD_SHA256 = '781f476ed193fa86d11d6a56e671f44806b3796141ef69598ab47983f0892b67'
MINIMUM_MOUNT_HEIGHT_M = .730
COMMISSIONED_EXTENSION_M = .120


def lift100_configuration(*, extension_m=COMMISSIONED_EXTENSION_M,
                          base_xy=(1.75, 1.80), payload_mass_kg=3., verify=True):
    """Return public calibration and conservative static collision geometry.

The solid envelope encloses the column, connector enclosure and mounting
interface. It deliberately preserves the asymmetric flange-to-footprint datum
in the manufacturer's drawing. Dynamic operation requires a separate actuator
and measured state integration; callers must not use this as live sensing.
    """
    if (isinstance(extension_m, bool) or not math.isfinite(extension_m)
            or (verify and not 0 <= extension_m <= .9)):
        raise ValueError('Lift100 extension must be finite and within [0, .9] m')
    if (isinstance(payload_mass_kg, bool) or not math.isfinite(payload_mass_kg)
            or (verify and (payload_mass_kg < 0 or payload_mass_kg + 1.2 > 20
                            or 76.333 + 1.2 + payload_mass_kg > 100))):
        raise ValueError('Lift100 payload must fit both robot and lift mass limits')
    xy = np.asarray(base_xy, dtype=float)
    if xy.shape != (2,) or not np.isfinite(xy).all():
        raise ValueError('Lift100 base XY must contain two finite coordinates')
    height = MINIMUM_MOUNT_HEIGHT_M + float(extension_m)
    transform = np.eye(4)
    transform[:3, 3] = [*xy, height]
    center = np.array([xy[0], xy[1] + .036, height / 2])
    dimensions = [.325, .492, height]
    known_load = 76.333 + 1.2 + float(payload_mass_kg)
    return {
        'schema_version': 1, 'manufacturer': 'OnRobot', 'product': 'Lift100',
        'configuration_checked': bool(verify),
        'drawing_variant': 'v2', 'station_index': 0,
        'motion_mode': 'commissioned_stationary',
        'state_source': 'commissioned_calibration_not_encoder',
        'extension_m': float(extension_m), 'axis_world': [0., 0., 1.],
        'world_from_robot_base': transform.tolist(),
        'minimum_robot_mount_height_m': MINIMUM_MOUNT_HEIGHT_M,
        'mount_datum': 'Datasheet robot mounting interface; no unverified extra adapter offset',
        'lift_mass_kg': 86.,
        'limits': {'stroke_m': [0., .9], 'maximum_speed_m_s': .1,
                   'minimum_commanded_speed_m_s': .01,
                   'static_interface_torque_nm': 3400., 'moving_interface_torque_nm': 1900.,
                   'position_accuracy_m': .003, 'position_repeatability_m': .0005,
                   'above_0_07_m_s_maximum_continuous_s': 600.,
                   'above_0_07_m_s_required_pause_s': 70.},
        'footprint_world_xy_m': [[float(xy[0] - .1625), float(xy[1] - .210)],
                                 [float(xy[0] + .1625), float(xy[1] + .282)]],
        'planner_obstacles_frame': 'robot_base',
        'commissioned_collision_cuboids': [{'name': 'lift100_stationary_envelope',
            'dims': dimensions, 'posexyz_wxyz': [*(center - transform[:3, 3]).tolist(), 1., 0., 0., 0.]}],
        'planner_obstacles': [{'name': 'lift100_stationary_envelope', 'dims': dimensions,
            'pose': [*(center - transform[:3, 3]).tolist(), 1., 0., 0., 0.],
            'center_world_m': center.tolist(),
            'provenance': 'Calibrated manufacturer-dimension envelope; not simulation truth'}],
        'load_budget': {'robot_official_mass_kg': 72., 'robot_urdf_mass_kg': 76.333,
                        'six_cup_tool_mass_kg': 1.2, 'carton_mass_kg': float(payload_mass_kg),
                        'known_load_kg': known_load,
                        'remaining_adapter_cables_budget_kg': 100. - known_load,
                        'dynamic_torque_verified': False},
        'sources': {'datasheet': DATASHEET_URL, 'datasheet_sha256': DATASHEET_SHA256,
                    'cad': CAD_URL, 'cad_sha256': CAD_SHA256},
    }


def lift100_pallet_clearance(configuration, pallet_parts):
    """Check every calibrated pallet part's footprint against the lift envelope."""
    bounds = np.asarray(configuration['footprint_world_xy_m'], dtype=float)
    result = []
    for part in pallet_parts:
        center, size = np.asarray(part['center_world_m'], float), np.asarray(part['size_m'], float)
        if (center.shape != (3,) or size.shape != (3,) or not np.isfinite([*center, *size]).all()
                or np.any(size <= 0)):
            raise ValueError('Pallet calibration must contain finite positive part dimensions')
        low, high = center[:2] - size[:2] / 2, center[:2] + size[:2] / 2
        separation = np.maximum(low - bounds[1], bounds[0] - high)
        gap = float(np.linalg.norm(np.maximum(separation, 0)))
        result.append({'name': str(part['name']), 'xy_gap_m': gap,
                       'overlap': bool(np.all(separation < 0))})
    return {'passed': bool(result) and all(not row['overlap'] for row in result),
            'minimum_xy_gap_m': min((row['xy_gap_m'] for row in result), default=None),
            'parts': result}
