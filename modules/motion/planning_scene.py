"""Collision world from cell calibration and accepted camera observations only."""
import numpy as np
from scipy.spatial.transform import Rotation


def cuboid(name, center, dimensions, rotation=None):
    center, dimensions = np.asarray(center, float), np.asarray(dimensions, float)
    rotation = np.eye(3) if rotation is None else np.asarray(rotation, float)
    if (center.shape != (3,) or dimensions.shape != (3,) or rotation.shape != (3, 3)
            or not np.isfinite(np.r_[center, dimensions, rotation.ravel()]).all()
            or np.any(dimensions <= 0)):
        raise ValueError('Observed collision cuboid is invalid')
    q = Rotation.from_matrix(rotation).as_quat()
    return {'name': name, 'pose': [*center.tolist(), q[3], *q[:3].tolist()],
            'dims': dimensions.tolist()}


def commissioned_room(base):
    """Public cell drawing dimensions shared with scene.build_room, in base frame."""
    base = np.asarray(base, float)
    rows = [
        ('floor', [6.30, 12.30, .15], [3, 6, -.075]),
        ('west', [.15, 12.30, 3.5], [-.075, 6, 1.75]),
        ('east', [.15, 12.30, 3.5], [6.075, 6, 1.75]),
        ('north', [6, .15, 3.5], [3, 12.075, 1.75]),
        ('south_left', [3.85, .15, 3.5], [1.925, -.075, 1.75]),
        ('south_right', [.75, .15, 3.5], [5.625, -.075, 1.75]),
        ('door_header', [1.4, .15, 1.15], [4.55, -.075, 2.925]),
        ('ceiling', [6.30, 12.30, .10], [3, 6, 3.55]),
        ('door', [1.36, .045, 2.32], [4.55, -.025, 1.16]),
    ]
    rows += [(f'cabinet_{i}', [.34, .50, .70], [.19, y, .55])
             for i, y in enumerate((3.55, 7.15, 10.75))]
    return [cuboid('commissioned_' + name, np.asarray(center) - base, dims)
            for name, dims, center in rows]


def observed_world(policy):
    """Use measured top columns conservatively; never query spawned object poses.

    Occluded space beneath a visible top is occupied down to the commissioned
    support. This is a conservative collision approximation, not a recovered
    inventory of hidden boxes. Unseen arbitrary obstacles are not certified.
    """
    objects = list(policy.recipe.get('commissioned_collision_cuboids', []))
    current = getattr(policy, 'current', None)
    deck = float(policy.recipe.get('source_pallet_deck_z', -.70))
    source = getattr(policy, 'observed_source_tops', [])
    for index, item in enumerate(source):
        top, size = np.asarray(item['top']), np.asarray(item['size'])
        is_current = current is not None and np.linalg.norm(top - current['top']) < .04
        height = float(top[2] - deck)
        if is_current:
            # The selected carton is an intentional contact target or attached
            # payload. Lower support remains an obstacle.
            current_height = float(collision_dimensions(policy)[2])
            height -= current_height
        if height <= .003:
            continue
        pose = np.asarray(item['pose'])
        objects.append(cuboid('observed_source_' + str(index),
                              [top[0], top[1], deck + height / 2],
                              [size[0], size[1], height], pose[:3, :3]))
    for index, item in enumerate(getattr(policy, 'placement_history', [])):
        pose, size = np.asarray(item['observed_payload_pose']), np.asarray(item['dimensions_m'])
        objects.append(cuboid('verified_target_' + str(index),
                              pose[:3, 3] - pose[:3, 2] * size[2] / 2,
                              size, pose[:3, :3]))
    return objects


def collision_dimensions(policy):
    """Accepted model before lift; replace its height only after live measurement.

    A top-only RGB-D proposal reports zero observed height, not zero carton
    thickness. Occluded height comes explicitly from the accepted object model.
    """
    # Visible-mask extents omit cardboard edges; the accepted FP object model
    # supplies the complete width/depth. A live lift can refine height later.
    size = np.asarray(policy.current.get('model_dimensions_m', policy.current['size']), float).copy()
    live = np.asarray(policy.current['size'], float)
    if size.shape != (3,) or live.shape != (3,) or not np.isfinite(np.r_[size, live]).all():
        raise ValueError('Collision dimensions require a finite accepted object model')
    if live[2] < 0:
        raise ValueError('Negative observed carton height is invalid')
    if live[2] > 0:
        size[2] = live[2]
    if np.any(size <= 0):
        raise ValueError('Collision dimensions need accepted model height before lift')
    return size


def attached_payload(policy):
    """Measured seal relation or explicitly labelled preflight prediction only."""
    if not getattr(policy, '_planning_loaded', False):
        return None
    relation = np.asarray(policy.grasp_tcp_to_top, float).copy()
    size = collision_dimensions(policy)
    if relation.shape != (4, 4):
        raise ValueError('Loaded planning requires an accepted pose and dimensions')
    relation[:3, 3] -= relation[:3, 2] * size[2] / 2
    return {'tcp_to_center': relation.tolist(), 'dims': size.tolist(),
            'mass_kg': float(policy.recipe.get('payload_mass_upper_kg', 4.)),
            'mass_source': 'commissioned conservative payload bound; not image inference'}
