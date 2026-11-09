"""CPU contracts for native-internal payload geometry, without cuRobo imports."""
from types import SimpleNamespace

import torch
import pytest

from curobo_v2.native_payload_rollout import NativePayloadWorldRollout


class Collection:
    def __init__(self):
        self.names, self.values = [], []

    def add(self, value, name):
        self.names.append(name)
        self.values.append(value)


class Manager:
    def __init__(self, eta=0.):
        self.scene = SimpleNamespace(_weight=torch.tensor([2.]),
            config=SimpleNamespace(activation_distance=torch.tensor([eta]), num_spheres=4),
            forward=self.scene_forward)
        self.calls = 0
        self.scene_calls = 0
        self.query = None

    def scene_forward(self, state, *args, **kwargs):
        self.scene_calls += 1
        self.query = state
        # Native scene arithmetic is GPU-only. Capture its exact query here;
        # tests below exercise sphere-vs-box distances on these query centers.
        return state.robot_spheres[..., 0]*0

    def has_cost(self, name):
        return name == 'scene_collision'

    def get_cost(self, name):
        return self.scene

    def compute_costs(self, state, **kwargs):
        self.calls += 1
        self.scene.forward(state)
        result = Collection()
        result.add(torch.ones(state.tool_poses.position.shape[:2]+(1,)), 'existing_native')
        return result


def setup():
    managers = [Manager(), Manager(.005)]
    rollout = make_rollout(managers)
    planner = SimpleNamespace(config=SimpleNamespace(device_cfg=SimpleNamespace(device='cpu')))
    adapter = NativePayloadWorldRollout(planner, rollouts=[('optimizer', rollout), ('metrics', rollout)])
    return adapter, managers


def make_rollout(managers, sphere_links=(0, 1, 2, 2)):
    params = SimpleNamespace(link_name_to_idx_map={'attached_object': 2},
                             link_sphere_idx_map=torch.tensor(sphere_links))
    return SimpleNamespace(_cost_manager_list=managers,
        transition_model=SimpleNamespace(robot_model=SimpleNamespace(
            config=SimpleNamespace(kinematics_config=params))))


def state(center=(0., 0., 0.)):
    position = torch.tensor(center).reshape(1, 1, 1, 3).requires_grad_()
    # Last slot is reserved but inactive; native negative radii must survive.
    spheres = torch.tensor([[.2, .3, .4, .02], [-.2, .1, .3, .01],
                            [0., 0., 0., .499], [0., 0., 0., -100.]])
    spheres = spheres.reshape(1, 1, 4, 4)
    spheres = torch.cat((spheres[..., :3]+position, spheres[..., 3:]), dim=-1)
    return SimpleNamespace(tool_poses=SimpleNamespace(tool_frames=['six_cup_tcp'],
        position=position, quaternion=torch.tensor([1., 0., 0., 0.]).reshape(1, 1, 1, 4)),
        robot_spheres=spheres, other_native_field=object())


def request(world_x=1., loaded=True):
    return {'world': [{'name': 'neighbor', 'dims': [1., 1., 1.],
        'pose': [world_x, 0., 0., 1., 0., 0., 0.]}],
        'payload': {'dims': [1., 1., 1.], 'tcp_to_center': torch.eye(4).tolist()} if loaded else None}


def test_native_costs_preserved_and_each_unique_manager_wrapped_once():
    adapter, managers = setup()
    adapter.update(request(.95))
    for manager in managers:
        result = manager.compute_costs(state())
        assert result.names == ['existing_native', 'payload_world']
        assert result.values[0].item() == 1.
        assert result.values[1].item() > 0
        assert torch.cat(result.values, dim=-1).shape == (1, 1, 2)
        assert manager.calls == 1
    assert len(adapter.receipt['managers']) == 2


def test_tangent_zero_and_inward_geometry_has_outward_gradient():
    adapter, managers = setup()
    adapter.update(request())
    assert managers[0].compute_costs(state()).values[-1].item() == 0
    moved = state((.02, 0., 0.))
    value = managers[0].compute_costs(moved).values[-1].sum()
    assert abs(value.item()-.04) < 1e-6
    value.backward()
    assert moved.tool_poses.position.grad[0, 0, 0, 0] > 0


def test_request_updates_keep_tensor_storage_and_empty_resets_cost():
    adapter, managers = setup()
    pointers = adapter.storage_pointers()
    adapter.update(request(.95))
    assert managers[0].compute_costs(state()).values[-1].item() > 0
    adapter.update(request(1.2))
    assert managers[0].compute_costs(state()).values[-1].item() == 0
    adapter.update(request(.95, loaded=False))
    assert managers[0].compute_costs(state()).values[-1].item() == 0
    assert adapter.storage_pointers() == pointers


def test_fixed_capacity_retains_every_supplied_world_obstacle():
    adapter, managers = setup()
    row = request(2.)
    row['world'] = [dict(row['world'][0], name=f'world_{i}') for i in range(63)]
    row['world'].append(dict(row['world'][0], name='last', pose=[.95, 0., 0., 1., 0., 0., 0.]))
    adapter.update(row)
    assert managers[0].compute_costs(state()).values[-1].item() > 0
    assert adapter.receipt['world_obstacle_count'] == 64


def supported_request(*, ceiling=False):
    row = request()
    row['world'] = [{'name': 'support', 'dims': [2., 2., 1.],
                     'pose': [0., 0., -1., 1., 0., 0., 0.]}]
    if ceiling:
        row['world'].append({'name': 'ceiling', 'dims': [2., 2., 1.],
                            'pose': [0., 0., 1., 1., 0., 0., 0.]})
    row['payload']['source_support_contact'] = {'world_name': 'support'}
    return row


def down_state(z):
    value = state((0., 0., z))
    value.tool_poses.quaternion = torch.tensor([0., 1., 0., 0.]).reshape(1, 1, 1, 4)
    return value


def test_source_contact_uses_actual_three_mm_axial_stroke_and_retains_failure_beyond_it():
    adapter, managers = setup()
    adapter.update(supported_request())
    assert managers[0].compute_costs(down_state(-.002)).values[-1].item() == 0.
    beyond = down_state(-.004)
    cost = managers[0].compute_costs(beyond).values[-1].sum()
    assert abs(cost.item()-.002) < 1e-6
    cost.backward()
    assert beyond.tool_poses.position.grad[..., 2].item() < 0
    evidence = adapter.receipt['source_support_contact']
    assert evidence['trans_z_limits_m'] == [-.003, .003]
    assert evidence['stiffness_per_cup_n_m'] == 20000.
    assert evidence['damping_per_cup_n_s_m'] == 200.


def test_source_compression_moves_the_same_box_against_all_neighbors():
    adapter, managers = setup()
    adapter.update(supported_request(ceiling=True))
    # Nominal box top is below ceiling; compression moves it to exact tangency.
    assert managers[0].compute_costs(down_state(-.002)).values[-1].item() == 0.
    row = supported_request(ceiling=True)
    row['world'][1]['pose'][2] -= .001
    adapter.update(row)
    # Support compliance cannot make an intersecting ceiling disappear.
    assert abs(managers[0].compute_costs(down_state(-.002)).values[-1].item()-.002) < 1e-6


def test_source_contact_deflection_is_continuous_at_separation_and_resets():
    from curobo_v2.native_payload_rollout import source_contact_center
    center = torch.tensor([[0., 0., z] for z in [-.003, -.001, -1e-7, 0., 1e-7, .001]])
    eye = torch.eye(3).expand(6, 3, 3)
    down = torch.diag(torch.tensor([1., -1., -1.])).expand(6, 3, 3)
    moved, deflection, gap = source_contact_center(center, eye, torch.ones(3), down,
        torch.tensor([0., 0., -1.]), torch.eye(3), torch.tensor([2., 2., 1.]), torch.tensor(1.))
    torch.testing.assert_close(deflection, torch.tensor([.003, .001, 1e-7, 0., 0., 0.]), atol=3e-8, rtol=0)
    torch.testing.assert_close(moved[:, 2], center[:, 2].clamp_min(0), atol=3e-8, rtol=0)
    assert torch.all(gap >= -3e-8)  # FP32 cancellation at the exact stroke limit.
    adapter, managers = setup()
    pointers = adapter.storage_pointers()
    adapter.update(supported_request())
    row = supported_request(); row['payload'].pop('source_support_contact')
    adapter.update(row)
    assert managers[0].compute_costs(down_state(-.002)).values[-1].item() > 0
    assert adapter.storage_pointers() == pointers
    assert adapter.receipt['source_support_contact'] is None


def test_designated_support_cannot_compress_box_beyond_its_finite_footprint():
    adapter, managers = setup()
    row = supported_request()
    row['world'].append({'name': 'unrelated', 'dims': [1., 1., 1.],
                        'pose': [3., 0., -1., 1., 0., 0., 0.]})
    adapter.update(row)
    value = down_state(-.002)
    value.tool_poses.position = torch.tensor([3., 0., -.002]).reshape(1, 1, 1, 3).requires_grad_()
    assert abs(managers[0].compute_costs(value).values[-1].item()-.004) < 1e-6


def test_source_contact_geometry_gradient_and_tilted_axis_agree_with_difference():
    from curobo_v2.native_payload_rollout import source_contact_center
    dtype = torch.float64
    angle = torch.tensor(.13, dtype=dtype)
    c, s = angle.cos(), angle.sin()
    tcp = torch.stack((torch.stack((c, torch.zeros_like(c), -s)),
                       torch.tensor([0., -1., 0.], dtype=dtype),
                       torch.stack((-s, torch.zeros_like(c), -c))))
    args = (torch.eye(3, dtype=dtype), torch.ones(3, dtype=dtype), tcp,
            torch.tensor([0., 0., -1.], dtype=dtype), torch.eye(3, dtype=dtype),
            torch.tensor([2., 2., 1.], dtype=dtype), torch.tensor(1., dtype=dtype))
    def value(position):
        moved, displacement, gap = source_contact_center(position, *args)
        return moved[0]+2*moved[2]+displacement*.3+gap*.7
    center = torch.tensor([.1, .1, -.002], dtype=dtype, requires_grad=True)
    value(center).backward()
    gradient = center.grad.clone()
    for axis in range(3):
        delta = torch.zeros(3, dtype=dtype); delta[axis] = 1e-6
        fd = (value(center.detach()+delta)-value(center.detach()-delta))/(2e-6)
        torch.testing.assert_close(gradient[axis], fd, atol=1e-7, rtol=1e-7)
    moved, displacement, gap = source_contact_center(center.detach(), *args)
    assert moved[0] > center[0] and abs(moved[2].item()) < 1e-12
    assert 0 < displacement < .003 and abs(gap.item()) < 1e-12


def sphere_box_penetration(spheres, center, dims):
    delta = (spheres[..., :3]-torch.tensor(center)).abs()-torch.tensor(dims)*.5
    sdf = torch.linalg.vector_norm(delta.clamp_min(0), dim=-1)+delta.amax(-1).clamp_max(0)
    return torch.where(spheres[..., 3] > 0, (spheres[..., 3]-sdf).clamp_min(0), 0.)


def test_only_active_payload_world_centers_move_and_native_state_is_unmodified():
    adapter, managers = setup()
    adapter.update(supported_request())
    value = down_state(-.002)
    original = value.robot_spheres.clone()
    for manager in managers:
        manager.compute_costs(value)
        query = manager.query
        assert query is not value
        assert query.tool_poses is value.tool_poses
        assert query.other_native_field is value.other_native_field
        assert torch.equal(value.robot_spheres, original)
        assert torch.equal(query.robot_spheres[..., :2, :], original[..., :2, :])
        assert torch.equal(query.robot_spheres[..., 3, :], original[..., 3, :])
        assert torch.equal(query.robot_spheres[..., 3], original[..., 3])
        assert torch.equal(query.robot_spheres[..., 2, :2], original[..., 2, :2])
        torch.testing.assert_close(query.robot_spheres[..., 2, 2], torch.zeros(1, 1), atol=3e-8, rtol=0)
        assert manager.scene_calls == 1
    assert adapter.receipt['sphere_world_geometry']['unique_native_scene_costs'] == 2


def test_compliant_spheres_clear_support_but_still_hit_new_ceiling_after_translation():
    adapter, managers = setup()
    adapter.update(supported_request())
    value = down_state(-.002)
    manager = managers[0]
    manager.compute_costs(value)
    rigid = value.robot_spheres[..., 2:3, :]
    moved = manager.query.robot_spheres[..., 2:3, :]
    support = ([0., 0., -1.], [2., 2., 1.])
    assert sphere_box_penetration(rigid, *support).item() > 0
    assert sphere_box_penetration(moved, *support).item() == 0
    # Ceiling's bottom is 0.4985 m: rigid proxy clears, compressed one hits.
    ceiling = ([0., 0., .9985], [2., 2., 1.])
    assert sphere_box_penetration(rigid, *ceiling).item() == 0
    assert sphere_box_penetration(moved, *ceiling).item() > .0004


def test_sphere_compliance_stroke_and_both_request_resets_keep_world_checking():
    adapter, managers = setup()
    pointers = adapter.storage_pointers()
    manager = managers[0]
    adapter.update(supported_request())
    value = down_state(-.006)
    manager.compute_costs(value)
    moved = manager.query.robot_spheres[..., 2:3, :]
    assert sphere_box_penetration(moved, [0., 0., -1.], [2., 2., 1.]).item() > .0019
    row = supported_request()
    row['payload'].pop('source_support_contact')
    for reset in (row, dict(row, payload=None)):
        adapter.update(reset)
        value = down_state(-.002)
        manager.compute_costs(value)
        assert torch.equal(manager.query.robot_spheres, value.robot_spheres)
    assert pointers == adapter.storage_pointers()


@pytest.mark.parametrize('z', [-.002, 0., .002])
def test_world_query_gradient_retains_compression_derivative_and_is_finite(z):
    adapter, managers = setup()
    adapter.update(supported_request())
    value = down_state(z)
    managers[0].compute_costs(value)
    coordinate = managers[0].query.robot_spheres[..., 2, 2].sum()
    coordinate.backward()
    gradient = value.tool_poses.position.grad
    assert torch.isfinite(gradient).all()
    # Inside compression, payload world height stays fixed while TCP moves.
    expected = 0. if z < 0 else 1.
    assert abs(gradient[..., 2].item()-expected) < 1e-6


def test_shared_scene_cost_is_wrapped_once_and_incompatible_mapping_rejected():
    # Use fresh native callbacks rather than chaining an already wrapped cost.
    managers = [Manager(), Manager()]
    managers[1].scene = managers[0].scene
    planner = SimpleNamespace(config=SimpleNamespace(device_cfg=SimpleNamespace(device='cpu')))
    adapter = NativePayloadWorldRollout(planner,
        rollouts=[('first', make_rollout([managers[0]])), ('second', make_rollout([managers[1]]))])
    adapter.update(supported_request())
    managers[1].compute_costs(down_state(-.002))
    assert managers[0].scene_calls == 1
    assert adapter.receipt['sphere_world_geometry']['unique_native_scene_costs'] == 1
    manager = Manager()
    with pytest.raises(ValueError, match='inconsistent payload sphere ordering'):
        NativePayloadWorldRollout(planner, rollouts=[('first', make_rollout([manager])),
            ('second', make_rollout([manager], sphere_links=(0, 2, 1, 2)))])
