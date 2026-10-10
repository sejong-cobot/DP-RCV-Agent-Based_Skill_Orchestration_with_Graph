"""CPU contracts for native-internal payload geometry, without cuRobo imports."""
from types import SimpleNamespace

import torch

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
            config=SimpleNamespace(activation_distance=torch.tensor([eta])))
        self.calls = 0

    def has_cost(self, name):
        return name == 'scene_collision'

    def get_cost(self, name):
        return self.scene

    def compute_costs(self, state, **kwargs):
        self.calls += 1
        result = Collection()
        result.add(torch.ones(state.tool_poses.position.shape[:2]+(1,)), 'existing_native')
        return result


def setup():
    managers = [Manager(), Manager(.005)]
    rollout = SimpleNamespace(_cost_manager_list=managers)
    planner = SimpleNamespace(config=SimpleNamespace(device_cfg=SimpleNamespace(device='cpu')))
    adapter = NativePayloadWorldRollout(planner, rollouts=[('optimizer', rollout), ('metrics', rollout)])
    return adapter, managers


def state(center=(0., 0., 0.)):
    position = torch.tensor(center).reshape(1, 1, 1, 3).requires_grad_()
    return SimpleNamespace(tool_poses=SimpleNamespace(tool_frames=['six_cup_tcp'],
        position=position, quaternion=torch.tensor([1., 0., 0., 0.]).reshape(1, 1, 1, 4)))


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
