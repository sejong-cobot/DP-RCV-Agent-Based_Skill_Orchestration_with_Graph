"""CPU mocked-kernel contracts; this is not native GPU numerical parity."""
import inspect
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from curobo_v2.native_collision_batches import collision_batch_ranges, install_collision_batch_adapter, make_chunked_collision_forward


class Buffer:
    def __init__(self, shape):
        self.distance = torch.full(shape[:3], 99.)
        self.gradient = torch.full(shape, 99.)
        self.zero_calls = 0

    def zero_(self):
        self.zero_calls += 1
        self.distance.zero_(); self.gradient.zero_()


class Context:
    def save_for_backward(self, *values):
        self.saved = values


class FakeWarp:
    vec4, int32, float32 = 'vec4', 'int32', 'float32'
    uint8 = staticmethod(bool)
    from_torch = staticmethod(lambda value, dtype=None: value)

    def __init__(self):
        self.launches = []

    def launch(self, *, kernel, dim, inputs, stream, device):
        data, query, weight, eta, env, cost, grad, b, h, n, max_n, multi = inputs
        self.launches.append({'extent': dim, 'query_ptr': query.data_ptr(),
                              'cost_ptr': cost.data_ptr(), 'grad_ptr': grad.data_ptr(),
                              'env': env.tolist(), 'shape': (b, h, n, max_n)})
        assert dim == b*h*n*max_n and query.is_contiguous()
        query, cost, grad = query.reshape(b, h, n, 4), cost.reshape(b, h, n), grad.reshape(b, h, n, 4)
        for batch in range(b):
            scale = float(data.factor+int(env[batch]) if multi else data.factor)*float(weight[0])*max_n
            enabled = query[batch, :, :, 3] >= 0
            cost[batch] += query[batch, :, :, :3].square().sum(-1)*scale*enabled
            grad[batch, :, :, :3] += query[batch, :, :, :3]*(2*scale)*enabled.unsqueeze(-1)


def main():
    assert collision_batch_ranges(4, 5000, 6253, 64) == [(0, 1), (1, 2), (2, 3), (3, 4)]
    assert collision_batch_ranges(1, 5000, 6253, 64) is None
    assert collision_batch_ranges(4, 6000, 6253, 64) is None
    torch.manual_seed(23)
    query = torch.randn(4, 5, 7, 4); query[..., 3] = .1; query[:, :, 2, 3] = -1
    original_query = query.clone()
    sets = [SimpleNamespace(max_n=2, factor=1), SimpleNamespace(max_n=3, factor=3)]
    for data in sets:
        data.to_warp = lambda data=data: data
    scene = SimpleNamespace(get_valid_data=lambda: sets)
    env = torch.tensor([1, 0, 1, 0], dtype=torch.int32)
    weight, eta, distance = torch.tensor([1.7]), torch.tensor([.005]), torch.tensor([1.])
    wp = FakeWarp(); calls = []

    def native(ctx, q, buf, s, w, a, d, e, multi, loss=False):
        calls.append(True); buf.zero_()
        b, h, n, _ = q.shape
        for data in s.get_valid_data():
            wp.launch(kernel=None, dim=b*h*n*data.max_n,
                inputs=[data, q.view(-1, 4), w, a, e, buf.distance.view(-1), buf.gradient.view(-1), b, h, n, data.max_n, multi],
                stream=None, device=None)
        ctx.return_loss = loss; ctx.save_for_backward(buf.gradient)
        return buf.distance

    for multi in (False, True):
        for loss in (False, True):
            expected, actual = Buffer(query.shape), Buffer(query.shape)
            ctx_ref, ctx = Context(), Context()
            native(ctx_ref, query, expected, scene, weight, eta, distance, env, multi, loss)
            before_calls = len(calls); receipt = {}; wp.launches.clear()
            adapted = make_chunked_collision_forward(native, wp, None, lambda q: (None, None),
                                                      extent_limit=105, receipt=receipt)
            result = adapted(ctx, query, actual, scene, weight, eta, distance, env, multi, loss)
            assert len(calls) == before_calls and actual.zero_calls == 1
            assert torch.equal(result, expected.distance) and torch.equal(actual.gradient, expected.gradient)
            assert result is actual.distance and ctx.saved[0] is actual.gradient and ctx.return_loss is loss
            assert torch.equal(query, original_query)
            assert len(wp.launches) == 8
            for index, launch in enumerate(wp.launches):
                start = index % 4
                assert launch['query_ptr'] == query[start:start+1].data_ptr()
                assert launch['cost_ptr'] == actual.distance[start:start+1].data_ptr()
                assert launch['grad_ptr'] == actual.gradient[start:start+1].data_ptr()
                assert launch['env'] == (env[start:start+1].tolist() if multi else env.tolist())
            row = receipt['launch_signatures'][0]
            assert row['all_pairs_original'] == row['all_pairs_launched'] == 700
    for limit in (100000, 1):
        previous = len(calls)
        adapted = make_chunked_collision_forward(native, wp, None, lambda q: (None, None), extent_limit=limit)
        adapted(Context(), query, Buffer(query.shape), scene, weight, eta, distance, env, True, True)
        assert len(calls) == previous+1
    print('PASS CPU mock:4 modes,2 obstacle sets,disabled spheres,all-pair counts,pointer aliasing,one zero,full saved gradient,input unchanged,native fast/unsupported paths. Native GPU parity not executed.')


def test_chunked_forward_contracts_without_native_imports():
    main()


def test_installer_restores_static_descriptor_without_native_imports():
    class NativeFunction:
        @staticmethod
        def forward(*args, **kwargs):
            return 'native result'

    original = inspect.getattr_static(NativeFunction, 'forward')
    fake_native = SimpleNamespace(SphereObstacleCollision=NativeFunction,
        wp=FakeWarp(), sphere_obstacle_collision_kernel=None,
        get_warp_device_stream=lambda query: (None, None))
    collision = ModuleType('curobo._src.geom.collision')
    collision.wp_autograd = fake_native
    modules = {name: ModuleType(name) for name in ('curobo', 'curobo._src', 'curobo._src.geom')}
    modules['curobo._src.geom.collision'] = collision
    with patch.dict(sys.modules, modules):
        restore = install_collision_batch_adapter()
        assert inspect.getattr_static(NativeFunction, 'forward') is not original
        restore()
        assert inspect.getattr_static(NativeFunction, 'forward') is original
        assert NativeFunction.forward() == 'native result'


if __name__ == '__main__':
    main()
    test_installer_restores_static_descriptor_without_native_imports()
