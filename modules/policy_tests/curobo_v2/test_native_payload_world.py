"""CPU geometry and derivatives, independent of cuRobo/Isaac and run artifacts."""
import itertools

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from curobo_v2.native_payload_world import obb_signed_separation


def tensor(value):
    return torch.as_tensor(value, dtype=torch.float64)


def corner_reference(ca, ra, da, cb, rb, db):
    """Independently project all eight corners onto explicit unit SAT axes."""
    signs = np.array(list(itertools.product((-1., 1.), repeat=3)))
    a = ca + (signs * da / 2) @ ra.T
    b = cb + (signs * db / 2) @ rb.T
    axes = [*ra.T, *rb.T, *[np.cross(x, y) for x in ra.T for y in rb.T]]
    gaps = []
    for axis in axes:
        norm = np.linalg.norm(axis)
        if norm == 0:
            gaps.append(-np.inf)
            continue
        pa, pb = a @ (axis / norm), b @ (axis / norm)
        gaps.append(max(pb.min() - pa.max(), pa.min() - pb.max()))
    return np.asarray(gaps)


def test_axis_aligned_separation_tangent_intersection_and_degenerate_gradients():
    center = tensor([[0, 0, 0], [.25, 0, 0]]).requires_grad_()
    worlds = tensor([[2, 0, 0], [1, 0, 0], [.75, 0, 0], [0, 0, 0]])
    result = obb_signed_separation(center, torch.eye(3, dtype=torch.float64),
        torch.ones(3, dtype=torch.float64), worlds,
        torch.eye(3, dtype=torch.float64).expand(4, 3, 3), torch.ones(4, 3, dtype=torch.float64))
    torch.testing.assert_close(result, tensor([[1, 0, -.25, -1], [.75, -.25, -.5, -.75]]), atol=0, rtol=0)
    result.sum().backward()
    assert torch.isfinite(center.grad).all()


@pytest.mark.parametrize('dtype,atol', [(torch.float64, 2e-14), (torch.float32, 7e-7)])
def test_batched_random_rotations_match_independent_corner_projection(dtype, atol):
    rng = np.random.default_rng(827)
    centers = rng.uniform(-1, 1, (2, 3, 3))
    rotations = Rotation.random(6, random_state=rng).as_matrix().reshape(2, 3, 3, 3)
    dims = rng.uniform(.15, 1.2, (2, 3, 3))
    world_centers = rng.uniform(-1, 1, (7, 3))
    world_rotations = Rotation.random(7, random_state=rng).as_matrix()
    world_dims = rng.uniform(.15, 1.2, (7, 3))
    inputs = [centers, rotations, dims, world_centers, world_rotations, world_dims]
    expected = np.empty((2, 3, 7))
    for i, j, k in itertools.product(range(2), range(3), range(7)):
        expected[i, j, k] = corner_reference(centers[i, j], rotations[i, j], dims[i, j],
            world_centers[k], world_rotations[k], world_dims[k]).max()
    actual = obb_signed_separation(*(torch.as_tensor(x, dtype=dtype) for x in inputs))
    np.testing.assert_allclose(actual.numpy(), expected, rtol=0, atol=atol)


def test_edge_edge_axis_is_required_to_detect_separation():
    ca = np.zeros(3)
    cb = np.array([.29214694172482325, -.5114788501714164, -1.1200525918890922])
    ra = np.array([[.46366243015898523, .4898437495136113, -.7382887320835331],
        [.011009908735112123, .8300220299056724, .5576219254843839],
        [.8859435268507293, -.26667682864042336, .37945689649494796]])
    rb = np.array([[-.3146802985808905, .9457179780165794, .0812023136448339],
        [-.8655668608499134, -.2507914005828433, -.4334716631939418],
        [-.3895771028737032, -.20669102411553386, .897501254298067]])
    da = np.array([.30208453227185855, .5595343897562791, 1.2391277912830736])
    db = np.array([.722752671108619, .6929979149406333, 1.1188780601782582])
    gaps = corner_reference(ca, ra, da, cb, rb, db)
    assert max(gaps[:6]) < 0 and gaps.argmax() == 10
    actual = obb_signed_separation(tensor(ca), tensor(ra), tensor(da),
        tensor(cb[None]), tensor(rb[None]), tensor(db[None]))
    assert actual.item() == pytest.approx(.10228219789303827, abs=2e-14)


def test_nearly_parallel_axes_remain_normalized_not_masked():
    ra = Rotation.from_rotvec([0, 0, 1e-12]).as_matrix()
    args = [np.zeros(3), ra, np.array([.4, .3, .2]), np.array([.4, 0, 0]), np.eye(3), np.array([.4, .3, .2])]
    expected = corner_reference(*args).max()
    actual = obb_signed_separation(*(tensor(x if i < 3 else x[None]) for i, x in enumerate(args)))
    assert actual.item() == pytest.approx(expected, abs=2e-16)


def test_pose_and_size_gradients_match_finite_differences_away_from_axis_ties():
    base = tensor(Rotation.from_rotvec([.3, -.7, .2]).as_matrix())
    world_rotation = tensor(Rotation.from_rotvec([-.6, .1, .9]).as_matrix())[None]
    world_center = tensor([[.53, -.36, .64]])
    world_dims = tensor([[.32, .41, .29]])
    def f(center, angle, dims):
        c, s, zero, one = angle.cos(), angle.sin(), angle * 0, angle * 0 + 1
        rz = torch.stack([c, -s, zero, s, c, zero, zero, zero, one]).reshape(3, 3)
        return obb_signed_separation(center, rz @ base, dims, world_center, world_rotation, world_dims)
    assert torch.autograd.gradcheck(f, (tensor([.1, .03, .07]).requires_grad_(),
        tensor(.17).requires_grad_(), tensor([.4, .3, .24]).requires_grad_()), eps=1e-6, atol=2e-7, rtol=2e-5)


def test_recorded_sixth_descent_exact_payload_intersection():
    # RUN04 plan_00034 / request_0034 samples 5259, 5285; commanded_target_3.
    # FK uses recorded URDF, measured command q and unchanged tcp_to_center.
    centers = tensor([[.7642927690806285, 1.0216012733464572, -.3543175834218528],
        [.7644631618680705, 1.0218873076264543, -.3590910105308086]])
    rotations = tensor([[[.0030821937304892372, -.996323428783707, .08561649219503527],
        [.9946572519279302, .011889039748308622, .10254565181215342],
        [-.10318653159676137, .08484300156014937, .9910369250862568]],
        [[.003604900432737828, -.9964259369960591, .08439440256287516],
        [.9948822099537252, .01209570666509385, .1003149589888635],
        [-.10097723527827825, .08360086653254237, .991369999114812]]])
    dims = tensor([.39904933499573225, .29904871780768794, .2400694591030419])
    world_center = tensor([[.824524358903844, .665, -.5859652704484791]])
    result = obb_signed_separation(centers, rotations, dims, world_center,
        torch.eye(3, dtype=torch.float64)[None], dims[None])
    torch.testing.assert_close(result[:, 0], tensor([-1.0974740601636945e-5, -.00499047517473622]), atol=2e-12, rtol=0)


def test_empty_world_preserves_batch_shape():
    result = obb_signed_separation(torch.zeros(2, 5, 3), torch.eye(3), torch.ones(3),
        torch.empty(0, 3), torch.empty(0, 3, 3), torch.empty(0, 3))
    assert result.shape == (2, 5, 0)


def test_geometry_avoids_tf32_eligible_matrix_products():
    # Native IK enables TF32 globally. Geometry must keep full input precision
    # without changing that native solver setting or depending on CPU defaults.
    from torch.utils._python_dispatch import TorchDispatchMode

    class NoMatrixProducts(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert func._schema.name not in {
                'aten::mm', 'aten::bmm', 'aten::matmul', 'aten::addmm',
                'aten::baddbmm', 'aten::einsum'}, func
            return func(*args, **(kwargs or {}))

    center = torch.zeros(2, 4, 3, requires_grad=True)
    rotation = torch.as_tensor(Rotation.from_rotvec([.03, .02, .04]).as_matrix(),
                               dtype=torch.float32).expand(2, 4, 3, 3)
    world_center = torch.tensor([[.4, 0., 0.], [.3, .1, 0.]])
    with NoMatrixProducts():
        value = obb_signed_separation(center, rotation, torch.tensor([.4, .3, .24]),
            world_center, torch.eye(3).expand(2, 3, 3), torch.tensor([[.4, .3, .24]]).expand(2, 3))
        value.sum().backward()
    assert value.shape == (2, 4, 2)
    assert torch.isfinite(center.grad).all()
