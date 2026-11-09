"""Compare against the pinned native CPU constructor, not a second new algorithm."""
import ast
from dataclasses import dataclass
import math
from pathlib import Path
import re

import pytest
import torch

from curobo_v2.native_self_collision import native_self_collision_builder


@pytest.fixture
def native():
    # Execute the original method verbatim at its dependency boundary. Its
    # configuration object only stores these fields; no CUDA runtime is needed.
    source = Path('@@CUROBO_REPOSITORY@@') / 'curobo/_src/robot/types/self_collision_params.py'
    tree = ast.parse(source.read_text())
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SelfCollisionKinematicsCfg')
    method = next(n for n in owner.body if isinstance(n, ast.FunctionDef)
                  and n.name == 'create_from_sphere_pair_distances')
    method.decorator_list = []

    @dataclass
    class Native:
        num_spheres: int
        sphere_padding: torch.Tensor
        collision_pairs: torch.Tensor

    def reject(message):
        raise ValueError(message)

    scope = dict(torch=torch, math=math, SelfCollisionKinematicsCfg=Native,
                 log_debug=lambda *args: None, log_and_raise=reject)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), scope)
    original = scope[method.name]
    Native.create_from_sphere_pair_distances = staticmethod(original)
    return Native, original


@pytest.mark.parametrize('count,dtype', [(2, torch.float32), (7, torch.float32),
                                        (31, torch.float64), (13, torch.float16)])
def test_same_pairs_order_dtype_padding_and_inputs(native, count, dtype):
    owner, original = native
    generator = torch.Generator().manual_seed(97)
    values = torch.randn(count, count, generator=generator).to(dtype)
    values[torch.rand(count, count, generator=generator) < .65] = -torch.inf
    values[0, 0] = 1.  # Keep native diagnostic denominator defined.
    values[0, 1] = torch.nan
    if count > 2:
        values[1, 2] = torch.inf
        values[-1, :] = -torch.inf
    values = values.t()  # Noncontiguous and asymmetric, including lower-only values.
    before = values.clone()
    padding = torch.arange(count, dtype=torch.float64, requires_grad=True)
    expected = original(values, padding)
    descriptor = owner.__dict__['create_from_sphere_pair_distances']
    receipt = {}
    with native_self_collision_builder(receipt, native_type=owner):
        actual = owner.create_from_sphere_pair_distances(values, padding)
    assert owner.__dict__['create_from_sphere_pair_distances'] is descriptor
    assert torch.equal(actual.collision_pairs, expected.collision_pairs)
    assert actual.collision_pairs.dtype == torch.int16 and actual.collision_pairs.is_contiguous()
    assert actual.collision_pairs.device == expected.collision_pairs.device
    assert actual.num_spheres == expected.num_spheres
    assert actual.sphere_padding is padding
    torch.testing.assert_close(values, before, rtol=0, atol=0, equal_nan=True)
    if dtype in (torch.float32, torch.float64):
        assert receipt['builds'][0]['collision_pairs'] == len(expected.collision_pairs)


def test_empty_pair_table_with_nonempty_native_row(native):
    owner, original = native
    values = torch.full((4, 4), -torch.inf)
    values[0, 0] = 0.
    padding = torch.zeros(4)
    expected = original(values, padding)
    with native_self_collision_builder(native_type=owner):
        actual = owner.create_from_sphere_pair_distances(values, padding)
    assert torch.equal(actual.collision_pairs, expected.collision_pairs)
    assert actual.collision_pairs.shape == (0, 2)


@pytest.mark.parametrize('values,padding', [
    (torch.zeros(2, 2), torch.zeros(2, 1)),
    (torch.zeros(3, 2), torch.zeros(2)),
    (torch.empty(0, 0), torch.empty(0)),
    (torch.zeros(1, 1), torch.zeros(1)),
    (torch.full((3, 3), -torch.inf), torch.zeros(3)),
])
def test_native_errors_and_descriptor_restoration(native, values, padding):
    owner, original = native
    with pytest.raises(Exception) as expected:
        original(values, padding)
    descriptor = owner.__dict__['create_from_sphere_pair_distances']
    with pytest.raises(type(expected.value), match=re.escape(str(expected.value))):
        with native_self_collision_builder(native_type=owner):
            owner.create_from_sphere_pair_distances(values, padding)
    assert owner.__dict__['create_from_sphere_pair_distances'] is descriptor
