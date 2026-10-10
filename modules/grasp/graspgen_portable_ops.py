"""Exact inference-only PTv3 operators for GraspGen on current PyTorch.

Keeps original GraspGen PTv3, parameters and checkpoint keys unchanged. This
implements submanifold cross-correlation and CSR reductions with PyTorch rather
than the original CUDA-only spconv/torch_scatter extensions. It is not a model
replacement. Native CPU spconv and dense-convolution equivalence are tested.
"""

import itertools
import sys
import types

import torch
from torch import nn


class SparseConvTensor:
    def __init__(self, features, indices, spatial_shape, batch_size):
        self.features = features
        self.indices = indices
        self.spatial_shape = list(spatial_shape)
        self.batch_size = batch_size
        self._neighbor_cache = {}

    def replace_feature(self, features):
        value = SparseConvTensor(features, self.indices, self.spatial_shape, self.batch_size)
        value._neighbor_cache = self._neighbor_cache
        return value


class SubMConv3d(nn.Module):
    """spconv 2.x KRSC checkpoint layout, same active voxel support."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        bias=True,
        padding=0,
        indice_key=None,
        **kwargs,
    ):
        super().__init__()
        if kwargs:
            raise ValueError(f"Unsupported sparse convolution options: {kwargs}")
        if not isinstance(kernel_size, int) or kernel_size % 2 != 1:
            raise ValueError("Only odd cubic kernels are supported")
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(
            torch.empty(out_channels, kernel_size, kernel_size, kernel_size, in_channels)
        )
        nn.init.normal_(self.weight, std=0.02)
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

    def forward(self, value):
        n = len(value.indices)
        if n == 0:
            return value.replace_feature(value.features.new_zeros((0, len(self.weight))))
        cached = value._neighbor_cache.get(self.kernel_size)
        if cached is None:
            coordinates = value.indices.long()
            radius = self.kernel_size // 2
            offsets = torch.tensor(
                list(itertools.product(range(-radius, radius + 1), repeat=3)),
                device=coordinates.device,
                dtype=torch.long,
            )
            neighbor_xyz = coordinates[:, None, 1:] + offsets[None]
            shape = torch.tensor(value.spatial_shape, device=coordinates.device)
            valid = ((neighbor_xyz >= 0) & (neighbor_xyz < shape)).all(-1)
            # Collision-free mixed-radix keys, with explicit boundary masking.
            stride = torch.stack([shape[1] * shape[2], shape[2], shape.new_tensor(1)])
            volume = shape.prod()
            keys = coordinates[:, 0] * volume + (coordinates[:, 1:] * stride).sum(-1)
            if len(torch.unique(keys)) != n:
                raise ValueError("Sparse convolution requires unique voxel coordinates")
            sorted_keys, sort_index = keys.sort()
            neighbor_keys = coordinates[:, None, 0] * volume + (neighbor_xyz * stride).sum(-1)
            positions = torch.searchsorted(sorted_keys, neighbor_keys).clamp(max=n - 1)
            present = valid & (sorted_keys[positions] == neighbor_keys)
            neighbors = sort_index[positions]
            cached = neighbors, present
            value._neighbor_cache[self.kernel_size] = cached
        neighbors, present = cached
        features = value.features[neighbors] * present[..., None]
        weights = self.weight.flatten(1, 3)
        output = torch.einsum("nki,oki->no", features, weights)
        if self.bias is not None:
            output = output + self.bias
        return value.replace_feature(output)


def segment_csr(src, indptr, reduce="sum", out=None):
    if out is not None:
        raise ValueError("out= is not supported for inference CSR reduction")
    mapping = {"sum": "sum", "mean": "mean", "max": "max", "min": "min"}
    if reduce not in mapping:
        raise ValueError(f"Unsupported reduction: {reduce}")
    return torch.segment_reduce(src, mapping[reduce], lengths=indptr.diff())


class _UnavailablePointNetOps:
    def __getattr__(self, name):
        raise RuntimeError(f"PointNet op {name} requested, but this bridge only supports PTv3")


def install_portable_ops():
    """Install operators before importing the unchanged upstream PTv3 module."""
    parent = types.ModuleType("spconv")
    module = types.ModuleType("spconv.pytorch")
    module.SparseConvTensor = SparseConvTensor
    module.SubMConv3d = SubMConv3d
    module.modules = types.SimpleNamespace(is_spconv_module=lambda x: isinstance(x, SubMConv3d))
    parent.pytorch = module
    sys.modules["spconv"] = parent
    sys.modules["spconv.pytorch"] = module
    scatter = types.ModuleType("torch_scatter")
    scatter.segment_csr = segment_csr
    sys.modules["torch_scatter"] = scatter
    # Upstream imports PointNet unconditionally even when PTv3 is selected.
    # Explicit failure if any PointNet operation is ever invoked.
    pointnet = types.ModuleType("pointnet2_ops")
    pointnet._ext = _UnavailablePointNetOps()
    sys.modules["pointnet2_ops"] = pointnet
