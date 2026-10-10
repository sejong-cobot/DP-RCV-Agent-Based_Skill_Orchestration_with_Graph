"""Differentiable exact box/world SAT geometry; no planner or acceptance policy."""
import torch


def obb_signed_separation(payload_center, payload_rotation, payload_dims,
                          world_center, world_rotation, world_dims):
    """Return the maximum normalized SAT gap for each payload/world pair.

    Payload tensors have broadcastable leading dimensions and trailing shapes
    (3,), (3, 3), (3,). Fixed world tensors have shapes (M, 3), (M, 3, 3),
    (M, 3). Rotations map box-local axes to the common world frame; dimensions
    are full side lengths. Inputs must use the same floating dtype and device.
    Output shape is the broadcast payload batch shape followed by M.

    Positive means separated, zero means tangent, negative means intersection.
    This is the signed separating-axis margin, not Euclidean surface distance.
    All six face axes and nine edge cross axes use unit-length projections.
    Exactly degenerate cross axes contribute -inf. Near-parallel nonzero axes
    remain active; there is no geometric padding, shrinking, or acceptance gate.

    Axes and maxima are streamed, without a (..., M, 15, 3) axis tensor or a
    (..., M, 15) gap tensor. The usual absolute-value/max nonsmooth boundaries
    remain; PyTorch provides their subgradients. Zero axes never divide by zero.
    Pointwise products preserve float32 geometry even when the native solver
    globally enables TF32 matrix multiplication; no global setting is changed.
    """
    delta = world_center - payload_center.unsqueeze(-2)
    payload_axes = payload_rotation.unsqueeze(-3)
    half_payload = payload_dims.unsqueeze(-2) * .5
    half_world = world_dims * .5

    def project(axis, axes):
        # Do not use matmul/einsum here: native IK enables CUDA TF32, whose
        # input rounding can corrupt almost-parallel separating axes.
        return (axis[..., 0, None] * axes[..., 0, :]
                + axis[..., 1, None] * axes[..., 1, :]
                + axis[..., 2, None] * axes[..., 2, :])

    def gap(axis):
        squared_norm = (axis * axis).sum(dim=-1)
        nonzero = squared_norm > 0
        # Selecting before sqrt avoids a hidden infinite derivative at zero.
        norm = torch.where(nonzero, squared_norm, torch.ones_like(squared_norm)).sqrt()
        distance = (delta * axis).sum(dim=-1).abs()
        radius_payload = (project(axis, payload_axes).abs() * half_payload).sum(dim=-1)
        radius_world = (project(axis, world_rotation).abs() * half_world).sum(dim=-1)
        value = (distance - radius_payload - radius_world) / norm
        return torch.where(nonzero, value, -torch.inf)

    a = payload_axes.unbind(dim=-1)
    b = world_rotation.unbind(dim=-1)
    result = gap(a[0])
    for axis in (*a[1:], *b):
        result = torch.maximum(result, gap(axis))
    for axis_a in a:
        for axis_b in b:
            left, right = torch.broadcast_tensors(axis_a, axis_b)
            result = torch.maximum(result, gap(torch.linalg.cross(left, right, dim=-1)))
    return result
