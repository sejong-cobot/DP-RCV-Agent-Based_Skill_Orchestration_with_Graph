"""Bound CPU mesh initialization without changing sampled points or predictors."""
from types import FunctionType, MethodType

import numpy as np


BLOCK_ROWS = 128


def sampled_mesh_diameter(model_pts, n_sample=1000, *, block_rows=BLOCK_ROWS):
    """Evaluate the native sampled Euclidean maximum with bounded work arrays.

    Use the same NumPy random draw and float arithmetic. Coordinatewise
    subtraction keeps a long vector axis; the upstream (N,N,3) broadcast is
    extremely slow on the tested A100 host. Norms sum x², y², then z² as
    before. Monotonic sqrt can follow the maximum instead of each pair.
    """
    points = np.asarray(model_pts)
    if n_sample is not None:
        ids = np.random.choice(len(points), size=min(n_sample, len(points)), replace=False)
        points = points[ids]
    maxima = []
    for begin in range(0, len(points), block_rows):
        block = points[begin:begin + block_rows]
        squared = np.square(block[:, 0, None] - points[None, :, 0])
        squared += np.square(block[:, 1, None] - points[None, :, 1])
        squared += np.square(block[:, 2, None] - points[None, :, 2])
        maxima.append(squared.max())
    return np.sqrt(np.max(maxima))


def instantiate_native(native_class, *args, **kwargs):
    """Keep the native constructor/reset body, with an instance-local helper.

    Copy only the reset function's globals to replace its diameter routine.
    No upstream module, class or other estimator instance is patched.
    """
    reset = native_class.reset_object
    original = reset.__globals__['compute_mesh_diameter']

    def diameter(model_pts=None, mesh=None, n_sample=1000):
        if mesh is not None:
            return original(model_pts=model_pts, mesh=mesh, n_sample=n_sample)
        return sampled_mesh_diameter(model_pts, n_sample)

    method = FunctionType(reset.__code__, dict(reset.__globals__, compute_mesh_diameter=diameter),
                          reset.__name__, reset.__defaults__, reset.__closure__)
    method.__kwdefaults__ = reset.__kwdefaults__
    instance = native_class.__new__(native_class)
    instance.reset_object = MethodType(method, instance)
    native_class.__init__(instance, *args, **kwargs)
    return instance
