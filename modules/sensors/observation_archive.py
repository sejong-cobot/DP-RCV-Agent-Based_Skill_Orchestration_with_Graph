"""Lossless numeric NPZ evidence with a lower CPU compression cost."""

import os
import zipfile

import numpy as np


def savez_observation(file, **arrays):
    """Save named numeric arrays as ordinary NPZ members without using pickle.

    Validate every field before opening the destination. Compression changes
    archive bytes, while array dtype, shape and content hashes stay unchanged.
    """
    numeric = {}
    for name, value in arrays.items():
        array = np.asarray(value)
        if array.dtype.kind not in "biufc":
            raise ValueError(f"Observation field {name!r} must have a numeric dtype")
        numeric[name] = array
    if not hasattr(file, "write"):
        file = os.fspath(file)
        if not file.endswith(".npz"):
            file += ".npz"
    with zipfile.ZipFile(file, mode="w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=1, allowZip64=True) as archive:
        for name, array in numeric.items():
            with archive.open(name + ".npy", mode="w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, array, allow_pickle=False)
