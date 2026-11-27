#!/usr/bin/env python
"""Inspect a benchmark .mat: list keys, shapes, dtypes, ranges, class histogram.
Usage: python -I inspect_mat.py <file.mat> [<file2.mat> ...]
"""
import sys

import numpy as np


def _describe_arr(k, arr, depth=2):
    line = f"  {'  ' * depth}{k!r:24s} shape={str(arr.shape):24s} dtype={arr.dtype}"
    if arr.dtype.kind in "iu" and arr.size:
        uniq = np.unique(arr)
        if arr.ndim <= 2 and len(uniq) < 40:
            counts = {int(u): int((arr == u).sum()) for u in uniq}
            line += f" | classes: {counts}"
        else:
            line += f" | min={arr.min()} max={arr.max()}"
    elif arr.dtype.kind == "f" and arr.size:
        line += f" | min={arr.min():.4g} max={arr.max():.4g}"
    print(line)


def describe_h5(path):
    import h5py

    safe = path.encode("ascii", "backslashreplace").decode()
    print(f"===== {safe} [HDF5/v7.3] =====")
    with h5py.File(path, "r") as f:
        def walk(name, obj):
            if isinstance(obj, h5py.Dataset):
                arr = np.asarray(obj)  # MATLAB column-major -> 维度顺序反转,数值不变
                try:
                    _describe_arr(name, arr, depth=1)
                except Exception as e:
                    print(f"  {name}: <err {e!r}>")
        f.visititems(walk)
    print()


def describe(path):
    safe = path.encode("ascii", "backslashreplace").decode()  # cp1252 console safe
    from scipy.io import loadmat
    try:
        raw = loadmat(path)
    except NotImplementedError:
        describe_h5(path)
        return
    except Exception as e:
        print(f"===== {safe} =====\n  loadmat failed: {e!r}\n")
        return
    print(f"===== {safe} [scipy] =====")
    for k, v in raw.items():
        if k.startswith("__"):
            continue
        _describe_arr(k, np.asarray(v))
    print()


if __name__ == "__main__":
    for p in sys.argv[1:]:
        describe(p)
