import numpy as np


def as_depth(signal, kind="dav2"):
    """Only conversion, no GT fitting. RNW input is sigmoid disparity."""
    if not np.isfinite(signal).all() or signal.min() < 0:
        raise ValueError("Invalid prediction")
    if kind == "dav2":
        return 1.0 / np.maximum(signal, 1e-6)
    if kind == "rnw":
        return disp_to_depth(signal, 0.1, 100)[1]
    if kind == "depth":
        return signal
    raise ValueError(kind)


def disp_to_depth(disp, min_depth, max_depth):
    min_disp = 1 / max_depth  # 0.01
    max_disp = 1 / min_depth  # 10
    scaled_disp = min_disp + (max_disp - min_disp) * disp  # (10-0.01)*disp+0.01
    depth = 1 / scaled_disp
    return scaled_disp, depth
