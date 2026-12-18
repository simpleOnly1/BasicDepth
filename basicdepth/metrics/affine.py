"""DA-W inverse-depth alignment on the RNW evaluation mask."""

import numpy as np

from .metrics import compute_metrics
from .rnw import MIN_DEPTH, resize, valid


def score(disparity, gt, cap):
    """Fit inverse GT = a * disparity + b per image, then score depth."""
    mask = valid(gt, cap)
    target = gt[mask]
    x = resize(disparity, gt)[mask].astype(np.float64)
    if not x.size or not np.isfinite(x).all():
        raise ValueError("Empty reference or invalid disparity")

    # Center before fitting: the offset can dwarf the signal in DA-W.
    y = 1.0 / target.astype(np.float64)
    fitted = np.zeros_like(y)
    if x.max() != x.min():
        x -= x.mean()
        center = y.mean()
        slope = np.sum(x * (y - center)) / np.sum(x * x)
        fitted = center + slope * x
    # DA-W leaves both parameters zero for a singular fit. Nonpositive fits map to far.
    depth = 1.0 / np.maximum(fitted, 1.0 / cap)
    return compute_metrics(np.clip(depth, MIN_DEPTH, cap), target)
