"""Streaming adaptation of RNW evaluation (MIT, see LICENSE.RNW)."""

import cv2
import numpy as np

from basicdepth.metrics.metrics import compute_metrics

MIN_DEPTH = 1e-5


def valid(gt, cap):
    return (gt > MIN_DEPTH) & (gt < cap)


def resize(pred, gt):
    return cv2.resize(pred, gt.shape[::-1], interpolation=cv2.INTER_NEAREST)


def score(depth, gt, cap):
    mask = valid(gt, cap)
    target = gt[mask]
    estimate = resize(depth, gt)[mask]
    if not len(target) or not np.isfinite(estimate).all() or np.any(estimate <= 0):
        raise ValueError("Empty reference or invalid depth")
    estimate *= np.median(target) / np.median(estimate)
    return compute_metrics(np.clip(estimate, MIN_DEPTH, cap), target)


def mean(rows):
    return {k: np.mean([row[k] for row in rows]).item() for k in rows[0]}
