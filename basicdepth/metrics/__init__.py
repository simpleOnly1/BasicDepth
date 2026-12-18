from basicdepth.models.utils import as_depth
from basicdepth.utils.registry import METRIC_REGISTRY
from .affine import score as affine_score
from .rnw import score, mean


def median_score(disparity, gt, cap):
    return score(as_depth(disparity), gt, cap)


# Both registered protocols consume model-space inverse depth.
METRIC_REGISTRY.register_module(name="scale_shift", module=affine_score)
METRIC_REGISTRY.register_module(name="rnw", module=median_score)


def get_metric(name):
    metric = METRIC_REGISTRY.get(name)
    if metric is None:
        raise ValueError(f"Unknown depth protocol: {name}")
    return metric
