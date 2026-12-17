from basicdepth.utils.registry import METRIC_REGISTRY
from .rnw import score, mean

METRIC_REGISTRY.register_module(name="rnw", module=score)
