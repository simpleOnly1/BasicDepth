"""Small explicit registries. Backends with optional packages import them lazily."""

from mmengine.registry import Registry

ARCH_REGISTRY = Registry("architecture", scope="basicdepth")
MODEL_REGISTRY = Registry("depth_model", scope="basicdepth")
DATASET_REGISTRY = Registry("dataset", scope="basicdepth")
LOSS_REGISTRY = Registry("loss", scope="basicdepth")
METRIC_REGISTRY = Registry("metric", scope="basicdepth")
