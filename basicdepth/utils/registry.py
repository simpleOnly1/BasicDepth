"""Small explicit registries. Backends with optional packages import them lazily."""

from importlib import import_module
from pathlib import Path
from mmengine.registry import Registry

ARCH_REGISTRY = Registry("architecture", scope="basicdepth")
MODEL_REGISTRY = Registry("depth_model", scope="basicdepth")
DATASET_REGISTRY = Registry("dataset", scope="basicdepth")
LOSS_REGISTRY = Registry("loss", scope="basicdepth")
METRIC_REGISTRY = Registry("metric", scope="basicdepth")


def discover(package, filename, suffix):
    """Import only direct plugin modules, in a stable order like BasicSR."""
    for path in sorted(Path(filename).parent.glob(f"*_{suffix}.py")):
        import_module(f".{path.stem}", package)
