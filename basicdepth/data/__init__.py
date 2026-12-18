from torch.utils.data import DataLoader
from basicdepth.utils.registry import DATASET_REGISTRY
from .common import NUSCENES_ROOT, ROBOTCAR_ROOT
from .nuscenes import nuScenesSequence
from .robot_car import RobotCarSequence

DATASET_REGISTRY.register_module(name="ns", module=nuScenesSequence)
DATASET_REGISTRY.register_module(name="rc", module=RobotCarSequence)


def build_dataset(cfg, dataset, light, *, train=False, split_file=None):
    return DATASET_REGISTRY.get(dataset)(cfg, light, train=train, split_file=split_file)


def build_dataloader(dataset, cfg, *, shuffle=False):
    """One item is a complete window. Lightning partitions these across ranks."""
    return DataLoader(
        dataset,
        batch_size=cfg["batch_size"],
        num_workers=cfg["workers"],
        shuffle=shuffle,
    )
