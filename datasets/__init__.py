from .common import NUSCENES_ROOT, ROBOTCAR_ROOT
from .nuscenes import nuScenesSequence
from .robot_car import RobotCarSequence


def build_dataset(cfg, dataset, light, *, train=False, split_file=None):
    sequence = {"ns": nuScenesSequence, "rc": RobotCarSequence}[dataset]
    return sequence(cfg, light, train=train, split_file=split_file)
