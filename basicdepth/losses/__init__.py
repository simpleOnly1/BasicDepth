from torch.nn import L1Loss, SmoothL1Loss
from basicdepth.utils.registry import LOSS_REGISTRY

LOSS_REGISTRY.register_module(module=L1Loss)
LOSS_REGISTRY.register_module(module=SmoothL1Loss)


def build_loss(options):
    return LOSS_REGISTRY.build(options)
