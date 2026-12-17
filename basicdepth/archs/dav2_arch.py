"""Depth Anything V2 adapter and checkpoint loading."""

import torch

from basicdepth.archs.DepthAnything.dpt import DepthAnythingV2


from basicdepth.utils.registry import ARCH_REGISTRY


@ARCH_REGISTRY.register_module(name="DAV2")
class DispNet(DepthAnythingV2):
    """Keep the original DAV2 state dict and expose RNW disparity keys."""

    head = "depth_head.scratch.output_conv2"

    def __init__(self, size=518):
        if not torch.cuda.is_available():
            from .DepthAnything.dinov2_layers import attention

            attention.XFORMERS_AVAILABLE = False
        super().__init__(
            encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024]
        )
        self.input_size = size

    def forward(self, image):
        inputs = image
        if isinstance(inputs, dict):
            x = inputs["color_aug", 0, 0]
            disparity = super().forward(x)
            return {("disp", 0, 0): disparity[:, None]}
        return super().forward(inputs)
