"""Use the official conditioned ViT-S and its trained style encoder."""

from torch import nn
import torch
from basicdepth.utils.registry import ARCH_REGISTRY


@ARCH_REGISTRY.register_module()
class DAW(nn.Module):
    head = "depth.depth_head.scratch.output_conv2"

    def __init__(self, size=518):
        super().__init__()
        from daw.dpt_conditioned import DepthAnythingV2
        from daw.style_filter import StyleFilter_Top

        if not torch.cuda.is_available():
            from daw.dinov2_layers import attention

            attention.XFORMERS_AVAILABLE = False
        self.depth = DepthAnythingV2(
            encoder="vits",
            features=64,
            out_channels=[48, 96, 192, 384],
            use_adaln=True,
            condition_dim=64,
        )
        self.style = StyleFilter_Top()
        self.input_size = size

    def forward(self, image):
        return self.depth(image, condition=self.style(image))
