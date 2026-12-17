"""DA-W ViT-S adapted from taco-group/DA-W at 13b309e (see LICENSE.DA-W).

Reuse DAV2's DINOv2, preprocessing and DPT layers. Keep the original names
of all five modulation blocks so upstream checkpoints load strictly.
"""

import torch
from torch import nn
from basicdepth.utils.registry import ARCH_REGISTRY
from .DepthAnything.dpt import DepthAnythingV2, DPTHead
from .DepthAnything.dinov2 import DINOv2
from .daw.adaln import AdaLNBlock


class WeatherHead(DPTHead):
    def __init__(self, channels):
        super().__init__(channels, features=64, out_channels=[48, 96, 192, 384])
        for i in range(1, 5):
            self.add_module(f"adaln_scratch{i}", AdaLNBlock(64, 64))
        self.adaln_output = AdaLNBlock(64, 64)

    def forward(self, features, h, w, condition):
        levels = []
        for i, (tokens, _) in enumerate(features):
            grid = tokens.transpose(1, 2).reshape(tokens.shape[0], -1, h, w)
            grid = self.resize_layers[i](self.projects[i](grid))
            layer = getattr(self.scratch, f"layer{i + 1}_rn")
            modulate = getattr(self, f"adaln_scratch{i + 1}")
            levels.append(modulate(layer(grid), condition))
        a, b, c, d = levels
        x = self.scratch.refinenet4(d, size=c.shape[2:])
        x = self.scratch.refinenet3(x, c, size=b.shape[2:])
        x = self.scratch.refinenet2(x, b, size=a.shape[2:])
        x = self.scratch.refinenet1(x, a)
        x = self.scratch.output_conv1(self.adaln_output(x, condition))
        x = nn.functional.interpolate(
            x, (14 * h, 14 * w), mode="bilinear", align_corners=True
        )
        return self.scratch.output_conv2(x)


class WeatherDepth(nn.Module):
    image2tensor = DepthAnythingV2.image2tensor

    def __init__(self):
        super().__init__()
        self.pretrained = DINOv2(model_name="vits")
        self.depth_head = WeatherHead(self.pretrained.embed_dim)

    def forward(self, image, condition):
        features = self.pretrained.get_intermediate_layers(
            image, [2, 5, 8, 11], return_class_token=True
        )
        h, w = image.shape[-2:]
        return self.depth_head(features, h // 14, w // 14, condition).relu().squeeze(1)


@ARCH_REGISTRY.register_module()
class DAW(nn.Module):
    head = "depth.depth_head.scratch.output_conv2"

    def __init__(self, size=518):
        super().__init__()
        from .daw.style_filter import StyleFilter_Top

        if not torch.cuda.is_available():
            from .DepthAnything.dinov2_layers import attention

            attention.XFORMERS_AVAILABLE = False
        self.depth = WeatherDepth()
        self.style = StyleFilter_Top()
        self.input_size = size

    def forward(self, image):
        return self.depth(image, condition=self.style(image))
