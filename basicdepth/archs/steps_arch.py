"""STEPS test-time SCI uses the first illumination estimate only."""

import torch
from torch import nn
from basicdepth.utils.registry import ARCH_REGISTRY
from .rnw_arch import RNW


class EnhanceNetwork(nn.Module):
    def __init__(self, layers, channels):
        super(EnhanceNetwork, self).__init__()

        kernel_size = 3
        dilation = 1
        padding = int((kernel_size - 1) / 2) * dilation

        self.in_conv = nn.Sequential(
            nn.Conv2d(
                in_channels=1,
                out_channels=channels,
                kernel_size=kernel_size,
                stride=1,
                padding=padding,
            ),
            nn.ReLU(),
        )

        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels=channels,
                out_channels=channels,
                kernel_size=kernel_size,
                stride=1,
                padding=padding,
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )

        self.blocks = nn.ModuleList()
        for i in range(layers):
            self.blocks.append(self.conv)

        self.out_conv = nn.Sequential(
            nn.Conv2d(
                in_channels=channels, out_channels=1, kernel_size=3, stride=1, padding=1
            ),
            nn.Sigmoid(),
        )

    def forward(self, input):
        fea = self.in_conv(input)
        for conv in self.blocks:
            fea = fea + conv(fea)
        fea = self.out_conv(fea)

        illu = fea + input
        illu_k = illu
        illu = torch.clamp(illu, 0.0001, 1)

        return illu, illu_k


@ARCH_REGISTRY.register_module()
class STEPS(nn.Module):
    head = "G.DepthDecoder.disp_conv0"

    def __init__(self, layers=50):
        super().__init__()
        self.G = RNW(layers)
        self.enhance = EnhanceNetwork(1, 1)

    def forward(self, image, gray):
        illumination, _ = self.enhance(gray)
        return self.G((image / illumination).clamp(0, 1))
