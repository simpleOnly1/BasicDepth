"""Shared decoder for md4all, ACDepth and RoSAMDepth."""

import torch
from torch import nn
from torch.nn import functional as F


class Projection(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.conv = nn.Conv2d(inputs, outputs, 3, padding=1, padding_mode="reflect")

    def forward(self, x):
        return self.conv(x)


class Block(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.conv = Projection(inputs, outputs)

    def forward(self, x):
        return F.elu(self.conv(x))


class DepthDecoder(nn.Module):
    """Shared full-resolution disparity head for the ResNet-18 depth networks."""

    def __init__(self):
        super().__init__()
        widths = [256, 128, 64, 32, 16]
        layers = []
        channels = 512
        for width, skip in zip(widths, [256, 128, 64, 64, 0]):
            layers.extend([Block(channels, width), Block(width + skip, width)])
            channels = width
        layers.extend(Projection(w, 1) for w in reversed(widths[1:]))
        self.decoder = nn.ModuleList(layers)

    def forward(self, features):
        stem, a, b, c, x = features
        dec = self.decoder
        for i, skip in enumerate((c, b, a, stem, None)):
            x = F.interpolate(dec[2 * i](x), scale_factor=2, mode="nearest")
            if skip is not None:
                x = torch.cat((x, skip), dim=1)
            x = dec[2 * i + 1](x)
        return dec[10](x).sigmoid()
