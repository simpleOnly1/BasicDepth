"""ResNet-18 depth branch shared by md4all and ACDepth at inference.

Keep the upstream layer names for strict state loading. Pose, translation and
teacher networks do not participate in this branch.
"""

from torch import nn
import torch
from torch.nn import functional as F
from torchvision.models import resnet18
from basicdepth.utils.registry import ARCH_REGISTRY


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


@ARCH_REGISTRY.register_module(name="ACDepth")
@ARCH_REGISTRY.register_module(name="MD4All")
class MD4All(nn.Module):
    head = "decoder.decoder.10"

    def __init__(self):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.encoder = resnet18(weights=None)
        self.decoder = nn.Module()
        widths = [256, 128, 64, 32, 16]
        layers = []
        channels = 512
        for width, skip in zip(widths, [256, 128, 64, 64, 0]):
            layers.extend([Block(channels, width), Block(width + skip, width)])
            channels = width
        layers.extend(Projection(w, 1) for w in reversed(widths[1:]))
        self.decoder.decoder = nn.ModuleList(layers)

    def forward(self, image):
        enc = self.encoder.encoder
        stem = enc.relu(enc.bn1(enc.conv1(image)))
        a = enc.layer1(enc.maxpool(stem))
        b = enc.layer2(a)
        c = enc.layer3(b)
        x = enc.layer4(c)
        dec = self.decoder.decoder
        for i, skip in enumerate((c, b, a, stem, None)):
            x = F.interpolate(dec[2 * i](x), scale_factor=2, mode="nearest")
            if skip is not None:
                x = torch.cat((x, skip), dim=1)
            x = dec[2 * i + 1](x)
        return dec[10](x).sigmoid()
