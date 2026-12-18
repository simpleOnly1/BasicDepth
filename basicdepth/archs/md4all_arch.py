"""ResNet-18 depth branch shared by md4all and ACDepth at inference.

Keep the upstream layer names for strict state loading. Pose, translation and
teacher networks do not participate in this branch.
"""

from torch import nn
from .depth_decoder import DepthDecoder
from torchvision.models import resnet18
from basicdepth.utils.registry import ARCH_REGISTRY


@ARCH_REGISTRY.register_module(name="ACDepth")
@ARCH_REGISTRY.register_module(name="MD4All")
class MD4All(nn.Module):
    head = "decoder.decoder.10"

    def __init__(self):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.encoder = resnet18(weights=None)
        self.decoder = DepthDecoder()

    def forward(self, image):
        enc = self.encoder.encoder
        stem = enc.relu(enc.bn1(enc.conv1(image)))
        a = enc.layer1(enc.maxpool(stem))
        b = enc.layer2(a)
        c = enc.layer3(b)
        x = enc.layer4(c)
        return self.decoder((stem, a, b, c, x))
