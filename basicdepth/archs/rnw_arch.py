"""Inference branches of RNW and STEPS. See LICENSE.RNW and LICENSE.STEPS."""

from torch import nn
from basicdepth.utils.registry import ARCH_REGISTRY
from .rnw.disp_encoder import DispEncoder
from .rnw.disp_decoder import DispDecoder


@ARCH_REGISTRY.register_module()
class RNW(nn.Module):
    head = "DepthDecoder.disp_conv0"

    def __init__(self, layers=50):
        super().__init__()
        self.DepthEncoder = DispEncoder(layers)
        self.DepthDecoder = DispDecoder(self.DepthEncoder.num_ch_enc)

    def forward(self, image):
        return self.DepthDecoder(self.DepthEncoder(image))["disp", 0, 0]
