"""Depth Anything V2 adapter and checkpoint loading."""

import torch

from models.DepthAnything.dpt import DepthAnythingV2
from utils.records import sha

from .registry import MODELS


@MODELS.register_module(name="dav2")
class DispNet(DepthAnythingV2):
    """Keep the original DAV2 state dict and expose RNW disparity keys."""

    def __init__(self, option):
        super().__init__(
            encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024]
        )
        self.input_size = option["size"]

    def forward(self, inputs):
        if isinstance(inputs, dict):
            x = inputs["color_aug", 0, 0]
            disparity = super().forward(x)
            return {("disp", 0, 0): disparity[:, None]}
        return super().forward(inputs)


def load(cfg):
    if sha(cfg["weights"]) != cfg["sha256"]:
        raise ValueError("Unexpected checkpoint")
    # Some installations of xFormers only provide CUDA kernels.
    if not torch.cuda.is_available():
        from models.DepthAnything.dinov2_layers import attention

        attention.XFORMERS_AVAILABLE = False
    model = MODELS.build(name=cfg.get("model", {}).get("name", "dav2"), option=cfg)
    model.load_state_dict(
        torch.load(cfg["weights"], map_location="cpu", weights_only=True)
    )
    if "head_checkpoint" in cfg:
        if sha(cfg["head_checkpoint"]) != cfg["head_sha"]:
            raise ValueError("Training checkpoint changed")
        ckpt = torch.load(cfg["head_checkpoint"], map_location="cpu", weights_only=True)
        if ckpt["base_sha"] != cfg["sha256"]:
            raise ValueError("Training and inference require the same DAV2 weights")
        head = {
            k[5:]: v for k, v in ckpt["state_dict"].items() if k.startswith("head.")
        }
        model.depth_head.scratch.output_conv2.load_state_dict(head)
    return model.eval().to("cuda" if torch.cuda.is_available() else "cpu")


def extract(model, x):
    return model.pretrained.get_intermediate_layers(
        x, model.intermediate_layer_idx[model.encoder], return_class_token=True
    )
