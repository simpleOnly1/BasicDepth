"""RoSAMDepth inference with a single lookup view and a logarithmic depth sweep.

Only the forward cost volume contributes to the released depth prediction.
Inverse matching, high-level consistency targets and visualization outputs
are omitted. The pose and matching paths operate on the input tensor device.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from basicdepth.utils.registry import ARCH_REGISTRY
from .depth_decoder import DepthDecoder


def inverse_motion(vector):
    """Inverse camera transform from a batched axis-angle and translation."""
    omega, shift = vector.split(3, dim=-1)
    theta = omega.norm(dim=-1, keepdim=True)
    axis = omega / (theta + 1e-7)
    x, y, z = axis.unbind(1)
    zero = torch.zeros_like(x)
    skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], 1).view(-1, 3, 3)
    cosine = theta.cos()
    outer = axis[:, :, None] * (axis * (1 - cosine))[:, None, :]
    # Match the order of the scalar products used in the released transform.
    outer[:, 1, 0] = outer[:, 0, 1]
    outer[:, 2, 1] = outer[:, 1, 2]
    outer[:, 0, 2] = outer[:, 2, 0]
    eye = torch.eye(4, device=vector.device, dtype=vector.dtype).repeat(
        len(vector), 1, 1
    )
    rotation = eye.clone()
    rotation[:, :3, :3] = (
        outer + cosine[:, :, None] * eye[:, :3, :3] - theta.sin()[:, :, None] * skew
    )
    eye[:, :3, 3] = -shift
    return rotation @ eye


class PoseRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.ModuleList(
            [
                nn.Conv2d(512, 256, 1),
                nn.Conv2d(256, 256, 3, padding=1),
                nn.Conv2d(256, 256, 3, padding=1),
                nn.Conv2d(256, 12, 1),
            ]
        )

    def forward(self, x):
        for layer in self.net[:-1]:
            x = layer(x).relu()
        return inverse_motion(self.net[-1](x).mean(-1).mean(-1)[:, :6] * 0.01)


class MatchingEncoder(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.count = count
        res = resnet18(weights=None)
        self.layer0 = nn.Sequential(res.conv1, res.bn1, res.relu)
        self.layer1 = nn.Sequential(res.maxpool, res.layer1)
        self.layer2, self.layer3, self.layer4 = res.layer2, res.layer3, res.layer4
        self.reduce_conv = nn.Sequential(
            nn.Conv2d(count + 64, 64, 3, padding=1), nn.ReLU()
        )

    def sweep(self, query, reference, camera, motion, bounds):
        """Project every target ray at each depth. Keep only fully observed rays."""
        _, h, w = query.shape
        y, x = torch.meshgrid(
            torch.arange(h, device=query.device),
            torch.arange(w, device=query.device),
            indexing="ij",
        )
        pixels = torch.stack((x, y, torch.ones_like(x))).reshape(3, -1).to(query)
        low, high = bounds
        levels = np.exp(
            np.log(low) + np.log(high / low) * np.arange(self.count) / (self.count - 1)
        )
        z = query.new_tensor(levels)[:, None, None]
        rays = camera[None].inverse()[:, :3, :3] @ pixels.expand(self.count, -1, -1)
        xyz = z * rays
        points = torch.cat([xyz, torch.ones_like(xyz[:, :1])], 1)
        projected = (camera[None] @ motion[None])[:, :3] @ points
        xy = projected[:, :2] / (projected[:, 2:] + 1e-7)
        scale = xy.new_tensor([w - 1, h - 1])
        grid = (xy.transpose(1, 2).reshape(-1, h, w, 2) / scale - 0.5) * 2
        coords = (grid / 2 + 0.5) * scale
        valid = ((coords >= 2) & (coords <= scale - 1)).all(-1)
        valid[:, :2] = False
        valid[:, -2:] = False
        valid[:, :, :2] = False
        valid[:, :, -2:] = False
        # The reference implementation averages over positive observations and
        # rejects a pixel if any hypothesis was missing before max filling.
        warped = F.grid_sample(
            reference.expand(self.count, -1, -1, -1), grid, align_corners=True
        )
        error = (warped - query).abs().mean(1)
        valid_ray = (valid & (error > 0)).all(0)
        return error / error.new_tensor(1 + 1e-7) * valid_ray

    def forward(self, current, previous, K, pose, bounds):
        stem = self.layer0(current)
        fine = self.layer1(stem)
        reference = self.layer1(self.layer0(previous))
        intrinsics = K.clone()
        intrinsics[:, :2] /= 4
        costs = torch.stack(
            [
                self.sweep(q, r, k, t, bounds)
                for q, r, k, t in zip(fine, reference, intrinsics, pose)
            ]
        )
        mid = self.layer2(self.reduce_conv(torch.cat((fine, costs), 1)))
        coarse = self.layer3(mid)
        return stem, fine, mid, coarse, self.layer4(coarse)


@ARCH_REGISTRY.register_module()
class RoSAMDepth(nn.Module):
    head = "depth.decoder.10"

    def __init__(self, dataset, frames="single"):
        super().__init__()
        if frames not in ("single", "multi"):
            raise ValueError(frames)
        self.frames = frames
        self.width, self.height, count = {"ns": (576, 320, 128), "rc": (544, 320, 96)}[
            dataset
        ]
        self.stats = {
            "ns": {"day": (0.413, 0.2093), "night": (0.1652, 0.1728)},
            "rc": {"day": (0.5758, 0.319), "night": (0.2471, 0.2627)},
        }[dataset]
        self.encoder = MatchingEncoder(count)
        self.depth = DepthDecoder()
        self.pose_encoder = nn.Module()
        self.pose_encoder.encoder = resnet18(weights=None)
        self.pose_encoder.encoder.conv1 = nn.Conv2d(
            6, 64, 7, stride=2, padding=3, bias=False
        )
        self.pose = PoseRegressor()
        self.bins = (3.5, 80.0)

    def forward(self, image, K, weather, previous=None):
        mean, std = self.stats[weather]
        current = (image - mean) / std
        if self.frames == "multi" and previous is None:
            raise ValueError("Missing previous frame")
        ref = current if self.frames == "single" else (previous - mean) / std
        enc = self.pose_encoder.encoder
        stem = enc.maxpool(enc.relu(enc.bn1(enc.conv1(torch.cat([ref, current], 1)))))
        motion = self.pose(enc.layer4(enc.layer3(enc.layer2(enc.layer1(stem)))))
        return self.depth(self.encoder(current, ref, K, motion, self.bins))
