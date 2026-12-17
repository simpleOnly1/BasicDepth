"""RoSAMDepth network assembly using the authors' dataset-specific ManyDepth components."""

import importlib
from torch import nn
import torch
from basicdepth.utils.registry import ARCH_REGISTRY


@ARCH_REGISTRY.register_module()
class RoSAMDepth(nn.Module):
    head = "depth.decoder.10"

    def __init__(self, dataset, frames="single"):
        super().__init__()
        from rosamdepth.runtime import options, domain_name
        from pathlib import Path
        import rosamdepth

        if frames not in ("single", "multi"):
            raise ValueError(frames)
        self.frames = frames
        name = {"ns": "nuscenes", "rc": "robotcar"}[dataset]
        path = Path(rosamdepth.__file__).parent.parent / "configs" / (name + ".json")
        self.opt = opt = options(name, path)
        package = domain_name(name) + ".manydepth"
        nets = importlib.import_module(package + ".networks")
        self.geometry = importlib.import_module(package + ".layers")
        self.encoder = nets.ResnetEncoderMatching(
            opt.num_layers,
            False,
            input_height=opt.height,
            input_width=opt.width,
            adaptive_bins=True,
            min_depth_bin=opt.min_depth_tracker,
            max_depth_bin=opt.max_depth_tracker,
            depth_binning=opt.depth_binning,
            num_depth_bins=opt.num_depth_bins,
            normalizing_mode="Daytime",
        )
        self.depth = nets.DepthDecoder(self.encoder.num_ch_enc, opt.scales)
        self.pose_encoder = nets.ResnetEncoder(
            18, False, num_input_images=2, normalizing_mode="Daytime"
        )
        self.pose = nets.PoseDecoder(
            self.pose_encoder.num_ch_enc,
            num_input_features=1,
            num_frames_to_predict_for=2,
        )
        self.bins = (opt.min_depth_tracker, opt.max_depth_tracker)

    def forward(self, image, K, weather, previous=None):
        # The official single-frame path uses the target as its own lookup and still estimates pose.
        if self.frames == "multi" and previous is None:
            raise ValueError(
                "Multi-frame RoSAMDepth requires a verified previous frame"
            )
        ref = image if self.frames == "single" else previous
        names = [weather] * len(image)
        pair = (ref, image) if self.opt.maintain_temp else (image, ref)
        axis, delta = self.pose([self.pose_encoder(torch.cat(pair, 1), names)])
        pose = self.geometry.transformation_from_parameters(
            axis[:, 0], delta[:, 0], invert=self.opt.maintain_temp
        )[:, None]
        k2, k3 = K.clone(), K.clone()
        k2[:, :2] /= 4
        k3[:, :2] /= 8
        self.encoder.is_cuda = image.is_cuda
        features = self.encoder(
            image,
            ref[:, None],
            names,
            pose,
            k2,
            torch.inverse(k2),
            min_depth_bin=self.bins[0],
            max_depth_bin=self.bins[1],
            inv_poses=torch.inverse(pose),
            high_level_K=k3,
            high_lvel_invK=torch.inverse(k3),
        )[0]
        return self.depth(features)[0]["disp", 0]
