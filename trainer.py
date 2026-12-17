"""Lightning trainer for DAV2 prediction-head fine-tuning."""

from copy import deepcopy

import pytorch_lightning as pl
import torch
from torch import nn
from torch.nn import functional as F

from models.disp_net import extract, load


class DepthTrainer(pl.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.lr = cfg["learning_rate"]
        self.base_sha = cfg["sha256"]
        self.net = load(cfg).requires_grad_(False)
        # Expose the feature map immediately before DAV2's last two convolutions.
        scratch = self.net.depth_head.scratch
        self.reference = scratch.output_conv2
        scratch.output_conv2 = nn.Identity()
        self.head = deepcopy(self.reference).requires_grad_(True)

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        # Keep BGR input on CPU until DAV2's official OpenCV preprocessing.
        colors = batch["color_aug", 0, 0].permute(0, 2, 3, 1)
        bgr = colors.mul(255).round().byte().contiguous()
        return torch.cat(
            [self.net.image2tensor(im.numpy(), self.net.input_size)[0] for im in bgr]
        ).to(device)

    @torch.no_grad()
    def features(self, x):
        self.net.eval()
        return self.net.depth_head(
            extract(self.net, x), x.size(-2) // 14, x.size(-1) // 14
        )

    def forward(self, x):
        return self.head(self.features(x))

    def shared_step(self, x, stage):
        target = self.reference(self.features(x))
        prediction = self(x.flip(-1)).flip(-1)
        # Frozen pseudo-target, not a ground truth depth measurement.
        loss = F.l1_loss(prediction, target)
        if not torch.isfinite(loss):
            raise FloatingPointError(stage)
        self.log(
            stage + "_loss",
            loss,
            on_step=stage == "train",
            on_epoch=True,
            batch_size=len(x),
            prog_bar=True,
        )
        return loss

    def training_step(self, batch, batch_idx):
        return self.shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self.shared_step(batch, "val")

    def configure_optimizers(self):
        return torch.optim.Adam(self.head.parameters(), lr=self.lr)

    def on_save_checkpoint(self, checkpoint):
        # Lightning keeps optimizer and loop state. Frozen tensors come from DAV2.
        checkpoint["base_sha"] = self.base_sha
        checkpoint["state_dict"] = {
            k: v for k, v in checkpoint["state_dict"].items() if k.startswith("head.")
        }

    def on_load_checkpoint(self, checkpoint):
        if checkpoint["base_sha"] != self.base_sha:
            raise ValueError("DAV2 checkpoint mismatch")
        state = checkpoint["state_dict"]
        state.update(
            {k: v for k, v in self.state_dict().items() if not k.startswith("head.")}
        )
