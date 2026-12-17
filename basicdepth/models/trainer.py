"""Frozen reference and trainable prediction head shared by the Lightning recipes."""

from copy import deepcopy
import pytorch_lightning as pl
import torch
from basicdepth.data.windows import frame_pairs, prepare_window
from basicdepth.losses import build_loss
from . import build_model


class DepthTrainer(pl.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.pairs = frame_pairs(
            cfg["frame_ids"], cfg["network"].get("frames") == "multi"
        )
        self.lr = cfg["learning_rate"]
        self.base_sha = cfg["base_sha"]
        self.adapter = build_model(cfg)
        self.net = self.adapter.net.requires_grad_(False)
        self.head = deepcopy(self.net.get_submodule(self.net.head)).requires_grad_(True)
        self.loss_fn = build_loss(cfg["loss"])

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        self.adapter.device = device
        return prepare_window(self.adapter, batch, self.pairs)

    def forward(self, batch):
        # Swap only the prediction head during the student call. Frozen weights stay shared.
        weights = {
            self.net.head + "." + key: value
            for key, value in self.head.named_parameters()
        }
        raw = torch.func.functional_call(
            self.net, weights, (), self.adapter.inputs(batch)
        )
        return self.adapter.disparity(raw)

    def shared_step(self, batch, stage):
        self.net.eval()
        with torch.no_grad():
            target = self.adapter.disparity(self.net(**self.adapter.inputs(batch)))
        flip = {k: v.flip(-1) for k, v in batch.items() if k != "K"}
        if "K" in batch:
            flip["K"] = batch["K"].clone()
            flip["K"][:, 0, 2] = batch["image"].shape[-1] - 1 - batch["K"][:, 0, 2]
        loss = self.loss_fn(self(flip).flip(-1), target)
        if not torch.isfinite(loss):
            raise FloatingPointError(stage)
        self.log(
            stage + "_loss",
            loss,
            on_step=stage == "train",
            on_epoch=True,
            batch_size=len(target),
            prog_bar=True,
            sync_dist=True,
        )
        return loss

    def training_step(self, batch, batch_idx):
        return self.shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self.shared_step(batch, "val")

    def configure_optimizers(self):
        return torch.optim.Adam(self.head.parameters(), lr=self.lr)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["base_sha"] = self.base_sha
        checkpoint["state_dict"] = {
            k: v for k, v in checkpoint["state_dict"].items() if k.startswith("head.")
        }

    def on_load_checkpoint(self, checkpoint):
        if checkpoint["base_sha"] != self.base_sha:
            raise ValueError("Base checkpoint mismatch")
        checkpoint["state_dict"].update(
            {k: v for k, v in self.state_dict().items() if not k.startswith("head.")}
        )
