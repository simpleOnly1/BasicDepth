"""Train a DAV2 prediction head using PyTorch Lightning."""

import argparse
import hashlib
from pathlib import Path

import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader, DistributedSampler

from datasets import build_dataset
from trainer import DepthTrainer
from utils.config import load_config
from utils.paths import TRAIN
from utils.records import sha, start


def split_signature(data):
    """Include context frames, scene boundaries, order and calibration."""
    digest = hashlib.sha256()
    ids = set()
    for files, K in data.chunks:
        digest.update(K.tobytes())
        for path in files:
            digest.update((str(path.relative_to(data.root)) + "\n").encode())
            ids.add(path.stem)
    return ids, digest.hexdigest()


def train():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument("--dataset", choices=["ns", "rc"])
    parser.add_argument(
        "--name", required=True, help="run directory name under runs/train"
    )
    parser.add_argument("--resume", action="store_true", help="continue from last.ckpt")
    parser.add_argument(
        "--epochs", type=int, help="total epochs, including completed epochs"
    )
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.name in ("", ".."):
        parser.error("Use a single directory name")
    cfg = load_config()
    cfg.update(yaml.safe_load(args.config.read_text()))
    if args.dataset:
        cfg["dataset"] = args.dataset
    epochs = cfg.pop("epochs")
    if args.epochs is not None:
        epochs = args.epochs
    if epochs < 1:
        parser.error("epochs must be positive")
    out = TRAIN / args.name
    last = out / "last.ckpt"
    if args.resume and not last.is_file():
        parser.error(f"Missing {last}")
    if not args.resume and out.exists():
        parser.error("Choose another name or use --resume")

    pl.seed_everything(cfg["seed"], workers=True)
    dataset, weather = cfg["dataset"], cfg["weather"]
    data = build_dataset(cfg, dataset, weather, train=True)
    test = set(build_dataset(cfg, dataset, weather).ids)
    train_ids, cfg["frames_sha"] = split_signature(data)
    if train_ids & test:
        raise ValueError("Train and test overlap")
    opts = dict(batch_size=cfg["batch_size"], num_workers=cfg["workers"])
    val_loader = None
    if cfg["validation_split"]:
        val = build_dataset(
            dict(cfg, augment=False),
            dataset,
            weather,
            train=True,
            split_file=cfg["validation_split"],
        )
        val_ids, cfg["validation_frames_sha"] = split_signature(val)
        if val_ids & (train_ids | test):
            raise ValueError("Validation overlaps train or test")
        cfg["validation_sha"] = sha(val.path)
        val_loader = DataLoader(val, **opts)
    start(cfg, data, out, range(len(data)))
    module = DepthTrainer(cfg)
    save = ModelCheckpoint(dirpath=out, save_last=True, save_top_k=0, every_n_epochs=1)
    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        max_epochs=epochs,
        callbacks=[save],
        logger=CSVLogger(str(out), name="logs"),
        log_every_n_steps=1,
        limit_val_batches=0 if val_loader is None else 1.0,
    )
    # Lightning calls set_epoch on this sampler, including after a restart.
    sampler = DistributedSampler(data, num_replicas=1, rank=0, seed=cfg["seed"])
    trainer.fit(
        module,
        DataLoader(data, sampler=sampler, **opts),
        val_loader,
        ckpt_path=str(last) if args.resume else None,
    )


if __name__ == "__main__":
    train()
