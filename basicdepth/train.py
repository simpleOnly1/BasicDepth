"""Fine-tune a depth prediction head using PyTorch Lightning."""

import argparse
import hashlib
from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader

from basicdepth.data import build_dataset
from basicdepth.models.trainer import DepthTrainer
from basicdepth.utils.options import read_options, resolve
from basicdepth.utils.devices import configure_devices
from basicdepth.utils.paths import TRAIN
from basicdepth.utils.records import sha, start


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
    parser.add_argument("-opt", type=Path, required=True)
    parser.add_argument("--weights")
    parser.add_argument("--weather", choices=["night", "day"])
    parser.add_argument("--limit-batches", type=int)
    parser.add_argument(
        "--name", required=True, help="run directory name under runs/train"
    )
    parser.add_argument("--resume", action="store_true", help="continue from last.ckpt")
    parser.add_argument(
        "--epochs", type=int, help="total epochs, including completed epochs"
    )
    parser.add_argument(
        "--devices", help="auto, cpu, all, or visible GPU IDs such as 0,2"
    )
    parser.add_argument("--frame-ids", nargs="+", type=int)
    args = parser.parse_args()
    if args.limit_batches is not None and args.limit_batches < 1:
        parser.error("--limit-batches must be positive")
    if Path(args.name).name != args.name or args.name in ("", ".."):
        parser.error("Use a single directory name")
    cfg = resolve(
        read_options(
            args.opt, training=True, weights=args.weights, weather=args.weather
        )
    )
    accelerator, devices, rank, world = configure_devices(
        args.devices or cfg.get("devices", "auto"), "basicdepth.train"
    )
    cfg.update(devices=devices, accelerator=accelerator, world_size=world)
    if args.frame_ids:
        cfg["frame_ids"] = args.frame_ids
    cfg["limit_batches"] = args.limit_batches
    if cfg["network"].get("frames") == "multi" and -1 not in cfg["frame_ids"]:
        raise ValueError("Multi-frame training requires offset -1")
    epochs = cfg.pop("epochs")
    if args.epochs is not None:
        epochs = args.epochs
    if epochs < 1:
        parser.error("epochs must be positive")
    out = TRAIN / args.name
    last = out / "last.ckpt"
    if args.resume and not last.is_file():
        parser.error(f"Missing {last}")
    if rank == 0 and not args.resume and out.exists():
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
    if rank == 0:
        start(cfg, data, out, range(len(data)))
    module = DepthTrainer(cfg)
    save = ModelCheckpoint(dirpath=out, save_last=True, save_top_k=0, every_n_epochs=1)
    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=devices,
        strategy="ddp" if world > 1 else "auto",
        use_distributed_sampler=True,
        max_epochs=epochs,
        limit_train_batches=args.limit_batches or 1.0,
        callbacks=[save],
        logger=CSVLogger(str(out), name="logs"),
        log_every_n_steps=1,
        limit_val_batches=0 if val_loader is None else 1.0,
    )
    trainer.fit(
        module,
        DataLoader(data, shuffle=True, **opts),
        val_loader,
        ckpt_path=str(last) if args.resume else None,
    )


if __name__ == "__main__":
    train()
