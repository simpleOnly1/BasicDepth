"""Shared configuration and RNW prediction options."""

import json
import os
from pathlib import Path


def load_config(base=None):
    root = Path(__file__).resolve().parents[1]
    path = root / (base or os.environ.get("BASICDEPTH_CONFIG", "configs/base.json"))
    cfg = json.loads(path.read_text())
    cfg.setdefault("model", {"name": "dav2"})
    return cfg


def load_options(args, dataset):
    """Load RNW's positional config name and checkpoint."""
    import yaml

    path = Path("configs") / (args.config + ".yaml")
    option = yaml.safe_load(path.read_text())
    cfg = load_config()
    spec = option["dataset"]
    key = {"nuscenes": "ns", "robotcar": "rc"}[dataset]
    if spec["type"] != dataset or [spec["width"], spec["height"]] != cfg[key]["wh"]:
        raise ValueError(f"Dataset or resolution mismatch in {path}")
    cfg["model"] = option["model"]
    if args.checkpoint and Path(args.checkpoint).suffix == ".ckpt":
        from utils.records import sha

        cfg["head_checkpoint"] = args.checkpoint
        cfg["head_sha"] = sha(args.checkpoint)
    elif args.checkpoint:
        cfg["weights"] = args.checkpoint
    return cfg
