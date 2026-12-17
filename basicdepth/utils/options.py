"""Resolve a model option file without importing optional networks at startup."""

import hashlib
import os
from pathlib import Path
import sys
import yaml
from .config import load_config
from .paths import PROJECT
from .records import sha


def read_options(path, *, training=False, weather=None, weights=None, head=None):
    spec = yaml.safe_load(Path(path).read_text())
    cfg = load_config()
    if training:
        cfg.update(
            yaml.safe_load((PROJECT / "options/train/defaults.yaml").read_text())
        )
    if "base" in spec:
        cfg.update(yaml.safe_load((Path(path).parent / spec.pop("base")).read_text()))
    cfg.update(spec)
    # YAML assets are checkout-relative unless a local configuration shares them.
    assets = (PROJECT / cfg.get("asset_root", ".")).resolve()
    for key in ("weights", "style_weights", "camera_manifest"):
        if key in cfg and cfg[key]:
            cfg[key] = str(assets / cfg[key])
    if weather:
        cfg["weather"] = weather
    if weights:
        cfg["weights"] = str(weights)
    if head:
        cfg["head_checkpoint"] = str(head)
    return cfg


def resolve(cfg):
    name = cfg["model"]["name"]
    if name == "rosamdepth":
        assets = PROJECT / cfg.get("asset_root", ".")
        folder = (
            Path(os.environ.get("BASICDEPTH_EXTERNAL", assets / "external"))
            / "RoSAMDepth"
        )
        if not folder.is_dir():
            raise FileNotFoundError(
                f"{folder} missing. See THIRD_PARTY.md for the required checkout."
            )
        sys.path.insert(0, str(folder.resolve()))
    path = Path(cfg["weights"])
    if name == "rosamdepth":
        paths = [
            path / (part + ".pth")
            for part in ("encoder", "depth", "pose_encoder", "pose")
        ]
    else:
        paths = [path]
    if (
        name == "daw"
        and cfg.get("style_weights")
        and Path(cfg["style_weights"]).is_file()
    ):
        paths.append(Path(cfg["style_weights"]))
    hashes = [sha(p) for p in paths]
    if name == "dav2" and hashes[0] != cfg["sha256"]:
        raise ValueError("DAV2 weight hash mismatch")
    cfg["base_sha"] = (
        hashes[0]
        if len(hashes) == 1
        else hashlib.sha256("".join(hashes).encode()).hexdigest()
    )
    if cfg.get("head_checkpoint"):
        cfg["head_sha"] = sha(cfg["head_checkpoint"])
    return cfg
