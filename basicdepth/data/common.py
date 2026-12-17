"""RNW roots. Resolve paths from the project even when launched inside evaluation/."""

from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torch.nn import functional as F
from basicdepth.data.transforms import (
    RandomHorizontalFlipWithIntrinsic,
    ResizeWithIntrinsic,
)
from basicdepth.utils import read_list_from_file
from basicdepth.utils.config import load_config

PROJECT = Path(__file__).resolve().parents[2]
_cfg = load_config()
_root = PROJECT / _cfg["root"]
_ns = _root / _cfg["ns"]["path"]
NUSCENES_ROOT = dict(
    sequence=_ns / "sequences",
    split=_ns / "splits",
    test_color=_ns / "test/color",
    test_gt=_ns / "test/gt",
)
ROBOTCAR_ROOT = {light: _root / _cfg["rc"][light] for light in ("day", "night")}


def load_intrinsic(folder):
    K = np.load(folder / "intrinsic.npy").astype(np.float32)
    if (
        K.shape not in ((3, 3), (4, 4))
        or not np.isfinite(K).all()
        or min(K[0, 0], K[1, 1]) <= 0
    ):
        raise ValueError(f"Invalid intrinsics in {folder}")
    return K


def read_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    return image


class FrameSequence(Dataset):
    """Shared RNW make_sequence and pack_data logic. See LICENSE.RNW."""

    crop_with_intrinsic = None

    def __init__(self, cfg, spec, root, path, train):
        self.cap, self.wh = spec["cap"], tuple(spec["wh"])
        self.root, self.path, self.train = root, Path(path), train
        self.frame_ids = tuple(cfg.get("frame_ids", [0])) if train else (0,)
        if (
            0 not in self.frame_ids
            or any(type(i) is not int for i in self.frame_ids)
            or len(set(self.frame_ids)) != len(self.frame_ids)
        ):
            raise ValueError("frame_ids must be distinct integer offsets including 0")
        self.num_out_scales = cfg.get("num_out_scales", 1) if train else 1
        if not 1 <= self.num_out_scales <= min(self.wh).bit_length():
            raise ValueError("Invalid num_out_scales")
        self.flip = (
            RandomHorizontalFlipWithIntrinsic(0.5)
            if train and cfg.get("augment")
            else None
        )
        self.resize = ResizeWithIntrinsic(*self.wh)
        self.chunks = list(self.read_chunks())
        self.samples = self.make_sequence()
        if not self.samples:
            raise ValueError(f"No valid windows in {self.path}")
        self.files = [self.chunks[c][0][i] for c, i in self.samples]
        self.ids = [f.stem for f in self.files]
        if len(set(self.ids)) != len(self.ids):
            raise ValueError(f"Duplicate frame IDs in {self.path}")

    def read_chunks(self):
        raise NotImplementedError

    def make_sequence(self):
        # Only centers whose complete context fits inside one uninterrupted chunk.
        left, right = -min(self.frame_ids), max(self.frame_ids)
        return [
            (c, i)
            for c, (files, _) in enumerate(self.chunks)
            for i in range(left, len(files) - right)
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        if not self.train:
            return torch.from_numpy(self.image(index))
        chunk, center = self.samples[index]
        files, K = self.chunks[chunk]
        images = [read_image(files[center + offset]) for offset in self.frame_ids]
        if any(im.shape != images[0].shape for im in images):
            raise ValueError(f"Inconsistent frame sizes near {files[center]}")
        if self.crop_with_intrinsic:
            K, images = self.crop_with_intrinsic(K, *images, unpack=False)
        K, images = self.resize(K, *images)
        if self.flip:
            K, images = self.flip(K, *images, unpack=False)
        return self.pack_data(dict(zip(self.frame_ids, images)), K)

    def pack_data(self, colors, intrinsic):
        # RNW uses OpenCV BGR in [0, 1]. Each adapter handles its own color convention.
        out = {}
        h, w = colors[0].shape[:2]
        tensors = {
            i: torch.from_numpy(im).permute(2, 0, 1).float().div_(255)
            for i, im in colors.items()
        }
        for s in range(self.num_out_scales):
            rh, rw = h // 2**s, w // 2**s
            K = torch.from_numpy(intrinsic.copy())
            if s:
                K[0] = K[0] * rw / w
                K[1] = K[1] * rh / h
            out["K", s] = K
            out["inv_K", s] = torch.inverse(K)
            for fi, color in tensors.items():
                if s:
                    color = F.interpolate(color[None], (rh, rw), mode="area")[0]
                out["color", fi, s] = out["color_aug", fi, s] = color
        return out

    def crop(self, array):
        return array

    def image(self, i):
        return cv2.resize(
            self.crop(read_image(self.files[i])),
            self.wh,
            interpolation=cv2.INTER_LINEAR,
        )

    def gt(self, i, raw=False):
        if self.train:
            raise ValueError("Depth labels are only used for testing")
        depth = np.load(self.depth_dir / (self.ids[i] + self.depth_suffix))
        return depth if raw else self.crop(depth)
