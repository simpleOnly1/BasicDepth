"""RobotCar sequence boundaries follow w2kun/RNW datasets/robot_car.py."""

import numpy as np
from basicdepth.data.transforms import CenterCrop, CenterCropWithIntrinsic
from basicdepth.utils import read_list_from_file
from .common import PROJECT, FrameSequence, load_intrinsic


class RobotCarSequence(FrameSequence):
    rc = True
    depth_suffix = "_depth.npy"

    def __init__(self, cfg, weather, *, train=False, split_file=None):
        spec = cfg["rc"]
        root = PROJECT / cfg["root"] / spec[weather]
        path = split_file or root / ("train_split.txt" if train else "test_split.txt")
        super().__init__(cfg, spec, root, path, train)
        self.crop = CenterCrop(1152, 640)
        self.crop_with_intrinsic = CenterCropWithIntrinsic(1152, 640)
        self.depth_dir = root / "depth"

    def read_chunks(self):
        K = None
        if self.train:
            K = np.eye(4, dtype=np.float32)
            K[:3, :3] = load_intrinsic(self.root)[:3, :3]
        chunk = []
        for stamp in read_list_from_file(self.path, 1):
            if stamp.startswith("-----"):
                if chunk:
                    yield chunk, K
                    chunk = []
                continue
            if not stamp.isdecimal():
                raise ValueError(f"Bad timestamp {stamp!r} in {self.path}")
            chunk.append(self.root / "rgb" / (stamp + ".png"))
        if chunk:
            yield chunk, K
