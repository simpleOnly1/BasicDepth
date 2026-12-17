"""RNW nuScenes sequences adapted to the local token-based scene lists."""

from basicdepth.utils import read_list_from_file
from .common import PROJECT, FrameSequence, load_intrinsic


class nuScenesSequence(FrameSequence):
    rc = False
    depth_suffix = ".npy"

    def __init__(self, cfg, weather, *, train=False, split_file=None):
        spec = cfg["ns"]
        root = PROJECT / cfg["root"] / spec["path"]
        mode = "train" if train else "test"
        path = split_file or root / "splits" / f"{weather}_{mode}_split.txt"
        super().__init__(cfg, spec, root, path, train)
        self.depth_dir = root / "test/gt"

    def read_chunks(self):
        tokens = read_list_from_file(self.path, 1)
        if not self.train:
            yield [self.root / "test/color" / (t + ".jpg") for t in tokens], None
            return
        for scene in tokens:
            folder = self.root / "sequences" / scene
            # Lexical sorting of opaque tokens destroys the supplied list order.
            names = read_list_from_file(folder / "file_list.txt", 1)
            yield [folder / name for name in names], load_intrinsic(folder)
