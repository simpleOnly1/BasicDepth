"""A model converts an RNW-view BGR image into positive relative inverse depth."""

from pathlib import Path
import numpy as np
import torch
from basicdepth.archs import build_network


def read_weights(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
    return {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}


def branch(state, prefix):
    return {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}


def tensor(image):
    return (
        torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float().div_(255)
    )


class BaseModel:
    align_corners = True

    def __init__(self, cfg):
        if cfg["dataset"] not in ("ns", "rc"):
            raise ValueError(cfg["dataset"])
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = build_network(cfg["network"])
        self.load(Path(cfg["weights"]))
        if cfg.get("head_checkpoint"):
            ckpt = torch.load(
                cfg["head_checkpoint"], map_location="cpu", weights_only=True
            )
            if ckpt["base_sha"] != cfg["base_sha"]:
                raise ValueError("Fine-tuned head belongs to a different base model")
            self.net.get_submodule(self.net.head).load_state_dict(
                branch(ckpt["state_dict"], "head.")
            )
        self.net.eval().to(self.device)

    def load(self, path):
        self.net.load_state_dict(read_weights(path))

    def prepare(self, bgr, K=None, previous=None):
        return {"image": tensor(bgr)}

    def batch(self, images, intrinsics=None, references=None):
        samples = [
            self.prepare(
                im,
                None if intrinsics is None else intrinsics[i],
                None if references is None else references[i],
            )
            for i, im in enumerate(images)
        ]
        return {
            key: torch.stack([x[key] for x in samples]).to(self.device)
            for key in samples[0]
        }

    def inputs(self, batch):
        return batch

    def disparity(self, raw):
        if raw.ndim == 3:
            raw = raw[:, None]
        if raw.ndim != 4 or raw.shape[1] != 1:
            raise ValueError(raw.shape)
        if "depth_range" in self.cfg:
            near, far = self.cfg["depth_range"]
            return 1 / far + (1 / near - 1 / far) * raw
        return raw

    def predict_sample(self, dataset, index, K=None, previous=None):
        return self.predict(dataset.image(index), K, previous)

    @torch.inference_mode()
    def predict(self, bgr, K=None, previous=None):
        x = self.batch([bgr], [K], [previous])
        raw = self.net(**self.inputs(x))
        disp = self.disparity(raw)
        if disp.shape[-2:] != bgr.shape[:2]:
            disp = torch.nn.functional.interpolate(
                disp, bgr.shape[:2], mode="bilinear", align_corners=self.align_corners
            )
        return disp[0, 0].cpu().numpy()
