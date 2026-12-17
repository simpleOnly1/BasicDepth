"""Lightning md4all and ACDepth depth branch. Ignore teacher and pose parameters."""

from contextlib import contextmanager
import cv2
import torch
from basicdepth.utils.registry import MODEL_REGISTRY
from .base_model import BaseModel, read_weights, branch, tensor


class CfgNode(dict):
    """Inert container for legacy checkpoint metadata, without importing upstream config."""


CfgNode.__module__ = "config.config"


@contextmanager
def legacy_metadata():
    # 2.4 exposes the allowlist functions but not the newer context manager.
    api = torch.serialization
    if hasattr(api, "safe_globals"):
        with api.safe_globals([CfgNode, set]):
            yield
    else:
        saved = list(api.get_safe_globals())
        api.add_safe_globals([CfgNode, set])
        try:
            yield
        finally:
            api.clear_safe_globals()
            api.add_safe_globals(saved)


@MODEL_REGISTRY.register_module(name="md4all")
class MD4AllModel(BaseModel):
    def load(self, path):
        with legacy_metadata():
            state = read_weights(path)
        self.net.load_state_dict(branch(state, "depth_model.") or state)

    def prepare(self, bgr, K=None, previous=None):
        image = cv2.resize(
            bgr, tuple(self.cfg["input_wh"]), interpolation=cv2.INTER_LINEAR
        )
        mean, std = self.cfg["normalize"][self.cfg["weather"]]
        return {"image": (tensor(image[:, :, ::-1]) - mean) / std}
