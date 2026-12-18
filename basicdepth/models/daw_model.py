import torch
from basicdepth.utils.registry import MODEL_REGISTRY
from .base_model import BaseModel, read_weights


@MODEL_REGISTRY.register_module(name="daw")
class DAWModel(BaseModel):
    # DA-W uses half-pixel interpolation in both infer_image and evaluate.py.
    align_corners = False

    def load(self, path):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        state = ckpt.get("model", ckpt)
        self.net.depth.load_state_dict(
            {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
        )
        style = ckpt.get("style_filter")
        if style is None:
            style = read_weights(self.cfg["style_weights"])
        self.net.style.load_state_dict(
            {(k[7:] if k.startswith("module.") else k): v for k, v in style.items()}
        )

    def prepare(self, bgr, K=None, previous=None):
        return {"image": self.net.depth.image2tensor(bgr, self.net.input_size)[0][0]}
