import cv2
from basicdepth.utils.registry import MODEL_REGISTRY
from .base_model import BaseModel, read_weights, branch, tensor
from .rnw_model import generator


@MODEL_REGISTRY.register_module(name="steps")
class STEPSModel(BaseModel):
    def load(self, path):
        state = read_weights(path)
        self.net.G.load_state_dict(generator(state))
        self.net.enhance.load_state_dict(
            branch(state, "S.enhance.") or branch(state, "enhance.")
        )

    def prepare(self, bgr, K=None, previous=None):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return {"image": tensor(bgr), "gray": tensor(gray[:, :, None])}
