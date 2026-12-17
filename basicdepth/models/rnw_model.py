from basicdepth.utils.registry import MODEL_REGISTRY
from .base_model import BaseModel, read_weights, branch


def generator(state):
    weights = branch(state, "G.") or state
    return {
        k: v
        for k, v in weights.items()
        if k.startswith(("DepthEncoder.", "DepthDecoder."))
    }


@MODEL_REGISTRY.register_module(name="rnw")
class RNWModel(BaseModel):
    def load(self, path):
        self.net.load_state_dict(generator(read_weights(path)))
