from basicdepth.utils.registry import MODEL_REGISTRY
from .base_model import BaseModel


@MODEL_REGISTRY.register_module(name="dav2")
class DAV2Model(BaseModel):
    def prepare(self, bgr, K=None, previous=None):
        return {"image": self.net.image2tensor(bgr, self.net.input_size)[0][0]}
