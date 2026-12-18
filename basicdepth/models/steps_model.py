import cv2
import torch
from basicdepth.data.common import read_image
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

    @torch.inference_mode()
    def predict_sample(self, dataset, index, K=None, previous=None):
        # STEPS converts uint8 to gray before interpolation. Reversing these
        # operations changes the illumination input by up to a quantization step.
        raw = read_image(dataset.files[index])
        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)

        def view(image):
            return (
                tensor(
                    cv2.resize(dataset.crop(image), dataset.wh).reshape(
                        *dataset.wh[::-1], -1
                    )
                )[None]
                .contiguous()
                .to(self.device)
            )

        return self.disparity(self.net(view(raw), view(gray)))[0, 0].cpu().numpy()
