import cv2
import torch
from basicdepth.utils.registry import MODEL_REGISTRY
from .base_model import BaseModel, read_weights, tensor


@MODEL_REGISTRY.register_module(name="rosamdepth")
class RoSAMDepthModel(BaseModel):
    def load(self, path):
        for part in ("encoder", "depth", "pose_encoder", "pose"):
            state = read_weights(path / (part + ".pth"))
            if part == "encoder":
                # Fixed pixel grids are regenerated from the image shape.
                # The released auxiliary matching branches never feed the depth head.
                for prefix in (
                    "backprojector.",
                    "backprojector_high_level.",
                    "prematching_conv.",
                ):
                    state = {k: v for k, v in state.items() if not k.startswith(prefix)}
                self.net.bins = tuple(
                    float(state.pop(k, default))
                    for k, default in zip(
                        ("min_depth_bin", "max_depth_bin"), self.net.bins
                    )
                )
                for k, v in (
                    ("width", self.net.width),
                    ("height", self.net.height),
                ):
                    if int(state.pop(k, v)) != v:
                        raise ValueError(
                            "RoSAMDepth checkpoint and camera resolution differ"
                        )
            getattr(self.net, part).load_state_dict(state)

    def prepare(self, bgr, K=None, previous=None):
        if K is None:
            raise ValueError("Provide intrinsics for the actual input view")
        w, h = self.net.width, self.net.height
        camera = torch.eye(4)
        camera[:3, :3] = torch.as_tensor(K)[:3, :3]
        camera[0] *= w / bgr.shape[1]
        camera[1] *= h / bgr.shape[0]

        def resize(im):
            return tensor(cv2.resize(im, (w, h))[:, :, ::-1])

        fields = {"image": resize(bgr), "K": camera}
        if self.net.frames == "multi":
            if previous is None or previous.shape != bgr.shape:
                raise ValueError(
                    "Expected a calibrated previous image with matching dimensions"
                )
            fields["previous"] = resize(previous)
        return fields

    def inputs(self, batch):
        return dict(batch, weather=self.cfg["weather"])
