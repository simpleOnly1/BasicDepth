from basicdepth.utils.registry import MODEL_REGISTRY
from . import (
    dav2_model,
    daw_model,
    rnw_model,
    steps_model,
    md4all_model,
    acdepth_model,
    rosamdepth_model,
)


def build_model(cfg):
    return MODEL_REGISTRY.get(cfg["model"]["name"])(cfg)
