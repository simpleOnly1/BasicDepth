from basicdepth.utils.registry import MODEL_REGISTRY, discover

discover(__name__, __file__, "model")


def build_model(cfg):
    return MODEL_REGISTRY.get(cfg["model"]["name"])(cfg)
