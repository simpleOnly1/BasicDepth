"""RNW MODELS.build(name=..., option=...) on the installed MMEngine registry."""

from mmengine.registry import Registry


class ModelRegistry(Registry):
    def build(self, name, option):
        return super().build(dict(type=name, option=option))


MODELS = ModelRegistry("models")
