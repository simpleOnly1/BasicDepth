from basicdepth.utils.registry import ARCH_REGISTRY, discover

discover(__name__, __file__, "arch")


def build_network(options):
    return ARCH_REGISTRY.build(options)
