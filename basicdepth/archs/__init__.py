from basicdepth.utils.registry import ARCH_REGISTRY
from . import dav2_arch, daw_arch, rnw_arch, steps_arch, md4all_arch, rosamdepth_arch


def build_network(options):
    return ARCH_REGISTRY.build(options)
