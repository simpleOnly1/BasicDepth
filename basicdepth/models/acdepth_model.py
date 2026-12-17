"""ACDepth exposes features during training. Its released test branch shares md4all's depth path."""

from basicdepth.utils.registry import MODEL_REGISTRY
from .md4all_model import MD4AllModel

MODEL_REGISTRY.register_module(name="acdepth", module=MD4AllModel)
