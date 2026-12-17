"""Project defaults with optional machine-local overrides."""

import json
import os
from .paths import PROJECT


def load_config(base=None):
    local = PROJECT / "options/base.local.json"
    default = local if local.is_file() else PROJECT / "options/base.json"
    path = PROJECT / (base or os.environ.get("BASICDEPTH_CONFIG", default))
    cfg = json.loads(path.read_text())
    cfg.setdefault("model", {"name": "dav2"})
    return cfg
