"""Project defaults with optional machine-local overrides."""

import json
import os
from .paths import PROJECT


def load_config(base=None):
    path = PROJECT / (base or os.environ.get("BASICDEPTH_CONFIG", "options/base.json"))
    cfg = json.loads(path.read_text())
    cfg.setdefault("model", {"name": "dav2"})
    return cfg
