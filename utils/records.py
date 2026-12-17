import hashlib
import json
import os
import random
import subprocess
import sys
from importlib.metadata import distributions
from pathlib import Path

import cv2
import numpy as np
import torch


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(2**22), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def start(cfg, split, out, indices):
    cv2.setNumThreads(1)
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    out.mkdir(parents=True, exist_ok=True)
    files = project_sources()
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    info = dict(
        config=cfg,
        split=str(split.path),
        split_sha=sha(split.path),
        indices=list(indices),
        sources={str(f): sha(f) for f in files},
        commit=git.stdout.strip() or None,
        env=os.environ.get("CONDA_DEFAULT_ENV"),
        python=sys.version,
        cuda=torch.version.cuda,
        packages={d.metadata["Name"]: d.version for d in distributions()},
        device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        out=str(out),
        command=sys.argv,
    )
    path = out / "manifest.json"
    if path.exists():
        old = json.loads(path.read_text())
        for k in ("sources", "config", "indices", "split_sha", "device", "packages"):
            if old[k] != info[k]:
                raise RuntimeError(f"{k} changed, choose a new run")
    else:
        write(path, info)


def project_sources():
    """Track code actually imported by this command, including the entry point."""
    root = Path(__file__).resolve().parents[1]
    files = set()
    for module in list(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if not filename or not str(filename).endswith(".py"):
            continue
        path = Path(filename)
        if not path.is_absolute():
            path = root / path
        if root in path.parents and path.is_file():
            files.add(path.relative_to(root))
    return sorted(files)
