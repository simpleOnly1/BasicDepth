"""Re-score a full split from a raw disparity cache or exported depth maps."""

import argparse
import json
from pathlib import Path

import numpy as np

from basicdepth.data import build_dataset
from basicdepth.metrics import get_metric, mean, score
from basicdepth.utils.config import load_config
from basicdepth.utils.options import test_defaults
from basicdepth.utils.records import sha, write


def evaluate(folder, dataset, metric=None):
    name = metric or test_defaults()["metric"]
    measure = get_metric(name)
    source = folder / "source.json"
    info = json.loads(source.read_text()) if source.exists() else {}
    split_sha = sha(dataset.path)
    if info and info["split_sha"] != split_sha:
        raise ValueError("Prediction split mismatch")

    # Prefer the exact model output. Exported depths floor disparities at 1e-6.
    cache = folder
    if "manifest" in info:
        sibling = folder.parent / "cache" / folder.name
        if (sibling / "manifest.json").is_file():
            if sha(sibling / "manifest.json") != info["manifest"]:
                raise ValueError("Cache manifest mismatch")
            cache = sibling
    manifest = cache / "manifest.json"
    if manifest.is_file():
        run = json.loads(manifest.read_text())
        if run["split_sha"] != split_sha or run["indices"] != list(range(len(dataset))):
            raise ValueError("Expected a complete cache in split order")
        rows = []
        for i in range(len(dataset)):
            disp = np.load(cache / f"{i:04}.npy")
            rows.append(measure(disp, dataset.gt(i), dataset.cap))
        return mean(rows)

    predictions = np.load(folder / "predictions.npy", mmap_mode="r")
    if len(predictions) != len(dataset):
        raise ValueError("Expected predictions for the complete split")
    rows = []
    for i, depth in enumerate(predictions):
        if not np.isfinite(depth).all() or np.any(depth <= 0):
            raise ValueError(f"Invalid exported depth at index {i}")
        gt = dataset.gt(i)
        if name == "rnw":
            rows.append(score(depth, gt, dataset.cap))
        else:
            rows.append(measure(1.0 / depth, gt, dataset.cap))
    return mean(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--dataset", choices=["ns", "rc"], required=True)
    parser.add_argument("--weather", choices=["day", "night"], default="night")
    parser.add_argument("--metric", choices=["scale_shift", "rnw"],
                        default=test_defaults()["metric"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    ds = build_dataset(load_config(), args.dataset, args.weather)
    metrics = evaluate(args.folder, ds, args.metric)
    if args.output:
        if args.output.name == "metrics.json" and (args.output.parent / "source.json").exists():
            parser.error("Use a separate filename to preserve the original run metadata")
        args.output.parent.mkdir(exist_ok=True, parents=True)
        write(args.output, metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
