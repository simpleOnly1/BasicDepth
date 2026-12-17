"""Score exported depth maps in RNW split order, without loading a model."""

import argparse
import json
from pathlib import Path
import numpy as np
from basicdepth.data import build_dataset
from basicdepth.metrics import mean, score
from basicdepth.utils.config import load_config
from basicdepth.utils.records import sha, write


def evaluate(folder, dataset):
    path = folder / "source.json"
    if path.exists() and json.loads(path.read_text())["split_sha"] != sha(dataset.path):
        raise ValueError("Prediction split mismatch")
    predictions = np.load(folder / "predictions.npy", mmap_mode="r")
    if len(predictions) != len(dataset):
        raise ValueError("Expected predictions for the complete split")
    return mean(
        [score(pred, dataset.gt(i), dataset.cap) for i, pred in enumerate(predictions)]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--dataset", choices=["ns", "rc"], required=True)
    parser.add_argument("--weather", choices=["day", "night"], default="night")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    ds = build_dataset(load_config(), args.dataset, args.weather)
    metrics = evaluate(args.folder, ds)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        write(args.output, metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
