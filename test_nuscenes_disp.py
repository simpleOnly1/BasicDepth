"""RNW nuscenes prediction entry point for DAV2."""

import argparse

from datasets import nuScenesSequence
from utils.config import load_options
from utils.inference import predict


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weather", choices=["day", "night"])
    parser.add_argument("config", nargs="?", default="dav2_ns")
    parser.add_argument("checkpoint", nargs="?")
    parser.add_argument("--visualization", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = load_options(args, "nuscenes")
    dataset = nuScenesSequence(cfg, args.weather)
    predict(cfg, dataset, "ns_" + args.weather, args.visualization)
