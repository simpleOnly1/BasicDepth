"""RNW robotcar prediction entry point for DAV2."""

import argparse

from datasets import RobotCarSequence
from utils.config import load_options
from utils.inference import predict


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root_dir", choices=["day", "night"])
    parser.add_argument("config", nargs="?", default="dav2_rc")
    parser.add_argument("checkpoint", nargs="?")
    parser.add_argument("--visualization", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = load_options(args, "robotcar")
    dataset = RobotCarSequence(cfg, args.root_dir)
    predict(cfg, dataset, "rc_" + args.root_dir, args.visualization)
