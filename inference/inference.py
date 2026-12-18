"""Predict a relative disparity map for a single image."""

import argparse
from pathlib import Path
import cv2
import numpy as np
from basicdepth.models import build_model
from basicdepth.utils import save_prediction
from basicdepth.utils.paths import TEST
from basicdepth.utils.options import read_options, resolve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("-opt", default="options/test/dav2/nuscenes.yaml")
    parser.add_argument("--weights")
    parser.add_argument("--head")
    parser.add_argument("--weather", choices=["day", "night"])
    parser.add_argument(
        "--intrinsic", help="Camera matrix .npy in the input image coordinates"
    )
    parser.add_argument("--previous", help="Previous image for the multi-frame option")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    cfg = resolve(
        read_options(
            args.opt, weather=args.weather, weights=args.weights, head=args.head
        )
    )
    image = cv2.imread(str(args.image))
    if image is None:
        parser.error(f"Cannot read {args.image}")
    K = np.load(args.intrinsic) if args.intrinsic else None
    previous = cv2.imread(args.previous) if args.previous else None
    disparity = build_model(cfg).predict(image, K, previous)
    out = args.out or TEST / "images" / cfg.get("head_sha", cfg["model"]["name"])
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{args.image.stem}_disp.npy", disparity, allow_pickle=False)
    save_prediction(image, disparity, out / f"{args.image.stem}_vis.png", **cfg["visualization"])
    print(out)


if __name__ == "__main__":
    main()
