"""Predict relative disparity for one image without dataset metadata."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from models.disp_net import load
from utils import save_prediction
from utils.config import load_config
from utils.inference import predict_disp
from utils.paths import TEST


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--out", type=Path, default=TEST / "images")
    args = parser.parse_args()
    image = cv2.imread(str(args.image))
    if image is None:
        parser.error(f"Cannot read {args.image}")
    disparity = predict_disp(load(load_config()), image)
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / f"{args.image.stem}_disp.npy", disparity, allow_pickle=False)
    save_prediction(image, disparity, args.out / f"{args.image.stem}_vis.png")


if __name__ == "__main__":
    main()
