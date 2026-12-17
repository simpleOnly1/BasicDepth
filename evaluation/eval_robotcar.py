import argparse
import json
import os
import os.path as osp
import sys

import cv2
import numpy as np

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

from tqdm import trange, tqdm
from ui import PyTable
from utils import read_list_from_file
from transforms import CenterCrop
from datasets import ROBOTCAR_ROOT


# target size
_TARGET_SIZE = (1152, 640)


def compute_metrics(pred, gt):
    thresh = np.maximum((gt / pred), (pred / gt))
    a1 = (thresh < 1.25).mean()
    a2 = (thresh < 1.25**2).mean()
    a3 = (thresh < 1.25**3).mean()

    rmse = (gt - pred) ** 2
    rmse = np.sqrt(rmse.mean())
    rmse_log = (np.log(gt) - np.log(pred)) ** 2
    rmse_log = np.sqrt(rmse_log.mean())

    abs_rel = np.mean(np.abs(gt - pred) / gt)
    sq_rel = np.mean(((gt - pred) ** 2) / gt)

    result = {
        "abs_rel": abs_rel,
        "sq_rel": sq_rel,
        "rmse": rmse,
        "rmse_log": rmse_log,
        "a1": a1,
        "a2": a2,
        "a3": a3,
    }
    return result


def read_gt(dn, fs):
    """
    Read ground truth from given directory
    :param dn: directory name
    :param fs: files
    :return:
    """
    result = []
    for f in fs:
        result.append(np.load(os.path.join(dn, "{}_depth.npy".format(f))))
    return result


def print_table(title, data, str_format):
    table = PyTable(list(data.keys()), title)
    table.add_item({k: str_format.format(v) for k, v in data.items()})
    table.print_table()


def evaluate():
    # check length
    pred_len, gt_len = len(pred_depth), len(gt_depth)
    assert pred_len == gt_len, "The length of predictions must be same as ground truth."
    # store result
    errors = {
        "abs_rel": [],
        "sq_rel": [],
        "rmse": [],
        "rmse_log": [],
        "a1": [],
        "a2": [],
        "a3": [],
    }
    # transform
    crop = CenterCrop(*_TARGET_SIZE)
    # compute loss
    for i in trange(gt_len):
        # get item
        pred, gt = pred_depth[i], gt_depth[i]
        gt = crop(gt, inplace=False)
        mask = (gt > args.min_depth) & (gt < args.max_depth)
        # resize
        gt_h, gt_w = gt.shape
        pred = cv2.resize(pred, (gt_w, gt_h), interpolation=cv2.INTER_NEAREST)
        # get values
        pred_vals, gt_vals = pred[mask], gt[mask]
        if gt_vals.size <= 0:
            raise ValueError("The size of ground truth is zero.")
        # compute scale
        scale = np.median(gt_vals) / np.median(pred_vals)
        pred_vals *= scale
        pred_vals = np.clip(pred_vals, args.min_depth, args.max_depth)
        # compute error
        error = compute_metrics(pred_vals, gt_vals)
        # add
        for k in errors:
            errors[k].append(error[k])
    # compute mean
    errors = {k: np.mean(v).item() for k, v in errors.items()}
    # done
    tqdm.write("Done.")
    # output
    print_table("Evaluation Result", errors, "{:.4f}")
    # save result
    file_name = args.output_file_name
    if file_name is not None:
        out_dir = osp.dirname(file_name)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(file_name, "w") as fo:
            json.dump(errors, fo)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "data_root",
        type=str,
        help="Root directory of dataset.",
        choices=["day", "night"],
    )
    parser.add_argument(
        "--pred_dir", type=str, default=None, help="Directory where predictions stored."
    )
    parser.add_argument(
        "--max_depth", type=float, default=40.0, help="Maximum depth value."
    )
    parser.add_argument(
        "--min_depth", type=float, default=1e-5, help="Minimum depth value."
    )
    parser.add_argument(
        "--output_file_name",
        type=str,
        default=None,
        help="File path for saving result.",
    )

    from pathlib import Path
    from utils.paths import TEST

    opts = parser.parse_args()
    if opts.pred_dir is None:
        opts.pred_dir = str(TEST / "dav2" / ("rc_" + opts.data_root))
    if (
        TEST in Path(opts.pred_dir).resolve().parents
        and opts.output_file_name is None
        and opts.min_depth == 1e-5
        and opts.max_depth == 40.0
    ):
        opts.output_file_name = osp.join(opts.pred_dir, "metrics.json")
    return opts


if __name__ == "__main__":
    from datasets import RobotCarSequence
    from utils.config import load_config
    from utils.records import sha

    args = parse_args()
    dataset = RobotCarSequence(load_config(), args.data_root)
    source = osp.join(args.pred_dir, "source.json")
    if osp.exists(source):
        with open(source) as stream:
            if json.load(stream)["split_sha"] != sha(dataset.path):
                raise ValueError("Predictions belong to a different split")
    gt_depth = read_gt(osp.join(dataset.root, "depth"), dataset.ids)
    pred_depth = np.load(osp.join(args.pred_dir, "predictions.npy"), mmap_mode="r")
    evaluate()
