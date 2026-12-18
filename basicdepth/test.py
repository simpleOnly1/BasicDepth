"""Run a model on one RNW split and report the seven RNW metrics."""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
import torch.distributed as dist
from basicdepth.utils.devices import configure_devices
from basicdepth.data import build_dataset
from basicdepth.data.common import read_image, load_intrinsic
from basicdepth.models import build_model
from basicdepth.models.utils import as_depth
from basicdepth.metrics import mean, get_metric
from basicdepth.utils import save_prediction
from basicdepth.utils.paths import TEST
from basicdepth.utils.options import read_options, resolve
from basicdepth.utils.records import sha, start, write


def camera_inputs(ds, cfg):
    if cfg["model"]["name"] != "rosamdepth":
        return lambda i: (None, None)
    if cfg["dataset"] == "rc":
        K = load_intrinsic(ds.root)
        im = read_image(ds.files[0])
        K[0, 2] -= (im.shape[1] - 1152) / 2
        K[1, 2] -= (im.shape[0] - 640) / 2
        K[0] *= ds.wh[0] / 1152
        K[1] *= ds.wh[1] / 640
        if cfg["network"]["frames"] == "single":
            return lambda i: (K, None)
    path = Path(cfg["camera_manifest"])
    if not path.is_file():
        raise FileNotFoundError(
            f"RoSAMDepth requires calibrated views. Missing {path}. See README.md#data. For a single image use --intrinsic with inference.inference."
        )
    manifest = json.loads(path.read_text())
    cfg["camera_sha"] = sha(path)

    def get(i):
        item = manifest[ds.ids[i]]
        prev = None
        if cfg["network"]["frames"] == "multi":
            prev = cv2.resize(
                ds.crop(read_image(path.parent / item["previous"])), ds.wh
            )
        return np.asarray(item["K"], dtype=np.float32), prev

    return get


def evaluate(cfg, limit=None, visualization=False):
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    key = cfg["dataset"] + "_" + cfg["weather"]
    name = cfg["model"]["name"]
    ds = build_dataset(cfg, cfg["dataset"], cfg["weather"])
    cameras = camera_inputs(ds, cfg)
    tag = cfg.get("head_sha", cfg.get("test_name", name))
    if name == "rosamdepth":
        tag += "_" + cfg["network"]["frames"]
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        tag += f"_first{limit}"
    tag = cfg.get("run_name", tag)
    ids = range(len(ds) if limit is None else min(len(ds), limit))
    metric = get_metric(cfg["metric"])
    model = build_model(cfg)
    # Preserve earlier results when an unnamed run changes code or devices.
    selected = [tag]
    if rank == 0:
        suffix = start(
            cfg,
            ds,
            TEST / tag / "cache" / key,
            ids,
            version_cache="run_name" not in cfg,
        )
        if suffix:
            selected[0] = f"{tag}_{suffix}"
            print(f"Existing cache differs. Writing to {selected[0]}", flush=True)
            start(cfg, ds, TEST / selected[0] / "cache" / key, ids)
    if world > 1:
        dist.broadcast_object_list(selected, src=0)
    out = TEST / selected[0] / key
    cache = TEST / selected[0] / "cache" / key
    out.mkdir(parents=True, exist_ok=True)
    if visualization:
        (out / "visualization").mkdir(exist_ok=True)
    for i in tqdm(ids[rank::world], disable=rank != 0):
        path = cache / f"{i:04}.npy"
        if path.is_file():
            disp = np.load(path)
        else:
            disp = model.predict_sample(ds, i, *cameras(i))
            if not np.isfinite(disp).all() or disp.min() < 0 or disp.max() <= 0:
                raise ValueError(f"Invalid disparity at {ds.ids[i]}")
            np.save(cache / f"partial_{rank}.npy", disp, allow_pickle=False)
            (cache / f"partial_{rank}.npy").replace(path)
        if visualization:
            save_prediction(
                ds.image(i), disp, out / "visualization" / f"{ds.ids[i]}.png",
                **cfg["visualization"],
            )
    if world > 1:
        dist.barrier()
    if rank:
        return
    # Aggregate once in split order. No sampler padding or duplicated frames.
    temp = out / "partial.npy"
    predictions = np.lib.format.open_memmap(
        temp, mode="w+", dtype="float32", shape=(len(ids), *ds.wh[::-1])
    )
    rows = []
    for i in ids:
        disp = np.load(cache / f"{i:04}.npy")
        predictions[i] = as_depth(disp)
        rows.append(metric(disp, ds.gt(i), ds.cap))
    del predictions
    temp.replace(out / "predictions.npy")
    result = mean(rows)
    write(out / "metrics.json", result)
    write(
        out / "source.json",
        dict(
            split_sha=sha(ds.path), manifest=sha(cache / "manifest.json"), n=len(ids),
            metric=cfg["metric"], cap=ds.cap,
        ),
    )
    print(out, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-opt", required=True)
    parser.add_argument("--weather", choices=["day", "night"])
    parser.add_argument("--metric", choices=["scale_shift", "rnw"])
    parser.add_argument("--weights")
    parser.add_argument("--head")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--visualization", action="store_true")
    parser.add_argument("--devices")
    parser.add_argument("--name", help="Optional separate run directory under results")
    args = parser.parse_args()
    cfg = resolve(
        read_options(
            args.opt, weather=args.weather, weights=args.weights, head=args.head
        )
    )
    if args.metric:
        cfg["metric"] = args.metric
    accelerator, devices, rank, world = configure_devices(
        args.devices or cfg.get("devices", "auto"), "basicdepth.test"
    )
    if args.name is not None:
        if Path(args.name).name != args.name or args.name in ("", ".."):
            parser.error("Use a single directory name")
        cfg["run_name"] = args.name
    cfg.update(devices=devices, accelerator=accelerator, world_size=world)
    if world > 1:
        dist.init_process_group("nccl" if accelerator == "gpu" else "gloo")
    try:
        evaluate(cfg, args.limit, args.visualization)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
