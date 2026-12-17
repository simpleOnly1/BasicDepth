"""Common RNW test loop. Cache raw disparities and export unaligned depth."""

import numpy as np
import torch
from torch.nn.functional import interpolate

from models.disp_net import load
from models.utils import as_depth
from utils import save_prediction
from utils.paths import PROJECT, TEST
from utils.records import sha, start, write


def predict_disp(net, image):
    tensor, shape = net.image2tensor(image, net.input_size)
    outputs = net({("color_aug", 0, 0): tensor})
    disp = outputs[("disp", 0, 0)]
    return (
        interpolate(disp, shape, mode="bilinear", align_corners=True)[0, 0]
        .cpu()
        .numpy()
    )


@torch.inference_mode()
def predict(cfg, dataset, key, visualization=False):
    model_dir = TEST / cfg.get("head_sha", "dav2")
    cache = (model_dir / "cache") / key
    indices = range(len(dataset))
    start(cfg, dataset, cache, indices)
    out = model_dir / key
    out.mkdir(parents=True, exist_ok=True)
    if visualization:
        (out / "visualization").mkdir(exist_ok=True)
    tmp = out / "partial.npy"
    predictions = np.lib.format.open_memmap(
        tmp, mode="w+", dtype="float32", shape=(len(dataset), *dataset.wh[::-1])
    )
    net = None
    for i in indices:
        path = cache / f"{i:04}.npy"
        if path.exists():
            disp = np.load(path)
        else:
            if net is None:
                net = load(cfg)
            disp = predict_disp(net, dataset.image(i))
            if not np.isfinite(disp).all() or disp.max() <= 0:
                raise ValueError(i)
            np.save(cache / "partial.npy", disp, allow_pickle=False)
            (cache / "partial.npy").replace(path)

        predictions[i] = as_depth(disp)
        if visualization:
            save_prediction(
                dataset.image(i),
                disp,
                out / "visualization" / f"{dataset.ids[i]}_vis.png",
            )
    del predictions
    (out / "metrics.json").unlink(missing_ok=True)
    tmp.replace(out / "predictions.npy")
    write(
        out / "source.json",
        dict(
            split_sha=sha(dataset.path),
            cache=str(cache.relative_to(PROJECT)),
            manifest=sha(cache / "manifest.json"),
        ),
    )
    print(key, len(dataset), out / "predictions.npy")
