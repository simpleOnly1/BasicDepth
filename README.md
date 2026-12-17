# BasicDepth

A PyTorch framework for monocular relative depth estimation. Start with one image, train a prediction head with Lightning, or evaluate a dataset using the RNW protocol.

The first version supports **Depth Anything V2 ViT-L**, **nuScenes** and **Oxford RobotCar**. Training currently uses a single image per prediction. The dataset classes also expose temporal windows for new methods.

## Quick start

Run commands from the repository root in a fresh Python 3.10 environment.

```bash
git clone https://github.com/simpleOnly1/BasicDepth.git
cd BasicDepth
python -m pip install -r requirements.txt
mkdir -p weights
curl -fL https://huggingface.co/depth-anything/Depth-Anything-V2-Large/resolve/main/depth_anything_v2_vitl.pth \
  -o weights/depth_anything_v2_vitl.pth
python test_simple.py path/to/image.jpg
```

Check the [model terms](THIRD_PARTY.md) before downloading. The loader verifies the checkpoint against the SHA-256 digest in [configs/base.json](configs/base.json). CUDA is used when available. Set `CUDA_VISIBLE_DEVICES=""` to run on CPU.

Single-image inference writes a floating-point disparity map and a preview to `runs/test/images/`. Larger disparity generally indicates closer objects. These predictions have no absolute metric scale.

## Prepare a dataset

Use the preprocessed RNW-style layout. Raw SDK downloads require preprocessing. Only the dataset you select is needed. To keep paths local, copy `configs/base.json` to `configs/base.local.json`, edit `root` and `weights`, and export `BASICDEPTH_CONFIG=configs/base.local.json`.

```text
data/
├── nuScenes-Night/
│   ├── splits/{day,night}_{train,test}_split.txt
│   ├── sequences/<scene>/{file_list.txt,intrinsic.npy,*.jpg}
│   └── test/{color/<token>.jpg,gt/<token>.npy}
└── RobotCar-Night/
    └── <drive>/
        ├── train_split.txt
        ├── test_split.txt
        ├── intrinsic.npy
        ├── rgb/<timestamp>.png
        └── depth/<timestamp>_depth.npy
```

nuScenes training lists contain scene IDs. Each scene uses the order supplied in file_list.txt. RobotCar uses timestamps in the first column and dashed lines between segments. Temporal windows stay inside a single scene or segment. Check acquisition order before using a new dataset for temporal supervision.

## Train and resume

```bash
python train.py --config configs/train.yaml --dataset ns --name ns_head
python train.py --config configs/train.yaml --dataset ns --name ns_head --resume --epochs 2
```

The example trains the last two convolutions of the DAV2 head. It compares a flipped image prediction, mapped back to the original orientation, with a frozen prediction on the original image using L1 loss. This is a consistency objective. Evaluate depth accuracy independently with held-out ground truth.

- Choose `ns` or `rc` and one weather condition per run in [configs/train.yaml](configs/train.yaml).
- The loader returns BGR tensors keyed by ("color", frame, scale) and ("color_aug", frame, scale), with K and inv_K per scale. The DAV2 adapter handles RGB conversion and normalization. The trainer consumes frame 0 at scale 0.
- Validation is optional and requires a separate list in training format. The trainer checks for overlap with the test split and logs validation consistency loss.
- Each completed epoch saves `runs/train/<name>/last.ckpt`. It includes the trainable head, optimizer and loop state. Keep the original DAV2 weights for inference and resume. The epoch count is the total target.

## Predict and evaluate

```bash
python test_nuscenes_disp.py night --visualization
python evaluation/eval_nuscenes.py night
python test_robotcar_disp.py night
python evaluation/eval_robotcar.py night
```

Replace `night` with `day` for daytime data. Base-model results go to `runs/test/dav2/<dataset>_<weather>/`. The loader caches frame predictions separately. Each split directory holds predictions.npy, source.json and, after evaluation with the default depth bounds, metrics.json.

For a trained checkpoint, use the directory named after its SHA-256 digest.

```bash
ckpt=runs/train/ns_head/last.ckpt
python test_nuscenes_disp.py night dav2_ns "$ckpt"
digest=$(sha256sum "$ckpt" | cut -d' ' -f1)
python evaluation/eval_nuscenes.py night --pred_dir "runs/test/$digest/ns_night"
```

The evaluation input is reciprocal disparity before alignment. Evaluation uses nearest-neighbor resizing, a valid-depth mask, per-image median scaling and clipping. The upper limits are 60 m for nuScenes and 40 m for RobotCar. The lower limit is 0.00001 m. The scripts report Abs Rel, Sq Rel, RMSE, RMSE log and three threshold accuracies.

## Extend the framework

| Component | Starting point |
| --- | --- |
| New sequence format | [datasets/common.py](datasets/common.py) and [datasets/__init__.py](datasets/__init__.py) |
| Model registration and input conversion | [models/registry.py](models/registry.py) and [models/disp_net.py](models/disp_net.py) |
| Prediction representation | [models/utils.py](models/utils.py) and [utils/inference.py](utils/inference.py) |
| Training objective and parameter selection | [trainer.py](trainer.py) |
| Data loaders, logging and checkpoints | [train.py](train.py) |
| Evaluation protocols | [evaluation/](evaluation/) |

DAV2 is the only bundled backend. Adding a different architecture requires adapting preprocessing, checkpoint loading and the head-specific training code.

## Credits

The project follows [RNW](https://github.com/w2kun/RNW) for data and evaluation, and draws on [STEPS](https://github.com/ucaszyp/STEPS), [md4all](https://github.com/md4all/md4all), [ACDepth](https://github.com/msscao/ACDepth) and [BasicSR](https://github.com/XPixelGroup/BasicSR) for organization. See [third-party notices](THIRD_PARTY.md) for attribution and model terms.
