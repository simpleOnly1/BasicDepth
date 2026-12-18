# BasicDepth

Monocular relative depth estimation with PyTorch and Lightning. The package follows [BasicSR](https://github.com/XPixelGroup/BasicSR) conventions. Networks, checkpoint adapters and dataset protocols can change independently.

| Path | Responsibility |
| --- | --- |
| [basicdepth/archs](basicdepth/archs) | Networks and forward passes. ACDepth and md4all share their inference architecture. |
| [basicdepth/models](basicdepth/models) | Weight loading, preprocessing, output conversion and [DepthTrainer](basicdepth/models/trainer.py) |
| [basicdepth/data](basicdepth/data) | RNW splits, sequence windows, synchronized transforms, intrinsics |
| [basicdepth/losses](basicdepth/losses) | Registered training criteria |
| [basicdepth/metrics](basicdepth/metrics) | Inverse-depth scale and shift, legacy RNW median scaling |
| [options/train](options/train) and [options/test](options/test) | Per-model YAML recipes. Each train option inherits a test option and overrides shared training defaults. |
| [inference](inference) and [scripts](scripts) | Image prediction, reports and original trainer launchers |

## Quick start

Use Python 3.10 in a fresh environment. Run from the checkout root containing basicdepth/ and options/. No upstream checkout or path injection is needed. Review [third-party terms](THIRD_PARTY.md) before downloading.

```bash
python -m pip install -r requirements.txt
mkdir -p experiments/pretrained_models/DepthAnythingV2
curl -fL https://huggingface.co/depth-anything/Depth-Anything-V2-Large/resolve/main/depth_anything_v2_vitl.pth -o experiments/pretrained_models/DepthAnythingV2/depth_anything_v2_vitl.pth
python -m inference.inference path/to/image.jpg -opt options/test/dav2/nuscenes.yaml
```

Image inference saves relative inverse depth and an RNW preview under `results/images/`. Larger values indicate nearer objects. Use `--weights` for a custom checkpoint path. DAV2 ViT-L uses the checksum in [options/base.json](options/base.json).

## Models

Place the released files under `experiments/pretrained_models/`. Keep the original file names and checkpoint keys. The paths in this table are relative to that directory.

| Option directory | Weights |
| --- | --- |
| [dav2](options/test/dav2) | `DepthAnythingV2/depth_anything_v2_vitl.pth` |
| [daw](options/test/daw) | [DA-W](https://huggingface.co/qgfvadfuvads/DA-W) in `DA-W/daw_vits_stage2.pth` and `DA-W/daw_style_filter_stage1.pth` |
| [steps](options/test/steps) | [STEPS](https://github.com/ucaszyp/STEPS) in `steps/ns_best_wo_denoise.ckpt` and `steps/rc_best.ckpt` |
| [md4all](options/test/md4all) | [md4all](https://github.com/md4all/md4all) in `md4all/md4allDDa_{nuscenes,robotcar}.ckpt`. The `*_ada.yaml` options select `md4allADa_{nuscenes,robotcar}.ckpt`. |
| [acdepth](options/test/acdepth) | [ACDepth](https://github.com/msscao/ACDepth) in `acdepth/ACDepth_{nuScenes,RobotCar}.ckpt` |
| [rosamdepth](options/test/rosamdepth) | [RoSAMDepth](https://github.com/xagao/RoSAMDepth/releases/tag/v1.0.0) in `RoSAMDepth/RoSAMDepth_{nuScenes,RobotCar}/`, each with encoder.pth, depth.pth, pose_encoder.pth and pose.pth |
| [rnw](options/test/rnw) | Supply your own [RNW](https://github.com/w2kun/RNW) generator checkpoint in `rnw/{nuscenes,robotcar}.ckpt`. |

For a quick check with one visible GPU, run

```bash
python -m basicdepth.test -opt options/test/daw/nuscenes.yaml --devices 0 --limit 1 --visualization
```

All depth networks run inside BasicDepth. The registry imports files ending in `_arch.py` and `_model.py` from their package directories. The two md4all variants and ACDepth share the ResNet depth branch. RoSAMDepth uses its own pose estimator and matching encoder with the same decoder layout. STEPS takes its illumination input from grayscale computed before resizing.

## Data

Use preprocessed RNW splits. Copy options/base.json to options/base.local.json and set root to the dataset directory. The local copy is automatically selected and ignored by Git. BASICDEPTH_CONFIG takes precedence. Relative paths resolve from the checkout. An optional asset_root points to a shared directory containing experiments/pretrained_models/ and data/ camera manifests. Explicit --weights and --head paths are relative to the working directory.

```text
data/
├── nuScenes-Night/
│   ├── splits/{day,night}_{train,test}_split.txt
│   ├── sequences/<scene>/{file_list.txt,intrinsic.npy,*.jpg}
│   └── test/{color/<token>.jpg,gt/<token>.npy}
└── RobotCar-Night/<drive>/
    ├── train_split.txt
    ├── test_split.txt
    ├── intrinsic.npy
    ├── rgb/<timestamp>.png
    └── depth/<timestamp>_depth.npy
```

nuScenes uses file_list.txt order within scenes. RobotCar uses timestamp lists separated by dashed lines. Windows never span scene or segment boundaries. Check the acquisition order of custom lists.

RoSAMDepth needs calibrated views. RobotCar single-frame testing adjusts intrinsic.npy for the center crop. For nuScenes testing supply data/nuscenes_cameras.json keyed by test token. Each entry needs a 3×3 matrix under K in the resized RNW view (768×384 by default). The nuscenes_multi.yaml option also needs previous, a path relative to the manifest to the actual preceding image from the same camera and scene. Token sort order cannot establish time. Image inference accepts --intrinsic camera.npy in original image coordinates and --previous previous.jpg. Training uses calibration from each sequence.

## Train and resume

```bash
python -m basicdepth.train -opt options/train/md4all/nuscenes.yaml --devices 1 --name ns_head
python -m basicdepth.train -opt options/train/md4all/nuscenes.yaml --devices 1 --name ns_head --resume --epochs 2
python -m basicdepth.train -opt options/train/rosamdepth/nuscenes_multi.yaml --devices 0,1 --frame-ids -1 0 1 --name ns_pairs
```

The native recipe freezes the reference model and optimizes a copy of its last prediction head. It compares flipped predictions mapped back to the original view against frozen predictions with L1Loss or SmoothL1Loss. This checks the training pipeline. A lower consistency loss alone does not establish better depth. Use --limit-batches 1 for a short run. Training logs and last.ckpt are saved in experiments/NAME/. Keep the base weights to resume. Epochs specify the total target. Validation requires an independent validation_split in training format.

- [Training defaults](options/train/defaults.yaml) set batch_size in windows per device. Frame offsets can be set in YAML or by --frame-ids. In single-image mode every selected frame contributes independently to the loss. This adds no temporal constraint.
- RoSAMDepth multi uses every consecutive pair in the window. For offsets -1, 0, 1 it matches target 0 against -1 and target 1 against 0. A window of three yields two supervised predictions. Use offsets -1, 0 for one target per window.
- Native training and split testing accept --devices auto (one GPU when available), cpu, all, or comma-separated IDs relative to CUDA_VISIBLE_DEVICES. Multiple IDs launch one torchrun process per GPU on one node. Lightning partitions training windows. Testing distributes disjoint indices and aggregates in split order. Batch size and learning rate do not scale automatically.

The training options implement a shared head fine-tuning experiment. They do not reproduce the individual publications’ training losses, teacher pipelines or data synthesis. The evaluation path uses the released prediction branches only.

## Test and evaluate

```bash
python -m basicdepth.test -opt options/test/dav2/nuscenes.yaml --devices 0,1 --visualization
python -m basicdepth.test -opt options/test/md4all/nuscenes.yaml --head experiments/ns_head/last.ckpt --name ns_tuned
python -m basicdepth.evaluate results/dav2/ns_night --dataset ns
python -m basicdepth.evaluate results/dav2/ns_night --dataset ns --metric rnw --output results/dav2/ns_night/median.json
python -m scripts.show_eval_result results/{dav2,ns_tuned}/ns_night
```

Use --weather day for daytime data and --limit 3 for a short test. Unnamed tests preserve incompatible caches by adding a signature to the output directory. Choose a new --name when changing a named run. Cached disparity stays separate from predictions.npy (unaligned depth), metrics.json and source.json. The evaluator expects complete splits. Visualizations use magma with the 95th percentile as the display maximum.

All models start from the RNW view, followed by model-specific resizing and normalization. This may differ from upstream benchmark preprocessing. The adapter converts sigmoid disparities using each configured depth range. The [shared test defaults](options/test/defaults.yaml) apply to all model families. Both test and evaluate accept `--metric scale_shift` (default) or `--metric rnw` (legacy depth median scaling).

### Relative depth protocol

BasicDepth combines [DA-W](https://github.com/taco-group/DA-W/blob/13b309ee260317804e2b61d4870bb2d690786a53/evaluate.py) alignment with RNW splits, crops and depth ranges. Report this combination explicitly when comparing models.

1. Resize the raw relative inverse depth to the GT grid by nearest neighbor. Use only GT strictly between 1e-5 m and the dataset cap (60 m for nuScenes, 40 m for RobotCar).
2. On each image fit `a * disparity + b` to reciprocal GT by ordinary least squares in float64. Like DA-W, a constant disparity falls back to the far cap. Clamp fitted inverse depth from below at 1/cap, take the reciprocal and clip depth to [1e-5, cap].
3. Compute Abs Rel, Sq Rel, RMSE, RMSE log and three threshold accuracies per image, then average images equally. Fitting uses GT and cannot provide metric predictions at inference time.

The preview uses raw inverse depth without GT. The image minimum and 95th percentile define the magma display range. Display clipping never enters scoring. The test command records the metric and cap in source.json.

For exact rescoring pass the full raw cache directory (e.g. `results/dav2/cache/ns_night`) or the matching result folder. The latter uses its sibling cache when available. With only predictions.npy, the evaluator reconstructs disparity from unaligned depths, so values originally below the export floor of 1e-6 cannot be recovered. Save rescored metrics under a distinct filename.
