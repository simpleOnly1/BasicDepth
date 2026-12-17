# BasicDepth

Monocular relative depth estimation with PyTorch and Lightning. The package follows [BasicSR](https://github.com/XPixelGroup/BasicSR) conventions. Networks, checkpoint adapters and dataset protocols can change independently.

| Path | Responsibility |
| --- | --- |
| [basicdepth/archs](basicdepth/archs) | Networks and forward passes. ACDepth and md4all share their inference architecture. |
| [basicdepth/models](basicdepth/models) | Weight loading, preprocessing, output conversion and [DepthTrainer](basicdepth/models/trainer.py) |
| [basicdepth/data](basicdepth/data) | RNW splits, sequence windows, synchronized transforms, intrinsics |
| [basicdepth/losses](basicdepth/losses) | Registered training criteria |
| [basicdepth/metrics](basicdepth/metrics) | RNW evaluation |
| [options/train](options/train) and [options/test](options/test) | Per-model YAML recipes. Each train option inherits a test option and overrides shared training defaults. |
| [inference](inference) and [scripts](scripts) | Image prediction, reports and original trainer launchers |

## Quick start

Use Python 3.10 in a fresh environment. Run from the checkout root. Review [third-party terms](THIRD_PARTY.md) before downloading.

```bash
python -m pip install -r requirements.txt
mkdir -p weights
curl -fL https://huggingface.co/depth-anything/Depth-Anything-V2-Large/resolve/main/depth_anything_v2_vitl.pth -o weights/depth_anything_v2_vitl.pth
python -m inference.inference path/to/image.jpg -opt options/test/dav2/nuscenes.yaml
```

Image inference saves relative inverse depth and an RNW preview under `runs/test/images/`. Larger values indicate nearer objects. Use `--weights` for a custom checkpoint path. DAV2 ViT-L uses the checksum in [options/base.json](options/base.json).

## Models

Replace DATASET with nuscenes or robotcar. Keep the upstream checkpoint keys. Original training assets are separate.

| Option directory | Model and checkpoint |
| --- | --- |
| dav2 | Depth Anything V2 ViT-L as above |
| daw | [DA-W](https://github.com/taco-group/DA-W) ViT-S and [style encoder](https://huggingface.co/qgfvadfuvads/DA-W) in weights/daw_vits_stage2.pth and weights/daw_style_filter_stage1.pth |
| rnw | [RNW](https://github.com/w2kun/RNW) generator from your training checkpoint at weights/rnw/DATASET.ckpt |
| steps | [STEPS](https://github.com/ucaszyp/STEPS) generator and illumination branch at weights/steps/DATASET.ckpt |
| md4all | [md4all-DDa](https://github.com/md4all/md4all) depth branch at weights/md4all/DATASET.ckpt |
| acdepth | [ACDepth](https://github.com/msscao/ACDepth) student depth branch at weights/acdepth/DATASET.ckpt |
| rosamdepth | [RoSAMDepth release](https://github.com/xagao/RoSAMDepth/releases/tag/v1.0.0) folders weights/RoSAMDepth_nuScenes or weights/RoSAMDepth_RobotCar, each containing encoder, depth, pose_encoder and pose .pth files |

DA-W uses the bundled network for image inference, testing and native head training. Place both weights in weights/ and prepare the RNW data below.

```bash
python -m basicdepth.test -opt options/test/daw/nuscenes.yaml --devices 0
```

RoSAMDepth imports upstream modules. Install its checkout with `python scripts/upstream.py --install RoSAMDepth`. The default location is external/. Override its parent with BASICDEPTH_EXTERNAL. Revisions are pinned in [options/upstream.yaml](options/upstream.yaml).

## Data

Use preprocessed RNW splits. Copy options/base.json to options/base.local.json and set root to the dataset directory. The local copy is automatically selected and ignored by Git. BASICDEPTH_CONFIG takes precedence. Relative paths resolve from the checkout. An optional asset_root points to a shared directory containing weights/, data/ camera manifests and external/ for RoSAMDepth. Explicit --weights and --head paths are relative to the working directory.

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

The native recipe freezes the reference model and optimizes a copy of its last prediction head. It compares flipped predictions mapped back to the original view against frozen predictions with L1Loss or SmoothL1Loss. This checks the training pipeline. A lower consistency loss alone does not establish better depth. Use --limit-batches 1 for a short run. Training logs and last.ckpt are saved in runs/train/NAME/. Keep the base weights to resume. Epochs specify the total target. Validation requires an independent validation_split in training format.

- [Training defaults](options/train/defaults.yaml) set batch_size in windows per device. Frame offsets can be set in YAML or by --frame-ids. In single-image mode every selected frame contributes independently to the loss. This adds no temporal constraint.
- RoSAMDepth multi uses every consecutive pair in the window. For offsets -1, 0, 1 it matches target 0 against -1 and target 1 against 0. A window of three yields two supervised predictions. Use offsets -1, 0 for one target per window.
- Native training and split testing accept --devices auto (one GPU when available), cpu, all, or comma-separated IDs relative to CUDA_VISIBLE_DEVICES. Multiple IDs launch one torchrun process per GPU on one node. Lightning partitions training windows. Testing distributes disjoint indices and aggregates in split order. Batch size and learning rate do not scale automatically.

### Original training programs

Native head tuning is a shared baseline. To run a paper's objective, install its source and original dependencies separately and configure its own data, masks and initialization. The launcher checks the pinned Git revision and runs from that checkout.

```bash
python scripts/upstream.py --install ACDepth
python scripts/upstream.py -opt options/train/acdepth/nuscenes.yaml --devices 0,1 --dry-run
```

Remove --dry-run to execute. Choose a legacy interpreter with --python. Pass additional arguments after --. RNW needs a pretrained daytime model. DA-W launches stage II with its own dataset mixture for both downstream options. RoSAMDepth's original trainer supports one GPU and requires --data-path, --mask-path and --teacher. These programs retain their original protocols and dependencies.

## Test and evaluate

```bash
python -m basicdepth.test -opt options/test/dav2/nuscenes.yaml --devices 0,1 --visualization
python -m basicdepth.test -opt options/test/md4all/nuscenes.yaml --head runs/train/ns_head/last.ckpt --name ns_tuned
python -m basicdepth.evaluate runs/test/dav2/ns_night --dataset ns
python -m scripts.show_eval_result runs/test/{dav2,ns_tuned}/ns_night
```

Use --weather day for daytime data and --limit 3 for a short test. Unnamed tests preserve incompatible caches by adding a signature to the output directory. Choose a new --name when changing a named run. Cached disparity stays separate from predictions.npy (unaligned depth), metrics.json and source.json. The evaluator expects complete splits. Visualizations use magma with the 95th percentile as the display maximum.

All models start from the RNW view, followed by model-specific resizing and normalization. This may differ from upstream benchmark preprocessing. The adapter converts sigmoid disparities using each configured depth range. The evaluator resizes reciprocal disparity by nearest neighbor, masks GT strictly between 1e-5 m and 60 m for nuScenes or 40 m for RobotCar, applies per-image median scaling and clipping, and averages Abs Rel, Sq Rel, RMSE, RMSE log and three threshold accuracies across images.
