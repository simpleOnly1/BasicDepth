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
| [inference](inference) and [scripts](scripts) | Image prediction, batch testing and metric reports |

[Batch evaluation](#evaluate-six-models-and-save-previews) · [CLI reference](#command-line-reference) · [Training examples](#train-and-resume) · [Evaluation protocol](#relative-depth-protocol)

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

## Evaluate six models and save previews

Run [scripts/test_models.sh](scripts/test_models.sh) with Bash from the checkout root. It tests one model at a time using all selected devices, computes the seven metrics, saves RGB/disparity previews, and prints one table. It stops on the first failure. The default models are DAV2 ViT-L, DA-W, STEPS, md4all DDa, ACDepth and single-frame RoSAMDepth. RNW requires a separate checkpoint.

```bash
# One image per model to verify installation, then the full RobotCar night split
LIMIT=1 RUN_PREFIX=check bash scripts/test_models.sh robotcar 0
bash scripts/test_models.sh robotcar 0

# nuScenes without a camera manifest
bash scripts/test_models.sh nuscenes 0 dav2 daw steps md4all acdepth

# With calibrated data/nuscenes_cameras.json, add the sixth model
bash scripts/test_models.sh nuscenes 0 rosamdepth

# Example with two GPUs and a different output prefix
RUN_PREFIX=dual bash scripts/test_models.sh robotcar 0,1 daw steps
```

| Argument or environment variable | Meaning |
| --- | --- |
| First argument | Required YAML stem, `nuscenes` or `robotcar`. |
| Second argument | Required device selection, as for `--devices` below. |
| Remaining arguments | Optional space-separated model names. Omit for all six. nuScenes RoSAMDepth requires calibrated intrinsics for every tested token, even in single-frame mode. |
| `WEATHER` | `night` by default, or `day`. |
| `LIMIT` | Optional positive image count per model. The default processes the complete split. |
| `RUN_PREFIX` | Defaults to `benchmark`. Change it when changing devices, source code or weights. Repeating an identical run reuses cached predictions. |

Each job writes `results/<prefix>_<model>[_firstN]/<ns_or_rc>_<weather>/`. Open `visualization/` for PNGs, `metrics.json` for scores and `source.json` for the split and alignment protocol. Raw disparity maps are in the sibling `cache/<split>/` directory. The batch script selects `scale_shift` explicitly. For a different protocol or checkpoint use the individual commands below.

### Individual commands

Run any line independently. Replace `robotcar.yaml` with `nuscenes.yaml` for nuScenes after checking the [data requirements](#data). For md4all ADa use `robotcar_ada.yaml` or `nuscenes_ada.yaml`. For calibrated two-view RoSAMDepth use `nuscenes_multi.yaml`.

```bash
python -m basicdepth.test -opt options/test/dav2/robotcar.yaml --devices 0 --visualization
python -m basicdepth.test -opt options/test/daw/robotcar.yaml --devices 0 --visualization
python -m basicdepth.test -opt options/test/steps/robotcar.yaml --devices 0 --visualization
python -m basicdepth.test -opt options/test/md4all/robotcar.yaml --devices 0 --visualization
python -m basicdepth.test -opt options/test/acdepth/robotcar.yaml --devices 0 --visualization
python -m basicdepth.test -opt options/test/rosamdepth/robotcar.yaml --devices 0 --visualization
```

### Reuse batch outputs

The test command already computes metrics. To inspect an existing run, pass one or more split folders to `scripts.show_eval_result`. To rescore with a different alignment, use `basicdepth.evaluate` on a complete split.

```bash
python -m scripts.show_eval_result results/benchmark_{dav2,daw,steps,md4all,acdepth,rosamdepth}/rc_night
python -m basicdepth.evaluate results/benchmark_daw/rc_night --dataset rc --metric rnw --output results/benchmark_daw/rc_night/median.json
```

## Command-line reference

All three commands accept `-h` or `--help` to print usage and exit. The tables describe the supplied options. A command-line override takes precedence over the YAML value.

### Shared training and test flags

| Flag | Default | Meaning |
| --- | --- | --- |
| `-opt PATH` | Required | Model and dataset YAML under `options/train/` or `options/test/` for the corresponding command. |
| `--devices SPEC` | `auto` | `auto` uses one visible GPU if available, otherwise CPU. Use `cpu`, `all` for all visible GPUs, `1` for one GPU or `0,1` for distributed execution on one machine. IDs are relative to `CUDA_VISIBLE_DEVICES`. |
| `--weather SPLIT` | YAML, normally `night` | Select `day` or `night`. This also selects weather-specific normalization where applicable. |
| `--weights PATH` | Configured base weights | Replace the base checkpoint file, or the directory of four files for RoSAMDepth. DA-W style weights are configured separately in YAML. DAV2 checks the configured SHA-256. |

### Training only — `python -m basicdepth.train`

| Flag | Default | Meaning |
| --- | --- | --- |
| `--name NAME` | Required | One directory name under `experiments/`. Choose a new name for a new run. `pretrained_models` is reserved. |
| `--resume` | Off | Restore `experiments/NAME/last.ckpt`. Keep the original configuration and base weights. |
| `--epochs N` | YAML, 1 | Positive total epoch count including completed epochs. Increase this to continue a finished run. |
| `--limit-batches N` | All | Positive maximum number of training batches per rank per epoch. Validation is unaffected. |
| `--frame-ids I ...` | YAML, usually `0` | Distinct integer offsets including 0. Use `-1 0 1` for three frames. Matching requires consecutive offsets including -1 and 0. |

Training settings in [defaults.yaml](options/train/defaults.yaml) and the model YAML can be edited directly. These settings have no corresponding CLI flags.

| YAML field | Supplied value | Meaning |
| --- | --- | --- |
| `base` | Model-specific | Path to the inherited test YAML relative to the train YAML. |
| `dataset` | `ns` or `rc` | nuScenes or RobotCar, selected by the inherited recipe. |
| `batch_size` | 1 | Temporal windows per device per step. |
| `workers` | 0 | DataLoader worker processes per rank. Zero loads in the main process. |
| `learning_rate` | 0.00001 | Adam learning rate for the trainable prediction head. |
| `loss.type` | `L1Loss` | Flip-consistency criterion. Also supports `SmoothL1Loss`. |
| `validation_split` | `null` | Optional independent training-format list for validation loss. Must be disjoint from training and test frames. |
| `num_out_scales` | 1 | Number of image and calibration pyramid levels returned by the loader. The current trainer consumes level 0. |
| `augment` | `false` | Enable a synchronized horizontal flip of the training window and intrinsics. The trainer's consistency flip is independent. |

### Testing only — `python -m basicdepth.test`

| Flag | Default | Meaning |
| --- | --- | --- |
| `--name NAME` | Automatic | Set a directory name under `results/`. Use distinct names for partial and complete tests when naming explicitly. |
| `--head PATH` | None | Load a fine-tuned head from `experiments/NAME/last.ckpt` on top of matching base weights. |
| `--limit N` | All | Test the first N images in split order across all ranks. Partial results are for debugging. |
| `--visualization` | Off | Save side-by-side RGB and relative inverse depth PNGs. Configure `visualization.colormap` and `visualization.max_percentile` in [test defaults](options/test/defaults.yaml). |
| `--metric MODE` | `scale_shift` | Inverse-depth affine alignment or `rnw` for depth median scaling. The offline evaluator accepts the same choices. |

### Offline evaluation — `python -m basicdepth.evaluate`

This command recomputes scores from complete predictions. It runs on CPU and does not generate previews. To add previews, repeat the original test command with `--visualization` and the same run settings.

| Argument | Default | Meaning |
| --- | --- | --- |
| `folder` | Required positional | A single split directory containing `predictions.npy` or a complete raw cache with its manifest. Use the actual path printed by testing. |
| `--dataset ID` | Required | `ns` for nuScenes or `rc` for RobotCar. Selects data, crop and depth cap. |
| `--weather SPLIT` | `night` | Must match the cached split. Use `day` for daytime data. |
| `--metric MODE` | `scale_shift` | Select `scale_shift` or `rnw` explicitly to compare protocols on exactly the same predictions. |
| `--output PATH` | Console only | Also write the seven metrics to a JSON file. Use a separate filename to preserve the original results. |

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
