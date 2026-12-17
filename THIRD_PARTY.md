# Third-party notices

- [RNW](https://github.com/w2kun/RNW/tree/651f8f425d115afc9fd4808383e95a0b2d928d76), copyright 2021 kunwang. See [LICENSE.RNW](LICENSE.RNW) for the MIT terms. The data loaders, transforms, evaluation scripts, table rendering, list reading, visualization utilities, disparity conversion and prediction entry points reuse or adapt this code. Changes include configurable paths, common window construction, support for token-based scene lists, checkpoint handling and dataset-specific output directories.
- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) and [DINOv2](https://github.com/facebookresearch/dinov2) code is included in [basicdepth/archs/DepthAnything](basicdepth/archs/DepthAnything/). The upstream [Apache 2.0 license](basicdepth/archs/DepthAnything/LICENSE) and source headers are retained. The module layout and imports were adjusted for this repository.
- [STEPS](https://github.com/ucaszyp/STEPS) supplies the illumination network adapted in basicdepth/archs/steps_arch.py. See [LICENSE.STEPS](LICENSE.STEPS).
- [md4all](https://github.com/md4all/md4all) and [ACDepth](https://github.com/msscao/ACDepth) inform the shared ResNet depth architecture, input conventions and checkpoint keys. Original trainers remain upstream.
- [DA-W](https://github.com/taco-group/DA-W) and [RoSAMDepth](https://github.com/xagao/RoSAMDepth) are optional external checkouts. Review the authors’ licensing terms including noncommercial restrictions and the ManyDepth notices. Local adapters import these modules at runtime. See [pinned sources](options/upstream.yaml).
- Model weights are distributed separately. The [Depth Anything V2 authors](https://github.com/DepthAnything/Depth-Anything-V2#license) list ViT-L under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Review those terms for use of the model.
- No dataset is included. Obtain [nuScenes](https://www.nuscenes.org/) and [Oxford RobotCar](https://robotcar-dataset.robots.ox.ac.uk/) under their respective terms.

These notices apply to the identified third-party materials. No repository-wide license for original contributions has been selected.
