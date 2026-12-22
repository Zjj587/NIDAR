<h1 align="center">NIDAR</h1>

<p align="center"><strong>NIR-Guided Intrinsic Decomposition for Scalable Scene-Agnostic<br>LiDAR Intensity Reconstruction</strong></p>
<p align="center">Official implementation &middot; IROS 2026</p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.36878"><img src="https://img.shields.io/badge/arXiv-2609.36878-b31b1b" alt="Paper on arXiv"></a>
  <a href="https://huggingface.co/zhangjunjie587/NIDAR"><img src="https://img.shields.io/badge/Hugging_Face-Weights-f4c542" alt="Weights on Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-Apache_2.0-3776ab" alt="Code license: Apache 2.0"></a>
</p>

<p align="center">
  <a href="https://nidar-web.github.io/">Project page</a> &middot;
  <a href="#quick-start">Quick start</a> &middot;
  <a href="docs/DEMO.md">Demo guide</a> &middot;
  <a href="docs/DATA_ACCESS.md">Data access</a> &middot;
  <a href="docs/MODEL_ZOO.md">Models</a> &middot;
  <a href="docs/TRAINING.md">Training</a> &middot;
  <a href="applications/behavior_cloning/README.md">Behavior Cloning</a>
</p>

**Add a synthesized intensity channel to an existing point cloud.** NIDAR
combines RGB appearance, a pseudo-NIR prior, intrinsic decomposition, and
distribution calibration. Inputs include RGB images, XYZ geometry, and
camera/LiDAR calibration; outputs include intensity-valued point clouds and
visual comparisons.

<table>
  <tr><th width="50%">Ground-truth intensity</th><th width="50%">NIDAR intensity</th></tr>
  <tr>
    <td><img src="docs/assets/nuscenes-gt.png" width="100%" alt="Ground-truth intensity-colored nuScenes point cloud"></td>
    <td><img src="docs/assets/nuscenes-nidar.png" width="100%" alt="NIDAR intensity-colored point cloud for the same nuScenes example"></td>
  </tr>
</table>

*nuScenes intensity comparison from the [project page](https://nidar-web.github.io/#nuscenes-comparisons).*

**Try a two-frame reconstruction.** [Set up the model](#quick-start), then
choose [Waymo](docs/DATA_ACCESS.md#waymo) or
[nuScenes](docs/DATA_ACCESS.md#nuscenes) for the input. You need calibrated
RGB and point clouds, not just a photograph.

On a headless machine, use `--viewer none` and inspect
[`nidar_intensity_preview.png` and `comparison.png`](docs/DEMO.md#expected-outputs)
in a frame directory. The first shows the colored cloud; the second compares
the range images.

## Release Progress

- [x] Waymo: official-data download guide, conversion and end-to-end demo.
- [x] nuScenes: official mini download guide, conversion and end-to-end demo.
- [x] Public STN and full U-Net + DeepLab IRNet weights, with verified checksums.
- [x] IRNet training: dense-label preparation, training/resume and visual diagnostics.
- [x] Behavior Cloning (BC) research code: data preparation, BC-RNN training and evaluation.
- [x] BC reproduction workflow: pinned simulator setup, downloadable policies and official data access.
- [x] Simulator adapters: Isaac Sim export hook, UE5 conversion and shared inference code.
- [ ] IRNet improvements: supervision masks, label precision/normalization and quality ablations.
- [ ] Packaged UE5 and Isaac Sim demos.

## Quick Start

Use Python 3.10 and PyTorch 2.6 or newer. Install a PyTorch build appropriate
for your CPU/GPU.

```bash
git clone https://github.com/Zjj587/NIDAR.git
cd NIDAR
conda create -n nidar python=3.10 -y
conda activate nidar
pip install -r requirements.txt
python tools/download_weights.py --weights-root ./weights
```

The downloader uses a pinned Hugging Face revision and checks file sizes and
SHA-256. No login is needed. Add `--check-only` to verify existing files.

Choose a dataset, download it from the official provider, and prepare two frames:

| Dataset | Download and conversion guide |
| --- | --- |
| Waymo | [Official two-frame TFRecord or your own segment](docs/DATA_ACCESS.md#waymo) |
| nuScenes | [Official mini split -> two keyframes](docs/DATA_ACCESS.md#nuscenes) |

Then run the complete pipeline in your NIDAR inference environment:

```bash
python inference/run_nidar_demo.py \
  --input-root ./data/waymo_demo \
  --weights-root ./weights \
  --output-root ./outputs/demo \
  --viewer auto
```

The default processes two frames. Use `--frame-count 1` for a one-frame input,
`--device cpu` for CPU inference, or `--viewer none` on a headless machine.
For nuScenes, use `--input-root ./data/nuscenes_demo` and a fresh output directory.
The input manifest selects the dataset and its remap calibration automatically.
Add `--check-input` to validate inputs before inference. No author-hosted sample
is needed; we do not redistribute Waymo or nuScenes data.

For the interactive Open3D window, also run `pip install -r requirements-viewer.txt`.
Static PNG previews do not need Open3D. See the [demo guide](docs/DEMO.md).

## What You Get

Outputs are written under `./outputs/demo/results/`:

| Output | Purpose |
| --- | --- |
| `frame_*/nidar_intensity.npy` | XYZ coordinates and synthesized intensity |
| `frame_*/nidar_intensity.ply` | Point cloud with scalar intensity |
| `frame_*/nidar_intensity_colored.ply` | Point cloud ready for color visualization |
| `frame_*/nidar_intensity_preview.png` | Static point-cloud preview |
| `frame_*/comparison.png` | Ground-truth/prediction range-image comparison |
| `frame_*/comparison_masked.png` | Comparison restricted to jointly valid pixels |
| `summary.json`, `evaluation_summary.json` | Output manifest and evaluation summary |

Evaluation requires ground-truth intensity in the export. `--no-eval` skips
comparison images and metrics while retaining the synthesized point cloud.
See [troubleshooting](docs/TROUBLESHOOTING.md) for setup and output questions.

## Method And Models

[![NIDAR pipeline: cross-spectral prior, intrinsic decomposition, and distribution calibration](docs/assets/nidar-pipeline.png)](docs/assets/nidar-pipeline.png)

The default route uses **R + quantile remapping**. IRNet contains a U-Net
intrinsic network and a DeepLab intensity head; the direct intensity output
I_hat is not the final signal in this route.

| Artifact | Runtime path | Availability |
| --- | --- | --- |
| STN | `weights/stn/47.pth` | [Hugging Face](https://huggingface.co/zhangjunjie587/NIDAR) |
| IRNet, U-Net + DeepLab | `weights/irnet/epoch_010.pth` | [Hugging Face](https://huggingface.co/zhangjunjie587/NIDAR) |
| Waymo quantile calibration | `weights/quantile/wintensity_mapping_quantile_model.pkl` | Bundled and copied by the downloader |
| nuScenes quantile calibration | `inference/quantile_model/nintensity_mapping_quantile_model.pkl` | Bundled; selected automatically for nuScenes |

The STN is based on cs-stereo and is frozen for inference. Checkpoint identities,
training metadata and attribution are in the [model zoo](docs/MODEL_ZOO.md).
Small-head IRNet checkpoints are incompatible with this default.

## Train IRNet

Train the full **U-Net + DeepLab** IRNet using the frozen STN's pseudo-NIR
images. `R*S` reconstructs pseudo-NIR; the auxiliary `I_hat` head learns from
LiDAR intensity. No reflectance ground truth is required.

| Step | Guide |
| --- | --- |
| Download and convert sensor data | [Waymo / nuScenes](docs/DATA_ACCESS.md) |
| Understand inputs, labels and splits | [Training data](docs/TRAINING_DATA.md) |
| Prepare pairs, train and resume | [Training commands](docs/TRAINING.md#prepare-data) |
| Compare the paper and public recipe | [Historical training](docs/TRAINING.md#historical-training-and-current-recipe) |

```bash
python -m training.prepare --config training/sources.example.yaml \
  --output ./data/irnet_pairs --device cuda
python -m training.train --data ./data/irnet_pairs/manifest.json \
  --output ./runs/irnet --device cuda
```

Set the scene paths in the example YAML first. Training saves resumable and
inference checkpoints, loss histories, and per-epoch input/GT/output comparisons.
The default restores **densified LiDAR targets**, the intrinsic/intensity losses
and the recovered training schedule. An optional sparse baseline is also included.
See the [training configuration and scope](docs/TRAINING.md#historical-training-and-current-recipe).
Raw datasets and STN training are not included. Deployment remains `R + remap`;
training is not required to run the pretrained demo.

## Behavior Cloning

The [BC workflow](applications/behavior_cloning/README.md) includes
MuJoCo + visual BC-RNN controls for RGBD, grayscale, pseudo-NIR and an R residual
adapter, with data preparation, training, evaluation, and rollout video/trace
exports. STN and IRNet stay frozen; this application uses raw R without LiDAR
quantile remapping. Download the [trained policies](https://huggingface.co/zhangjunjie587/NIDAR/tree/main/bc/lift_c4_v1)
and follow the [legacy simulator setup](applications/behavior_cloning/docs/SIMULATOR.md).
Demonstrations are obtained from the official robomimic provider.

## Simulator Adapters

The [Isaac Sim and UE5 adapters](applications/simulators/README.md) prepare
calibrated RGB/point-cloud exports and run the public models with explicit R
and remap settings. Outputs include intensity point clouds, input/output
comparisons and projection overlays. Native capture applications and packaged
scene demos are not included in this source preview.

## Supported Workflows

| Workflow | Available functionality |
| --- | --- |
| Waymo conversion | Frame TFRecord to camera images, TOP-LiDAR points and calibration |
| nuScenes conversion | Six-camera and LIDAR_TOP export with calibrated poses |
| End-to-end inference | STN -> IRNet R -> projection -> dataset-specific remap |
| Static previews and MAE/RMSE/SSIM evaluation | Included |
| Interactive point-cloud viewing | Optional Open3D dependency |
| IRNet training | Dense-target preparation, training/resume and per-epoch visual comparisons |
| Behavior Cloning | [Training and rollout workflow](applications/behavior_cloning/README.md), policy downloads, simulator setup and videos/traces |
| Simulator adapters | [Isaac Sim / UE5 source preview](applications/simulators/README.md): export preparation and shared inference |
| STN training and packaged UE5/Isaac Sim demos | Not included |

## Limits

NIDAR estimates an intensity-like signal; it does not recover sensor-independent
absolute returned power or generate XYZ from RGB. Range, visibility, exposure,
and sensor domain affect the result. Quantile calibrations are dataset-specific,
not sensor-independent. Intrinsic outputs may lose detail or vary between adjacent frames.

The code license does not grant rights to weights or datasets. Read the
[third-party and artifact notices](THIRD_PARTY_NOTICES.md) before redistribution
or commercial use.

## Contributing And Support

Read [troubleshooting](docs/TROUBLESHOOTING.md), or open a
[GitHub issue](https://github.com/Zjj587/NIDAR/issues) with the command,
environment, checkpoint identities, and relevant log excerpt.
[CONTRIBUTING.md](CONTRIBUTING.md) describes focused fixes and checks.

## Citation

```bibtex
@misc{zhang2026nidar,
  author = {Junjie Zhang and Jie Yin and Kefei Qian and Jie Li and
            Mengpei Jia and Yajuan Dun and Wenbo Chu and Guofa Li},
  title = {{NIDAR}: {NIR}-Guided Intrinsic Decomposition for Scalable Scene-Agnostic {LiDAR} Intensity Reconstruction},
  year = {2026},
  eprint = {2609.36878},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2609.36878}
}
```

## License And Acknowledgments

The source code is released under [Apache 2.0](LICENSE). Weights, calibration,
datasets, and third-party components have separate terms; see the
[artifact notices](https://huggingface.co/zhangjunjie587/NIDAR/blob/main/LICENSE_NOTICES.md).
The STN builds on [cs-stereo](https://github.com/tiancheng-zhi/cs-stereo).
Media provenance is in [docs/assets/README.md](docs/assets/README.md).
