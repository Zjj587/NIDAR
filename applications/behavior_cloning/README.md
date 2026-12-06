# NIDAR for Behavior Cloning

Research workflow for **MuJoCo + visual BC-RNN**, with RGBD, grayscale,
pseudo-NIR and raw-reflectance controls. The policy is a CNN-GRU model, not ACT
or a language-conditioned VLA. STN and IRNet are frozen throughout BC training.

Training code, pretrained policies and official-data download commands are
available. The portable training tools and legacy simulator have separate
dependencies; follow the [pinned simulator setup](docs/SIMULATOR.md) before
collecting demonstrations or running closed-loop policies.

## Methods

All methods use the same normalized RGB and depth, a five-channel CNN,
eight-frame history and a seven-dimensional action head.

| Method | Fifth CNN channel | FiLM input | Training |
| --- | --- | --- | --- |
| `film_rgbd` | Zero | Zero | Whole policy |
| `film_rgbd_gray` | Normalized-RGB grayscale | Low-frequency grayscale | Whole policy |
| `film_nir` | STN pseudo-NIR | Zero | Whole policy |
| `film_r_residual` | STN pseudo-NIR | Low-frequency IRNet R | R adapter only; NIR policy frozen |

The gray control retains both of its original input routes. Zero-input FiLM
still has trainable parameters. The R adapter adds 16,704 trainable parameters
to the frozen NIR policy, with bounded scale/shift and a reference-action loss.
It uses **R raw**, not the intensity head, R*S, or quantile-remapped LiDAR
intensity. The IRNet frontend is the full U-Net + DeepLab-head version.

## Setup

Use Python 3.10 and a dedicated environment. From the NIDAR repository root:

```bash
cd applications/behavior_cloning
python -m pip install -r requirements.txt -r ../../requirements.txt
python -m unittest discover -s tests -v
```

All subsequent commands run from `applications/behavior_cloning`.
For pseudo-NIR/R preprocessing, use the parent NIDAR checkout and the released
[STN/IRNet weights](https://huggingface.co/zhangjunjie587/NIDAR):

```bash
python ../../tools/download_weights.py --weights-root ../../weights
```

The unchanged frontend files are stored at the repository root:

```text
NIDAR/weights/
  stn/47.pth
  irnet/epoch_010.pth
```

These are frontend weights, **not BC policy checkpoints**. The twelve portable
BC policies are [hosted separately on Hugging Face](https://huggingface.co/zhangjunjie587/NIDAR/tree/main/bc/lift_c4_v1).
`policy_downloads.json` pins their revision, sizes and SHA-256 values.
Training and inference refuse existing output directories; use a fresh run
directory for each command.

## Pretrained Robot Demo

After the simulator and frontend setup above, download the source dataset and
the R-adapter policy, then run a known example without training:

```bash
python -m nidar_bc.download_data --output data/lift_low_dim.hdf5
python -m nidar_bc.download_policies --weights-root weights/bc
python -m nidar_bc.rollout --source data/lift_low_dim.hdf5 \
  --checkpoint weights/bc/film_r_residual/seed_0.pt --demos demo_146 \
  --nidar-root ../.. --weights-root ../../weights --device cpu \
  --allow-development --output runs/pretrained_demo
```

Open `runs/pretrained_demo/demo_146.mp4`: the left view shows the robot, and
the right views show its RGB, depth, pseudo-NIR and low-frequency R inputs.
The directory also contains the action/state trace and success/stopping metadata.
This known example is a demonstration, not an independent benchmark.
Use `--device cuda` with a compatible CUDA PyTorch build for faster inference.

To download all matched controls and seeds:

```bash
python -m nidar_bc.download_policies --weights-root weights/bc \
  --methods film_rgbd film_rgbd_gray film_nir film_r_residual --seeds 0 1 2
```

`--check-only` verifies local policy files without downloading. The downloaded
policies already use the portable format; do not run `import_weights` on them.

## Data To Policy

### 1. Prepare aligned demonstrations

Download the original Lift PH low-dimensional demonstrations from the official
provider. This command verifies the exact historical file by size and SHA-256;
it reuses a matching file and never overwrites a different one.

```bash
python -m nidar_bc.download_data --output data/lift_low_dim.hdf5
```

The dataset is downloaded upstream, not redistributed in this repository.
Use the legacy dataset and simulator pair described in [DATA.md](docs/DATA.md);
the newer robosuite-converted datasets are not interchangeable with these weights.

The backend-specific option replays actions from a compatible legacy Lift HDF5,
adds four distractors, and records the wrist RGBD image **before** each action.
It resets only at episode start, not at each recorded state.

```bash
python -m nidar_bc.collect \
  --source data/lift_low_dim.hdf5 \
  --splits configs/splits.example.json --output data/raw_episodes
```

The tiny example split is for checking the workflow, not a benchmark protocol.
The simulator adapter needs the environment described in
[ENVIRONMENT.md](docs/ENVIRONMENT.md), not just `requirements.txt`.
Alternatively, supply aligned RGBD/action NPZ episodes without this adapter;
see [the data contract](docs/DATA.md).

### 2. Freeze the feature bank

```bash
python -m nidar_bc.prepare \
  --episodes data/raw_episodes/episodes.json --output data/bank \
  --nidar-root ../.. --weights-root ../../weights --device cuda
```

This produces `manifest.json`, episode NPZ files and `input_preview.png`.
The reference exposure percentile and action mean/std are computed from the
training split only, then shared by all four methods. Prepare one bank once;
do not independently preprocess each method or refit normalization on test data.

### 3. Train the matched controls, then the R adapter

```bash
python -m nidar_bc.train --data data/bank/manifest.json \
  --method film_rgbd --seed 0 --epochs 60 --output runs/rgbd_s0

python -m nidar_bc.train --data data/bank/manifest.json \
  --method film_rgbd_gray --seed 0 --epochs 60 --output runs/gray_s0

python -m nidar_bc.train --data data/bank/manifest.json \
  --method film_nir --seed 0 --epochs 60 --output runs/nir_s0

python -m nidar_bc.train --data data/bank/manifest.json \
  --method film_r_residual --seed 0 --epochs 30 \
  --baseline runs/nir_s0/best.pt --output runs/r_s0
```

Repeat the same protocol for seeds 1 and 2 for a multi-seed comparison. Default
learning rates are 3e-4 for full-policy training and 1e-4 for the R adapter.
The adapter requires an identical bank, normalization and seed to its parent.
The parent receives no gradients and its parameters are checked after each epoch.
Checkpoints are selected by validation action MSE, never rollout success.

Each run writes `best.pt`, `last.pt`, `history.json`, `loss_curve.png`,
`config.json` and `status.json`. `last.pt` is a saved endpoint; a resume command
is not implemented. Fresh training is not a claim of exact
reproduction of historical scores or checkpoint bytes.

### 4. Evaluate actions offline

```bash
python -m nidar_bc.evaluate --data data/bank/manifest.json \
  --checkpoint runs/nir_s0/best.pt --split test --output runs/nir_s0_actions
```

Outputs are `metrics.json` and `actions.npz`. These report action-prediction error,
**not task success**. Split membership is checked against the checkpoint.

### 5. Run closed-loop simulation and save every episode

```bash
python -m nidar_bc.rollout --source data/lift_low_dim.hdf5 \
  --checkpoint runs/nir_s0/best.pt --demos demo_175 \
  --nidar-root ../.. --weights-root ../../weights \
  --output runs/nir_s0_rollout --device cuda
```

Use the same held-out initial states and stop rule for every method and seed.
The default is 20 Hz control and at most 400 actions, stopping at the first
official success or environment termination, matching the retained convention.
`--full-horizon` continues after success until the horizon or environment done;
report this as a different evaluation protocol. The success test is checked
independently against target height > table height + 0.04 m.

Outputs per episode:

- `demo_*.mp4`: robot scene and actual policy input channels, including gray/NIR/R.
- `demo_*.npz`: actions, simulator states, joint positions, target positions,
  success flags and the initial policy input.
- `episodes.json` and `summary.json`: all outcomes, including failures, any-success
  and terminal-success, stop reason and artifact hashes. Videos are decode-checked.

The agent-view camera is for video only; the policy uses the wrist camera.
A success-stopped video does not measure how long the policy would retain a grasp.
`--allow-development` is only for explicitly labeled development replays.

## Retained Assets

`import_bank` converts a hash-bound historical cache without changing its feature
arrays. `import_weights` converts only the policies in `policy_weights.json`,
using restricted checkpoint loading. See [DATA.md](docs/DATA.md) for commands.
Neither utility downloads private data or embeds a host, credential or owner path.

## Scope And Attribution

The retained implementation uses robomimic's environment interface and a custom
BC-RNN; it is not the upstream robomimic BC-RNN implementation. No new success
rate is reported by this code-organization work. Architecture/input compatibility
does not establish an independent R benefit over pseudo-NIR.

See [NOTICE](NOTICE), [LICENSE](LICENSE), and `SOURCE_PROVENANCE.json` for code
provenance. Third-party simulators, assets, data and model weights are separate
dependencies with their respective terms; they are not included here.
