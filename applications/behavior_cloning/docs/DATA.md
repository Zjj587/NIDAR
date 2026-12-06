# Data And Checkpoint Contract

## Official Source Dataset

The retained policies use the original **robomimic Lift PH low-dimensional**
dataset (200 demonstrations). Download it directly from its provider:

```bash
python -m nidar_bc.download_data --output data/lift_low_dim.hdf5
python -m nidar_bc.download_data --output data/lift_low_dim.hdf5 --check-only
```

- Source: [official legacy dataset guide](https://robomimic.github.io/docs/v0.2/datasets/robomimic_v0.1.html).
- File size: 18,548,952 bytes.
- SHA-256: `18106c8c072020672fecdd2a9ffbfe7dc656823cb877f972ade7fad34d2a5b74`.

The provider's current default datasets target newer robosuite releases. Do not
substitute a converted dataset for this file: simulator XML, flattened states
and controller behavior must match the legacy runtime. The downloader fails
closed on a changed response, and removes its incomplete temporary download.
The upstream data terms apply; this repository does not rehost the dataset.

## Raw Episodes

Each NPZ contains:

| Array | Shape | Meaning |
| --- | --- | --- |
| `rgb` | T,H,W,3 uint8 | RGB order, not OpenCV BGR |
| `depth_m` | T,H,W | Finite nonnegative metric depth |
| `actions` | T,7 float | Normalized controller commands in [-1,1] |

Observation t is recorded **before applying action t**. Do not shift commands
by one frame. Joint positions and target ground truth are not policy inputs.
Actions must have the same controller semantics and units as the source Lift
environment; seven arbitrary joint targets are not a drop-in replacement.

An `episodes.json` example:

```json
{
  "alignment": "obs[t] -> action[t]",
  "episodes": [
    {"id":"train_0", "source_demo":"demo_2", "split":"train", "file":"train_0.npz"},
    {"id":"val_0", "source_demo":"demo_14", "split":"validation", "file":"val_0.npz"},
    {"id":"test_0", "source_demo":"demo_175", "split":"test", "file":"test_0.npz"}
  ]
}
```

File paths are relative to the manifest directory and cannot escape it.
Optional input `sha256` values are verified. All lighting/view variants of one
source demonstration must remain in the same split. Do not split by frames.

## Frozen Bank

One episode NPZ contains `features` (T,10,128,128 uint8) and `actions` (T,7 float32).
The manifest binds the files, lengths, splits, frontend weights and normalization.
The ten bank channels are raw RGB (0-2), depth (3), raw luma (4), pseudo-NIR (5),
raw R (6), and exposure-normalized RGB (7-9). Grayscale controls are computed from
the normalized RGB, **not** bank channel 4.

Each policy window has shape 8,6,128,128 float32 in [0,1]. Early windows repeat
the first observation on the left. The target is the command at the last window
index. R and gray FiLM inputs are area-reduced to 8x8 and bilinearly expanded;
this is spatial low-pass filtering, not temporal smoothing.

The standard frontend uses STN 384x1248, exposure ratio 0.5, and full IRNet
640x960, with R bilinearly restored to the camera resolution before bank resizing.
These BC preprocessing sizes intentionally differ from the generic point-cloud
demo. No STN or IRNet optimizer is created.

The fresh-data recipe fits reference exposure and action scaling on training
episodes. Imported historical policies use the exact constants in
`historical_protocol.json`, including reference P90=220.0. A new bank may have a
different reference; it must not silently be paired with an old policy.

## Import Retained Assets

For owners of the original cache and its matching manifest:

```bash
python -m nidar_bc.import_bank --cache data/retained_features.h5 \
  --legacy-manifest data/retained_manifest.json --output data/imported_bank

python -m nidar_bc.import_weights --legacy-dir weights/legacy_bc \
  --output weights/portable_bc
```

The first command retains the original training/validation arrays and action
scaling. It does not invent a held-out test split. The second checks all twelve
catalogued files by name, size and SHA-256 before conversion. It never falls back
to unrestricted pickle loading. Converted legacy policies are intended for
inference; training a new R adapter requires a parent produced on the exact same
portable bank, with a matching manifest hash.

The source HDF5 and feature cache are not rehosted here. Obtain the HDF5 under
its upstream terms with `download_data`. Portable BC policies are available
through `download_policies` and its pinned `policy_downloads.json` catalog.
`policy_weights.json` remains the original-file inventory for legacy conversion.
Re-collecting arbitrary examples is not an exact reconstruction of the retained
training set.
