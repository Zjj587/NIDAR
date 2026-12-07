# NIDAR Simulator Adapters

Portable preparation and inference code for **Isaac Sim and UE5 exports**.
This package consumes RGB, existing XYZ geometry and camera calibration; it
does not create geometry from RGB. It uses the public STN and full U-Net +
DeepLab IRNet. The default signal is **R**, with an explicit remap selection.

The adapters are a source preview. A packaged native simulator scene/capture
demo is not included. The Isaac exporter is a hook for an already-running
capture application, not an RTX driver or a simulator installer. The UE adapter
reads the documented export format, not arbitrary Unreal projects.

## Setup

Use the parent NIDAR environment and weights. From the repository root:

```bash
python -m pip install -r requirements.txt
python tools/download_weights.py --weights-root weights
cd applications/simulators
python -m unittest discover -s tests -v
```

All commands below run from `applications/simulators`. Neither conversion nor
inference requires a simulator installation. Only the USD export hook needs
the existing Isaac runtime. Install `requirements-viewer.txt` at the repository
root to use the optional Open3D viewer.

## Isaac Sim

Use actual camera intrinsics and world poses from the same frozen scene state
as the point cloud. Do not infer calibration from nominal camera ring positions.

For an already-running capture application:

```python
from nidar_sim.isaac_export import export_from_stage

# camera_frames: [(camera_prim_path, uint8_rgb_or_rgba), ...], one snapshot.
# xyz_world: matching Nx3 WORLD coordinates, expressed in USD stage units.
export_from_stage(
    output="data/isaac_frame", stage=stage, xyz_world=xyz_world,
    camera_frames=camera_frames, frame_id="000001", time_code=capture_time_code,
)
```

The caller must transform local LiDAR returns to world coordinates first and
freeze/align all sensor observations. No simulator update, stage save, ROS
extension, file deletion or hidden scene loading occurs in this hook. It reads
the actual USD transform, stage length units and pinhole camera apertures.
Distorted cameras must be rectified; nonzero aperture offsets require explicit
intrinsics through `export_arrays` or the JSON contract below.

For observations already saved to disk, provide a JSON described in
[the input contract](docs/INPUTS.md), then convert:

```bash
python -m nidar_sim.prepare isaacsim --source data/isaac_export/capture.json \
  --output data/isaac_frame
```

## UE5

The retained export layout is `Camera0_AutoSave_00191.png`, other calibrated
cameras with the **same frame token**, `LidarData.ply`, and `calibration.txt`.
The [input contract](docs/INPUTS.md) defines the calibration convention.

```bash
python -m nidar_sim.prepare ue5 --input-root data/ue_export \
  --frame-token 00191 --meters-per-unit 0.01 --point-frame body \
  --output data/ue_frame
```

`0.01` is correct only when BOTH point positions and calibration translations
are centimeters. Use `1` for meters. Declare whether the PLY is already in the
body reference, in the LiDAR frame, or needs the explicit `pointcloud` transform.
The adapter does not guess units, choose the first image from a glob, or apply
the LiDAR transform twice. Empty/truncated calibration and missing cameras fail.
Native UE project/plugin code and scene assets are not bundled.

## Generate Intensity

Use either platform's prepared manifest with the same command:

```bash
python -m nidar_sim.run --manifest data/isaac_frame/manifest.json \
  --weights-root ../../weights --output outputs/isaac_r \
  --signal r --remap waymo --device cpu
```

Use `data/ue_frame/manifest.json` and a new output directory for UE5. Add
`--viewer open3d` for the draggable point cloud. `--check-input` validates the
snapshot and weight paths without model loading or output writes.

Remap choices are `none`, `waymo` and `nuscenes`; there is intentionally no
implicit choice. The last two transfer a bundled dataset's reference intensity
distribution. They are not calibrated simulator ground truth or new sensor
models. Raw R is always saved alongside the final signal. For an intensity-head
diagnostic, use `--signal i_hat --remap none`; it is never silently named R.

Overlapping cameras use `--merge closest` by default; `mean`, `max`, `min` are
also available. Closest means the smallest camera-space depth for a point,
not a per-pixel occlusion z-buffer. Sampling preserves the retained conventions:
Isaac floor, UE nearest. No histogram-based cross-camera brightness matching is
enabled. Resize dimensions and exposure are explicit and saved in the result.

## Outputs

| File | Contents |
| --- | --- |
| `nidar_intensity.npy` | World XYZ in meters plus final scalar intensity |
| `nidar_intensity.ply` | The same scalar plus visualization RGB |
| `raw_signal.npy` | Unremapped R or I_hat, normalized to [0, 1] |
| `intensity_preview.png`, `raw_preview.png` | Top-down point-cloud previews |
| `camera_*/comparison.png` | RGB, pseudo-NIR, R and I_hat at the same view |
| `camera_*/projection_overlay.png` | Projected-point locations over RGB |
| `projection.npz` | Projected mask and contributing-camera count |
| `summary.json` | Output signal, remap, coverage, settings and checksums |

Unprojected points remain zero and are separately identified by the mask.
Projection coverage is not physical visibility. No LiDAR GT is inferred from
PLY colors or simulator intensity fields, and these previews are not GT-error
maps. Existing outputs are never overwritten or deleted.

Source attribution and distribution boundaries are in [NOTICE](NOTICE).
