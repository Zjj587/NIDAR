# Simulator Input Contract

## Isaac Export JSON

`capture.json` lives beside its image and point files. Example for one camera:

```json
{
  "format": "nidar-isaac-export-v1",
  "frame_id": "000001",
  "point_coordinates": "world",
  "meters_per_unit": 1.0,
  "pointcloud": "points.npy",
  "cameras": [{
    "id": "camera_00",
    "image": "camera_00.png",
    "width": 640,
    "height": 480,
    "intrinsic": [[320, 0, 320], [0, 320, 240], [0, 0, 1]],
    "world_from_camera_usd": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1.7], [0, 0, 0, 1]]
  }]
}
```

Numbers above illustrate the schema, not a calibration for an existing scene.
Use calibrated values from your scene. Matrices act on **column vectors**;
transpose a raw USD `Gf.Matrix4d` representation. USD camera local axes are
right/up/backward; optical axes are right/down/forward. Points and matrix
translations use the same declared source length unit. NPY contains exactly
three XYZ columns; PLY uses named x/y/z vertex properties, in any property order.

Camera images must be rectified pinhole RGB images at the declared dimensions,
not depth or colorized reflectance images. The hook accepts RGB/RGBA arrays;
OpenCV reads are converted from BGR. Relative paths cannot escape the snapshot.

## Retained UE Calibration Text

```text
camera0_to_body:
(x,y,z): 0,0,0
(r,p,q): 0,0,0
lidar_to_body:
(x,y,z): 0,0,0
(r,p,q): 0,0,0
FOV=90
width:1920 height:1080
```

Add one `cameraN_to_body` block per camera. The optional `pointcloud` block uses
the same layout. Angles are degrees and preserve the retained pipeline's
`Rz(q) @ Ry(p) @ Rx(r)` convention. **This is not a general FRotator parser**;
do not paste arbitrary native UE Euler angles without checking the convention.
UE camera axes are forward/right/up, mapped to optical as `(Y, -Z, X)`.
FOV is horizontal, with square pixels and centered principal point. Different
per-camera intrinsics or distortion require conversion to the normalized
snapshot contract instead of this legacy parser.

`--point-frame body` means XYZ is already in the reference used by the camera
poses. `lidar` applies `lidar_to_body`; `pointcloud` applies that named block.
Both point data and pose translations are scaled by `--meters-per-unit`.

## Prepared Snapshot

Preparation writes `manifest.json`, `points.npy` and lossless RGB PNGs. The
manifest identifies `nidar-simulator-frame-v1`, platform, frame ID, meters,
world-frame XYZ, and each camera's `intrinsic` and `optical_from_world` matrices.
Image and point checksums are required. Missing cameras, changed files,
duplicate IDs, NaNs, scaled/sheared transforms, or incomplete status are rejected.
UE's body reference is named "world" only within this single snapshot; no
global trajectory or registration across unrelated snapshots is implied.

Keep a record of capture time, scene state, simulator version and asset rights
with the source observations. Current conversion cannot prove synchronization
from filenames alone. The package does not silently invent GT intensity or
camera calibration for old point-cloud-only captures.
