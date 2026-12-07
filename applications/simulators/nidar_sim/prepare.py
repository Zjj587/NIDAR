"""Convert an explicit Isaac export or the retained UE camera/calibration format."""
import argparse
import json
from pathlib import Path
import re

import cv2
import numpy as np

from .geometry import legacy_rpy_pose, meters, optical_from_pose
from .io import identifier, read_xyz, source_file, write_snapshot


def rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Missing or undecodable RGB image: " + str(path))
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def prepare_isaac(source, output):
    source = Path(source).resolve()
    spec = json.loads(source.read_text())
    if spec.get("format") != "nidar-isaac-export-v1" or spec.get("point_coordinates") != "world":
        raise ValueError("Provide explicit world-frame points and actual USD camera poses")
    scale = meters(spec["meters_per_unit"])
    xyz = read_xyz(source_file(source.parent, spec["pointcloud"])) * scale
    cameras = []
    for camera in spec["cameras"]:
        image = rgb(source_file(source.parent, camera["image"]))
        cameras.append(dict(id=camera["id"], rgb=image, width=camera["width"], height=camera["height"],
            intrinsic=camera["intrinsic"], optical_from_world=optical_from_pose(camera["world_from_camera_usd"], "usd", scale)))
    return write_snapshot(output, "isaacsim", spec["frame_id"], xyz, cameras, [source.parent],
                          dict(source="explicit_usd_camera_export", meters_per_source_unit=scale))


def parse_legacy_ue(path):
    # This is a documented legacy text format, not an Unreal FRotator parser.
    text = Path(path).read_text(encoding="utf-8")
    pattern = r"(camera\d+_to_body|lidar_to_body|pointcloud):\s*\(x,y,z\):\s*([^\n]+)\s*\(r,p,q\):([^\n]+)"
    poses = {}
    for match in re.finditer(pattern, text, re.IGNORECASE):
        name = match[1].lower()
        if name in poses:
            raise ValueError("Duplicate calibration pose: " + name)
        xyz = [float(x.strip()) for x in match[2].split(",")]
        angles = [float(x.strip().replace("\N{DEGREE SIGN}", "")) for x in match[3].split(",")]
        poses[name] = legacy_rpy_pose(xyz, angles)
    fovs = re.findall(r"FOV\s*=\s*([-+0-9.eE]+)", text)
    sizes = re.findall(r"width\s*:\s*(\d+)\s+height\s*:\s*(\d+)", text)
    if len(fovs) != 1 or len(sizes) != 1 or not 0 < float(fovs[0]) < 180:
        raise ValueError("Expected one valid horizontal FOV and image width/height")
    if len(poses) != len(re.findall(r"(?:camera\d+_to_body|lidar_to_body|pointcloud):", text, re.IGNORECASE)):
        raise ValueError("Malformed calibration block")
    return poses, float(fovs[0]), tuple(map(int, sizes[0]))


def prepare_ue(root, output, token, scale, point_frame, cloud="LidarData.ply", calibration="calibration.txt"):
    root, scale = Path(root).resolve(), meters(scale)
    identifier(token)
    poses, fov, (width, height) = parse_legacy_ue(source_file(root, calibration))
    camera_keys = sorted((k for k in poses if k.startswith("camera")), key=lambda k: int(re.search(r"\d+", k)[0]))
    if not camera_keys or width <= 0 or height <= 0:
        raise ValueError("Camera calibration is incomplete")
    xyz = read_xyz(source_file(root, cloud))
    if point_frame not in ("body", "lidar", "pointcloud"):
        raise ValueError("Declare the point frame explicitly")
    if point_frame != "body":
        key = "lidar_to_body" if point_frame == "lidar" else "pointcloud"
        if key not in poses:
            raise ValueError("Missing point-cloud transform: " + key)
        pose = poses[key]
        xyz = xyz @ pose[:3, :3].T + pose[:3, 3]
    focal = width / (2 * np.tan(np.deg2rad(fov) / 2))
    k = [[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]]
    cameras = []
    for key in camera_keys:
        index = int(re.search(r"\d+", key)[0])
        image = rgb(source_file(root, f"Camera{index}_AutoSave_{token}.png"))
        cameras.append(dict(id=f"camera_{index:02d}", rgb=image, width=width, height=height,
            intrinsic=k, optical_from_world=optical_from_pose(poses[key], "ue", scale)))
    return write_snapshot(output, "ue5", token, xyz * scale, cameras, [root],
        dict(source="legacy_ue_export", pose_convention="Rz(yaw)Ry(pitch)Rx(roll)",
             meters_per_source_unit=scale, source_point_frame=point_frame, world_reference="body"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="platform", required=True)
    isaac = modes.add_parser("isaacsim")
    isaac.add_argument("--source", type=Path, required=True, help="Explicit camera/export JSON")
    isaac.add_argument("--output", type=Path, required=True)
    ue = modes.add_parser("ue5")
    ue.add_argument("--input-root", type=Path, required=True)
    ue.add_argument("--output", type=Path, required=True)
    ue.add_argument("--frame-token", required=True)
    ue.add_argument("--meters-per-unit", type=float, required=True)
    ue.add_argument("--point-frame", choices=("body", "lidar", "pointcloud"), required=True)
    ue.add_argument("--pointcloud", default="LidarData.ply")
    ue.add_argument("--calibration", default="calibration.txt")
    args = parser.parse_args()
    if args.platform == "isaacsim":
        result = prepare_isaac(args.source, args.output)
    else:
        result = prepare_ue(args.input_root, args.output, args.frame_token, args.meters_per_unit,
                            args.point_frame, args.pointcloud, args.calibration)
    print(result)


if __name__ == "__main__":
    main()
