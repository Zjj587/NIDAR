"""Prepare a portable feature bank from aligned RGBD/action NPZ episodes."""
import argparse
from pathlib import Path
import re

import cv2
import numpy as np

from .common import contained, new_output, read_json, sha, write_json
from .data import FORMAT, load_manifest, validate_episode
from .diagnostics import bank_preview
from .features import feature_bank
from .frontend import FrozenNidar, metadata


def raw_episode(path):
    with np.load(path, allow_pickle=False) as saved:
        rgb, depth, actions = saved["rgb"], saved["depth_m"], saved["actions"]
    if rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[-1] != 3 or depth.shape != rgb.shape[:3]:
        raise ValueError("Expected uint8 RGB [T,H,W,3] and metric depth [T,H,W]")
    if not np.isfinite(depth).all() or (depth < 0).any() or actions.shape != (len(rgb), 7) or not len(rgb):
        raise ValueError("Invalid depth/actions or unaligned sequence")
    if not np.isfinite(actions).all() or np.abs(actions).max() > 1.00001:
        raise ValueError("Expected finite normalized controller actions in [-1,1]")
    return rgb, depth, actions.astype(np.float32)


def prepare(source, output, generator):
    source = Path(source).resolve()
    spec = read_json(source)
    if spec.get("alignment") != "obs[t] -> action[t]":
        raise ValueError("Explicit action alignment is required")
    rows = spec["episodes"]
    if not rows or not any(r["split"] == "train" for r in rows):
        raise ValueError("Training episodes are required for normalization")
    seen, demos = set(), {}
    for row in rows:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", row["id"]) or row["id"] in seen or row["split"] not in ("train", "validation", "test"):
            raise ValueError("Invalid/duplicate episode or unknown split")
        seen.add(row["id"])
        if row["source_demo"] in demos and demos[row["source_demo"]] != row["split"]:
            raise ValueError("Source demo leakage across splits")
        demos[row["source_demo"]] = row["split"]
        path = contained(source.parent, row["file"])
        if "sha256" in row and sha(path) != row["sha256"]:
            raise ValueError("Raw episode checksum mismatch")
        raw_episode(path)
    p90, actions = [], []
    for row in rows:
        if row["split"] == "train":
            rgb, _, act = raw_episode(contained(source.parent, row["file"]))
            p90.extend(float(np.percentile(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), 90)) for f in rgb)
            actions.append(act)
    reference = max(float(np.median(p90)), 1.0)
    joined = np.concatenate(actions)
    output = new_output(output)
    (output / "episodes").mkdir()
    result = dict(format=FORMAT, alignment=spec["alignment"], history=8,
                  preprocessing=metadata(reference), source_manifest_sha256=sha(source),
                  action_mean=joined.mean(0).tolist(), action_std=np.maximum(joined.std(0), 1e-3).tolist(),
                  normalization_source="training_episodes_only", episodes=[])
    for row in rows:
        rgb, depth, act = raw_episode(contained(source.parent, row["file"]))
        features = []
        for image, distance in zip(rgb, depth):
            nir, reflectance = generator(image)
            features.append(feature_bank(image, distance, nir, reflectance, reference))
        bank = np.asarray(features)
        validate_episode(bank, act)
        if not result["episodes"]:
            bank_preview(bank[0], output / "input_preview.png")
        dest = contained(output, "episodes/" + row["id"] + ".npz")
        np.savez_compressed(dest, features=bank, actions=act)
        result["episodes"].append(dict(id=row["id"], source_demo=row["source_demo"], split=row["split"],
                                       file=dest.relative_to(output).as_posix(), frames=len(act), sha256=sha(dest)))
    write_json(output / "manifest.json", result)
    load_manifest(output / "manifest.json")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--nidar-root", type=Path, required=True)
    p.add_argument("--weights-root", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    prepare(a.episodes, a.output, FrozenNidar(a.nidar_root, a.weights_root, a.device))


if __name__ == "__main__":
    main()
