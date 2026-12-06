"""Render aligned expert trajectories from a legacy robomimic Lift HDF5."""
import argparse
from pathlib import Path
import re

import numpy as np

from .common import new_output, read_json, sha, write_json

NOMINAL = dict(scale=1.0, headlight_scale=1.0, azimuth_deg=0.0, shadow=False)


def step_env(env, action):
    result = env.step(action)
    if len(result) == 4:
        _, reward, done, _ = result
    elif len(result) == 5:
        _, reward, terminated, truncated, _ = result
        done = terminated or truncated
    else:
        raise ValueError("Unsupported simulator step return")
    return float(reward), bool(done)


def collect(args):
    import h5py
    from . import scene
    splits = read_json(args.splits)
    if set(splits) - {"train", "validation", "test"} or not splits.get("train") or not splits.get("validation"):
        raise ValueError("Explicit train/validation and optional test demo IDs required")
    ids = [demo for demos in splits.values() for demo in demos]
    if len(set(ids)) != len(ids) or not all(re.fullmatch(r"demo_[0-9]+", d) for d in ids):
        raise ValueError("Duplicate or invalid source IDs")
    output = new_output(args.output)
    records = []
    with h5py.File(args.source, "r") as source:
        if any(d not in source["data"] for d in ids):
            raise ValueError("Missing source demo")
        env = scene.create_env(source)
        try:
            if float(env.env.control_freq) != 20.0:
                raise ValueError("Expected recorded 20 Hz controller")
            for split, demos in splits.items():
                for demo in demos:
                    group = source["data"][demo]
                    scene.reset_scene(env, group, NOMINAL)
                    rgb, depth, actions = [], [], []
                    for action in group["actions"]:
                        # Capture before applying action[t]; no per-step reset or teleport.
                        image, distance, _ = scene.frame(env)
                        rgb.append(image)
                        depth.append(distance)
                        actions.append(np.asarray(action, np.float32))
                        _, done = step_env(env, actions[-1])
                        if done:
                            break
                    file = output / (demo + ".npz")
                    np.savez_compressed(file, rgb=np.asarray(rgb), depth_m=np.asarray(depth),
                                        actions=np.asarray(actions, np.float32))
                    records.append(dict(id=demo, source_demo=demo, split=split,
                                        file=file.name, frames=len(actions), sha256=sha(file)))
                    write_json(output / "progress.json", dict(completed=len(records), total=len(ids)))
        finally:
            scene.close_env(env)
    write_json(output / "episodes.json", dict(alignment="obs[t] -> action[t]",
        source_sha256=sha(args.source), scene="lift_c4_nominal", episodes=records))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--splits", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    collect(p.parse_args())


if __name__ == "__main__":
    main()
