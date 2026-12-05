"""Convert a hash-bound retained HDF5 cache without changing its features."""
import argparse
from pathlib import Path
import re

import numpy as np

from .common import contained, new_output, read_json, sha, write_json
from .data import FORMAT, load_manifest, validate_episode
from .frontend import metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--legacy-manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    import h5py
    old = read_json(a.legacy_manifest)
    if sha(a.cache) != old["cache_sha256"]:
        raise ValueError("Retained cache checksum mismatch")
    ids, demos = set(), {}
    for split in ("train", "validation"):
        for row in old[split]:
            if not re.fullmatch(r"[A-Za-z0-9_-]+", row["key"]) or row["key"] in ids:
                raise ValueError("Invalid or duplicate retained episode ID")
            ids.add(row["key"])
            if row["demo"] in demos and demos[row["demo"]] != split:
                raise ValueError("Source demo leakage across splits")
            demos[row["demo"]] = split
    out = new_output(a.output)
    rows = []
    with h5py.File(a.cache, "r") as source:
        for split in ("train", "validation"):
            for row in old[split]:
                group = source[row["key"]]
                bank, actions = group["features"][:], group["actions"][:].astype(np.float32)
                validate_episode(bank, actions)
                path = contained(out, row["key"] + ".npz")
                np.savez_compressed(path, features=bank, actions=actions)
                rows.append(dict(id=row["key"], source_demo=row["demo"], split=split, file=path.name,
                                 frames=len(actions), sha256=sha(path)))
    result = dict(format=FORMAT, alignment="obs[t] -> action[t]", history=8, episodes=rows,
                  preprocessing=metadata(old["reference_p90"]), action_mean=old["action_mean"],
                  action_std=old["action_std"], normalization_source="retained_training_manifest",
                  legacy_cache_sha256=old["cache_sha256"])
    write_json(out / "manifest.json", result)
    load_manifest(out / "manifest.json")


if __name__ == "__main__":
    main()
