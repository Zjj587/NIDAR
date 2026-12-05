"""Convert only checksum-known legacy policies to tensor-only portable files."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .common import new_output, read_json, require_modern_torch, save_checkpoint, sha
from .frontend import metadata
from .models import make_model


def convert(path, output, catalog, protocol):
    entries = [r for r in catalog["checkpoints"] if r["file"] == path.name]
    if len(entries) != 1:
        raise ValueError("Policy is not in the retained checkpoint catalog")
    entry = entries[0]
    if path.stat().st_size != entry["bytes"] or sha(path) != entry["sha256"]:
        raise ValueError("Legacy policy hash mismatch")
    require_modern_torch()
    allowed = [np.core.multiarray._reconstruct, np.ndarray, np.dtype,
               type(np.dtype("float32")), type(np.dtype("float64"))]
    with torch.serialization.safe_globals(allowed):
        old = torch.load(path, map_location="cpu", weights_only=True)
    if old["method"] != entry["method"] or old["seed"] != entry["seed"]:
        raise ValueError("Legacy identity mismatch")
    net = make_model(entry["method"])
    net.load_state_dict(old["state_dict"], strict=True)
    mean, std = (np.asarray(old[k], np.float32) for k in ("action_mean", "action_std"))
    if not np.array_equal(mean, np.asarray(protocol["action_mean"], np.float32)) or not np.array_equal(std, np.asarray(protocol["action_std"], np.float32)):
        raise ValueError("Legacy action normalization changed")
    payload = dict(format="nidar-bc-v1", method=entry["method"], seed=entry["seed"], history=8,
        state_dict=net.state_dict(), action_mean=torch.from_numpy(mean.copy()), action_std=torch.from_numpy(std.copy()),
        preprocessing=metadata(protocol["reference_p90"]), data_sha256=None,
        train_demos=protocol["train_demos"], validation_demos=protocol["validation_demos"],
        legacy_sha256=entry["sha256"], selection="retained_historical_checkpoint")
    if output.exists():
        raise FileExistsError(output)
    save_checkpoint(output, payload)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--legacy-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    catalog, protocol = (read_json(root / n) for n in ("policy_weights.json", "historical_protocol.json"))
    out = new_output(a.output)
    for row in catalog["checkpoints"]:
        convert(a.legacy_dir / row["file"], out / row["file"], catalog, protocol)


if __name__ == "__main__":
    main()
