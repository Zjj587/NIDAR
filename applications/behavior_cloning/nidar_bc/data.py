"""Episode-disjoint, action-aligned windows without duplicating histories."""
from functools import lru_cache
from pathlib import Path
import re

import numpy as np
import torch
from torch.utils.data import Dataset

from .common import contained, read_json, sha
from .features import inputs

FORMAT = "nidar-bc-bank-v1"


def validate_episode(features, actions):
    if features.dtype != np.uint8 or features.ndim != 4 or features.shape[1:] != (10, 128, 128):
        raise ValueError("features must be uint8 [T,10,128,128]")
    if actions.shape != (len(features), 7) or len(features) == 0:
        raise ValueError("actions must be aligned [T,7]")
    if actions.dtype != np.float32 or not np.isfinite(actions).all() or np.abs(actions).max() > 1.00001:
        raise ValueError("actions must be finite float32 in [-1,1]")


def load_manifest(path, verify_files=True):
    path = Path(path).resolve()
    value = read_json(path)
    if value.get("format") != FORMAT or value.get("alignment") != "obs[t] -> action[t]":
        raise ValueError("Unsupported bank or action alignment")
    if value.get("history") != 8 or not value.get("episodes"):
        raise ValueError("Expected history=8 and nonempty episodes")
    ids, demos = set(), {}
    for row in value["episodes"]:
        if row["split"] not in ("train", "validation", "test"):
            raise ValueError("Unknown split")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", row["id"]) or row["id"] in ids:
            raise ValueError("Invalid or duplicate episode ID")
        ids.add(row["id"])
        demo = row["source_demo"]
        if demo in demos and demos[demo] != row["split"]:
            raise ValueError("Source demo appears in different splits: " + demo)
        demos[demo] = row["split"]
        file = contained(path.parent, row["file"])
        if verify_files:
            if sha(file) != row["sha256"]:
                raise ValueError("Episode checksum mismatch: " + row["id"])
            with np.load(file, allow_pickle=False) as saved:
                validate_episode(saved["features"], saved["actions"])
                if row["frames"] != len(saved["actions"]):
                    raise ValueError("Episode length mismatch")
    mean, std = (np.asarray(value[k], np.float32) for k in ("action_mean", "action_std"))
    if mean.shape != (7,) or std.shape != (7,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std < 1e-3).any():
        raise ValueError("Invalid action statistics")
    reference = value["preprocessing"]["reference_p90"]
    if not np.isfinite(reference) or not 0 < reference <= 255:
        raise ValueError("Invalid RGB reference percentile")
    value["manifest_sha256"] = sha(path)
    return value


class Windows(Dataset):
    def __init__(self, manifest_path, method, split, manifest=None):
        self.path = Path(manifest_path).resolve()
        self.manifest = manifest or load_manifest(self.path)
        self.method, self.history = method, self.manifest["history"]
        self.rows = [r for r in self.manifest["episodes"] if r["split"] == split]
        if not self.rows:
            raise ValueError("Empty requested split: " + split)
        self.mean, self.std = (np.asarray(self.manifest[k], np.float32) for k in ("action_mean", "action_std"))
        self.indices = [(i, t) for i, row in enumerate(self.rows) for t in range(row["frames"])]

    @lru_cache(maxsize=2)
    def episode(self, index):
        with np.load(contained(self.path.parent, self.rows[index]["file"]), allow_pickle=False) as saved:
            return saved["features"], saved["actions"]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        episode, t = self.indices[index]
        bank, actions = self.episode(episode)
        steps = np.maximum(np.arange(t - self.history + 1, t + 1), 0)
        return torch.from_numpy(inputs(bank[steps], self.method)), torch.from_numpy(
            (actions[t] - self.mean) / self.std), torch.from_numpy(actions[t])
